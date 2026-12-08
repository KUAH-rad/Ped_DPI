"""Pituitary model v1: two stages, EfficientNet-B0 + FPN decoder, DSNT (soft-argmax) keypoints.

stage loc : whole slice resampled to LOC_MM mm/px, LOC_PX square -> gland centre (1 heatmap).
stage kp  : CROP_MM crop around the centre at KP_PX px -> caliper endpoints (S: 4, C: 2) + morphology.

python train.py loc            # one locator for both views
python train.py kp S|C         # endpoint model per view
"""
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import json
import random

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from encoders import make_encoder  # noqa: E402

CACHE = Path("../data/cache")
OUT = Path("../runs"); OUT.mkdir(exist_ok=True)
LOC_MM, LOC_PX = 0.8, 320       # 256 mm field of view
CROP_MM, KP_PX = 32.0, 256      # 0.125 mm/px
MORPH = ["concave", "flat", "convex"]
DEV = "cuda" if torch.cuda.is_available() else "cpu"   # CPU when CUDA_VISIBLE_DEVICES="" (inference only)


# ---------------------------------------------------------------- data
HOLDOUT = None   # "vendor:Philips", "vendor:Siemens" or "year:2020" (see apply_holdout)


def apply_holdout(lab, spec):
    """Re-split by patient for hold-out validation. Held-out group (all its patients) -> test; the rest keep val as val,
    train + test -> train. Patients whose studies fall in both groups are dropped."""
    lab = lab.copy()
    kind, val = spec.split(":")
    if kind == "vendor":
        grp = lab.vendor.astype(str).str.split().str[0].str.capitalize() == val
    elif kind == "year":
        grp = lab.study.str[:4].astype(int) >= int(val)
    else:
        raise ValueError(spec)
    g = grp.groupby(lab.pid).agg(["all", "any"])
    held, mixed = set(g.index[g["all"]]), set(g.index[g["any"] & ~g["all"]])
    lab = lab[~lab.pid.isin(mixed)].copy()
    h = lab.pid.isin(held)
    lab.loc[h, "split"] = "test"
    lab.loc[~h & (lab.split == "test"), "split"] = "train"
    return lab


def load(view=None):
    lab = pd.read_csv("labels.csv", dtype={"pid": str, "study": str})
    lab = lab[lab.use & lab.x0.notna()]
    if HOLDOUT:
        lab = apply_holdout(lab, HOLDOUT)
    lab = lab.merge(report_targets(), on=["pid", "study"], how="left")
    for c in ("rep_size", "rep_abn", "rep_les"):
        lab[c] = lab[c].fillna(-1).astype(int)
    if view:
        lab = lab[lab.view == view]
    imgs = {}
    for s in lab.stem:
        a = np.load(CACHE / f"{s}.npy")
        lo, hi = np.percentile(a, [1, 99.5])
        imgs[s] = np.clip((a - lo) / (hi - lo + 1e-6), 0, 1.2).astype(np.float32)
    return lab.reset_index(drop=True), imgs


def report_targets():
    """Report-derived weak labels (local LLM extraction): size 0 small/1 normal/2 enlarged, abnormal 0/1, lesion 0/1; -1 = unknown."""
    r = pd.read_csv(Path(__file__).resolve().parent.parent / "data" / "report_labels.csv", dtype={"PATIENT_ID": str})
    r["pid"] = r.PATIENT_ID.astype(str); r["study"] = pd.to_datetime(r.STUDY_DTTM_1).dt.strftime("%Y%m%d")
    r = r.drop_duplicates(["pid", "study"])
    r["rep_size"] = r.pituitary_size.map({"small": 0, "normal": 1, "enlarged": 2, "large": 2})
    r["rep_abn"] = r.pituitary_overall.map({"normal": 0, "abnormal": 1})
    les = r.pituitary_lesion.fillna("not_mentioned")
    r["rep_les"] = np.where(les == "none", 0, np.where(les == "not_mentioned", -1, 1))
    return r[["pid", "study", "rep_size", "rep_abn", "rep_les"]]


def kps(r):
    k = 4 if r.view == "S" else 2
    return np.array([[r[f"x{i}"], r[f"y{i}"]] for i in range(k)], np.float64)


def affine(center, spacing, out_mm, out_px, rot=0.0, scale=1.0, shift=(0, 0)):
    """Matrix mapping source pixels -> output pixels (centre at middle, out_mm field)."""
    s = spacing / (out_mm / out_px) * scale
    a = math.radians(rot)
    R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]) * s
    t = np.array([out_px / 2, out_px / 2]) + np.asarray(shift) - R @ np.asarray(center)
    return np.hstack([R, t[:, None]])


def warp(img, M, n):
    return cv2.warpAffine(img, M, (n, n), flags=cv2.INTER_LINEAR, borderValue=0)


class DS(torch.utils.data.Dataset):
    def __init__(self, lab, imgs, stage, train, centers=None):
        self.lab, self.imgs, self.stage, self.train, self.centers = lab, imgs, stage, train, centers

    def __len__(self):
        return len(self.lab)

    def __getitem__(self, i):
        r = self.lab.iloc[i]
        img, k = self.imgs[r.stem], kps(r)
        rng = np.random
        aug = self.train
        rot = rng.uniform(-10, 10) if aug else 0
        sc = rng.uniform(0.9, 1.1) if aug else 1
        if self.stage == "loc":
            c = np.array([r.cols / 2, r.rows / 2])
            M = affine(c, r.spacing, LOC_MM * LOC_PX, LOC_PX, rot, sc, rng.uniform(-30, 30, 2) if aug else (0, 0))
            n = LOC_PX
            tgt = (k.mean(0, keepdims=True) @ M[:, :2].T + M[:, 2])
        else:
            c = self.centers[i] if self.centers is not None else k.mean(0)
            jit = rng.normal(0, 1.5 / r.spacing, 2) if aug else 0   # ~1.5 mm locator error
            M = affine(c + jit, r.spacing, CROP_MM, KP_PX, rot, sc)
            n = KP_PX
            tgt = k @ M[:, :2].T + M[:, 2]
        x = warp(img, M, n)
        if aug:
            x = np.clip(x * rng.uniform(0.85, 1.15) + rng.uniform(-0.08, 0.08), 0, 1.3) ** rng.uniform(0.8, 1.25)
            if self.stage == "kp" and r.view == "C" and rng.rand() < 0.5:   # left-right flip, swap TV ends
                x = x[:, ::-1].copy(); tgt = tgt[::-1].copy(); tgt[:, 0] = n - 1 - tgt[:, 0]
        y = torch.tensor(tgt / n * 2 - 1, dtype=torch.float32)   # normalised [-1, 1]
        m = MORPH.index(r.morph) if r.morph in MORPH else -1
        return torch.from_numpy(np.ascontiguousarray(x))[None], y, m, i


# ---------------------------------------------------------------- model
class Net(nn.Module):
    def __init__(self, k, stride, morph=False, enc="effb0", freeze=False, report=False):
        super().__init__()
        self.enc = make_encoder(enc)
        self.freeze = freeze
        if freeze:
            for p in self.enc.backbone.parameters():
                p.requires_grad = False
        ch = self.enc.channels
        lvl = int(math.log2(stride)) - 1
        self.lat = nn.ModuleList(nn.Conv2d(c, 96, 1) for c in ch[lvl:])
        self.head = nn.Sequential(nn.Conv2d(96, 96, 3, padding=1), nn.BatchNorm2d(96), nn.ReLU(),
                                  nn.Conv2d(96, 96, 3, padding=1), nn.BatchNorm2d(96), nn.ReLU(),
                                  nn.Conv2d(96, k, 1))
        self.lvl = lvl
        self.cls = nn.Sequential(nn.Dropout(0.3), nn.Linear(ch[-1], 3)) if morph else None
        self.rep = nn.Sequential(nn.Dropout(0.3), nn.Linear(ch[-1], 3 + 2 + 2)) if report else None
        self.last_rep = None

    def train(self, mode=True):
        super().train(mode)
        if self.freeze:   # frozen backbone keeps its BN statistics
            self.enc.backbone.eval()
        return self

    def forward(self, x):
        f = self.enc(x)[self.lvl:]
        y = self.lat[-1](f[-1])
        for i in range(len(f) - 2, -1, -1):
            y = F.interpolate(y, size=f[i].shape[-2:], mode="bilinear", align_corners=False) + self.lat[i](f[i])
        hm = self.head(y)
        g = f[-1].mean((2, 3))
        logit = self.cls(g) if self.cls is not None else None
        self.last_rep = self.rep(g) if self.rep is not None else None   # report heads (training only)
        return hm, logit


def dsnt(hm):
    """Heatmap logits -> (prob map, expected coordinate in [-1, 1])."""
    b, k, h, w = hm.shape
    p = hm.flatten(2).float().softmax(-1).view(b, k, h, w)
    xs = (torch.arange(w, device=hm.device) + 0.5) / w * 2 - 1
    ys = (torch.arange(h, device=hm.device) + 0.5) / h * 2 - 1
    return p, torch.stack([(p.sum(2) * xs).sum(-1), (p.sum(3) * ys).sum(-1)], -1)


def gauss_reg(p, y, sigma):
    """JS divergence between heatmap and a Gaussian at the target (DSNT regulariser)."""
    b, k, h, w = p.shape
    xs = (torch.arange(w, device=p.device) + 0.5) / w * 2 - 1
    ys = (torch.arange(h, device=p.device) + 0.5) / h * 2 - 1
    g = torch.exp(-((xs[None, None, None, :] - y[..., 0, None, None]) ** 2 +
                    (ys[None, None, :, None] - y[..., 1, None, None]) ** 2) / (2 * sigma ** 2))
    g = g / g.sum((2, 3), keepdim=True).clamp_min(1e-12)
    m = 0.5 * (p + g)
    kl = lambda a, c: (a * (a.clamp_min(1e-12).log() - c.clamp_min(1e-12).log())).sum((2, 3))
    return 0.5 * (kl(p, m) + kl(g, m)).mean()


# ---------------------------------------------------------------- train / eval
def run(stage, view=None, epochs=None, enc="effb0", freeze=False, seed=0, outdir=OUT, morph_w=0.02, balanced=False,
        frac=1.0, report_w=0.0):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    lab, imgs = load(view)
    # rad_ok: radiologist labels (caliper + morphology) available; kp_ok: rad_ok and caliper label verified (<=1 mm)
    lab["rad_ok"] = True
    if frac < 1:   # label-efficiency: radiologist labels only for a fixed subset of train patients
        # same subset as the earlier frac runs: drawn from train patients that have a verified endpoint label in this view
        elig = (lab.split == "train") & (lab.kp_clean | (stage == "loc"))
        pids = np.sort(lab[elig].pid.unique())
        keep = set(np.random.default_rng(1000 + seed).permutation(pids)[:int(round(frac * len(pids)))])
        lab.loc[(lab.split == "train") & ~lab.pid.isin(keep), "rad_ok"] = False
    lab["kp_ok"] = lab.rad_ok & (lab.kp_clean | (lab.split != "train") | (stage == "loc"))
    trn = lab.split == "train"
    if report_w > 0:   # reports exist for every exam: keep all train images, mask the radiologist losses instead
        lab.loc[trn & ~lab.rad_ok, "morph"] = np.nan
    else:
        lab = lab[lab.kp_ok | ~trn]
    lab = lab.reset_index(drop=True)
    k, stride, n = (1, 4, LOC_PX) if stage == "loc" else ((4 if view == "S" else 2), 2, KP_PX)
    epochs = epochs or (60 if stage == "loc" else 100)
    tr, va = lab[lab.split == "train"], lab[lab.split == "val"]
    mk = lambda d, t: torch.utils.data.DataLoader(DS(d.reset_index(drop=True), imgs, stage, t), batch_size=24,
                                                  shuffle=t, num_workers=8, drop_last=t, persistent_workers=True,
                                                  worker_init_fn=lambda w: np.random.seed(torch.initial_seed() % 2**32))
    dl_tr, dl_va = mk(tr, True), mk(va, False)
    net = Net(k, stride, morph=stage == "kp", enc=enc, freeze=freeze, report=report_w > 0).to(DEV)
    kp_ok_t = torch.tensor(tr.kp_ok.values)
    rep_t = torch.tensor(tr[["rep_size", "rep_abn", "rep_les"]].values, dtype=torch.long)
    bb = {id(p) for p in net.enc.backbone.parameters()}
    enc_lr = 4e-4 if enc in ("effb0", "r50") else 5e-5      # ViTs fine-tune with a small lr
    groups = [{"params": [p for p in net.parameters() if id(p) not in bb and p.requires_grad], "lr": 1e-3}]
    if not freeze:
        groups.append({"params": list(net.enc.backbone.parameters()), "lr": enc_lr})
    opt = torch.optim.AdamW(groups, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in groups],
                                                total_steps=epochs * len(dl_tr), pct_start=0.1)
    sigma = 2 * stride / n * 2   # 2 output px, in normalised units
    tag = f"{stage}{view or ''}" if enc == "effb0" and not freeze and seed == 0 and outdir == OUT else \
        f"{stage}{view or ''}_{enc}{'_frz' if freeze else ''}_s{seed}"
    if morph_w != 0.02 or balanced:
        tag += f"_mw{morph_w:g}{'bal' if balanced else ''}"
    if frac < 1:
        tag += f"_frac{int(frac * 100)}"
    if report_w > 0:
        tag += f"_rep{report_w:g}"
    outdir.mkdir(parents=True, exist_ok=True)
    json.dump(dict(stage=stage, view=view, enc=enc, freeze=freeze, seed=seed, epochs=epochs, morph_w=morph_w,
                   balanced=balanced, frac=frac, report_w=report_w, holdout=HOLDOUT, n_train=int(len(tr)), n_val=int(len(va)), n_train_kp=int(tr.kp_ok.sum())),
              open(outdir / f"{tag}.json", "w"))
    cw = None
    if balanced:   # inverse-frequency class weights from the training images
        cnt = tr.morph.map({m_: i for i, m_ in enumerate(MORPH)}).value_counts().reindex(range(3)).fillna(1).values
        cw = torch.tensor(cnt.sum() / (3 * cnt), dtype=torch.float32, device=DEV)
    best, best_f1 = 1e9, -1.0
    for ep in range(epochs):
        net.train()
        for x, y, m, idx in dl_tr:
            x, y, m = x.to(DEV), y.to(DEV), m.to(DEV)
            ok = kp_ok_t[idx].to(DEV)
            with torch.autocast("cuda", torch.bfloat16):
                hm, logit = net(x)
            p, c = dsnt(hm)
            loss = torch.zeros((), device=DEV)
            if ok.any():
                loss = loss + (c - y).abs().sum(-1)[ok].mean() + gauss_reg(p[ok], y[ok], sigma)
            if net.last_rep is not None:
                rl, rt = net.last_rep.float(), rep_t[idx].to(DEV)
                for a, b, j in ((0, 3, 0), (3, 5, 1), (5, 7, 2)):
                    if (rt[:, j] >= 0).any():
                        loss = loss + report_w * F.cross_entropy(rl[:, a:b], rt[:, j], ignore_index=-1)
            if logit is not None and (m >= 0).any():
                loss = loss + morph_w * F.cross_entropy(logit.float()[m >= 0], m[m >= 0], weight=cw, label_smoothing=0.1)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        res = evaluate(net, dl_va, stage)
        # kp: mean |pred - Excel| over the view's measurements (Excel is the truth, also for unclean labels)
        score = res["err_mm"].mean() if stage == "loc" else res.filter(like="xl_err").abs().mean().mean()
        if score < best:
            best = score; torch.save(net.state_dict(), outdir / f"{tag}.pt")
            res.to_csv(outdir / f"{tag}_val.csv", index=False)
        f1 = -1.0
        if stage == "kp":   # morphology is selected on its own (image-level macro F1 on val)
            from sklearn.metrics import f1_score
            ok = res.morph_true >= 0
            f1 = f1_score(res.morph_true[ok], res.morph_pred[ok], average="macro")
            if f1 > best_f1:
                best_f1 = f1; torch.save(net.state_dict(), outdir / f"{tag}_morphbest.pt")
                res.to_csv(outdir / f"{tag}_morphbest_val.csv", index=False)
        if ep % 5 == 4 or ep == epochs - 1:
            msg = f"{tag} ep{ep+1} val score {score:.3f}mm (best {best:.3f})"
            if stage == "kp":
                msg += f" morph acc {(res.morph_pred == res.morph_true)[ok].mean():.3f} F1 {f1:.3f} (best {best_f1:.3f})"
            print(msg, flush=True)
    return best


@torch.no_grad()
def evaluate(net, dl, stage):
    """Per-image errors in mm on the source grid."""
    net.eval(); ds = dl.dataset; rows = []
    for x, y, m, idx in dl:
        with torch.autocast("cuda", torch.bfloat16):
            hm, logit = net(x.to(DEV))
        _, c = dsnt(hm)
        c, y = c.cpu().numpy(), y.numpy()
        prob = logit.float().softmax(-1).cpu().numpy() if logit is not None else None
        for j, i in enumerate(idx.tolist()):
            r = ds.lab.iloc[i]
            n = LOC_PX if stage == "loc" else KP_PX
            mm = LOC_MM if stage == "loc" else CROP_MM / KP_PX
            pc, tc = (c[j] + 1) / 2 * n * mm, (y[j] + 1) / 2 * n * mm   # mm in crop frame (no aug -> isotropic)
            row = dict(stem=r.stem, pid=r.pid, study=r.study, view=r.view, err_mm=np.linalg.norm(pc - tc, axis=-1).mean())
            if stage == "kp":
                for nm, a, b in ([("h", 0, 1), ("ap", 2, 3)] if r.view == "S" else [("tv", 0, 1)]):
                    row[f"{nm}_pred"] = np.linalg.norm(pc[a] - pc[b]); row[f"{nm}_lab"] = np.linalg.norm(tc[a] - tc[b])
                    row[f"len_err_{nm}"] = row[f"{nm}_pred"] - row[f"{nm}_lab"]
                    xl = {"h": r.height, "ap": r.ap, "tv": r.tv}[nm]
                    row[f"xl_err_{nm}"] = row[f"{nm}_pred"] - xl if xl == xl and xl < 40 else np.nan
                row["morph_true"] = m[j].item(); row["morph_pred"] = int(prob[j].argmax())
                row.update({f"p_{q}": prob[j][t] for t, q in enumerate(MORPH)})
            rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("stage"); ap.add_argument("view", nargs="?")
    ap.add_argument("--enc", default="effb0"); ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--epochs", type=int)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--morph_w", type=float, default=0.02); ap.add_argument("--balanced", action="store_true")
    ap.add_argument("--frac", type=float, default=1.0); ap.add_argument("--report_w", type=float, default=0.0)
    ap.add_argument("--holdout", default=None, help="vendor:Philips | vendor:Siemens | year:2020")
    a = ap.parse_args()
    HOLDOUT = a.holdout
    run(a.stage, a.view, a.epochs, a.enc, a.freeze, a.seed, Path(a.out), a.morph_w, a.balanced, a.frac, a.report_w)
