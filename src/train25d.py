"""2.5D endpoint model with a 3D brain-MRI foundation encoder (BrainSegFounder, MONAI SwinUNETR-swinViT).

Input: the 32-mm in-plane crop (256x256, 0.125 mm/px, same as the 2D model) of every slice in the slab
(±8 mm around the measurement slice), resampled to D planes along z. The 3D features are averaged over depth
and fed to the same FPN + DSNT head and morphology head as the 2D model, which predicts the endpoints on
the measurement (centre) slice. Compared settings: pretrained fine-tune, pretrained frozen, random init.

python train25d.py S --init pre|frz|scratch --seed 0 [--px 256] [--centre] [--batch 8]
--px 256 gives the same 0.125 mm/px as the 2D model (default 128 = 0.25 mm/px).
--centre feeds only the measurement slice, repeated over all D planes (2D information through the 3D encoder).
"""
import argparse
import json
import math
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train import (CROP_MM, DEV, KP_PX, MORPH, affine, dsnt, evaluate, gauss_reg, kps, load)  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SLABS = ROOT / "data" / "slabs"
WEIGHTS = ROOT / "weights" / "model_weights_UKB-pretrain.pt"
D, ZMM, P25 = 16, 8.0, 128   # depth planes, half-range (mm), in-plane pixels (0.25 mm/px over 32 mm)
Z = np.linspace(-ZMM, ZMM, D)


def load_slabs(lab):
    vols = {}
    for s in lab.stem:
        f = SLABS / f"{s}.npz"
        if f.exists():
            z = np.load(f)
            v = z["vol"]; lo, hi = np.percentile(v, [1, 99.5])
            vols[s] = (np.clip((v - lo) / (hi - lo + 1e-6), 0, 1.2).astype(np.float32), z["z"])
    return vols


CENTRE = False


class DS25(torch.utils.data.Dataset):
    def __init__(self, lab, vols, train):
        self.lab, self.vols, self.train = lab, vols, train

    def __len__(self):
        return len(self.lab)

    def __getitem__(self, i):
        r = self.lab.iloc[i]
        vol, z = self.vols[r.stem]
        k = kps(r); rng = np.random; aug = self.train
        rot = rng.uniform(-10, 10) if aug else 0
        sc = rng.uniform(0.9, 1.1) if aug else 1
        jit = rng.normal(0, 1.5 / r.spacing, 2) if aug else 0
        M = affine(k.mean(0) + jit, r.spacing, CROP_MM, P25, rot, sc)
        sl = np.stack([cv2.warpAffine(s, M, (P25, P25), flags=cv2.INTER_AREA, borderValue=0) for s in vol])
        # resample along z to D planes (linear), zero outside the available range
        x = np.zeros((D, P25, P25), np.float32)
        if CENTRE:
            x[:] = sl[int(np.argmin(np.abs(z)))]
        for j, zz in enumerate([] if CENTRE else Z):
            if zz < z[0] or zz > z[-1]:
                continue
            t = np.searchsorted(z, zz); t0 = max(t - 1, 0); t1 = min(t, len(z) - 1)
            w = 0 if t1 == t0 else (zz - z[t0]) / (z[t1] - z[t0])
            x[j] = (1 - w) * sl[t0] + w * sl[t1]
        tgt = k @ M[:, :2].T + M[:, 2]
        if aug:
            x = np.clip(x * rng.uniform(0.85, 1.15) + rng.uniform(-0.08, 0.08), 0, 1.3) ** rng.uniform(0.8, 1.25)
            if r.view == "C" and rng.rand() < 0.5:
                x = x[:, :, ::-1].copy(); tgt = tgt[::-1].copy(); tgt[:, 0] = P25 - 1 - tgt[:, 0]
        y = torch.tensor(tgt / P25 * 2 - 1, dtype=torch.float32)
        m = MORPH.index(r.morph) if r.morph in MORPH else -1
        return torch.from_numpy(np.ascontiguousarray(x))[None], y, m, i


class Net25(nn.Module):
    def __init__(self, k, init="pre", freeze=False):
        super().__init__()
        from monai.networks.nets import SwinUNETR
        self.vit = SwinUNETR(in_channels=1, out_channels=1, feature_size=48, spatial_dims=3).swinViT
        if init != "scratch":
            sd = torch.load(WEIGHTS, map_location="cpu", weights_only=True)["state_dict"]
            self.vit.load_state_dict({kk.replace("module.swinViT.", ""): v for kk, v in sd.items() if kk.startswith("module.swinViT.")})
        self.freeze = freeze
        if freeze:
            for p in self.vit.parameters():
                p.requires_grad = False
        ch = [48, 96, 192, 384, 768]
        self.lat = nn.ModuleList(nn.Conv2d(c, 96, 1) for c in ch)
        self.head = nn.Sequential(nn.Conv2d(96, 96, 3, padding=1), nn.BatchNorm2d(96), nn.ReLU(),
                                  nn.Conv2d(96, 96, 3, padding=1), nn.BatchNorm2d(96), nn.ReLU(), nn.Conv2d(96, k, 1))
        self.cls = nn.Sequential(nn.Dropout(0.3), nn.Linear(768, 3))
        self.backbone = self.vit

    def train(self, mode=True):
        super().train(mode)
        if self.freeze:
            self.vit.eval()
        return self

    def forward(self, x):
        f = [t.mean(2) for t in self.vit(x)]   # (B, C, D', H', W') -> average over depth
        y = self.lat[-1](f[-1])
        for i in range(len(f) - 2, -1, -1):
            y = F.interpolate(y, size=f[i].shape[-2:], mode="bilinear", align_corners=False) + self.lat[i](f[i])
        return self.head(y), self.cls(f[-1].mean((2, 3)))


def run(view, init, seed, epochs, outdir, morph_w=0.02, batch=16):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    lab, _ = load(view)
    lab = lab[lab.kp_clean | (lab.split != "train")]
    vols = load_slabs(lab)
    lab = lab[lab.stem.isin(vols)].reset_index(drop=True)
    tr, va = lab[lab.split == "train"], lab[lab.split == "val"]
    mk = lambda d, t: torch.utils.data.DataLoader(DS25(d.reset_index(drop=True), vols, t), batch_size=batch, shuffle=t,
                                                  num_workers=8, drop_last=t, persistent_workers=True,
                                                  worker_init_fn=lambda w: np.random.seed(torch.initial_seed() % 2**32))
    dl_tr, dl_va = mk(tr, True), mk(va, False)
    k = 4 if view == "S" else 2
    net = Net25(k, init, freeze=init == "frz").to(DEV)
    bb = {id(p) for p in net.vit.parameters()}
    groups = [{"params": [p for p in net.parameters() if id(p) not in bb], "lr": 1e-3}]
    if init != "frz":
        groups.append({"params": list(net.vit.parameters()), "lr": 1e-4 if init == "scratch" else 5e-5})
    opt = torch.optim.AdamW(groups, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in groups], total_steps=epochs * len(dl_tr), pct_start=0.1)
    sigma = 2 * 2 / P25 * 2
    tag = f"kp{view}_bsf_{init}" + (f"_px{P25}" if P25 != 128 else "") + ("_centre" if CENTRE else "") + f"_s{seed}"
    outdir.mkdir(parents=True, exist_ok=True)
    json.dump(dict(view=view, init=init, seed=seed, epochs=epochs, px=P25, centre=CENTRE, batch=batch, n_train=len(tr), n_val=len(va)), open(outdir / f"{tag}.json", "w"))
    best = 1e9
    for ep in range(epochs):
        net.train()
        for x, y, m, _ in dl_tr:
            x, y, m = x.to(DEV), y.to(DEV), m.to(DEV)
            with torch.autocast("cuda", torch.bfloat16):
                hm, logit = net(x)
            p, c = dsnt(hm)
            loss = (c - y).abs().sum(-1).mean() + gauss_reg(p, y, sigma)
            if (m >= 0).any():
                loss = loss + morph_w * F.cross_entropy(logit.float()[m >= 0], m[m >= 0], label_smoothing=0.1)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        res = evaluate(net, dl_va, "kp")
        score = res.filter(like="xl_err").abs().mean().mean()
        if score < best:
            best = score; torch.save(net.state_dict(), outdir / f"{tag}.pt"); res.to_csv(outdir / f"{tag}_val.csv", index=False)
        if ep % 5 == 4 or ep == epochs - 1:
            print(f"{tag} ep{ep + 1} val {score:.3f}mm (best {best:.3f})", flush=True)
    return best


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("view"); ap.add_argument("--init", default="pre", choices=["pre", "frz", "scratch"])
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--out", default=str(ROOT / "runs" / "exp_bsf"))
    ap.add_argument("--px", type=int, default=128); ap.add_argument("--centre", action="store_true")
    ap.add_argument("--batch", type=int, default=16)
    a = ap.parse_args()
    P25, CENTRE = a.px, a.centre
    run(a.view, a.init, a.seed, a.epochs, Path(a.out), batch=a.batch)
