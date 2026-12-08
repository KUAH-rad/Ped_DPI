"""Automatic measurement-slice selection from the whole T1 series (one model per view).

Label: index of the slice the radiologist measured on (content-matched, data/series/*.npz from build_series.py).
Input per slice: 3 channels = slices i-1, i, i+1 (each normalised like train.py: 1st–99.5th percentile -> [0, 1], clip 1.2),
a 64-mm crop at 0.25 mm/px (256 px) around the gland centre (training: caliper centre + jitter; inference: median
locator centre over the series, see auto_eval.py).
Network: ResNet50 (ImageNet, RGB weights kept for the 3 slices) -> GAP -> 128-d per slice, + relative slice position,
-> 1D conv over the slice sequence (k=3, x2) -> one score per slice -> softmax over the series.
Loss: cross-entropy against a soft target (0.8 on the measured slice, 0.1 on each neighbour).
Checkpoint: best validation +-1-slice accuracy (ties: lower validation loss).

python train_slicesel.py S|C [--seed 0] [--epochs 30] [--out ../runs/slicesel]
"""
import argparse
import glob
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from encoders import HF  # noqa: E402
from train import affine, kps  # noqa: E402

ROOT = HERE.parent
SER = ROOT / "data" / "series"
FOV_MM, PX = 64.0, 256
DEV = "cuda"


def norm(s):
    s = s.astype(np.float32)
    lo, hi = np.percentile(s, [1, 99.5])
    return np.clip((s - lo) / (hi - lo + 1e-6), 0, 1.2)


def load_series(stem):
    z = np.load(SER / f"{stem}.npz")
    return np.stack([norm(s) for s in z["vol"]]).astype(np.float32), int(z["target"])


def stack3(vol, M):
    """Warp every slice with M and return (N, 3, PX, PX) with neighbours as channels (edge-replicated)."""
    w = np.stack([cv2.warpAffine(s, M, (PX, PX), flags=cv2.INTER_LINEAR, borderValue=0) for s in vol])
    p = np.concatenate([w[:1], w, w[-1:]])
    return np.stack([p[:-2], p[1:-1], p[2:]], 1)


class SliceNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = timm.create_model("resnet50", pretrained=False, num_classes=0, in_chans=3)
        sd = load_file(glob.glob(f"{HF}/models--smp-hub--resnet50.imagenet/snapshots/*/model.safetensors")[0])
        sd = {k: v for k, v in sd.items() if not k.startswith("fc.")}
        missing, unexpected = self.enc.load_state_dict(sd, strict=False)
        assert not missing and not unexpected, (missing, unexpected)
        self.proj = nn.Sequential(nn.Dropout(0.3), nn.Linear(2048, 128), nn.ReLU())
        self.seq = nn.Sequential(nn.Conv1d(129, 64, 3, padding=1), nn.ReLU(), nn.Conv1d(64, 1, 3, padding=1))

    def forward(self, x):                      # x: (N, 3, H, W) = one series
        f = self.proj(self.enc(x))             # (N, 128)
        pos = torch.linspace(-1, 1, len(x), device=x.device)[:, None]
        return self.seq(torch.cat([f, pos], 1).T[None])[0, 0]   # (N,) scores


def soft_target(n, t):
    y = np.zeros(n, np.float32); y[t] = 0.8
    for j in (t - 1, t + 1):
        if 0 <= j < n:
            y[j] = 0.1
    return torch.from_numpy(y / y.sum())


def items(view):
    idx = pd.read_csv(ROOT / "data" / "series_index.csv")
    idx = idx[(idx.n_slices >= 3) & (pd.to_numeric(idx.ncc_target, errors="coerce") > 0.98)]
    lab = pd.read_csv(HERE / "labels.csv", dtype={"pid": str, "study": str})
    lab = lab[(lab.view == view) & lab.split.isin(["train", "val", "test"])]
    return lab.merge(idx[["stem", "n_slices", "target"]], on="stem")


def centre(r):
    """Reference gland centre for training: mean of the caliper endpoints (falls back to the image centre)."""
    k = kps(r)
    k = k[~np.isnan(k).any(1)]
    return k.mean(0) if len(k) else np.array([r.cols / 2, r.rows / 2])


def batch(r, vol, rng, train):
    c = centre(r)
    if train:
        c = c + rng.normal(0, 3.0 / r.spacing, 2)      # 3-mm jitter (locator error is ~1.4 mm median)
        M = affine(c, r.spacing, FOV_MM, PX, rng.uniform(-10, 10), rng.uniform(0.9, 1.1))
    else:
        M = affine(c, r.spacing, FOV_MM, PX)
    x = stack3(vol, M)
    if train:
        x = np.clip(x * rng.uniform(0.85, 1.15) + rng.uniform(-0.08, 0.08), 0, 1.3) ** rng.uniform(0.8, 1.25)
        if r.view == "C" and rng.random() < 0.5:
            x = x[..., ::-1]
    return torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))


class SDS(torch.utils.data.Dataset):
    """One item = one whole series (read from disk on demand to keep RAM small)."""
    def __init__(self, rows, train):
        self.rows, self.train = rows.reset_index(drop=True), train

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows.iloc[i]
        vol, t = load_series(r.stem)
        rng = np.random.default_rng(torch.initial_seed() % 2 ** 32 + i) if self.train else None
        return batch(r, vol, rng, self.train), t, r.stem


def loader(rows, train, seed=0):
    g = torch.Generator(); g.manual_seed(seed)
    return torch.utils.data.DataLoader(SDS(rows, train), batch_size=None, shuffle=train, num_workers=4,
                                       prefetch_factor=2, persistent_workers=False, generator=g)


@torch.no_grad()
def evaluate(net, rows):
    net.eval(); out = []
    for x, t, stem in loader(rows, False):
        vol = x
        with torch.autocast("cuda", torch.bfloat16):
            s = net(x.to(DEV)).float()
        p = s.softmax(0)
        out.append(dict(stem=stem, target=int(t), pred=int(p.argmax()), n=len(vol),
                        loss=float(-(soft_target(len(vol), t).to(DEV) * p.clamp_min(1e-8).log()).sum())))
    o = pd.DataFrame(out); o["err"] = (o.pred - o.target).abs()
    return o


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("view"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=30); ap.add_argument("--out", default=str(ROOT / "runs" / "slicesel"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    d = items(a.view)
    tr, va = d[d.split == "train"].reset_index(drop=True), d[d.split == "val"].reset_index(drop=True)
    print(f"{a.view}: train {len(tr)} series, val {len(va)}, slices median {d.n_slices.median():.0f}", flush=True)
    net = SliceNet().to(DEV)
    opt = torch.optim.AdamW([{"params": net.enc.parameters(), "lr": 2e-4},
                             {"params": list(net.proj.parameters()) + list(net.seq.parameters()), "lr": 1e-3}], weight_decay=1e-4)
    ACC = 4
    steps = a.epochs * math.ceil(len(tr) / ACC)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[2e-4, 1e-3], total_steps=steps, pct_start=0.1)
    tag = f"slice{a.view}_r50_s{a.seed}"; best = (-1, 1e9)
    for ep in range(a.epochs):
        net.train(); tot = 0.0; opt.zero_grad()
        for j, (x, t, _) in enumerate(loader(tr, True, a.seed * 1000 + ep)):
            with torch.autocast("cuda", torch.bfloat16):
                s = net(x.to(DEV)).float()
            loss = -(soft_target(len(x), int(t)).to(DEV) * s.log_softmax(0)).sum() / ACC
            loss.backward(); tot += float(loss) * ACC
            if (j + 1) % ACC == 0 or j == len(tr) - 1:
                opt.step(); opt.zero_grad()
                if sched.last_epoch < steps - 1:
                    sched.step()
        o = evaluate(net, va)
        acc0, acc1, vl = (o.err == 0).mean() * 100, (o.err <= 1).mean() * 100, o.loss.mean()
        msg = f"ep {ep:3d} train {tot / len(tr):.3f} | val loss {vl:.3f} exact {acc0:.1f}% within1 {acc1:.1f}%"
        if (acc1, -vl) > (best[0], -best[1]):
            best = (acc1, vl); torch.save(net.state_dict(), out / f"{tag}.pt"); o.to_csv(out / f"{tag}_val.csv", index=False)
            msg += " *"
        print(msg, flush=True)
    json.dump(dict(view=a.view, seed=a.seed, epochs=a.epochs, fov_mm=FOV_MM, px=PX, n_train=len(tr), n_val=len(va),
                   best_val_within1=best[0], best_val_loss=best[1]), open(out / f"{tag}.json", "w"))


if __name__ == "__main__":
    main()
