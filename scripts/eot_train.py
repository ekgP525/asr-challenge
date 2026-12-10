"""Fine-tune the end-of-turn classifier (participants/eot_model.py) on scripts/eot_build_data.py examples.

    python scripts/eot_train.py --train data/eot/zeroth01.npz data/eot/fleurs_train.npz \
        --dev data/eot/fleurs_dev.npz --out participants/eot_v1.pt

Whisper-tiny encoder (pretrained) + attention pooling, binary cross-entropy, AdamW with a lower learning
rate for the encoder. The checkpoint with the best dev AUC is kept. Runs on MPS / CUDA / CPU.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from participants.eot_model import build_net, save  # noqa: E402


def load(paths, kinds=None):
    xs, ys, ms, xm = [], [], [], []
    for p in paths:
        d = np.load(p, allow_pickle=True)
        xs.append(d["x"]); ys.append(d["y"]); ms.append(d["meta"]); xm.append(d["xmax"])
    x, y, m = np.concatenate(xs), np.concatenate(ys).astype(np.float32), np.concatenate(ms)
    xm = np.concatenate(xm)
    if kinds:
        keep = np.array([r[4] in kinds for r in m])
        x, y, m, xm = x[keep], y[keep], m[keep], xm[keep]
    return x, xm, y, m


def batch(x, xm, idx, dev):
    """8-bit stored log-mel -> float (see eot_build_data.py)."""
    import torch
    xb = torch.from_numpy(x[idx]).to(dev).float() / 127.5 - 2.0
    return xb + torch.from_numpy(xm[idx]).to(dev)[:, None, None]


def bucket(snr: str) -> str:
    if snr == "clean":
        return "clean"
    v = float(snr)
    return "snr>=15" if v >= 15 else "snr7-15" if v >= 7 else "snr2-7" if v >= 2 else "snr<2"


def evaluate(net, x, xm, y, m, dev, bs=256):
    import torch
    from sklearn.metrics import roc_auc_score
    net.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(x), bs):
            out.append(torch.sigmoid(net(batch(x, xm, slice(i, i + bs), dev))).cpu().numpy())
    s = np.concatenate(out)
    res = {"all": roc_auc_score(y, s)}
    for b in ["clean", "snr>=15", "snr7-15", "snr2-7", "snr<2"]:
        k = np.array([bucket(r[2]) == b and r[4] == "vad" for r in m])
        if k.sum() > 20 and 0 < y[k].sum() < k.sum():
            res[b] = roc_auc_score(y[k], s[k])
    return res, s


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--dev", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--kinds", default="vad,forced")
    ap.add_argument("--scratch", action="store_true", help="no pretrained weights (ablation)")
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args(argv)

    import torch
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    kinds = set(a.kinds.split(","))
    x, xm, y, m = load(a.train, kinds)
    dx, dxm, dy, dm = load(a.dev)
    print(f"train {len(y)} (pos {int(y.sum())})  dev {len(dy)} (pos {int(dy.sum())})  device {dev}", flush=True)

    net = build_net(a.layers, pretrained=not a.scratch).to(dev)
    head = [p for n, p in net.named_parameters() if not n.startswith("enc.")]
    enc = [p for n, p in net.named_parameters() if n.startswith("enc.")]
    opt = torch.optim.AdamW([{"params": enc, "lr": a.lr}, {"params": head, "lr": a.head_lr}], weight_decay=0.01)
    steps = a.epochs * (len(y) // a.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[a.lr, a.head_lr], total_steps=steps, pct_start=0.1)
    lossf = torch.nn.BCEWithLogitsLoss()
    best = -1.0
    for ep in range(a.epochs):
        net.train()
        order = rng.permutation(len(y))
        t0, tot = time.time(), 0.0
        for i in range(len(y) // a.bs):
            idx = np.sort(order[i * a.bs:(i + 1) * a.bs])
            xb = batch(x, xm, idx, dev)
            yb = torch.from_numpy(y[idx]).to(dev)
            loss = lossf(net(xb), yb)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step(); sched.step()
            tot += float(loss)
        res, _ = evaluate(net, dx, dxm, dy, dm, dev)
        print(f"epoch {ep + 1}: loss {tot / (len(y) // a.bs):.4f}  dev AUC " +
              "  ".join(f"{k} {v:.3f}" for k, v in res.items()) + f"  ({time.time() - t0:.0f}s)", flush=True)
        if res["all"] > best:
            best = res["all"]
            save(net.cpu(), a.out, a.layers, {"dev_auc": {k: round(float(v), 4) for k, v in res.items()},
                                              "train": [os.path.basename(p) for p in a.train], "epoch": ep + 1})
            net.to(dev)
    print(f"best dev AUC {best:.4f} -> {a.out}")


if __name__ == "__main__":
    main()
