"""Train one surrogate model. Identical loop for both, by design.

The U-Net and the FNO see the same data, the same splits, the same loss, the
same optimiser, the same number of epochs and the same seed. The ONLY thing that
differs is the architecture. If the comparison is not set up that way, the
result measures our tuning effort rather than the models.

    python scripts/train.py --model unet
    python scripts/train.py --model fno

Device handling: picks CUDA, then Apple MPS, then CPU. The script is unchanged
between this machine and a Colab T4 -- that is deliberate, so the notebook and
the command line run identical code.
"""

import argparse, json, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models"))
from baseline_unet import UNet          # noqa: E402
from fno import build_fno               # noqa: E402


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda"), torch.cuda.get_device_name(0)
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps"), "Apple MPS"
    return torch.device("cpu"), "CPU"


def rel_l2(pred, true):
    """Relative L2 error, per sample, averaged over the batch.

    Dividing by the norm of the truth makes the number scale-free and
    comparable across fields of different magnitude -- and it is the metric the
    neural-operator literature reports, so our numbers are comparable to theirs.
    Computed per sample and THEN averaged: averaging the numerator and
    denominator separately would let a few large-magnitude samples dominate.
    """
    n = (pred - true).flatten(1).norm(dim=1)
    d = true.flatten(1).norm(dim=1).clamp_min(1e-8)
    return (n / d).mean()


def load(path, seed=0):
    d = np.load(path, allow_pickle=False)
    X, Y, split, re = d["X"], d["Y"], d["split"].astype(str), d["re"]
    idx = {s: np.where(split == s)[0] for s in ("train", "test_id", "test_ood")}
    # carve a validation slice out of TRAIN only. The test sets are never
    # touched during training -- not for early stopping, not for anything.
    rng = np.random.default_rng(seed)
    tr = idx["train"].copy(); rng.shuffle(tr)
    n_val = max(1, int(0.1 * len(tr)))
    idx["val"], idx["train"] = tr[:n_val], tr[n_val:]
    return X, Y, re, idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["unet", "fno"], required=True)
    ap.add_argument("--data", default="data/dataset_64.npz")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--width", type=int, default=None)
    ap.add_argument("--modes", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="checkpoints")
    a = ap.parse_args()

    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev, dev_name = pick_device()
    X, Y, re, idx = load(a.data, a.seed)
    print("device: %s | train %d  val %d  test_id %d  test_ood %d"
          % (dev_name, len(idx["train"]), len(idx["val"]),
             len(idx["test_id"]), len(idx["test_ood"])))

    Xt = torch.tensor(X, dtype=torch.float32)
    Yt = torch.tensor(Y, dtype=torch.float32)

    if a.model == "unet":
        model = UNet(4, 3, width=a.width or 16)
    else:
        model = build_fno(4, 3, n_modes=a.modes, width=a.width or 32)
    model = model.to(dev)
    n_par = sum(p.numel() for p in model.parameters())
    print("%s: %.3fM parameters" % (a.model, n_par / 1e6))

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)

    xtr, ytr = Xt[idx["train"]].to(dev), Yt[idx["train"]].to(dev)
    xva, yva = Xt[idx["val"]].to(dev), Yt[idx["val"]].to(dev)
    hist, best, t0 = [], float("inf"), time.time()
    os.makedirs(a.out, exist_ok=True)
    ckpt = os.path.join(a.out, "%s.pt" % a.model)

    for ep in range(a.epochs):
        model.train()
        perm = torch.randperm(len(xtr), device=dev)
        tot = 0.0
        for i in range(0, len(perm), a.batch_size):
            b = perm[i:i + a.batch_size]
            opt.zero_grad(set_to_none=True)
            loss = rel_l2(model(xtr[b]), ytr[b])
            loss.backward(); opt.step()
            tot += loss.item() * len(b)
        sched.step()
        model.eval()
        with torch.no_grad():
            va = rel_l2(model(xva), yva).item()
        tr = tot / len(xtr)
        hist.append({"epoch": ep, "train": tr, "val": va})
        if va < best:
            best = va
            torch.save({"model": a.model, "state_dict": model.state_dict(),
                        "width": a.width, "modes": a.modes, "n_params": n_par}, ckpt)
        if ep % 20 == 0 or ep == a.epochs - 1:
            print("epoch %3d  train %.4f  val %.4f  (best %.4f)" % (ep, tr, va, best), flush=True)

    wall = time.time() - t0
    with open(os.path.join(a.out, "%s_history.json" % a.model), "w") as fh:
        json.dump({"history": hist, "best_val": best, "train_wall_time": wall,
                   "device": dev_name, "n_params": n_par,
                   "epochs": a.epochs, "seed": a.seed}, fh, indent=1)
    print("\nbest val rel-L2 %.4f | trained in %.1f min on %s" % (best, wall / 60, dev_name))
    print("checkpoint:", ckpt)


if __name__ == "__main__":
    main()
