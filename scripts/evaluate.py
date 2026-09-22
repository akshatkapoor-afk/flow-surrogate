"""Evaluation. This is the actual deliverable.

Produces, for both models:
  1. relative L2 on the in-distribution test set AND the held-out high-Re set
  2. error as a function of Reynolds number -- where the model stops being
     trustworthy, rather than a single averaged number that hides it
  3. wall-clock: solver vs inference, on CPU and GPU, with training time
     reported as the one-off cost it is (not hidden)
  4. the hero figure: truth / prediction / error map / wake profile
  5. the five worst cases, and what they have in common

Design note on the error metric: we report relative L2 PER SAMPLE and then
aggregate. Pooling all samples into one global norm would let a few
high-magnitude fields dominate and would flatter the models.
"""

import argparse, json, os, sys, time
import numpy as np
import torch
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "models"))
import viz                                    # noqa: E402
from baseline_unet import UNet                # noqa: E402
from fno import build_fno                     # noqa: E402
from train import pick_device, load           # noqa: E402

CH = ["u", "v", "p"]


def build(ckpt):
    d = torch.load(ckpt, map_location="cpu", weights_only=False)
    if d["model"] == "unet":
        m = UNet(4, 3, width=d.get("width") or 16)
    else:
        m = build_fno(4, 3, n_modes=d.get("modes") or 12, width=d.get("width") or 32)
    m.load_state_dict(d["state_dict"]); m.eval()
    return m, d.get("n_params")


def per_sample_rel_l2(pred, true):
    """(N,) relative L2 over all channels, and (N,3) per channel."""
    n = np.linalg.norm((pred - true).reshape(len(pred), -1), axis=1)
    d = np.maximum(np.linalg.norm(true.reshape(len(true), -1), axis=1), 1e-8)
    pc = []
    for c in range(true.shape[1]):
        nc = np.linalg.norm((pred[:, c] - true[:, c]).reshape(len(pred), -1), axis=1)
        dc = np.maximum(np.linalg.norm(true[:, c].reshape(len(true), -1), axis=1), 1e-8)
        pc.append(nc / dc)
    return n / d, np.stack(pc, 1)


def predict(model, X, dev, bs=32):
    model = model.to(dev); out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            xb = torch.tensor(X[i:i + bs], dtype=torch.float32, device=dev)
            out.append(model(xb).cpu().numpy())
    return np.concatenate(out)


def time_inference(model, X, dev, repeats=20):
    """Per-sample inference latency, batch size 1, after warm-up.

    Batch 1 is the honest comparison: the solver produces one flow field at a
    time, so a batched throughput number would not be like-for-like.
    """
    model = model.to(dev)
    x = torch.tensor(X[:1], dtype=torch.float32, device=dev)
    with torch.no_grad():
        for _ in range(5):
            model(x)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(repeats):
            model(x)
        if dev.type == "cuda":
            torch.cuda.synchronize()
    return (time.perf_counter() - t0) / repeats


def fig_error_vs_re(res, re, split, out):
    """Error against Reynolds number. The single most informative plot here:
    a mean error hides exactly where a model becomes untrustworthy."""
    viz.use_style()
    fig, ax = plt.subplots(figsize=(7.4, 3.8))
    test = np.isin(split, ["test_id", "test_ood"])
    # SCATTER, not a connected line. Each point is an independent test case at
    # its own Reynolds number -- there is no continuum between them, and joining
    # them up would render sampling noise as structure. The trend is carried by
    # a binned mean instead, which is a claim we can actually support.
    edges = np.linspace(re[test].min(), re[test].max(), 9)
    for name in ("unet", "fno"):
        c, mk = viz.SERIES[name]
        x, y = re[test], 100 * res[name]["per_sample"][test]
        ax.scatter(x, y, s=16, marker=mk, color=c, alpha=0.55, linewidths=0,
                   label="%s (per case)" % name.upper())
        bx, by = [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (x >= lo) & (x < hi)
            if m.sum():
                bx.append(0.5 * (lo + hi)); by.append(y[m].mean())
        ax.plot(bx, by, color=c, lw=2.0, marker=mk, ms=5,
                label="%s (binned mean)" % name.upper())
    ax.axvline(600, color=viz.MUTED, lw=1.0, ls="--")
    ax.axvspan(600, re.max(), color=viz.GRID, alpha=0.35, lw=0)
    ax.text(608, ax.get_ylim()[1] * 0.97, "held out: never trained on",
            fontsize=7, color=viz.MUTED, va="top")
    ax.set_xlabel("Reynolds number"); ax.set_ylabel("relative L2 error (%)")
    ax.set_title("Error vs Reynolds number", loc="left")
    ax.grid(True, alpha=0.5); ax.set_axisbelow(True)
    ax.legend(loc="upper left", fontsize=6.5, ncol=2)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.savefig(out); plt.close(fig); print("wrote", out)


def fig_hero(preds, Y, X, re, picks, titles, out, model="fno"):
    """Four panels per case: truth, prediction, |error|, wake profile."""
    viz.use_style()
    fig, axes = plt.subplots(len(picks), 4, figsize=(12.0, 2.7 * len(picks)),
                             constrained_layout=True)
    if len(picks) == 1:
        axes = axes[None]
    for r, (i, tt) in enumerate(zip(picks, titles)):
        truth, pred = Y[i, 0], preds[model][i, 0]
        mask = X[i, 0]
        err = np.abs(pred - truth)
        lim = max(abs(truth).max(), abs(pred).max())
        for ax, arr, ti in ((axes[r, 0], truth, "ground truth  u"),
                            (axes[r, 1], pred, "%s prediction" % model.upper())):
            im = ax.imshow(arr, origin="lower", cmap=viz.CMAP_SIGNED, vmin=-lim, vmax=lim)
            viz._finish(ax, im, ti, mask)
        viz.magnitude_field(axes[r, 2], err, "|error|", mask)
        col = int(0.62 * truth.shape[1])
        axp = axes[r, 3]
        axp.plot(truth[:, col], np.arange(truth.shape[0]), color=viz.GREEN,
                 lw=2.0, label="truth")
        for nm in ("unet", "fno"):
            c, mk = viz.SERIES[nm]
            axp.plot(preds[nm][i, 0][:, col], np.arange(truth.shape[0]),
                     color=c, lw=1.4, ls="--", label=nm.upper())
        axp.set_title("wake profile at x = %d" % col)
        axp.grid(True, alpha=0.5); axp.set_axisbelow(True)
        axp.tick_params(labelsize=6)
        for s in ("top", "right"):
            axp.spines[s].set_visible(False)
        if r == 0:
            axp.legend(fontsize=6, loc="upper right")
        if r == len(picks) - 1:
            axp.set_xlabel("u", fontsize=7)
        axp.set_ylabel("y (cell index)", fontsize=7)
        axes[r, 0].set_ylabel(tt, fontsize=7.5, color=viz.INK)
    fig.suptitle("Ground truth, prediction, error and wake profile", fontsize=9)
    fig.savefig(out); plt.close(fig); print("wrote", out)


def fig_worst(preds, Y, X, re, order, err, out, model="fno", n=5):
    viz.use_style()
    fig, axes = plt.subplots(n, 3, figsize=(7.8, 2.2 * n), constrained_layout=True)
    for r, i in enumerate(order[:n]):
        truth, pred = Y[i, 0], preds[model][i, 0]; mask = X[i, 0]
        lim = max(abs(truth).max(), abs(pred).max())
        for ax, arr, ti in ((axes[r, 0], truth, "truth"), (axes[r, 1], pred, "prediction")):
            im = ax.imshow(arr, origin="lower", cmap=viz.CMAP_SIGNED, vmin=-lim, vmax=lim)
            viz._finish(ax, im, ti if r == 0 else "", mask)
        viz.magnitude_field(axes[r, 2], np.abs(pred - truth), "|error|" if r == 0 else "", mask)
        axes[r, 0].set_ylabel("Re %.0f\n%.1f%% err" % (re[i], 100 * err[i]),
                              fontsize=7, color=viz.INK)
    fig.suptitle("The five worst %s predictions" % model.upper(), fontsize=9)
    fig.savefig(out); plt.close(fig); print("wrote", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/dataset_64.npz")
    ap.add_argument("--ckpt", default="checkpoints")
    ap.add_argument("--figures", default="figures")
    ap.add_argument("--out", default="results.json")
    a = ap.parse_args()

    X, Y, re, idx = load(a.data)
    d = np.load(a.data, allow_pickle=False)
    split, solver_wall = d["split"].astype(str), d["wall_time"]
    dev, dev_name = pick_device()
    os.makedirs(a.figures, exist_ok=True)

    res, preds, report = {}, {}, {"device": dev_name, "splits": {}}
    for name in ("unet", "fno"):
        ck = os.path.join(a.ckpt, "%s.pt" % name)
        if not os.path.exists(ck):
            sys.exit("missing checkpoint %s -- run scripts/train.py --model %s" % (ck, name))
        model, n_par = build(ck)
        p = predict(model, X, dev)
        preds[name] = p
        e, pc = per_sample_rel_l2(p, Y)
        res[name] = {"per_sample": e, "per_channel": pc, "n_params": n_par}
        hist_p = os.path.join(a.ckpt, "%s_history.json" % name)
        hist = json.load(open(hist_p)) if os.path.exists(hist_p) else {}
        entry = {"n_params": int(n_par),
                 "train_wall_time_s": hist.get("train_wall_time"),
                 "train_device": hist.get("device"),
                 "inference_s_cpu": time_inference(model, X, torch.device("cpu"))}
        if dev.type != "cpu":
            entry["inference_s_%s" % dev.type] = time_inference(model, X, dev)
        for s in ("test_id", "test_ood"):
            m = split == s
            entry[s] = {"rel_l2_mean": float(e[m].mean()),
                        "rel_l2_median": float(np.median(e[m])),
                        "rel_l2_p90": float(np.percentile(e[m], 90)),
                        "n": int(m.sum()),
                        "per_channel": {c: float(pc[m, k].mean()) for k, c in enumerate(CH)}}
        report["splits"][name] = entry

    report["solver_s_per_sim_mean"] = float(solver_wall.mean())
    report["dataset_total_core_hours"] = float(solver_wall.sum() / 3600)

    fig_error_vs_re(res, re, split, os.path.join(a.figures, "error_vs_re.png"))

    id_i = np.where(split == "test_id")[0]
    ood_i = np.where(split == "test_ood")[0]
    e_fno = res["fno"]["per_sample"]
    easy = id_i[np.argmin(e_fno[id_i])]
    hard = id_i[np.argmax(e_fno[id_i])]
    oodw = ood_i[np.argmax(e_fno[ood_i])]
    fig_hero(preds, Y, X, re, [easy, hard, oodw],
             ["EASY (in-dist)\nRe %.0f  %.1f%%" % (re[easy], 100 * e_fno[easy]),
              "HARD (in-dist)\nRe %.0f  %.1f%%" % (re[hard], 100 * e_fno[hard]),
              "OOD (unseen Re)\nRe %.0f  %.1f%%" % (re[oodw], 100 * e_fno[oodw])],
             os.path.join(a.figures, "hero.png"))

    test = np.where(np.isin(split, ["test_id", "test_ood"]))[0]
    order = test[np.argsort(-e_fno[test])]
    fig_worst(preds, Y, X, re, order, e_fno, os.path.join(a.figures, "worst_cases.png"))
    report["worst_5"] = [{"re": float(re[i]), "rel_l2": float(e_fno[i]),
                          "split": str(split[i])} for i in order[:5]]

    with open(a.out, "w") as fh:
        json.dump(report, fh, indent=1)

    print("\n%-6s %-9s %8s %8s %8s" % ("model", "split", "mean", "median", "p90"))
    for name in ("unet", "fno"):
        for s in ("test_id", "test_ood"):
            r = report["splits"][name][s]
            print("%-6s %-9s %7.2f%% %7.2f%% %7.2f%%"
                  % (name, s, 100 * r["rel_l2_mean"], 100 * r["rel_l2_median"],
                     100 * r["rel_l2_p90"]))
    print("\nwrote", a.out)


if __name__ == "__main__":
    main()
