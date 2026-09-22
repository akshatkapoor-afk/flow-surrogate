"""
Generate the flow-surrogate dataset.

Simulates 2D incompressible flow past a circular cylinder across a range of
Reynolds numbers, cylinder diameters and vertical positions, and stores the
time-averaged velocity and pressure fields.

Design decisions worth knowing before you read the code
-------------------------------------------------------
1. WE SIMULATE AT 128x128 AND DOWNSAMPLE TO 64x64. At 64x64 the cylinder spans
   only ~6 cells and the Re=800 boundary layer is thinner than one cell, so the
   physics would not be resolved at the resolution we train on. Simulating at
   double resolution and block-averaging down costs ~4x compute and makes the
   ground truth defensible. It also yields the 128x128 fields free of charge,
   which is exactly what a zero-shot super-resolution test needs.

2. THE TARGET IS A TIME AVERAGE, NOT A SNAPSHOT. Above Re~47 a cylinder sheds a
   von Karman vortex street and never reaches steady state. A snapshot at a
   fixed time would make the target depend on shedding PHASE, which varies
   almost discontinuously with Re -- the model would be asked to learn noise.
   The map (Re, diameter, y_centre) -> MEAN field is smooth and well posed.

3. AVERAGING WINDOW = 20 TIME UNITS. Measured label noise from averaging over a
   non-integer number of shedding cycles: 1.09% at 10 units, 0.77% at 20, 0.36%
   at 30 (worst case, Re=100). 0.77% sits well below any error the models will
   reach, so it does not distort the comparison. This is a NOISE FLOOR: no
   surrogate can score below the uncertainty in its own labels.

4. Re IS NORMALISED BY THE TRAINING RANGE, NOT THE FULL RANGE:
       re_norm = (Re - 100) / 500
   so training data spans [0, 1] and the held-out high-Re set spans [1, 1.4].
   The model is therefore fed input values it has literally never seen, which
   is the honest way to pose an out-of-distribution test.

Run:  python scripts/generate_data.py --n 300 --workers 2
"""

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from solver import Grid, Case, simulate       # noqa: E402

SIM_RES = 128          # resolution we actually simulate at
OUT_RES = 64           # resolution we train at
T_TRANSIENT = 30.0     # discard while shedding establishes
T_AVERAGE = 20.0       # average over this long (see note 3)

RE_TRAIN_LO, RE_TRAIN_HI = 100.0, 600.0    # in-distribution
RE_OOD_LO, RE_OOD_HI = 600.0, 800.0        # held-out unseen regime
DIA_LO, DIA_HI = 0.35, 0.55
YC_LO, YC_HI = 1.8, 2.2


def block_mean(a, factor):
    """Downsample by averaging factor x factor blocks.

    Averaging (not subsampling) is the right choice: it is what a coarser
    finite-volume cell actually represents, and it does not alias the small
    scales that exist at 128 but cannot be represented at 64.
    """
    h, w = a.shape
    return a.reshape(h // factor, factor, w // factor, factor).mean(axis=(1, 3))


def sample_cases(n_id, n_ood, seed=0):
    """Draw the parameter sets. Fixed seed => the dataset is reproducible.

    We deliberately over-sample the in-distribution range rather than sampling
    uniformly over [100, 800]: uniform sampling would spend ~29% of an already
    small budget on data we never train on.
    """
    rng = np.random.default_rng(seed)
    cases = []
    for i in range(n_id + n_ood):
        ood = i >= n_id
        lo, hi = (RE_OOD_LO, RE_OOD_HI) if ood else (RE_TRAIN_LO, RE_TRAIN_HI)
        cases.append(dict(
            idx=i,
            re=float(rng.uniform(lo, hi)),
            diameter=float(rng.uniform(DIA_LO, DIA_HI)),
            y_center=float(rng.uniform(YC_LO, YC_HI)),
            ood=bool(ood),
        ))
    return cases


_GRID = None


def _worker_init():
    """Each process builds its own Grid once.

    The Poisson factorisation costs ~0.4 s and is then reused for every case
    that worker handles -- this is the whole reason the sweep is affordable.
    """
    global _GRID
    os.environ["OMP_NUM_THREADS"] = "1"     # avoid thread oversubscription
    _GRID = Grid(nx=SIM_RES, ny=SIM_RES)


def run_one(spec, raw_dir):
    """Simulate one case and write it to its own file.

    Per-case files make the sweep restartable: if it dies at case 280 we keep
    the first 279 and skip them on the next run.
    """
    path = os.path.join(raw_dir, "case_%04d.npz" % spec["idx"])
    if os.path.exists(path):
        return path, 0.0, True

    r = simulate(_GRID, Case(re=spec["re"], diameter=spec["diameter"],
                             y_center=spec["y_center"]),
                 t_transient=T_TRANSIENT, t_average=T_AVERAGE)

    f = SIM_RES // OUT_RES
    np.savez_compressed(
        path,
        u128=r["u"].astype(np.float32), v128=r["v"].astype(np.float32),
        p128=r["p"].astype(np.float32), mask128=r["mask"].astype(np.float32),
        u64=block_mean(r["u"], f).astype(np.float32),
        v64=block_mean(r["v"], f).astype(np.float32),
        p64=block_mean(r["p"], f).astype(np.float32),
        mask64=block_mean(r["mask"], f).astype(np.float32),
        re=spec["re"], diameter=spec["diameter"], y_center=spec["y_center"],
        ood=spec["ood"],
        # solver wall-clock: this is the numerator of the speedup claim, so it
        # is recorded per case rather than estimated afterwards
        wall_time=r["wall_time"], max_div=r["max_div"], leak=r["leak"],
        dt=r["dt"], n_steps=r["n_steps"],
    )
    return path, r["wall_time"], False


def _run_one_star(args):
    return run_one(*args)


def assemble(cases, raw_dir, out_dir):
    """Stack the per-case files into the two arrays training will consume."""
    ids = [c["idx"] for c in cases]
    keep = [i for i in ids if os.path.exists(os.path.join(raw_dir, "case_%04d.npz" % i))]
    print("assembling %d / %d cases" % (len(keep), len(ids)))

    X, Y64, Y128, M128, meta = [], [], [], [], []
    yy, xx = np.meshgrid(np.linspace(0, 1, OUT_RES), np.linspace(0, 1, OUT_RES),
                         indexing="ij")

    for i in keep:
        d = np.load(os.path.join(raw_dir, "case_%04d.npz" % i))
        re_norm = (float(d["re"]) - RE_TRAIN_LO) / (RE_TRAIN_HI - RE_TRAIN_LO)
        # Input channels, identical for both models so the comparison is fair:
        #   0 geometry mask   1 normalised Re (constant field)   2,3 coordinates
        # Coordinates are supplied explicitly rather than relying on a model's
        # built-in positional embedding, so the U-Net and the FNO see exactly
        # the same information.
        X.append(np.stack([d["mask64"], np.full_like(xx, re_norm), xx, yy]))
        Y64.append(np.stack([d["u64"], d["v64"], d["p64"]]))
        Y128.append(np.stack([d["u128"], d["v128"], d["p128"]]))
        M128.append(d["mask128"])
        meta.append(dict(idx=int(i), re=float(d["re"]),
                         diameter=float(d["diameter"]),
                         y_center=float(d["y_center"]), ood=bool(d["ood"]),
                         wall_time=float(d["wall_time"]),
                         max_div=float(d["max_div"]), leak=float(d["leak"])))

    X = np.asarray(X, np.float32); Y64 = np.asarray(Y64, np.float32)
    re = np.array([m["re"] for m in meta]); ood = np.array([m["ood"] for m in meta])

    # split: OOD is fixed by Reynolds number; the in-distribution pool is split
    # randomly with a fixed seed
    rng = np.random.default_rng(1)
    id_idx = np.where(~ood)[0]; rng.shuffle(id_idx)
    n_test = max(1, int(0.2 * len(id_idx)))
    split = np.array(["train"] * len(re), dtype=object)
    split[id_idx[:n_test]] = "test_id"
    split[np.where(ood)[0]] = "test_ood"

    os.makedirs(out_dir, exist_ok=True)
    np.savez_compressed(os.path.join(out_dir, "dataset_64.npz"),
                        X=X, Y=Y64, re=re, split=split.astype(str),
                        diameter=np.array([m["diameter"] for m in meta]),
                        y_center=np.array([m["y_center"] for m in meta]),
                        wall_time=np.array([m["wall_time"] for m in meta]))
    np.savez_compressed(os.path.join(out_dir, "dataset_128.npz"),
                        Y=np.asarray(Y128, np.float32),
                        mask=np.asarray(M128, np.float32),
                        re=re, split=split.astype(str))
    with open(os.path.join(out_dir, "meta.json"), "w") as fh:
        json.dump(meta, fh, indent=1)

    wt = np.array([m["wall_time"] for m in meta])
    print("\nX %s  Y64 %s" % (X.shape, Y64.shape))
    for s in ("train", "test_id", "test_ood"):
        print("  %-9s %3d" % (s, int((split == s).sum())))
    print("solver wall-clock: mean %.1f s, total %.2f core-hours"
          % (wt.mean(), wt.sum() / 3600))
    print("max divergence over dataset: %.1e" % max(m["max_div"] for m in meta))
    print("mean cylinder leakage:       %.2f%%"
          % (100 * np.mean([m["leak"] for m in meta])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-id", type=int, default=250)
    ap.add_argument("--n-ood", type=int, default=50)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", default="data")
    ap.add_argument("--assemble-only", action="store_true")
    a = ap.parse_args()

    raw_dir = os.path.join(a.out, "raw"); os.makedirs(raw_dir, exist_ok=True)
    cases = sample_cases(a.n_id, a.n_ood)

    if not a.assemble_only:
        # Process in SHUFFLED order. Case definitions and indices are untouched
        # (same seed => identical dataset); only the order of computation
        # changes. This matters because sample_cases() emits all
        # in-distribution cases first and all out-of-distribution cases last:
        # run in that order, an interruption at 80% would leave the dataset
        # with ZERO OOD samples -- and the OOD result is the entire point of
        # this benchmark. Interleaving means a partial sweep still yields a
        # usable, proportionally sampled dataset.
        order = list(cases)
        np.random.default_rng(7).shuffle(order)

        t0 = time.time()
        with Pool(a.workers, initializer=_worker_init) as pool:
            done = 0
            for path, wt, cached in pool.imap_unordered(
                    _run_one_star, [(c, raw_dir) for c in order], chunksize=1):
                done += 1
                el = time.time() - t0
                print("[%3d/%3d] %s %s  elapsed %5.1f min  eta %5.1f min"
                      % (done, len(cases), os.path.basename(path),
                         "(cached)" if cached else "%5.1fs" % wt,
                         el / 60, (el / done) * (len(cases) - done) / 60),
                      flush=True)

    assemble(cases, raw_dir, a.out)


if __name__ == "__main__":
    main()
