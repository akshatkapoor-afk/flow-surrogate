"""Sanity-check figure: three simulated flow fields, eyeballed before training.

The point is to catch a broken solver BEFORE spending hours training on its
output. What to look for:
  * a stagnation point on the upstream face (u -> 0, p at its maximum)
  * a low-pressure region immediately behind the cylinder
  * a wake that is asymmetric and wavy, not a symmetric steady bubble --
    a symmetric wake at these Reynolds numbers means shedding never started
  * velocity ~ 0 inside the cylinder outline
"""
import argparse, glob, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import viz
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--raw", default="data/raw")
ap.add_argument("--out", default="figures/dataset_samples.png")
ap.add_argument("--res", default="128", choices=["64", "128"])
a = ap.parse_args()

files = sorted(glob.glob(os.path.join(a.raw, "case_*.npz")))
if not files:
    sys.exit("no cases found in %s" % a.raw)

recs = []
for f in files:
    d = np.load(f)
    recs.append((float(d["re"]), f))
recs.sort()
# pick low / middle / high Reynolds number from whatever exists so far
picks = [recs[0], recs[len(recs) // 2], recs[-1]]
R = a.res

viz.use_style()
fig, axes = plt.subplots(3, 4, figsize=(11.5, 7.0))
for row, (re, f) in enumerate(picks):
    d = np.load(f)
    u, v, p = d["u" + R], d["v" + R], d["p" + R]
    m = d["mask" + R]
    speed = np.sqrt(u ** 2 + v ** 2)
    viz.signed_field(axes[row, 0], u, "u  (streamwise)", m)
    viz.signed_field(axes[row, 1], v, "v  (transverse)", m)
    viz.signed_field(axes[row, 2], p, "p  (pressure)", m)
    viz.magnitude_field(axes[row, 3], speed, "|velocity|", m)
    axes[row, 0].set_ylabel("Re = %.0f\nD = %.2f,  y = %.2f"
                            % (re, float(d["diameter"]), float(d["y_center"])),
                            fontsize=7.5, color=viz.INK)

fig.suptitle("Time-averaged fields from the solver  (%sx%s, mean over 20 time units)"
             % (R, R), fontsize=9, y=0.995)
os.makedirs(os.path.dirname(a.out), exist_ok=True)
fig.savefig(a.out)
print("wrote", a.out, "from", len(recs), "available cases")
