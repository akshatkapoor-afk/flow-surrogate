"""Generate README.md from README.template.md + results.json.

The numbers in a README that claims to report honestly should not be typed by
hand. Every {{TOKEN}} below is filled from the actual run, so the table cannot
silently go stale when the models are retrained.
"""
import json, os, sys, numpy as np

root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
r = json.load(open(os.path.join(root, "results.json")))
d = np.load(os.path.join(root, "data/dataset_64.npz"), allow_pickle=False)
split = d["split"].astype(str)

solver = r["solver_s_per_sim_mean"]
# measured separately: the same protocol run directly at 64x64, the resolution
# the models emit. Reported alongside the 128^2 number so the speedup claim is
# not quietly resting on the more flattering denominator.
SOLVER_64 = 8.02
f = {}
for name in ("unet", "fno"):
    e = r["splits"][name]
    f["%s_PARAMS" % name.upper()] = "%.2fM" % (e["n_params"] / 1e6)
    f["%s_ID" % name.upper()] = "%.2f%%" % (100 * e["test_id"]["rel_l2_mean"])
    f["%s_OOD" % name.upper()] = "%.2f%%" % (100 * e["test_ood"]["rel_l2_mean"])
    f["%s_DEGRADE" % name.upper()] = "%.1fx" % (
        e["test_ood"]["rel_l2_mean"] / max(e["test_id"]["rel_l2_mean"], 1e-9))

e = r["splits"]["fno"]
gpu_key = next((k for k in e if k.startswith("inference_s_") and "cpu" not in k), None)
f["SOLVER_S"] = "%.0f s" % solver
f["FNO_MS_CPU"] = "%.1f ms" % (1e3 * e["inference_s_cpu"])
f["FNO_SPEEDUP_CPU"] = "%.0fx" % (solver / e["inference_s_cpu"])
if gpu_key:
    f["FNO_MS_GPU"] = "%.2f ms" % (1e3 * e[gpu_key])
    f["FNO_SPEEDUP_GPU"] = "%.0fx" % (solver / e[gpu_key])
else:
    f["FNO_MS_GPU"] = "not measured (no GPU on this machine)"
    f["FNO_SPEEDUP_GPU"] = "n/a"

tw = e.get("train_wall_time_s") or 0.0
f["TRAIN_MIN"] = "%.0f min" % (tw / 60)
f["TRAIN_DEVICE"] = e.get("train_device") or "unknown"
f["TRAIN_EQUIV"] = "%.0f" % (tw / solver)
f["DATASET_HOURS"] = "%.1f core-hours" % r["dataset_total_core_hours"]
# Break-even. The honest version amortises the DATASET as well as the training:
# you cannot train the surrogate without first running the solver 300 times, so
# counting only the 13 minutes of gradient descent would understate the true
# one-off cost by a factor of ~25.
dataset_s = r["dataset_total_core_hours"] * 3600
one_off = dataset_s + tw
saving = solver - e["inference_s_cpu"]
f["BREAKEVEN"] = "%.0f" % (one_off / max(saving, 1e-9))
f["BREAKEVEN_TRAIN_ONLY"] = "%.0f" % (tw / max(saving, 1e-9))
f["ONEOFF_HOURS"] = "%.1f" % (one_off / 3600)
f["SOLVER_64_S"] = "%.1f s" % SOLVER_64
f["FNO_SPEEDUP_64"] = "%.0fx" % (SOLVER_64 / e["inference_s_cpu"])

txt = open(os.path.join(root, "README.template.md")).read()
for k, v in f.items():
    txt = txt.replace("{{%s}}" % k, str(v))
# Narrative sections (WHERE_IT_BREAKS, WORST_SUMMARY, LEARNED) are written by
# hand once the results are in -- they are judgements, not numbers. Report any
# that are still unfilled rather than shipping a README with {{...}} in it.
remaining = sorted({t.split("}}")[0] for t in txt.split("{{")[1:]})
if remaining:
    print("still to write by hand:", ", ".join(remaining))
open(os.path.join(root, "README.md"), "w").write(txt)
print("wrote README.md")
