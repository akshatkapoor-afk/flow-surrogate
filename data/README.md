# data/

This directory is intentionally empty in git. The dataset is ~N MB of `.npz`
and is regenerated from source rather than committed.

To regenerate:

    python scripts/generate_data.py --out data/

Runtime: see the timing line printed at the end of the run. Every simulation
records its own solver wall-clock time into the `.npz`; those numbers are what
the README's speedup table is computed from, so the dataset must be regenerated
on the machine you intend to quote timings for.
