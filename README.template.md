# flow-surrogate

A neural operator surrogate for 2D incompressible flow past a cylinder, benchmarked against
the solver that generated its training data, and tested on Reynolds numbers it was never
trained on.

![hero](figures/hero.png)

**This is a reproduction, not novel research.** The Fourier Neural Operator is Li et al.
(2021); the solver is a textbook projection method. Nothing here is new. What this repo tries
to do is measure a learned surrogate honestly, including where it fails.

## Results

Relative L2 error on time-averaged velocity and pressure fields. `test_id` is held-out data
from the training regime (Re 100–600). `test_ood` is Re 600–800 — **never seen during
training**, not at any Reynolds number in that range.

| model | params | in-distribution | out-of-distribution | degradation |
|---|---|---|---|---|
| U-Net (baseline) | {{UNET_PARAMS}} | {{UNET_ID}} | {{UNET_OOD}} | {{UNET_DEGRADE}} |
| FNO | {{FNO_PARAMS}} | {{FNO_ID}} | {{FNO_OOD}} | {{FNO_DEGRADE}} |

The FNO beats the baseline, by about 12% relative, with 26% fewer parameters. That is a real
but modest margin, and it is smaller than the gap between easy and hard cases *within* either
model.

**Read the next table before quoting the one above.** The combined figure is dominated by the
streamwise velocity `u`, whose norm is large because the freestream is ~1.0 everywhere.
Predicting a near-constant field is easy, and it drags the aggregate down. Broken out per
field, FNO:

| field | in-distribution | out-of-distribution |
|---|---|---|
| u (streamwise velocity) | 1.67% | 3.13% |
| v (transverse velocity) | 14.52% | 22.08% |
| p (pressure) | 12.96% | 20.76% |
| *combined (what gets quoted)* | *3.33%* | *6.01%* |

Pressure is the field you would integrate to get lift and drag. It is wrong by ~13%
in-distribution and ~21% out-of-distribution. Any claim that this surrogate is accurate to
3% is a claim about a nearly uniform velocity field, not about forces on the cylinder.

Timing, per flow field, same machine:

| | time per field | vs solver |
|---|---|---|
| solver at 128², then downsampled (how the labels were made) | {{SOLVER_S}} | 1x |
| solver directly at 64² (same resolution the model outputs) | {{SOLVER_64_S}} | 1x |
| FNO inference (CPU) | {{FNO_MS_CPU}} | {{FNO_SPEEDUP_CPU}} / {{FNO_SPEEDUP_64}} |
| FNO inference (GPU) | {{FNO_MS_GPU}} | {{FNO_SPEEDUP_GPU}} |

Two denominators are given because both are defensible and they differ by ~8x. Against the
128² solver that produced the training labels, inference is {{FNO_SPEEDUP_CPU}} faster.
Against a solver run directly at 64² — the resolution the model actually emits, though
under-resolved for this Re range — it is {{FNO_SPEEDUP_64}}. Quoting only the larger number
would be choosing the flattering denominator.

### Break-even

Training took {{TRAIN_MIN}} on {{TRAIN_DEVICE}}. Amortising *only* training gives a
break-even of {{BREAKEVEN_TRAIN_ONLY}} evaluations, and that number is misleading: you cannot
train without first running the solver 300 times to build the dataset, which cost
{{DATASET_HOURS}}.

Counting the whole one-off cost — {{ONEOFF_HOURS}} hours of dataset generation plus training —
**the surrogate breaks even after about {{BREAKEVEN}} evaluations.** The dataset itself was
300 simulations. So this surrogate repays its construction only once you need roughly as many
new flow fields again as it took to build it. Below that, run the solver.

## What this is not

Written before the results above were known, so it is not shaped by them.

- **A reproduction.** FNO is from the neuraloperator library, not reimplemented. The solver
  is a standard fractional-step method. No new method is proposed.
- **64×64.** The models train and predict at 64×64. That is small. Resolution is not what
  this is testing.
- **A narrow flow regime.** One geometry family (a circular cylinder), Re 100–800, three
  parameters of variation. Real engineering geometries are not one circle.
- **Time-averaged, not unsteady.** The target is the mean field. The models predict no
  time-dependence at all and cannot produce a vortex street. Rollout is not attempted.
- **2D. No turbulence modelling.** No 3D, no LES, no RANS closure, no wall functions.
- **Not validated against experiment.** The ground truth is *this solver's output*. The
  benchmark measures whether a surrogate can reproduce a specific numerical solver, not
  whether either matches a wind tunnel.
- **A confined cylinder.** The cylinder blocks ~12.5% of the channel. Measured Strouhal
  numbers run 19–32% above published unconfined values (0.217 vs 0.164 at Re=100; 0.233 vs
  0.196 at Re=200; 0.250 vs 0.203 at Re=300). The offset is consistent in sign and rough
  magnitude with confinement, but no directly comparable confined-cylinder reference was
  found, so no claim of quantitative agreement is made. This is **forced by the 64×64
  spec**: for the cylinder to span at least ~6 cells its diameter must exceed ~9% of the
  domain height. A resolved cylinder and an unconfined one are not simultaneously available
  at this resolution.
- **A slightly porous cylinder.** Brinkman penalisation leaves ~1.5% of freestream velocity
  inside the solid. It is inherent to the splitting: the projection step adds back `dt·∇p`,
  which is not damped inside the body. Tightening the penalisation parameter 100× changed
  nothing, confirming it is timestep-limited rather than penalisation-limited. Removing it
  entirely would require a geometry-dependent Poisson matrix, which would remove the single
  factorisation that makes the dataset affordable at all.
- **Labels with a noise floor.** The targets are averages over a finite number of
  vortex-shedding cycles, so they carry residual noise. Measured by comparing a 20-time-unit
  average against a 40-unit one: **0.77% at Re=100, 0.0027% at Re=700.** The low-Reynolds end
  is the noisy one, because there the shedding is nearly perfectly periodic and a non-integer
  number of cycles leaves a large coherent residue; at high Re the wake is chaotic and the
  residue averages away. Convenient for this benchmark: the out-of-distribution labels are the
  cleanest in the dataset, so the OOD result below cannot be blamed on noisy ground truth.

## Where it breaks

**There is no generalisation cliff at the training boundary.** This was the result I expected
to find and did not. Error rises smoothly and continuously with Reynolds number, and crossing
from Re=600 (trained) to Re=601 (never seen) produces no discontinuity at all. The binned mean
goes from ~2% at Re=100-200, to ~5% at Re=500-600 *while still inside the training range*, to
~7.5% at Re=750-800.

So the honest statement is not "the model fails to extrapolate". It is **"high Reynolds number
is harder, everywhere"** — and that difficulty is already plainly visible inside the training
set. A model evaluated only at Re=200 would look twice as accurate as the same model evaluated
at Re=550, with no out-of-distribution data involved. Reporting a single in-distribution
average would have hidden this completely.

**Both architectures fail on the same cases.** The U-Net and FNO curves track each other almost
point for point. Whatever makes a case hard is a property of the flow, not of the architecture.

**The error is in the wake, not at the cylinder.** I predicted the opposite. The FNO truncates
to the 12 lowest Fourier modes, which is a low-pass filter, so I expected out-of-distribution
error to concentrate near the cylinder surface where thin high-Re boundary layers live. It does
not. The cylinder boundary is nearly clean; the error is in the far wake. The wake profiles show
what is actually happening: at Re=675 the true velocity deficit drops to u≈0.80 and both models
predict ≈0.90. **They systematically under-predict the wake deficit** — they are too smooth,
exactly where the flow is most chaotic and most sensitive to Reynolds number.

![error vs Re](figures/error_vs_re.png)

![worst cases](figures/worst_cases.png)

The five worst FNO predictions are at Re = 675, 755, 568, 718 and 534. What they have in
common:

1. **All are high Reynolds number.** The lowest is 534, near the top of the training range.
   Not one of the worst five comes from Re < 500, even though half the test data does.
2. **The error is in the far wake**, in every case, and the cylinder boundary is nearly clean.
3. **The outflow boundary is over-represented.** The last 4 columns are 6% of the domain but
   carry 14.2% of the squared error.

Point 3 looked like it might be an artifact of the solver's outflow condition rather than a
genuine modelling failure, so it was tested rather than assumed: excluding those columns moves
the out-of-distribution error from 6.01% to 5.74%. Real, but minor. The wake proper is 50% of
the domain and carries 51.4% of the error — exactly proportional. **The finding survives the
correction.**

## What I learned, and what I would do next

- **The headline metric was flattering the model and I nearly shipped it alone.** Relative L2
  over all three fields is dominated by `u`, whose norm is inflated by a near-uniform
  freestream. "3.3% error" is largely a statement about how well the model reproduces a
  constant. Pressure — the field you would actually integrate for forces — is four times worse.
  Any surrogate benchmark reporting a single aggregate number over fields of different
  magnitude deserves this same scrutiny.

- **The interesting axis was Reynolds number, not the train/test split.** I set up an
  out-of-distribution test expecting a cliff, and the honest result is a ramp that starts well
  inside the training data. Error vs Re was more informative than the ID/OOD table it was
  meant to support.

- **I predicted the wrong failure mode.** Reasoning from the architecture — FNO truncates to 12
  Fourier modes, therefore it should lose thin high-Re boundary layers — I expected error near
  the cylinder. It is in the far wake instead. The mechanism is over-smoothing of a chaotic
  region, not loss of near-wall detail. Plausible reasoning from first principles is not
  evidence.

- **The cost story is less impressive than the speedup.** 7,456x per inference is real, but the
  dataset cost 5.6 core-hours and dominates the training cost by 25x. Break-even is ~312 flow
  fields. For a one-off study, the solver wins outright; a surrogate is worth it only for
  design sweeps or optimisation loops that need thousands of evaluations.

**What I would do next, in order:**

1. **Report per-field errors as the primary metric**, and weight the loss to stop `u` dominating
   training. The models are currently optimising mostly for the easiest field.
2. **Uncertainty estimates via ensemble disagreement.** Error rises smoothly with Re, so a model
   that flags its own unreliability looks tractable here — and a surrogate that knows when it
   does not know is the property that would make this usable in an engineering loop.
3. **Push the OOD range further.** Re 600-800 was not a hard enough test; the ramp is smooth
   throughout. Re 1500-2000 would find the actual breaking point.
4. **A longer domain.** The outflow sits ~6 diameters downstream and contributes
   disproportionate error. That is a dataset design flaw, not a model flaw.

## Reproduce it

```bash
git clone <this repo> && cd flow-surrogate
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python scripts/generate_data.py --n-id 250 --n-ood 50 --workers 2   # ~{{DATASET_HOURS}}
python scripts/train.py --model unet
python scripts/train.py --model fno
python scripts/evaluate.py                                          # regenerates every figure
```

`notebooks/results.ipynb` runs the same pipeline and works unchanged in Google Colab on a T4.
In Colab, install only `neuraloperator` — do not install `requirements.txt` wholesale, since
Colab ships its own CUDA-matched torch build.

### Repo layout

```
scripts/solver.py         the fluid solver (read this one)
scripts/generate_data.py  parameter sweep -> dataset
scripts/train.py          identical training loop for both models
scripts/evaluate.py       metrics, figures, timings
models/baseline_unet.py   the baseline that makes the FNO number mean something
models/fno.py             thin wrapper over neuraloperator
```
