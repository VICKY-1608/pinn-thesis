# Step 3: parametric damage model

Step 2's PINN found damage *locations* well but gave severity 1/3–2/3 of the truth and widths
2–6× too large. Step 3 replaces Step 2's E network and H1 prior with a parametric damage
model. The only unknowns are the location, severity and width of each damage, plus E0.
Step 2's results are left unchanged and used for comparison.

```powershell
.\.venv\Scripts\python -m pytest "PINNs 3RD CASE\tests"                     # 9 tests
.\.venv\Scripts\python -u "PINNs 3RD CASE\run_param_study.py"               # 63 runs, one at a time, resumable (~7 h)
.\.venv\Scripts\python "PINNs 3RD CASE\run_param_study.py" --summary-only  # rebuild tables and figures
```

## Setup

| Item | Choice |
|---|---|
| Stiffness model | E(x) = E0 · Π_k (1 − s_k exp(−(x − c_k)² / 2σ_k²)); equals Step 2's sum form for separated damages and keeps E > 0 if two fitted damages overlap |
| Unknowns | E0 > 0, c_k ∈ (0, 1), s_k ∈ (0, 0.95), σ_k ∈ (0.01, 0.15) (FWHM 0.024–0.35 L), all enforced by reparametrisation |
| Number of damages | K = 1 and K = 2 fitted separately for every run; BIC (χ² + (3K+1) ln 40) picks one; no K = 0 (a healthy beam should give s ≈ 0) |
| w network, loss | Step 1 MLP, residual, data/PDE/BC terms and weights, all unchanged; **H1 prior off** (the parametrisation is the prior) |
| Schedule | warm-up 1000 (w only) → **scan** → **settle** 1000 (w only, with PDE, damage frozen) → joint Adam 5000 → L-BFGS ≤ 1500 |
| Scan | after warm-up, grid search over (c, s, σ) scoring how well E·w'' matches the known moment M = q0 x(x−1)/2 (the same information the PDE + BCs carry); E0 by linear least squares; greedy for K = 2 |
| Cases | Step 2's six + **step30**: a non-Gaussian smoothed step, 30 % over x = 0.45–0.55 (true FWHM 0.10) |
| Noise | 0 %, 0.3 %, 1 %, each with **noise seeds 0, 1, 2**. Seed 0 = Step 2's exact data. At 0 % the seeds differ only in network initialisation |
| Comparison | H1 PINN = Step 2's seed-0 results (plus 3 new trainings on step30 with Step 2's unchanged code); curvature baseline on all seeds; **parametric LSQ**: the same parametric model fitted with no network (exact beam solution, multi-start bounded least squares) |
| Detection, metrics | Step 2's, unchanged (d̂ > 5 %, peak = location and severity, FWHM, hit within 0.1 L) |
| Compute | 4 threads, one training at a time, 6.4 min per run (2 trainings), 7.0 h total |

**Information difference:** the H1 PINN and the baseline are given the true E0. The parametric
methods estimate it.

## Results

Full table (every method, case, noise level and damage, mean [min–max] over seeds):
`outputs/summary.md` / `summary.csv`. All profiles: `outputs/summary_grid.png`. Severity and width
ratios with error bars: `outputs/summary_errorbars.png`. Per-run figures and JSON: `outputs/runs/`.
These are written by `run_param_study.py` and are not versioned; the two summary figures are kept in
`docs/figures/`:

![Step 3: identified damage profiles](../docs/figures/beam_step3_summary_grid.png)

![Step 3: severity and width ratios with error bars over seeds](../docs/figures/beam_step3_summary_errorbars.png)

### Severity and width

Severity · FWHM, predicted. Parametric methods: mean [min–max] over 3 seeds. H1 PINN: seed 0.

| Case (true) | Noise | H1 PINN (Step 2) | Parametric PINN | Parametric LSQ (no network) |
|---|---|---|---|---|
| mid30 (30 % · 0.071) | 1 % | 9 % · 0.43 | 17 % [9–25] · 0.21 [0.18–0.23] | 37 % [16–62] · 0.16 [0.024–0.35] |
| | 0.3 % | 11 % · 0.30 | 18 % [13–22] · 0.18 [0.13–0.27] | 35 % [16–59] · 0.15 [0.024–0.35] |
| | 0 % | 16 % · 0.18 | 18 % [17–19] · 0.17 [0.16–0.18] | **30 % · 0.071** |
| mid50 (50 % · 0.071) | 1 % | 19 % · 0.35 | 26 % [19–36] · 0.28 [0.23–0.34] | 53 % [29–80] · 0.16 [0.024–0.35] |
| | 0.3 % | 27 % · 0.20 | 32 % [29–36] · 0.17 [0.15–0.18] | 56 % [37–79] · 0.071 [0.024–0.12] |
| | 0 % | 34 % · 0.15 | 37 % [35–38] · 0.13 [0.12–0.14] | **50 % · 0.071** |
| step30 (30 % · 0.10), non-Gaussian | 1 % | 13 % · 0.40 | 22 % [16–30] · 0.23 [0.19–0.31] | 44 % [21–71] · 0.16 [0.024–0.35] |
| | 0.3 % | 16 % · 0.27 | 24 % [19–28] · 0.16 [0.11–0.21] | 43 % [22–69] · 0.10 [0.024–0.20] |
| | 0 % | 27 % · 0.14 | 26 % [24–27] · 0.15 [0.14–0.18] | 36 % · 0.080 |

* **Parametric PINN vs H1 PINN.** The parametric PINN is better at 0.3 % and 1 % noise. Severity
  rises from 9–27 % to 17–32 % (truth 30–50 %), and width is 1.6–4× too wide instead of 2.7–6×.
  At 0 % noise the two are about the same. It is still **biased low and wide** in every case and
  at every noise level.
* **Parametric LSQ** is unbiased in the mean, but its spread is huge at 0.3–1 % noise: severity
  16–80 %, and the width fills the whole allowed range from 0.024 to 0.35. At 0 % noise it recovers
  the Gaussian damages exactly. That 0 % result is the best case, because the model family contains
  the truth. On the non-Gaussian step at 0 % it gives 36 % · 0.080 for a 30 % · 0.10 plateau, which
  is a good fit for a wrong shape.
* **The PINN gives a stable but biased answer; LSQ an unbiased but unstable one.** At 0.3–1 %
  noise the PINN's seed spread is several times smaller than LSQ's (severity range 7–16 points vs
  37–46 points).

### Detection, location, false alarms

| | H1 PINN (Step 2) | Parametric PINN | Parametric LSQ | Baseline |
|---|---|---|---|---|
| False alarms, all runs | 9 in 21 runs | **7 in 63 runs** | 9 in 63 runs | 65 in 63 runs |
| Largest background artefact, median / worst | 0.16 / 0.74 | 0.10 / 0.27 | 0.02 / 0.46 | 0.57 / 139 |
| mid10 detected (1 % / 0.3 % / 0 %) | 0/1, 0/1, 0/1 | 1/3, 1/3, 2/3 (6–15 %) | 2/3, 2/3, 3/3 (31 %, 19 %, 10 %) | 0/3, 0/3, 0/3 |
| mid30 / mid50 / step30 location error | 0.002–0.037 | 0.000–0.029 (mean) | 0.000–0.026 (mean) | 0.012–0.037 |
| support30 (x = 0.1): location error | 0.04–0.10 (piles at x = 0) | 0.065–0.071, peak at x ≈ 0.03 | 1 %: missed 0/3; 0.3 %: 0.044; 0 %: exact | 0.055 |
| two-damage case: BIC picks K = 2 (1 % / 0.3 % / 0 %) | – | 0/3, 2/3, 3/3 | 1/3, 2/3, 3/3 | – |

On single-damage and healthy beams BIC picks K = 1 in 50 of 54 PINN runs and 54 of 54 LSQ runs.
In the 4 exceptions the second damage is negligible (s ≤ 0.03) or sits on top of the first.

### Two damages: what the detection rule hides

At 0 % noise the table says the parametric PINN "misses" the 0.7 damage in all 3 seeds. Its
fitted parameters say otherwise. In every seed it places the two damages at c = 0.288–0.292 and
0.709–0.711 (truth 0.3 / 0.7), with s ≈ 0.29–0.32 / 0.25–0.29. But both are ~0.3 L wide and
E0 = 1.18–1.23 instead of 1. The two humps overlap above the 5 % threshold, so Step 2's
region-based rule counts them as one detection. Read by parameters, the PINN locates both damages
to ≤ 0.012 L. Read by profile, it reports one. At 0.3 % noise the same happens in 2 of 3 seeds
(c = 0.276 / 0.735 and 0.297 / 0.772). At 1 % noise BIC rejects the second damage in all seeds.

The high E0 together with wide damages is the E0 degeneracy (next section): a stiffer beam with
broad soft zones fits the deflection about as well as the true beam with narrow ones.

## Why severity and width stay biased

### 1. At 0.3–1 % noise the data do not determine the width

Fitting the exact parametric model with the width held fixed, on mid30 / mid50 (all 3 seeds),
gives this profile (`analysis/profile_width.py`, seconds to run). Here Δχ² is the increase in χ² over
the best fit, and a range within Δχ² < 4 is consistent with the data:

| Noise | FWHM range with Δχ² < 4 (truth 0.071) |
|---|---|
| 1 % | 0.035–0.35 (the whole allowed range) in 3 of 6 case-seeds; never narrower than 0.035–0.14 |
| 0.3 % | 0.035–0.071 up to 0.035–0.35, depending on the seed |
| 0 % (σ floor 0.1 %) | 0.047–0.106 (mid30), 0.047–0.071 (mid50) |

The deflection measures roughly the missing stiffness integrated over the damage (s × width),
not how sharply it is concentrated. A narrow deep dip and a wide shallow one give the same 40
sensor readings to within the noise, and E0 can absorb part of a broad dip. **No damage model
can fix this at 1 % noise. Only more information can** (see Next steps). This is why LSQ, which
has no bias, scatters across the whole range.

### 2. At 0 % noise the PINN is limited by its soft PDE constraint

At 0 % noise the data do pin the width down (LSQ recovers it exactly), yet the PINN still comes
out about 2× too wide. To check, take the PINN's identified E, push it through the exact beam
solution, and compare with the sensors:

| 0 % noise, seed 0 | χ² of the PINN's w network | χ² of the exact w for the PINN's E |
|---|---|---|
| mid30, K = 1 | 46 | 826 |
| mid50, K = 1 | 21 | 252 |
| two, K = 1 | 84 | 488 |

(χ² in units of the 0.1 % σ floor, 40 sensors.) The w network fits the data, but it is not the
deflection of the E the PINN reports. The PDE is a *soft* penalty: Step 1's weight 1e3 means a
~3 % tolerance. That is enough slack for the network to fit the data with a curvature the
smeared E does not produce. In the PINN, the PDE tolerance, not the data, sets the resolution.
That makes this a property of the method, not of the measurements.

### 3. Schedule fix needed along the way

In the pilot, the two-damage case at 0.3 % noise ended with both damages pushed onto the
supports (x = 0.02 / 0.96, χ² = 68 vs 28 achievable). At the start of joint training, w did not
yet satisfy the PDE for the scanned E. The quickest way to cut the PDE loss was to move the
damage to where the PDE cannot see E (M → 0 at the pins), and there the gradient on c vanishes.
The **settle** stage fixes it by fitting w to the physics with the damage parameters frozen
before they are allowed to move. After the fix the same case found both damages. All 63
reported runs use the fixed schedule. The 4 pre-fix pilot runs were discarded.

## What works

* **Fewer false alarms, bounded artefacts.** 7 false alarms in 63 parametric-PINN runs vs 9 in 21
  for the H1 PINN and 65 in 63 for the baseline. Background artefacts are at most 0.27, against
  0.74 (H1) and 139 (baseline).
* **Better severity at 0.3–1 % noise than Step 2**, with a small seed spread. Locations are as good
  as Step 2's or better.
* **E0 is estimated, not given:** 0.97–1.09 for healthy and single-damage beams (truth 1).
* **Some response to 10 % damage.** The parametric PINN detects it in 4 of 9 runs, though
  shallow and wide. Step 2's methods never detect it.
* **Robust to the wrong shape.** On the non-Gaussian step the parametric PINN behaves just as on
  the Gaussian mid30 (24–26 % at ≤ 0.3 % noise), so the gains do not depend on the model shape
  matching the truth.

## What fails

* **Severity and width are still biased:** 1.5–4× too wide, 0.5–0.9× too shallow. At ≥ 0.3 % noise
  the cause is the data (point 1). At 0 % it is the soft PDE (point 2).
* **Near the supports:** the peak still sits at x ≈ 0.03 instead of 0.1 (location error
  0.065–0.071), just as in Step 2. The width bound stops the damage piling up at x = 0, but the
  information there is missing.
* **Two damages at 1 % noise:** BIC never keeps the second damage for the PINN (0/3 runs) and
  rarely for LSQ (1/3). The 20 % damage at 0.7 is below what 1 % noise resolves.
* **E0 degeneracy:** with two damages, E0 drifts to 1.1–1.2 with broad damages. Knowing E0 (as
  Step 2 did) would remove this.

## Next steps

1. **Harden the PDE.** Raise the PDE weight in stages, or compute w from E exactly (as LSQ does)
   and drop the network for this statically determinate beam. Point 2 shows the PINN is the
   bottleneck at low noise.
2. **More information, not a better prior**, for ≥ 0.3 % noise (point 1): denser sensors or
   inclinometers, a second load case, or a measured healthy reference state. This is also the
   only fix for support damage.
3. **Count damages by parameters** for the parametric methods (each s_k > 5 %), so that
   overlapping wide damages are not merged by the profile rule.
4. **Give E0** where it is known in practice, to remove the E0 degeneracy.
5. The Step 2 H1 PINN on seeds 1 and 2 (skipped, ~2 h) would put error bars on that column too.
