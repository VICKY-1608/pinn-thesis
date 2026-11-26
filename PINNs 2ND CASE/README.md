# Step 2: damage identification with the beam PINN

Find and size local damage, modelled as E(x) = E0 (1 − d(x)), in a simply supported
beam under uniform load. The input is 40 noisy deflection sensors. The PINN (Step 1
networks, residual and loss, imported unchanged) is compared against the classic
curvature method.

```powershell
.\.venv\Scripts\python -m pytest "PINNs 2ND CASE\tests"
.\.venv\Scripts\python -u "PINNs 2ND CASE\run_damage_study.py"                 # 18 runs, one at a time, resumable
.\.venv\Scripts\python "PINNs 2ND CASE\run_damage_study.py" --summary-only    # rebuild tables/figures
```

## Setup

| Item | Choice |
|---|---|
| Damage shape | Gaussian dip, std 0.03 L → FWHM 0.071 L (≈ 3 sensor spacings) |
| Cases | healthy · mid-span 10 / 30 / 50 % · 30 % at x = 0.1 · two damages (0.3: 30 %, 0.7: 20 %) |
| Load | uniform q0 = 384/5 (healthy mid-span deflection = 1), identical for all cases |
| Reference w | w'' = M/E integrated numerically (200 001 points, verified by tests) |
| Noise | 0 %, 0.3 %, 1 % of max deflection, seed 0 |
| PINN | Step 1 model, loss and 3-stage schedule; λ_reg = 1e-2; 4 CPU threads |
| 0 % noise | the data term is scaled with a floor σ = 0.1 % of max w; the data are not changed |
| Baseline | quintic smoothing spline (residual = noise level) → central finite-difference w'' at the sensors → E = M/w'' |
| Detection | d̂ > 5 %; location = peak; severity = peak value; width = FWHM; a hit if within 0.1 L of a true centre |

Both methods get the same information: known load, known BCs, known σ and known E0.

## Results

`run_damage_study.py` writes the full table (`outputs/summary.md` / `summary.csv`), all profiles
(`outputs/summary_grid.png`) and per-run figures and JSON files (`outputs/runs/`). These outputs are
not versioned; the profile grid is kept in
[`docs/figures/beam_step2_summary_grid.png`](../docs/figures/beam_step2_summary_grid.png):

![Step 2: identified damage profiles, all cases and noise levels](../docs/figures/beam_step2_summary_grid.png)

Severity and width are shown as predicted / true. True width is 0.071 for every damage.

| Case | Noise | PINN: location err · severity · width | Baseline: location err · severity · width |
|---|---|---|---|
| mid 10 % | all | **missed** (0 %, 0.3 %, 1 %) | **missed** (0 %, 0.3 %, 1 %) |
| mid 30 % | 0 % | 0.008 · 16 % · 0.18 | 0.012 · 12 % · 0.26 |
| | 0.3 % | 0.011 · 11 % · 0.30 | 0.036 · 8 % · 0.49 |
| | 1 % | 0.037 · 9 % · 0.43 | 0.062 · 9 % · 0.45 |
| mid 50 % | 0 % | 0.010 · 34 % · 0.15 | 0.012 · 29 % · 0.18 |
| | 0.3 % | 0.023 · 27 % · 0.20 | 0.012 · 23 % · 0.26 |
| | 1 % | 0.002 · 19 % · 0.35 | 0.037 · 16 % · 0.49 |
| near support (x = 0.1), 30 % | 0 % | peak piled up **at x = 0** (47 %) | peak at first usable point x = 0.045 (35 %) |
| | 0.3 % | peak **at x = 0** (10 %), broad | peak at x = 0.045 (26 %) |
| | 1 % | broad 9 % rise, peak 0.14 | **missed** |
| two (0.3 / 0.7) | 0 % | 0.001 · 18 % / 0.002 · 10 % | 0.059 · 14 % / 0.059 · 10 % |
| | 0.3 % | 0.016 · 23 % / 0.002 · 11 % | 0.034 · 17 % / 0.059 · 13 % |
| | 1 % | 0.3 misplaced to 0.13; 0.7 found (0.029 · 11 %) | 0.3 found (0.059 · 13 %); 0.7 missed |

False alarms and artefacts (all 18 runs):

| | PINN | Baseline |
|---|---|---|
| False alarms, healthy beam (1 % / 0.3 % / 0 %) | 1 (marginal, 5.1 %, interior) / 0 / 0 | 1 / 1 / 0 (all at supports) |
| False alarms, all runs | 7 | 14 |
| Largest artefact away from damage (typical / worst) | 0.1–0.25 / 0.74 | 0.2–6 / **139** |
| d RMSE at 1 % noise (mid30 / mid50) | 0.08 / 0.12 | 0.57 / 18.7 |

Single noise realisation per setting: differences of a few percent are not significant.

## What works

* **Detecting and locating moderate-to-severe damage away from the supports.** Damage of 30 %
  or more at mid-span is found at every noise level. The PINN's location error is
  0.002–0.037 L, and it is usually more accurate than the baseline.
* **Separating two damages,** at noise ≤ 0.3 %, with location error ≤ 0.016 L for the PINN.
* **Robustness.** The PINN never blows up. The baseline divides by a curvature that goes to
  zero at the supports, so it produces huge spurious values there (up to |d| ≈ 139) and
  twice as many false alarms. The PINN's d̂ stays bounded because the PDE, the smooth E
  network and E > 0 hold it together.

## What fails

* **Severity and width (both methods).** Peaks come out 1/3 to 2/3 of the true depth and
  2–6× too wide, even at 0 % noise. A local dip changes w only through a double
  integral, so 40 sensors mainly determine *how much stiffness is missing around a
  region*, not how sharply it is concentrated. On top of that, the smoothness prior (H1, λ_reg = 1e-2,
  tuned on the smooth E of Step 1) actively flattens sharp dips.
* **Small damage (10 %).** It is missed by both methods even without noise. Smeared over
  ≈ 0.3 L, it peaks at about 3 %, below the 5 % threshold. 10 % sits below what this
  setup can resolve, not just below what noise allows.
* **Near the supports.** Neither method can *localize* damage at x = 0.1. Both pile it up
  at the boundary (PINN at x = 0, baseline at its first finite-difference point), and the
  PINN overshoots to 47 % at 0 % noise. The reason is physical: the moment, and with it
  the information about E, goes to zero at a pin, so stiffness changes there barely affect w.
  Most PINN false alarms in damaged beams also occur in the support zones. They are
  side-effects of smearing a central dip.
* **Two damages at 1 % noise.** Neither method gets both: the PINN misplaces the 30 %
  damage, and the baseline misses the 20 % one.

## Next steps

1. Use a **total-variation (L1 of E′) prior** or a **parametric damage model** (location,
   severity, width as trainable parameters) instead of the H1 prior. Both allow sharp drops and
   should fix most of the severity/width bias.
2. Add **information near the supports**: rotation sensors (inclinometers) at the pins,
   denser sensors there, or a second load case (e.g. a point load near the support).
3. Run **several noise seeds** per setting to give every number in the tables an error bar.
4. Try a **stronger baseline**, e.g. a curvature difference against a measured healthy state.
