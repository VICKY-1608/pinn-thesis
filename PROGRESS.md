# Progress: Phase 2, Step 1 (2D plane-stress orthotropic PINN, forward problem)

Last updated: 2026-11-27. Branch: `phase2-plate-forward` (merge into `main` after test B passes).

## Done

| Item | Where | Status |
|---|---|---|
| Plate PINN package (material, scaling, physics, geometry, problems, model, losses, training, metrics, plots) | `plate_pinn/` | done |
| Orthotropic lamina: Q, rotated Q-bar(θ), stiffness-field interface `C(xy) -> (N,3,3)` for later laminate / damage fields | `plate_pinn/material.py` | done |
| Non-dimensionalisation (L, σ0, E_ref = E1) documented and tested | `plate_pinn/scaling.py` | done |
| Mixed form (u, v, σxx, σyy, σxy; Haghighat et al. 2021) and pure displacement form, flag `--form` | `plate_pinn/physics.py` | done |
| Loss weighting: fixed / LRA / NTK, flag `--weighting` | `plate_pinn/train.py` | done |
| Unit tests: exact MMS fields give ~0 residuals (both forms, θ = 0° and 30°), Q-bar vs tensor transformation, scaling invariance; beam tests unchanged | `tests/` | 29/29 pass |
| Test A, MMS on the unit square, θ = 0° (6 runs) | `outputs/plate/` (not versioned) | done |
| Test A, MMS, θ = 30° | `outputs/plate/` | done (6 runs) |
| Per-run peak-RAM logging (`metrics.json → memory_mb`, `rss` in every log line) | `plate_pinn/memory.py` | done |
| Repo pushed to private GitHub `VICKY-1608/pinn-thesis` (`main`, `phase2-plate-forward`); outputs, checkpoints, decks and personal details excluded | `.gitignore` | done |
| Key figures for READMEs | `docs/figures/` (1.6 MB) | done |

Test B (orthotropic plate with a hole vs FE), glass/epoxy: FE reference done and verified; PINN ablation in progress
(target: SCF within ~3 % of FE, field errors < 5 %). Full runs and carbon/epoxy not started.

## Current results: MMS relative L2 error (101 × 101 grid, carbon/epoxy, target < 1e-2)

Regenerate with `python run_plate_study.py mms` (writes `outputs/plate/mms_summary.md`).

| θ | form | weighting | u | v | σxx | σyy | σxy | max | pass |
|---|---|---|---|---|---|---|---|---|---|
| 0° | displacement | fixed | 1.17e-04 | 9.43e-05 | 1.79e-04 | 1.62e-04 | 8.08e-04 | 8.08e-04 | yes |
| 0° | displacement | NTK | 1.11e-04 | 1.15e-04 | 1.62e-04 | 1.83e-04 | 8.58e-04 | 8.58e-04 | yes |
| 0° | displacement | LRA | 2.56e-03 | 2.47e-03 | 2.65e-03 | 2.04e-03 | 4.65e-03 | 4.65e-03 | yes |
| 0° | mixed | fixed | 1.85e-04 | 1.85e-04 | 3.51e-04 | 4.13e-04 | 1.57e-03 | 1.57e-03 | yes |
| 0° | mixed | NTK | 1.13e-04 | 8.38e-05 | 4.25e-04 | 4.72e-04 | 1.31e-03 | 1.31e-03 | yes |
| 0° | mixed | LRA | 9.82e-03 | 2.19e-02 | 1.32e-02 | 1.48e-02 | 2.63e-02 | 2.63e-02 | **no** |
| 30° | displacement | fixed | 3.56e-04 | 7.31e-04 | 2.25e-04 | 2.95e-04 | 2.11e-04 | 7.31e-04 | yes |
| 30° | displacement | NTK | 2.99e-04 | 6.62e-04 | 1.62e-04 | 2.58e-04 | 1.45e-04 | 6.62e-04 | yes |
| 30° | displacement | LRA | 1.56e-02 | 2.84e-02 | 1.18e-02 | 1.99e-02 | 1.14e-02 | 2.84e-02 | **no** |
| 30° | mixed | fixed | 3.51e-04 | 4.54e-04 | 6.88e-04 | 1.06e-03 | 8.26e-04 | 1.06e-03 | yes |
| 30° | mixed | NTK | 3.08e-04 | 3.58e-04 | 6.91e-04 | 8.82e-04 | 7.11e-04 | 8.82e-04 | yes |
| 30° | mixed | LRA | 4.88e-02 | 1.18e-01 | 2.32e-02 | 5.25e-02 | 1.69e-02 | 1.18e-01 | **no** |

Peak RAM of the θ = 30° runs: 541–669 MB per process (θ = 0° runs predate the logging). Wall time at θ = 30°: 13–21 min per run (the mixed/fixed run's ~11 h is invalid, see below).

Summary: fixed and NTK pass in all 8 cases (worst 1.57e-3); LRA fails 3 of 4. NTK gives no consistent gain over fixed weights.

### Finding: failure mode of LRA (runs kept in `outputs/plate/`, not deleted)

LRA (Wang, Teng & Perdikaris 2021) sets λ_i ∝ max|∇θ L_eq| / mean|∇θ L_i|. With our loss scaling, the
boundary and constitutive terms have small, smooth gradients compared with the peaky equilibrium gradient, so
their λ grow steadily (final λ = 1e4–9e4 relative to λ_eq = 1) and are then frozen for L-BFGS. The optimiser
then fits the BCs and the constitutive law almost exactly (final terms 1e-9–2e-7) while the equilibrium loss
ends at 1.2e-4–6.8e-3, versus 3–5e-7 with fixed weights (residual RMS 20–140× larger). Errors: 2.6e-2 (mixed,
0°), 1.2e-1 (mixed, 30°), 2.8e-2 (displacement, 30°); the displacement form at 0° still passed (4.7e-3) but
was ~6× worse than fixed weights. The failure is worse at θ = 30° and in the mixed form (one more term to inflate). Conclusion: with
physically scaled residuals, max/mean-gradient balancing over-weights the well-conditioned terms; LRA is kept
behind its flag for reference only.

Run settings (all): seed 0, 6000 Adam steps (lr 1e-3 → 1e-5, 2000 interior + 400 boundary points resampled each step), then up to 5000 L-BFGS iterations on a fixed set (4000 + 800 points); 5 networks (one per field), 4 × 40 tanh; float64; 4 CPU threads.

## Test B, glass/epoxy: FE reference (done, verified)

`plate_pinn/fem.py` (scikit-fem P2, gmsh mesh graded to the hole, stresses by L2 projection of C·ε(u_h));
`python run_plate_study.py fe --material glass --levels 7` writes `outputs/plate/fe/glass/` (levels, reference,
`fe_convergence.md`, `fe_scf_convergence.png`). Quarter model W = H = 1, R = 0.2 (d/W = 0.2), θ = 0°.

| level | h at hole | elements | dofs | SCF = σxx(0,R)/σ0 | ΔSCF | max field diff vs finest (R<r<2R) |
|---|---|---|---|---|---|---|
| 0 | R/8 | 267 | 1 164 | 4.7714 | | 3.1e-2 |
| 1 | R/16 | 664 | 2 826 | 4.9842 | +2.1e-1 | 1.3e-2 |
| 2 | R/32 | 2 080 | 8 634 | 5.0817 | +9.8e-2 | 6.4e-3 |
| 3 | R/64 | 7 293 | 29 776 | 5.1178 | +3.6e-2 | 2.9e-3 |
| 4 | R/128 | 27 199 | 109 976 | 5.1320 | +1.4e-2 | 1.2e-3 |
| 5 | R/256 | 32 646 | 132 186 | 5.1365 | +4.6e-3 | 5.6e-4 |
| 6 (reference) | R/512 | 55 976 | 226 378 | **5.1376** | +1.0e-3 | – |

Observed order 2.1; Richardson-extrapolated SCF 5.1379 (reference within 6e-5). Peak σxx on the hole is at (0, R).

Verification of the FE code: patch tests (affine displacement, θ = 0°/30°, with and without hole) exact to
1e-14; uniform tension exact; force balance ∫σxx dy over sections = 1 to 1e-5; large plate (d/W = 0.04)
isotropic SCF 3.013 (Kirsch 3), glass 4.426 (Lekhnitskii 4.402, Tan-corrected 4.409).

Sanity check of SCF = 5.14 vs theory: Lekhnitskii K_T∞ (E1 = 39, E2 = 13, G12 = 4.5 GPa, ν12 = 0.28) = 4.402;
Tan's orthotropic finite-width correction for d/W = 0.2 gives K_T = 4.605 for a LONG strip. Our plate is
short (loaded edge 5R from the hole, length = width); FE at the same d/W with the loaded edge moved out:
L/W = 1 → 5.132, 2 → 4.634, 4 → 4.559 (Tan 4.605, −1 %). Isotropic: 3.360 / 3.156 / 3.152 vs 3.140 (Howland).
So 5.14 is consistent: ≈ 4.6 from width, +11 % from the short length.

## Test B: PINN changes

* Boundary loss: averaged per (edge, component) group instead of over the pooled points. With pooling, the
  hole arc (9 % of the boundary points) hardly counted: in the first quick run the hole traction residual was
  0.33 (RMS, scaled) while the loss looked small. Identity on the MMS square (equal groups), so the MMS results
  stand (test added).

## Test B, glass/epoxy: PINN ablation (mixed form, fixed weights, seed 0, 4 × 40 per field)

Every run differs from `abl0` in ONE setting (except `abl4` / `combo`, marked). Steps: 2000 Adam + 3000 L-BFGS,
2000 + 400 points (Adam, resampled), 4000 + 800 (L-BFGS), 30 % of interior points in R < r < 2R.
Errors are relative L2 vs FE on the 101 × 101 grid; SCF = σxx(0, R); FE SCF = 5.1376.
Regenerate with `python run_plate_study.py hole`.

| run | change | u | v | σxx | σyy | σxy | max near hole | SCF | SCF error | eq train / fresh | wall |
|---|---|---|---|---|---|---|---|---|---|---|---|
| check | baseline, only 500 L-BFGS | 2.8e-1 | 6.7e-1 | 2.1e-1 | 9.1e-1 | 5.8e-1 | 9.7e-1 | 1.006 | 80.4 % | – | 2 min |
| abl0 | baseline | 2.5e-2 | 4.4e-2 | 2.5e-2 | 1.65e-1 | 8.3e-2 | 8.7e-2 | 3.903 | 24.0 % | 7.3e-5 / 6.4e-5 | 7 min |
| abl1a | radial grading of hole points, p = 2 | 3.5e-2 | 6.6e-2 | 3.6e-2 | 1.98e-1 | 1.10e-1 | 1.25e-1 | 3.658 | 28.8 % | 1.0e-4 / 7.2e-5 | 7 min |
| abl1b | RAR every 200 Adam steps, +100 points | 2.7e-2 | 5.3e-2 | 2.8e-2 | 1.84e-1 | 9.7e-2 | 1.15e-1 | 3.903 | 24.0 % | 9.3e-5 / 8.3e-5 | 7 min |
| abl2 | hard BCs (distance-function transform) | 1.8e-2 | 4.6e-2 | 1.9e-2 | 1.44e-1 | 5.8e-2 | 7.1e-2 | 4.098 | 20.2 % | 1.7e-4 / 1.8e-4 | 7 min |
| abl3 | Fourier features m = 32, σ = 1 | **9.6e-4** | **2.6e-3** | **8.9e-3** | **2.0e-2** | **1.2e-2** | **1.8e-2** | 4.551 | 11.4 % | 5.9e-6 / 5.5e-5 | 8 min |
| abl4 | Fourier σ = 1 + hard BCs (combination) | 2.6e-1 | 4.8e-1 | 1.7e-1 | 7.3e-1 | 7.3e-1 | 6.7e-1 | 2.491 | 51.5 % | 4.3e-5 / **2.6** | 16 min |
| combo_sig1_fixedset | Fourier σ = 1 + grading + RAR, 8000 L-BFGS (one fixed set) | 1.8e-4 | 5.0e-4 | 2.9e-3 | 9.4e-3 | 5.6e-3 | 8.0e-3 | 4.956 | 3.5 % | 1.5e-6 / 5.3e-6 | 129 min* |
| combo_sig1_chunk | as above, L-BFGS in 8 chunks of 1000 on fresh sets | 1.9e-3 | 2.5e-3 | 1.3e-2 | 3.8e-2 | 2.8e-2 | 4.0e-2 | 4.519 | 12.0 % | 2.6e-5 / 3.1e-5 | 196 min* |
| combo_sig0.5 (hard BC) | Fourier σ = 0.5 + grading + RAR + hard BCs, 8000 L-BFGS (fixed set) | **3.4e-4** | **8.1e-4** | **1.9e-3** | **1.1e-2** | **5.3e-3** | **4.8e-3** | **5.011** | **2.5 %** | 7.4e-6 / 8.0e-6 | 142 min* |
| combo_sig2 (hard BC) | Fourier σ = 2 + grading + RAR + hard BCs | killed at L-BFGS 7750 / 8000: u 3.9e-1, v 5.7e-1, σxx 2.7e-1 (failed like abl4) | | | | | | | | | |
| combo_sig0.5_chunk, combo_sig2_chunk | – | not run (queue stopped: system low on memory) | | | | | | | | | |

`eq train / fresh`: mean squared scaled equilibrium residual on the L-BFGS training set vs on 20 000 fresh
uniform points (seed 123) — a ratio ≫ 1 means the net overfits the collocation points.
\* Wall times of the combo runs are inflated ~2×: by mistake two runs shared the CPU (an orphaned process of
an earlier queue version kept running beside the new queue).

Findings:
* The baseline is not limited by Adam (plateau ~1.6e-2 loss) but by L-BFGS length: 500 → 3000 iterations
  takes u from 28 % to 2.5 %, and the loss was still falling. The loss is a poor proxy here (low loss, large
  error) because a field that ignores the hole satisfies equilibrium well.
* Fourier features help by far the most (u, v 10–20× better; stresses 3–8×): the steep gradient at the hole is
  the representation bottleneck (spectral bias). The remaining SCF error sits in a thin layer at the peak
  (hole edge 75°–90°, and within ~0.015 ≈ 0.08 R of the edge along the ligament), where σxx falls from 5.14
  to ~4; elsewhere the hole-edge and ligament profiles match FE.
* Hard BCs help moderately (all fields, SCF 24 → 20 %). Grading alone made things worse (fewer points elsewhere),
  RAR alone had no effect at this budget.
* **Combined configuration (8000 L-BFGS)**: Fourier + grading + RAR with σ = 1 reaches SCF 3.5 % and all field
  errors < 1 %; with hard BCs and σ = 0.5 the SCF error is 2.5 % (target ~3 % met) with all fields < 1.1 %.
  The longer L-BFGS stage is what moves the SCF: abl3 (3000 iterations) 11.4 % → 3.5 %.
* **Hard BCs + Fourier depend on σ**: σ = 0.5 works (no overfitting, train/fresh residual 7e-6 / 8e-6); σ = 1
  (abl4) and σ = 2 fail with errors of 25–55 % and, for abl4, a fresh-point residual 6 × 10⁴ times the training
  value (spikes at r ≈ 0.4–0.8): the high-frequency embedding combined with the transform overfits the fixed
  point set. Without hard BCs, σ = 1 does not overfit (5e-6 vs 1.5e-6).
* **Chunked L-BFGS on fresh point sets is worse** (SCF 12 % vs 3.5 %): each restart throws away the curvature
  history, so the 8 × 1000 iterations behave like a much shorter run. Not used further; the code stays
  (`--lbfgs-chunk`, default off) and the fresh-point residual is used as the overfitting check instead.
* Regression capacity check (fit 4 × 40 nets to FE data, no physics): u 4.6e-3, σxx 3.8e-3, σyy/σxy ~1.6e-2,
  but σ from C·ε(u) 6–21 %: derivatives are the weak point without features.

## Test B, glass/epoxy: candidate configurations (2000 Adam + 8000 L-BFGS, Fourier m = 32, σ = 0.5, grading p = 2, RAR)

SCF error vs the Richardson-extrapolated FE value 5.1379; field errors relative L2 vs FE (101 × 101 grid);
residual = mean squared scaled equilibrium residual on the L-BFGS training set vs 20 000 fresh uniform points.
Error maps: `outputs/plate/<run>/hole_band.png` (ring R < r < 2R), profiles `hole_profiles.png`.

| run | hard BCs | seed | u | v | σxx | σyy | σxy | SCF | error vs 5.1379 | σxx hole edge | eq train / fresh | peak RSS | wall |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cand_sig0.5_soft | no | 0 | 1.9e-4 | 5.2e-4 | 1.5e-3 | 6.0e-3 | 3.7e-3 | 5.048 | **1.76 %** | 1.2e-2 | 1.4e-6 / 1.8e-6 | 828 MB | 28 min |
| combo_sig0.5 | yes | 0 | 3.4e-4 | 8.1e-4 | 1.9e-3 | 1.1e-2 | 5.3e-3 | 5.011 | 2.47 % | 1.5e-2 | 7.4e-6 / 8.0e-6 | 846 MB | (shared CPU) |
| cand_sig0.5_hard | yes | 1 | stopped at L-BFGS step 9000 (system low on memory); last logged errors u 4.9e-4, v 1.1e-3, σxx 1.9e-3, σyy 1.2e-2, σxy 5.3e-3 | | | | | | | | | | |

* No overfitting in either completed run (fresh / train ≈ 1).
* Without hard BCs σ = 0.5 is slightly better on every metric, so hard BCs are not needed; the same
  configuration can then be used for the displacement-form cross-check.
* Near-hole error maps: largest errors in a thin layer at the hole edge near 90° (σxx max 1.8 % of max|σxx|
  soft, 2.5 % hard); no spikes away from the hole.
* The seed-1 run still has to be repeated (needs ~1 GB free RAM; the browser was using ~5 GB).

## Decisions made

1. **Material and geometry defaults**: carbon/epoxy E1 = 140, E2 = 10, G12 = 5 GPa, ν12 = 0.3; glass/epoxy E1 = 39, E2 = 13, G12 = 4.5 GPa, ν12 = 0.28. Hole: quarter model [0, 1]², R = 0.2 (d/W = 0.2), fibres at 0° along the load (θ supported in code via Q-bar).
2. **Order**: MMS → glass/epoxy hole → carbon/epoxy hole, sequential (never in parallel).
3. **Test B pass criterion**: agreement with FE (scikit-fem, P2) on the same finite geometry. Lekhnitskii K_T∞ is a sanity check only (glass 4.40, carbon 6.90).
4. **Scaling of loss terms**: every residual divided by a physical scale built from the field magnitudes; weights λ = 1/ε². With this, fixed λ = 1 for all terms worked without tuning.
5. **Outputs are not versioned** (reproducible from the scripts); key figures go to `docs/figures/`. Personal details for slides live in the git-ignored `presentation/personal_info.local.json`.
6. **One Python process per run**, runs sequential, 4 threads (8 threads were 2.5× slower on this CPU).

## Memory incident (2026-11-27) and diagnosis

The θ = 30° queue was reported as killed for low system memory. Findings:

* The training process is not the cause: peak RSS 541–650 MB per run; system commit charge was 18.3 / 21.3 GB, mostly other applications (browser ≈ 3 GB, Claude ≈ 1.8 GB, VS Code ≈ 0.8 GB).
* No leak: in a 2500-iteration instrumented run (θ = 30°, mixed, NTK, the most graph-heavy path) RSS stayed at 386–421 MB through Adam and oscillated 430–540 MB in L-BFGS (larger fixed batch, 100-vector history) without a trend. Code review: history stores Python floats (`.item()`), `retain_graph` is only used inside the weight update and freed by the same step's backward, figures are closed, each run is its own process.
* Only the queue's wrapper was killed; its shell survived and is running the 5 missing runs, one process each, now with memory logging. Collocation sizes are **unchanged**, so the θ = 30° runs are directly comparable with θ = 0°.
* The first θ = 30° run (mixed/fixed) finished correctly, but its wall time (~11 h) is invalid: the machine was suspended / thrashing during it.

## Next steps

1. Candidate configuration for glass/epoxy: Fourier σ = 0.5 (m = 32) + radial grading p = 2 + RAR + hard BCs,
   2000 Adam + 8000 L-BFGS (SCF 2.5 %, fields < 1.1 %). Open checks before full runs (awaiting approval):
   σ = 0.5 without hard BCs (for the displacement-form cross-check, which has no hard BCs) and a second seed.
2. With that configuration: full glass/epoxy runs, mixed (main) and displacement (cross-check), then SCF vs
   collocation density.
3. Stop and report glass/epoxy (SCF, field errors, error maps near the hole) before carbon/epoxy.
4. Carbon/epoxy (same steps; FE convergence study first), commit milestone.
5. Report `PHASE2_STEP1_REPORT.md`, README section; then the PR into `main`.
