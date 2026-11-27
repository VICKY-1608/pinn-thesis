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

Test B (orthotropic plate with a hole vs FE): **not started**, waiting for confirmation.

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

Summary: fixed and NTK pass in all 8 cases (worst 1.57e-3); LRA fails 3 of 4 (its weights grow until the equilibrium term is starved). NTK gives no consistent gain over fixed weights.

Run settings (all): seed 0, 6000 Adam steps (lr 1e-3 → 1e-5, 2000 interior + 400 boundary points resampled each step), then up to 5000 L-BFGS iterations on a fixed set (4000 + 800 points); 5 networks (one per field), 4 × 40 tanh; float64; 4 CPU threads.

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

1. ~~Finish the θ = 30° MMS runs~~ (done; all 5 completed with RSS logging, no further memory problems).
2. Agree on the configuration carried into test B (proposal: fixed weights; mixed form primary, displacement form as cross-check; LRA dropped; NTK kept only behind its flag).
3. **Test B, glass/epoxy** (after confirmation):
   1. `plate_pinn/fem.py`: scikit-fem P2 solver on a gmsh mesh graded to the hole; patch test; FE mesh-convergence study of the SCF; check against K_T∞ and the finite-width correction for d/W = 0.2.
   2. PINN vs FE: contours, pointwise error maps, relative L2 errors, SCF at (0, R); `--quick` first, then full runs.
   3. SCF vs collocation density (interior points and hole refinement fraction).
   4. Commit milestone "glass hole passing".
4. Test B, carbon/epoxy (same steps), commit milestone.
5. Report `PHASE2_STEP1_REPORT.md`, README section, open issues before the inverse step; then open the PR into `main`.
