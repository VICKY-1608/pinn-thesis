# Beam PINN: identifying E(x) from noisy deflections

A physics-informed neural network (PyTorch) that solves the **inverse problem** of
recovering a spatially varying Young's modulus `E(x)` of a 1D Euler–Bernoulli beam
from ~40 noisy displacement measurements and the known load.

```
d²/dx² [ E(x) I w''(x) ] = q(x),   x ∈ [0, 1],   simply supported:  w = 0, M = E I w'' = 0 at x = 0, 1
```

## Quick start

```powershell
py -m venv .venv
.\.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python -m pip install numpy sympy matplotlib pytest
.\.venv\Scripts\python -m pytest              # physics sanity checks
.\.venv\Scripts\python run_inverse.py         # full run -> outputs/results.png, metrics.json, model.pt
.\.venv\Scripts\python run_inverse.py --quick # smoke test
.\.venv\Scripts\python run_inverse.py --noise 0.03 --w-reg 3e-2   # experiment
```

## Layout

| File | Role |
|---|---|
| `beam_pinn/analytical.py` | Manufactured solution: chosen `w(x)`, `E(x)`; load `q(x)` derived symbolically with SymPy so the PDE holds exactly |
| `beam_pinn/data.py` | Synthetic sensors: 40 interior points, Gaussian noise (default 1 % of peak deflection) |
| `beam_pinn/model.py` | Two tanh MLPs: `w_net` (40×4) and a smaller `e_net` (20×3) with `E = exp(·) > 0` |
| `beam_pinn/physics.py` | Autograd derivatives and the residual `(E I w'')'' − q` |
| `beam_pinn/losses.py` | The four normalized loss terms and their weights |
| `beam_pinn/train.py` | Warm-up → joint Adam → L-BFGS |
| `beam_pinn/plotting.py` | `outputs/results.png`: w fit, **predicted vs true E(x)**, loss history, E error |
| `tests/test_physics.py` | Checks that the autograd residual of the *exact* fields is ~1e-12, BCs hold, and noise has the right σ |

## The synthetic problem

Everything is nondimensional (`x = X/L`, `E = E_phys/E₀`,
`w = w_phys·E₀I/(q₀L⁴)`), so all quantities are O(1). That matters a lot for PINN
conditioning.

* `w(x) = sin(πx) + 0.1 sin(2πx)` satisfies `w = w'' = 0` at both pins.
* `E(x) = 1 + 0.5x + 0.25 sin(3πx)` is hidden from the network.
* `q(x) = (E w'')''` is computed symbolically and is the known load.

Using a manufactured solution means the ground truth is exact. Any error is error in the
PINN, not in a reference solver.

## How the residual is computed

`physics.beam_fields` differentiates with `torch.autograd.grad(..., create_graph=True)`:

```
w → w' → w'' ;  M = E·I·w'' ;  M → M' → M''  ;  r = M'' − q
```

The moment `M` is differentiated twice instead of expanding
`E''w'' + 2E'w''' + Ew''''` by hand. Autograd applies the product rule for us, and it
also differentiates through the E network, which is the only route by which the loss
gives E any gradient. `create_graph=True` keeps each derivative differentiable, so both the
next derivative and the backward pass to the weights work. The activations are tanh because ReLU networks have
w'' = 0 almost everywhere. The code runs in float64 because fourth derivatives lose
precision fast in float32.

## The loss function, term by term

```
L = λ_data·L_data + λ_pde·L_pde + λ_bc·L_bc + λ_reg·L_reg
```

**Design principle.** First divide each term by a physical scale so it is
dimensionless and O(1). Then each weight becomes λ = 1/ε², where ε is
how much error you are willing to tolerate in that piece of information, relative to its
scale. In that form the loss is (up to constants) a negative log-likelihood with one
Gaussian error model per source of information. This makes the weights explainable
rather than magic numbers, and they transfer across problems because they don't depend
on the units.

### 1. Data misfit: `L_data = mean[(w_θ(x_i) − w_obs,i)² / σ²]`, λ_data = 1

* **Role:** the only term that knows what *this particular* beam does. Without it,
  any (w, E) pair satisfying the PDE would do. Infinitely many exist, e.g. every E
  paired with its own deflection.
* **Scale σ²:** dividing by the noise variance makes this a χ² per sample. **At a
  correct, non-overfitting fit L_data ≈ 1, not 0.** Pushing it below ~1 means the
  network is fitting noise. With this scaling the stopping target is built into the loss.
* **λ = 1:** it is the reference. Every other weight is expressed relative to "one
  noise standard deviation".

### 2. PDE residual: `L_pde = mean[((E I w_θ'')'' − q)² / q_rms²]`, λ_pde = 10³

* **Role:** the **only** term through which E is identified. It says: *given the
  curvature w'' the data imply, which stiffness makes the beam carry the known load?*
  It also acts as a strong, physically correct smoother on w, because any noise-fitting
  wiggle of wavelength k produces a residual ~k⁴ and is heavily penalized. That is what
  lets a 4th-derivative quantity be extracted from noisy data at all.
* **Scale q_rms:** turns the residual into a relative load error.
* **λ = 10³ ⇔ ε ≈ 3 %:** the physics is trusted to about 3 % RMS of the load, which
  is much tighter than the sensors (1 % noise on w becomes a much larger error in w''''). If λ_pde
  is too low, w follows the noise and E absorbs the noise's fake curvature. If it is too high
  (≳10⁵), the optimizer satisfies the PDE with *some* (w, E) pair and barely looks at the
  data, so E converges slowly or to the wrong profile. The same balance explains why the
  term is excluded during warm-up (see below).

### 3. Boundary conditions: `L_bc = mean[w(0,1)²]/w_max² + mean[M(0,1)²]/M_ref²`, λ_bc = 10³

* **Role:** pins the solution of the 4th-order ODE. Without BCs, adding any cubic
  `a + bx + cx² + dx³` to w leaves `w''''` unchanged in the constant-E case, and the
  data alone fix those modes only loosely near the ends, where there are few sensors.
* **Scales:** w by the peak measured deflection. M by `q_max L²/8`, the textbook
  maximum moment of a simply supported beam under uniform load. Both make the
  BC error relative.
* **λ = 10³:** the BCs are exact physics, just like the PDE, so they get the same
  tolerance. They are enforced at only two points, so they need a weight at least this
  high to compete with 256 collocation points. Soft BCs keep the term visible for
  explanation. A hard constraint `w = x(1−x)·N(x)` is a drop-in alternative for the
  displacement part.
* Note that `M(0) = E(0)·w''(0) = 0` constrains **w**, not E: it is satisfied by
  `w'' = 0` whatever `E(0)` is.

### 4. Smoothness prior on E: `L_reg = mean[E'(x)²]`, λ_reg = 10⁻² (chosen by sweep, see Results)

* **Why it is needed (ill-posedness):** E only appears in the PDE multiplied by the
  curvature, `M = E I w''`. At a simply supported end `w'' → 0`, so **the data
  contain almost no information about E near the supports.** The PDE residual is
  nearly flat in E there, and without a prior the network may put anything there. This is a
  property of the physics, not of the network. The plot shades the region
  `|M| < 10 % max` where this applies.
* **Why 10⁻²:** the true E has mean E'² ≈ 3, so this term contributes ~0.03 to the
  loss, against ~1 for the data term. That is small enough not to flatten E where the
  PDE determines it, but large enough to suppress the curvature noise that leaks from
  the w-fit into E. The value came from a sweep at 1 % noise:

  | λ_reg | 10⁻³ | **10⁻²** | 3·10⁻² | 10⁻¹ |
  |---|---|---|---|---|
  | E relative L2 error | 22.4 % | **13.6 %** | 14.0 % | 15.2 % |

  If it is too small, noise in w'' becomes wiggles and offsets in E, worst at the supports.
  If it is too large, E is biased toward a constant and loses its slope and bumps.
* The smaller `e_net` and `E = exp(·)` (positivity, multiplicative error scale) are
  *implicit* regularizers that work alongside it.

### Why train in stages

1. **Warm-up (data + BC only, E frozen):** E is read off w''. If w is still a
   random function, the PDE term would "explain" its random curvature by distorting
   E, and the optimizer can get stuck there. Fitting w to the data first gives the PDE a
   meaningful curvature to work with.
2. **Joint Adam (all four terms):** collocation points are resampled each step, so
   the residual is enforced over the whole domain instead of memorized on a grid.
3. **L-BFGS polish (fixed grid):** Adam stalls on stiff 4th-order residuals. A
   quasi-Newton optimizer typically gains another order of magnitude.

## Results

All runs: 40 sensors, seed 0, default schedule (1k warm-up, 5k Adam, 1.5k L-BFGS),
about 4.5 min each on a laptop CPU. "Interior" excludes the shaded bands where |M| < 10 % of max.
Runs write figures, logs and checkpoints to `outputs/` (default run) and `outputs/step1_experiments/`;
these are not versioned, regenerate them with `run_inverse.py`. The default run's figure is kept in
[`docs/figures/beam_step1_results.png`](docs/figures/beam_step1_results.png):

![Step 1 default run: w fit, predicted vs true E(x), loss history, E error](docs/figures/beam_step1_results.png)

| Noise | λ_reg | E error (whole beam) | E error (interior) | Max abs. error in E | Folder |
|---|---|---|---|---|---|
| 1 % | 10⁻³ | 22.4 % | 18.8 % | 1.16 | `step1_experiments/noise_0.01_reg_1e-3` |
| **1 %** | **10⁻² (default)** | **13.6 %** | **13.0 %** | **0.56** | [`docs/figures/beam_step1_results.png`](docs/figures/beam_step1_results.png) |
| 1 % | 3·10⁻² | 14.0 % | 13.4 % | 0.42 | `step1_experiments/noise_0.01_reg_3e-2` |
| 1 % | 10⁻¹ | 15.2 % | 13.9 % | 0.38 | `step1_experiments/noise_0.01_reg_1e-1` |
| 0.3 % | 10⁻² | 6.6 % | 5.1 % | 0.28 | `step1_experiments/noise_0.003_reg_1e-2` |
| 0.01 % | 10⁻² | 4.8 % | 4.3 % | 0.16 | `step1_experiments/noise_0.0001_reg_1e-2` |

What these show:

* **The method works.** With almost no noise, the shape of E(x), including both bumps
  and the dip, is recovered correctly. What remains is a small upward offset, and the
  E error was still decreasing when the training budget ran out. At that noise level
  the error comes from the optimization budget, not from the formulation.
* **The error grows with noise, as the physics predicts.** For a simply supported beam,
  M(x) follows from the load alone, so E = M / (I w''). The accuracy of E is therefore
  the accuracy of the curvature of the w-fit, and noise in w goes directly into E.
* **The supports are the weak spot.** Both M and w'' go to zero there, so
  E(0) = M'(0)/w'''(0) depends on a third derivative of noisy data. The badly determined
  region is wider than the |M| < 10 % band. At 1 % noise, E(0) is off by about 55 %.
* **The data term shows overfitting.** On this noise draw the *true* w scores
  L_data = 0.92, and the fit reaches 0.74. The fit absorbs about 20 % of the noise
  variance, which is the information that then leaks into E.
* **The Adam stage makes E temporarily worse.** In every run the E error rises from about
  30 % to about 40 % when the PDE term is switched on. Only L-BFGS brings it down, and
  late in L-BFGS the error rises again while the loss keeps falling (overfitting). A
  lower learning rate for the E network or early stopping on a validation set would be
  the next things to try.

Step 2 (damage identification) lives in `PINNs 2ND CASE/` and reuses this code.

## Things to try

* `--noise 0.03`: watch the E error grow, then raise `--w-reg` to trade bias for variance.
* `--sensors 10`: fewer sensors make the PDE carry more of the reconstruction.
* Turn `--w-pde` up or down by 10× to see the two failure modes described above.
* Replace the fixed λ's with adaptive schemes (gradient-norm balancing, learning-rate
  annealing, or learnable σ's in the likelihood view).
