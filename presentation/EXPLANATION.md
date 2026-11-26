# Presentation guide: definitions and graph explanations

Companion to `results_presentation.pptx` (17 slides). Every number below comes from the run files. The full list of
values and their sources is in `number_sources.md`. If you rerun `make_ppt.py` after new runs, the slides update
automatically but this file does not, so check the numbers again then.

Everything in this work is **nondimensional**: position is x/L (0 to 1 along the beam), stiffness is E/E₀ and
deflection is scaled so it is about 1. That is why the axes show "(–)" (no unit).

---

## 1. Definitions

Each term has one simple sentence (what it is) and one sentence on why it matters in this work.

### The problem

**Inverse problem**
- What: working backwards from measured effects (deflections) to the hidden cause (the stiffness).
- Why it matters: this is the whole thesis. The load and the deflections are known, and the stiffness E(x) is the unknown.

**Forward problem**
- What: the normal direction: given the stiffness and the load, compute the deflection.
- Why it matters: it is how the synthetic "measurements" were made, and it is the exact model the LSQ method uses.

**Ill-posed problem**
- What: a problem where very different answers can explain the data almost equally well, so small noise causes big changes in the answer.
- Why it matters: identifying E from deflection is ill-posed, mostly near the supports and for the damage width. This explains most of the remaining errors.

**Identifiability**
- What: whether the data contain enough information to pin a quantity down uniquely.
- Why it matters: at 0.3–1 % noise the damage *width* is not identifiable from 40 deflection sensors. That is a property of the data, not of the method.

**Euler–Bernoulli beam**
- What: the classic slender-beam model, where the bending moment equals stiffness times curvature (M = E I w″).
- Why it matters: it is the governing physics the PINN enforces. All results are for this 1-D model.

**Simply supported beam**
- What: a beam resting on a pin at one end and a roller at the other, so it cannot move down at the ends but is free to rotate.
- Why it matters: it gives the boundary conditions w = 0 and M = 0 at both ends. The zero moment at the supports is why E is hard to identify there.

**Deflection w(x)**
- What: how far the beam bends down at position x.
- Why it matters: it is the only thing measured, at 40 sensor positions.

**Curvature w″(x)**
- What: the second derivative of the deflection, i.e. how sharply the beam bends at x.
- Why it matters: E is linked to the data only through the curvature. Taking two derivatives of noisy data amplifies the noise, which is the core difficulty.

**Young's modulus E and E(x)**
- What: E is the material stiffness; E(x) means the stiffness can change along the beam.
- Why it matters: E(x) is the unknown. A local drop in E(x) is how damage is represented.

**Second moment of area I**
- What: a number describing how the cross-section resists bending (a deeper section has a larger I).
- Why it matters: I is set to 1 here. Only the product EI matters, so "identifying E" here means identifying EI.

**EI (bending stiffness)**
- What: Young's modulus times I, the beam's total resistance to bending.
- Why it matters: this is the quantity the beam equation actually contains.

**Bending moment M(x)**
- What: the internal turning effect of the load at position x.
- Why it matters: in Steps 2–3 (uniform load, simply supported) M is known exactly without knowing E, so E = M / w″. Since M = 0 at the supports, E is almost invisible there.

**Load q(x)**
- What: the force per unit length pushing on the beam.
- Why it matters: it is known. Step 1 uses a load built to match a chosen solution; Steps 2–3 use the same uniform load q₀ = 384/5 for every case, as in a real test.

**PDE (partial differential equation)**
- What: an equation linking a function to its derivatives; here (E I w″)″ = q.
- Why it matters: it is the physics the network must satisfy. Strictly, the beam equation is an ordinary differential equation in one variable, but "PDE loss" is the standard PINN name.

**Boundary conditions (BC)**
- What: rules the solution must obey at the ends of the beam (here w = 0 and M = 0 at x = 0 and 1).
- Why it matters: without them the beam equation has infinitely many solutions.

**Manufactured solution**
- What: choosing the answer first (a w and an E), then computing the load that makes the equation exactly true.
- Why it matters: in Step 1 it gives an exact true E, so every error is measured exactly, with no numerical reference solver to doubt.

**Nondimensional**
- What: all quantities divided by reference values so they are of order 1 and have no units.
- Why it matters: neural networks train much better on numbers of order 1, and the results do not depend on a particular beam size.

### Damage description

**Damage d(x)**
- What: the fraction of stiffness lost at x, defined by E(x) = E₀ [1 − d(x)]; d = 0.3 means 30 % stiffness loss.
- Why it matters: all damage plots show d(x), true vs identified.

**E₀**
- What: the stiffness of the undamaged beam.
- Why it matters: Step 2 gives the methods the true E₀. The parametric methods in Step 3 must estimate it, which adds one more unknown.

**Severity**
- What: the depth of the damage, i.e. the peak value of d(x).
- Why it matters: it tells how bad the damage is. Its ratio to the true value is plotted on slide 13.

**Location**
- What: the position of the damage peak.
- Why it matters: it is the quantity the PINNs get most reliably.

**Width, FWHM (full width at half maximum)**
- What: how wide the damage is, measured where d drops to half its peak.
- Why it matters: it is the quantity the data determine worst. The true width is 0.071 L for the Gaussian damages and 0.10 L for the step.

**Gaussian damage**
- What: a smooth bell-shaped stiffness dip.
- Why it matters: it is the shape of most test cases, and also the shape the parametric model assumes.

**Smoothed step (step30)**
- What: a flat-bottomed 30 % dip between x = 0.45 and 0.55 with smooth edges.
- Why it matters: it tests the parametric model on a shape it does *not* assume, which avoids an "inverse crime" (testing a model only on data made by the same model).

**Parametric damage model**
- What: describing each damage with just three numbers (centre c, severity s, width σ) plus E₀, instead of a free curve.
- Why it matters: it is the Step 3 idea. Fewer unknowns give stabler answers, but the model can only produce Gaussian shapes.

**K (number of damages)**
- What: how many damages the parametric model contains, 1 or 2.
- Why it matters: both are fitted for every run, and BIC picks one.

**BIC (Bayesian information criterion)**
- What: a score equal to χ² plus a penalty for each extra parameter; the lower score wins.
- Why it matters: it decides whether a second damage is real or just fitting noise.

### The PINN

**PINN (physics-informed neural network)**
- What: a neural network trained to fit the measurements *and* to satisfy the governing equation at the same time.
- Why it matters: it is the method of the thesis. It needs no mesh and no separate solver, and it estimates the unknown E together with w.

**Neural network, MLP (multilayer perceptron)**
- What: a chain of simple layers, each a weighted sum followed by a nonlinear function, that can represent smooth curves.
- Why it matters: one network represents w(x) (4 hidden layers × 40 neurons) and one represents E(x) (3 × 20).

**tanh activation**
- What: the smooth S-shaped function used inside each layer.
- Why it matters: it can be differentiated many times. The beam equation needs fourth derivatives, which a ReLU network cannot give.

**exp(·) output for E**
- What: the E-network's raw output is passed through an exponential.
- Why it matters: it guarantees E > 0, because a negative stiffness is physically impossible.

**Automatic differentiation (autograd)**
- What: the software computes exact derivatives of the network's output with respect to x.
- Why it matters: it gives w″ and M″ at any point without finite differences or a mesh.

**float64**
- What: double-precision numbers (about 16 significant digits).
- Why it matters: fourth derivatives lose precision quickly, and single precision was not accurate enough.

**Collocation points**
- What: positions along the beam where the beam equation is checked during training.
- Why it matters: 256 random points are redrawn at every Adam step, so the physics holds everywhere and not just on a fixed grid; L-BFGS uses 512 fixed points.

**Loss function**
- What: one number the training tries to make small; here a weighted sum of four terms.
- Why it matters: the balance between the terms decides how much the answer follows the data and how much it follows the physics.

**Data loss L_data**
- What: the average squared mismatch between the network's deflection and the 40 measurements, divided by the noise variance σ².
- Why it matters: because it is scaled by σ², it is a χ² per sensor, so a good fit gives about 1, not 0. Below 1 means the network is fitting noise.

**PDE loss L_PDE**
- What: the average squared beam-equation residual (E I w″)″ − q, divided by the load size.
- Why it matters: it is the only route through which E is identified, and it also keeps w smooth.

**BC loss L_BC**
- What: the squared deflection and moment at the two supports, which should both be zero.
- Why it matters: it pins the ends of the beam.

**Smoothness prior L_reg, "H1 prior"**
- What: a penalty on the slope of E (mean of E′²); "H1" is the mathematical name for this kind of penalty.
- Why it matters: it stops noise turning into wiggles in E, but it also flattens sharp damage. That is why it is switched off in Step 3.

**Loss weights λ**
- What: multipliers for each loss term (data 1, PDE 1000, BC 1000, prior 0.01).
- Why it matters: λ_PDE = 1000 means the physics is enforced to about 3 %. That slack is the cause of the 0 % noise bias on slide 15.

**Soft vs hard constraint**
- What: a soft constraint is a penalty that may be slightly violated; a hard constraint is satisfied exactly.
- Why it matters: the PDE is soft in this work. Making it hard is the top item of future work.

### Training

**Optimiser**
- What: the algorithm that adjusts the network weights step by step to reduce the loss.
- Why it matters: the two optimisers below are used one after the other.

**Adam**
- What: a gradient-based optimiser that adapts its step size for each parameter.
- Why it matters: it is robust from a random start. It runs 5000 steps with learning rate 0.002 decaying to 0.0001.

**L-BFGS**
- What: a quasi-Newton optimiser that also uses curvature information of the loss, so it converges faster near a minimum.
- Why it matters: it is the final polish (up to 1500 iterations), and most of the accuracy is gained there.

**Learning rate**
- What: the size of each optimiser step.
- Why it matters: too large is unstable and too small is slow, so it decays during Adam.

**Warm-up**
- What: the first 1000 Adam steps, which fit only the deflection to the data and BCs, with the physics off.
- Why it matters: if the PDE acted on a still-random w, it would distort E, and training could get stuck.

**Start-value scan (Step 3)**
- What: a quick grid search over damage position, severity and width before training.
- Why it matters: it gives the parametric model a sensible starting point.

**Settle stage (Step 3)**
- What: 1000 steps that fit w to the physics while the damage parameters are frozen.
- Why it matters: without it, in the pilot runs the damages drifted onto the supports, where the PDE cannot see them.

**Seed, noise seed**
- What: the number that fixes the random draw (of noise, or of network initial weights).
- Why it matters: Step 3 used 3 noise seeds per setting, to show how much results change from one noise draw to another. Steps 1–2 used one.

### Measurements and errors

**Noise level**
- What: the standard deviation of the random error added to each sensor, as a percentage of the maximum deflection.
- Why it matters: 0.3–1 % is realistic. It is the main factor that limits accuracy.

**σ (sigma) and the σ floor**
- What: σ is the noise standard deviation. At 0 % noise the data term instead uses a floor σ = 0.1 % of the maximum deflection.
- Why it matters: without the floor, the data term would divide by zero.

**χ² (chi-square)**
- What: the sum over sensors of (misfit / σ)²; with 40 sensors, an honest fit at the noise level gives about 40.
- Why it matters: it is used to judge fits on slide 15 and inside BIC.

**Relative L2 error**
- What: the size of the error curve divided by the size of the true curve, over the whole beam, as a percentage.
- Why it matters: it is the main accuracy number for w and E in Step 1.

**Interior error**
- What: the same error measured only where |M| ≥ 10 % of its maximum, i.e. away from the supports.
- Why it matters: it separates the method's error from the region where the physics gives almost no information.

**Overfitting**
- What: fitting the noise instead of the signal.
- Why it matters: it shows as a data term below 1 (0.736 on slide 8), and the fitted noise leaks into E.

**Bias vs variance (spread)**
- What: bias is being consistently wrong in one direction; variance is scattering between repeats.
- Why it matters: the parametric PINN is biased (too shallow and too wide) but stable; LSQ is unbiased on average but scatters.

### Detection and comparison methods

**Detection threshold**
- What: any region where the identified d exceeds 5 % counts as a detected damage.
- Why it matters: the rule is fixed in advance and applied identically to every method.

**Hit, miss, false alarm**
- What: a detection within 0.1 L of a true damage is a hit; a true damage without one is a miss; a detection with no true damage nearby is a false alarm.
- Why it matters: these are the basic reliability counts (slide 14).

**Background artefact**
- What: the largest identified |d| away from any true damage.
- Why it matters: it shows whether a method produces spurious damage, even below the detection threshold.

**Finite-difference curvature (the baseline)**
- What: the classical method: smooth the data with a spline, estimate w″ from neighbouring points, then E = M / w″.
- Why it matters: it is the standard non-ML comparison. It fails badly near the supports, where w″ → 0 and the division blows up.

**Smoothing spline**
- What: a smooth piecewise-polynomial curve fitted through noisy points.
- Why it matters: it is the first step of the baseline, used to reduce noise before differentiating.

**Least-squares fit**
- What: choosing model parameters that minimise the sum of squared mismatches with the data.
- Why it matters: it is the standard way to fit a model to measurements.

**Parametric LSQ**
- What: the same Step 3 damage model, fitted directly with the exact beam solution and no neural network (started from many initial guesses, "multi-start").
- Why it matters: it shows what the data alone can support. When LSQ also scatters, the limit is the information in the data, not the PINN.

**Exact-forward check**
- What: taking the E reported by the PINN, computing the deflection it truly produces (integrating w″ = M/E twice), and comparing that with the sensors.
- Why it matters: it shows whether the PINN's w and E agree with each other (slide 15).

### Future work

**Augmented Lagrangian**
- What: an optimisation technique that enforces a constraint progressively, using a penalty plus learned multipliers, until it holds almost exactly.
- Why it matters: it is a planned way to make the PDE (nearly) hard.

**Inclinometer**
- What: a sensor that measures slope (rotation) instead of deflection.
- Why it matters: slope changes near the supports carry more information about E there, which could fix support damage.

**Composite structure, laminate**
- What: a structure made of layers of different materials (e.g. fibres in resin), each with its own stiffness.
- Why it matters: this is the target application and future work. The present results are for a 1-D beam only.

---

## 2. Graph explanations

### Slide 2: problem schematic (diagram)
- **Axes:** none; this is a drawing of the setup.
- **What each element is:**
  - grey bar: the beam
  - triangles: pin and roller supports
  - arrows: the known load
  - purple patch: a local damaged zone
  - blue dots: the 40 deflection sensors
- **What it shows:** the inverse problem in one picture. Known load and 40 noisy deflections go in; E(x) comes out.
- **Meaning:** it frames everything that follows.
- **Committee question:** "Why only deflection sensors?"
  - **Answer:** "Deflection is the most common and cheapest measurement, and it is the hardest case for identification because E enters only through its second derivative. Adding slope sensors is in my future work."

### Slide 4: architecture diagram and loss equations
- **Axes:** none.
- **Elements:**
  - x feeds two networks: w-network and E-network.
  - Autograd forms w″, M = EIw″ and M″.
  - These feed the four loss terms: data, PDE, BC, prior on E.
  - On the right, the formulas for each term.
- **What it shows:** how data and physics are combined in one loss.
- **Meaning:** E gets its information only through the PDE term, which explains later results.
- **Committee question:** "Why two separate networks instead of one with two outputs?"
  - **Answer:** "E is expected to be smoother than w, so a smaller E-network acts as an implicit regulariser. The exponential output guarantees E > 0. In Step 3, the E-network is replaced by the parametric model, which is easy to do with separate networks."

### Slide 6: Step 1 deflection fit vs exact solution
- **Left panel:**
  - x-axis: position x/L; y-axis: deflection w (nondimensional).
  - Lines: black dashed = exact solution; blue = PINN deflection; grey dots = the 40 noisy sensors at 1 % noise.
- **Right panel:**
  - x-axis: x/L; y-axis: (PINN − exact) × 1000.
  - Lines, darkest to lightest: noise 0.01 % (solid), 0.3 % (dashed), 1 % (dotted).
- **What it shows:**
  - Relative L2 error of w: 0.0077 % at 0.01 % noise, 0.19 % at 0.3 %, 0.49 % at 1 %.
  - At 1 % noise the largest deviation is near the left support.
  - The 0.3 % and 1 % error curves wave around zero, i.e. the network shape follows the noise slightly.
- **Meaning:** good. The deflection is reproduced to well under 1 %. But a small error in w becomes a large error in E, because E depends on w″.
- **Committee question:** "Where is the FEA validation?"
  - **Answer:** "I used a manufactured analytical solution instead of FEA. It is exact, so there is no discretisation error in the reference, and every error I report belongs to the PINN. For Steps 2–3 the reference deflection is integrated numerically on 200 001 points, which the tests verify."

### Slide 7: Step 1 identified stiffness E(x) vs true
- **Axes:** x-axis: x/L; y-axis: E/E₀.
- **Lines:**
  - black dashed: true E(x), a linear grading with a bump and a dip
  - dark blue solid: PINN at 0.01 % noise; mid-blue dashed: 0.3 %; light blue dotted: 1 %
  - grey bands: where |M| < 10 % of its maximum (E weakly identifiable)
  - table: errors per noise level
- **What it shows:**
  - At 0.01 % noise the shape is right (the bump, the dip and the high point near the right end are all there), with a small upward offset. Error 4.8 % (whole beam), 4.3 % (interior), max |ΔE| 0.16.
  - At 0.3 % noise: 6.6 % / 5.1 % / 0.28.
  - At 1 % noise: 13.6 % / 13.0 % / 0.56. The curve loses the bump and drifts well above the truth at the left support, where the largest error (0.56) is.
- **Meaning:** good with a known limit. The method recovers E's shape, the error grows with noise as expected, and the largest errors sit at the supports, where the physics carries no information.
- **Committee question:** "Why is the error so large at x = 0 at 1 % noise?"
  - **Answer:** "At a pinned support the bending moment is zero, so E multiplies a curvature that is also near zero. The deflection barely depends on E there. Any value of E fits the data, so the prior and the noise decide it. That is a property of the beam, not of the network; the curvature baseline has the same problem, worse."

### Slide 8: Step 1 loss convergence, each term (1 % noise)
- **Axes:** x-axis: optimiser step (0 to about 7700); y-axis: weighted value of the term, log scale.
- **Panels:** data term, PDE term, BC term, smoothness prior. Dotted vertical lines mark the start of Adam (step 1000), L-BFGS (step 6000) and the end.
- **What it shows:**
  - **Data:** starts at 5020 (random network), drops to about 1 within the warm-up, and ends at 0.736.
  - **PDE:** logged but not trained during warm-up, so it stays in the hundreds. When it is switched on at step 1000 it is 314; it falls to about 0.025 by the end of Adam and to 0.00061 after L-BFGS.
  - **BC:** jumps when the PDE is switched on (the network has to rearrange), then falls to 0.0251.
  - **Smoothness prior:** rises from about 0.0002 to about 0.02. E starts as a flat line (zero slope) and gains shape during training, so this rise is expected.
- **Meaning:** good. Training converges and every term settles. The data term ending below 1 is a mild sign of overfitting: the fit absorbs some noise, which leaks into E. The log also shows the E error rising from 29.4 % to 37.2 % when the PDE is first switched on, before L-BFGS brings it down to 13.6 %.
- **Committee question:** "Why does the data term not go to zero?"
  - **Answer:** "Because it is divided by the noise variance, the correct value at a good fit is about 1 per sensor. Zero would mean the network reproduces the noise exactly. 0.736 means it fits slightly more than the signal."

### Slide 9: Step 1 choosing the smoothness weight λ_reg (1 % noise)
- **Left panel:**
  - x-axis: x/L; y-axis: E/E₀.
  - Lines: black dashed = true E; blue lines = identified E for λ_reg = 0.001 (dotted), 0.01 (solid), 0.03 (dashed), 0.1 (dash-dot).
- **Right panel:**
  - x-axis: λ_reg on a log scale; y-axis: relative L2 error of E (%).
  - Lines: blue = whole beam; pink = interior.
- **What it shows:**
  - Whole-beam errors: 22.4 % at 0.001, 13.6 % at 0.01, 14.0 % at 0.03, 15.2 % at 0.1.
  - With too little smoothing, E shoots up at both ends (above 2 at the left support).
  - With too much, it becomes nearly straight and loses the peak near x = 0.87.
- **Meaning:** a classic bias–variance trade-off, with the best value at 0.01. This value, tuned for a *smooth* E, later flattens sharp damage in Step 2. That limitation motivated Step 3.
- **Committee question:** "Is 0.01 really optimal, or just one noise draw?"
  - **Answer:** "It is from one noise draw, so differences of 0.4 points (13.6 vs 14.0 %) are not significant. The clear message is the shape of the curve: too little smoothing is much worse, and the plateau between 0.01 and 0.1 is flat."

### Slide 10: Steps 2–3 test cases
- **Axes:** x-axis: x/L; y-axis: true damage d(x).
- **Panels:** the seven test cases:
  - healthy (no damage)
  - mid10, mid30, mid50: one Gaussian damage at mid-span, 10 / 30 / 50 %
  - support30: 30 % at x = 0.1
  - two: 30 % at 0.3 and 20 % at 0.7
  - step30: 30 % smoothed step, Step 3 only
  - Grey bands: support zones within 0.1 L of a pin.
- **What it shows:** the cases cover:
  - false alarms (healthy)
  - severity range (mid10/30/50)
  - the hardest location (support30)
  - separating two damages (two)
  - a wrong-shape test (step30)
- **Meaning:** the cases were fixed in advance, and the detection rule is the same for every method.
- **Committee question:** "Why a Gaussian damage shape?"
  - **Answer:** "It is smooth and has a clear location, depth and width, so errors in each can be measured. Real damage need not be Gaussian, which is why I added the step case. The parametric PINN behaved about the same on it."

### Slide 11: Step 2 damage profiles, PINN vs curvature baseline
- **Axes:** x-axis: x/L; y-axis: damage d(x). Rows: mid30, two, support30. Columns: noise 0 %, 0.3 %, 1 %.
- **Lines:**
  - black dashed: true damage
  - green: Step 2 PINN
  - vermillion squares: baseline at the sensor positions; triangles at the frame edge mean the baseline is off the scale
  - dotted horizontal: the 5 % threshold
- **What it shows:**
  - **Mid-span:** for mid30 and mid50, PINN location error is 0.002–0.037 L at every noise level, but the peak is only 30–67 % of the true depth and much wider than 0.071 L.
  - **Two damages:** separated at 0 % and 0.3 % noise, but not cleanly at 1 %.
  - **Support damage:** neither method localises it. The PINN piles the damage up at x = 0 (0 % noise), and the baseline goes off scale near the supports, up to |d| = 139 in the worst Step 2 run.
- **Meaning:** good for detecting and locating damage of 30 % or more away from the supports. Bad for depth and width. The 10 % damage (not shown) was missed by both methods at every noise level.
- **Committee question:** "Why is the identified damage so much wider and shallower?"
  - **Answer:** "The deflection responds to the *total* missing stiffness over a region, roughly severity times width. A narrow deep dip and a wide shallow one give nearly the same 40 readings. The smoothness prior tuned in Step 1 also prefers the wide shallow version. That is what Step 3 attacks."

### Slide 12: Step 3 parametric damage model, profiles over 3 noise seeds
- **Axes:** x-axis: x/L; y-axis: d(x). Rows: mid30, two, step30. Columns: noise 0 %, 0.3 %, 1 %.
- **Lines:**
  - black dashed: true damage
  - blue: parametric PINN, one line per seed
  - orange dash-dot: parametric LSQ, one line per seed (peaks above 0.6 are cut off)
  - green: Step 2 PINN, seed 0 only
- **What it shows:**
  - **Parametric PINN:** the three blue lines lie close together, so it is stable, but still shallower and wider than the truth.
  - **LSQ at 0 %:** exact (30 % severity, 0.071 L width on mid30).
  - **LSQ at 0.3–1 %:** the seeds scatter from very narrow and deep spikes to wide and shallow humps.
  - **Two damages, 0 %:** the PINN's fitted centres are within 0.012 L of 0.3 and 0.7 in every seed. Its humps are wide and overlap above 5 %, so the profile rule counts one detection.
- **Meaning:**
  - The parametric PINN trades unbiasedness for stability.
  - LSQ's scatter proves that the data, not the PINN, limit width and depth at realistic noise.
  - The detection rule undercounts overlapping damages.
- **Committee question:** "If LSQ is exact at 0 % noise, why use a PINN at all?"
  - **Answer:** "LSQ is exact here only because this beam is statically determinate, so the exact solution is a cheap integral, and because the damage shape matches its model. With real noise it is unstable (severity from 52 % to 236 % of the truth across seeds). The PINN needs no forward solver, which matters for structures where no closed-form solution exists, such as plates and composites. Its weakness, the soft PDE, can be fixed."

### Slide 13: Step 3 severity and width vs truth, all methods
- **Axes:** x-axis: noise level (0 %, 0.3 %, 1 %). y-axis, log scale:
  - top row: identified severity / true severity
  - bottom row: identified width / true width
  - Columns: mid30, mid50, step30.
  - Dashed line at 1 = perfect.
- **Markers:**
  - green diamond: Step 2 PINN (seed 0 only, no bar)
  - vermillion square: baseline
  - orange triangle: LSQ
  - blue circle: parametric PINN
  - The marker is the mean over seeds where the damage was detected; the bar spans min to max; "2/3" means detected in 2 of 3 seeds.
- **What it shows:**
  - **Parametric PINN, 0.3–1 % noise:** mean severity 53–81 % of the truth.
  - **Step 2 PINN, same noise:** 30–55 %.
  - **Widths:** both PINNs are still too wide at every noise level. Over all three noise levels, the parametric PINN gives 1.1–4.8× the true width (single seeds) and the Step 2 PINN 1.35–6.1×.
  - **LSQ:** severity is centred near 1, but single seeds range from 52 % to 236 %. Its width bars span about 0.24× to 5×.
  - **At 0 % noise:** LSQ is at 1 for the Gaussian cases; on the non-Gaussian step it gives 1.19 severity and 0.8 width (a good fit with the wrong shape).
- **Meaning:**
  - The parametric model is a real improvement in severity at realistic noise, with less spread than LSQ.
  - Bias remains in every case.
  - No method gets both depth and width right at ≥ 0.3 % noise.
- **Committee question:** "Why plot ratios on a log scale?"
  - **Answer:** "A factor of 2 too high and a factor of 2 too low are equally wrong. On a log axis they are the same distance from 1, so over- and under-estimates can be compared fairly."

### Slide 14: robustness to noise, false alarms and artefacts
- **Left panel:**
  - x-axis: noise level; y-axis: false alarms per run.
  - Bars: vermillion = baseline, green = Step 2 PINN, orange = LSQ, blue = parametric PINN.
  - Labels: alarms / runs.
- **Right panel:**
  - x-axis: noise level; y-axis: worst |d̂| away from any true damage, in the worst run, on a log scale.
- **What it shows:**
  - **False alarms (left):**

    | Method | 0 % | 0.3 % | 1 % | Total |
    |---|---|---|---|---|
    | Baseline | 18/21 | 21/21 | 26/21 | 65 in 63 runs |
    | Step 2 PINN | 3/7 | 3/7 | 3/7 | 9 in 21 runs |
    | LSQ | 0/21 | 2/21 | 7/21 | 9 in 63 runs |
    | Parametric PINN | 1/21 | 2/21 | 4/21 | 7 in 63 runs |

  - **Worst artefacts (right):**
    - baseline: 1.40, 9.23 and 139 (growing with noise)
    - parametric PINN: 0.27, 0.25 and 0.26 (flat)
    - Step 2 PINN: 0.47, 0.74 and 0.24
    - LSQ: 0.023, 0.27 and 0.46
- **Meaning:** very good for the PINNs. They never blow up, because the PDE, the smooth network and E > 0 keep them bounded. The baseline divides by a curvature that goes to zero at the supports, so its artefacts explode with noise.
- **Committee question:** "Isn't the baseline being treated unfairly?"
  - **Answer:** "It gets the same data, the same known load, the same known E₀, and a smoothing spline matched to the true noise level, and it is judged by the same detection rule. Its weakness at the supports is built into the method (E = M / w″ with w″ → 0). A stronger baseline, e.g. comparison against a measured healthy state, is listed as future work."

### Slide 15: Step 3, why the PINN stays biased at 0 % noise
- **Axes:** x-axis: case (mid30, mid50, step30, two), three seeds each, at 0 % noise. y-axis: χ² over the 40 sensors, log scale, with σ = 0.1 % floor.
- **Markers:**
  - blue dot: χ² of the PINN's own w-network
  - purple diamond: χ² of the exact deflection of the E the PINN reports
  - The line between them is the gap for that run.
  - Labels give seed and K.
  - Dashed line: χ² = 40, one σ per sensor.
- **What it shows:** per run, network → exact:

  | Case | Seed 0 | Seed 1 | Seed 2 |
  |---|---|---|---|
  | mid30 | 14.9 → 15.9 (K = 2) | 8.7 → 234 | 12.4 → 126 |
  | mid50 | 21.4 → 252 | 14.0 → 289 | 10.0 → 78 |
  | step30 | 9.7 → 187 | 7.4 → 145 | 22.6 → 448 (K = 2) |
  | two | 7.9 → 10.0 | 8.2 → 29 | 8.5 → 65 |

  - In 10 of 12 runs the exact deflection fits 3.5–27× worse than the network.
  - The two exceptions are mid30 seed 0 (ratio 1.1) and two-damage seed 0 (ratio 1.3).
  - The exact-model LSQ reaches χ² ≤ 0.11 on the same data.
- **Meaning:**
  - In most runs, the network bends w to fit the data while reporting an E that cannot produce that w. The soft PDE (weight 1000, about 3 % tolerance) allows this.
  - So at 0 % noise the method's own constraint, not the data, is the main limit. This points directly to the hard-PDE future work.
  - In the 2 exceptions the bias has another cause: at the 0.1 % floor, a slightly wider and shallower damage is still consistent with the data.
- **Committee question:** "How do you know the exact deflection you computed is right?"
  - **Answer:** "The same integration routine reproduces the stored true deflection of each case to better than 10⁻⁵. For K = 1 it reproduces the values in my Step 3 analysis exactly (826, 252 and 488 for mid30, mid50 and two, seed 0). LSQ, which uses the same exact solution, reaches χ² ≤ 0.11, so the routine can fit the data almost perfectly when E is right."

---

## 3. Three questions to expect about the work as a whole

**"Why is this relevant to composite structures if everything is a 1-D isotropic beam?"**
- Answer: "The beam is the simplest case with an exact answer, so the method's limits can be measured cleanly. The two limits I found carry over directly to composites, plates and real measurements: information near supports and the soft physics constraint. The next steps are a composite beam and then laminated plates with layer-wise stiffness."

**"Why synthetic data, not experiments?"**
- Answer: "With synthetic data the true stiffness is known exactly, so every error is measurable. Experiments come after the method's limits are understood. The noise levels (0.3–1 %) were chosen to be realistic."

**"What is your single most important finding?"**
- Answer: "With 40 deflection sensors at realistic noise, the damage location is identified reliably, but its width and depth are not separately identifiable. Even an exact-model fit scatters. Better accuracy needs more information (more or different sensors, a second load case), not a better network. At zero noise, the PINN's own soft physics constraint is the next limit."
