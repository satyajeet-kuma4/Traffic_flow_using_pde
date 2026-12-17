# Neural PDE Solver for Traffic Flow Simulation

This project extends the presentation *Traffic Flow Modelling Using PDEs*
(`Traffic_PDE_Presentation.pptx`). The presentation builds the LWR traffic model,
fits its parameters to Indian road data, and solves it exactly with the method of
characteristics. This code adds physics-informed neural network (PINN) solvers in
**PyTorch** and **TensorFlow** for the same PDE and validates them against that exact solution.

## Results

| Solver | Relative L2 error | Max error | Max flow error | Training |
|---|---|---|---|---|
| PyTorch PINN (GPU) | 0.70 % | 1.9 veh/km | 2.7 veh/min | 79 s |
| TensorFlow PINN (CPU) | 0.60 % | 1.7 veh/km | 2.5 veh/min | 74 s |

The comparison uses a 201 x 101 grid over x in [0, 1] km and t in [0, 0.5] min.
The largest errors sit at the corner `x = 1.45 t`, where the empty road meets the ramp.

## Running

```
pip install -r requirements.txt
python analytical_solution.py   # exact solution + characteristics plot
python pinn_pytorch.py          # ~1.5 min on GPU
python pinn_tensorflow.py       # ~1.5 min on CPU
python verify.py                # metrics table + plots
```

## Files

| File | Role | Slides |
|---|---|---|
| `config.py` | Fitted parameters, initial and boundary conditions, evaluation grid | 5, 7, 15, 17 |
| `analytical_solution.py` | Exact solution by the method of characteristics (the reference) | 16–19 |
| `pinn_pytorch.py` | Neural solver in PyTorch | new |
| `pinn_tensorflow.py` | Same neural solver in TensorFlow | new |
| `verify.py` | Compares both neural solvers with the exact solution | new |

---

## 1. The model (slides 5–7, 15)

- `k(x, t)` is the traffic density in vehicles per km.
- Conservation of cars on a road section `[a, b]` gives `∂k/∂t + ∂q/∂x = 0`.
- Greenshields speed: `v(k) = v_max (1 − k / k_max)`.
- Flow: `q(k) = k·v(k) = v_max (k − k² / k_max)`.
- Regression on the road data gave `v_max = 1.45 km/min` and `k_max = 119 veh/km`.

Applying the chain rule, `∂q/∂x = q'(k) ∂k/∂x`, gives the nonlinear homogeneous PDE:

    ∂k/∂t + c(k) ∂k/∂x = 0,     c(k) = q'(k) = v_max (1 − 2k / k_max) = 1.45 − 0.02437 k

`c(k)` is the **wave speed**, the speed at which a given density value moves along the road.
It is different from the car speed `v(k)`. For example, at `k = 59.5` the cars move at
0.725 km/min, but the wave speed is 0. Dense traffic sends its waves backward or holds them still.

## 2. The exact solution (slides 16–19)

**Setup (slide 17):** a 1 km road section with a linear density ramp,
`k(x, 0) = λx`. The ramp runs from `k = 0` at `x = 0` up to `k = k_max/2 = 59.5` at `x = 1`,
so `λ = 59.5`. Cars enter at `x = 0` from an empty road, which gives the boundary condition `k(0, t) = 0`.

**Method of characteristics:** along a curve with `dx/dt = c(k)`, the chain rule gives
`dk/dt = k_t + c(k) k_x = 0`. So the density is constant along that curve. Because `k` is
constant, `c(k)` is constant too, and each curve is a straight line:

    x = x0 + c(λ x0)·t = x0 + 1.45 (1 − x0)·t

This is linear in `x0`, so it can be solved for `x0`:

    x0 = (x − 1.45t) / (1 − 1.45t)

The density is carried unchanged from the starting point, so `k(x, t) = λ·x0`:

    k(x, t) = 59.5 (x − 1.45t) / (1 − 1.45t)      for 1.45t ≤ x ≤ 1
    k(x, t) = 0                                  for x < 1.45t

The second line comes from the lines starting on the boundary `x = 0`. They carry `k = 0`
(empty road) at the free-flow speed 1.45 km/min.

**What it means physically** (`results/characteristics.png`): the light traffic at the left
moves fast and the dense traffic at the right moves slowly, so the faster cars catch up and
the ramp steepens. All the lines meet at `x = 1` at the **breaking time**
`t* = 1/1.45 = 0.69 min`, when a **shock wave** forms (slide 5): a sudden jump from empty road
to dense traffic. The formula is only valid before `t*`, so the simulation stops at `t = 0.5 min`.

`analytical_solution.py` also checks the formula numerically. The PDE residual is about 1e-8,
and the initial and boundary conditions are satisfied exactly.

## 3. The neural solver (PINN)

A network takes `(x, t)` and outputs the density. **It is never shown the exact solution.**
It is trained so that the PDE holds:

1. Sample 4096 random `(x, t)` points on the road section and time interval.
2. Use automatic differentiation to get `∂k/∂t` and `∂k/∂x` from the network.
3. Compute the residual `r = k_t + c(k) k_x`. An exact solution gives `r = 0` everywhere.
4. Minimise `mean(r²)` with Adam (10,000 steps, learning rate 1e-3 decaying to 1e-4).

**Normalised output:** the network predicts `ρ = k / k_max`, which lies in [0, 0.5],
instead of `k`, which runs up to 59.5. Networks train better with values near 1.
Inputs are also scaled to [−1, 1].

**Conditions built into the network:**

    ρ(x, t) = ρ0(x) + (t / T)·(x / 1 km)·NN(x, t)

- At `t = 0` the second term is zero, so the initial ramp is matched exactly.
- At `x = 0` both terms are zero, so the empty-road boundary is matched exactly.

Without this, training would need separate loss terms for the initial and boundary
conditions, with weights to tune.

**Network:** 2 inputs → 4 hidden layers × 64 tanh neurons → 1 output, with Xavier initialisation.

**PyTorch vs TensorFlow:** both use the same maths and hyperparameters.

| | PyTorch | TensorFlow |
|---|---|---|
| Derivatives | `torch.autograd.grad(..., create_graph=True)` | `tf.GradientTape(persistent=True)` |
| Training step | Python loop | compiled with `@tf.function` |

## 4. Verification

`verify.py` evaluates both networks on the same grid as the exact solution and reports:

- **relative L2 error** over all space and time, the main accuracy number;
- **max error** in veh/km;
- **error at t = 0.5 min**, when the ramp is steepest and hardest to fit;
- **max flow error** in veh/min, computed through `q(k)`. This is the quantity a traffic engineer cares about.

Plots: `density_heatmaps.png` (exact, predicted, error), `snapshots.png` (density
profiles at 4 times), `training_loss.png`, and `characteristics.png`.

**Where the network struggles:** at the corner `x = 1.45t`. There the slope jumps from 0
to `59.5 / (1 − 1.45t)`, and a smooth tanh network rounds it off. The corner gets sharper
over time, which is why the error is larger at `t = 0.5`. Closer to `t*` the solution
becomes a true shock, which a plain PINN cannot represent.

---

## 5. Corrections to the presentation

The code uses the corrected values below.

| Slide | Presentation | Correct | Reason |
|---|---|---|---|
| 7 | `c = v(p)`, velocity of car | `c(k) = q'(k)`, wave speed | The chain rule on `q(k)` gives `q'(k)`, not `v(k)` |
| 15 | `q = k(1.45 − 0.0084k²)` | `q = k(1.45 − 0.01218k)` | It should be `k`, not `k²`, and `1.45/119 = 0.01218`. The 0.0084 is `1/119` with `v_max` left out |
| 16 | `c(k) = 1.45 − 0.0168k` | `c(k) = 1.45 − 0.02437k` | `2·1.45/119 = 0.02437`, the same missing factor of `v_max` |
| 16, eq. 3 | `∂k/∂t = ∂k/∂x + (dx/dt)∂k/∂x` | `dk/dt = ∂k/∂t + (dx/dt)∂k/∂x` | Typo in the first term |
| 17 | `k_max/2 = 59.95`, `k(x,0) = 59.59x` | `59.5`, `59.5x` | `119/2 = 59.5` |
| 18 | `x = 1.145t` | `x = 1.45t` | Typo |
| 19 | `x0 = (x − 1.45t)/(1 − 0.44284t)` | `x0 = (x − 1.45t)/(1 − 1.45t)` | Even with the slide's own coefficient, the denominator should be `1 − 1.00716t`, which is `1 − 0.0168·59.95·t` |
| 19 | `k(x,t) = x0` | `k(x,t) = λ·x0` | `k` equals the initial density `λx0`, not `x0` |
| 19 | (no range given) | valid for `1.45t ≤ x ≤ 1`, `t < 0.69 min`; `k = 0` for `x < 1.45t` | Domain of the formula and the shock time |

Regression on the road data (slides 10–14) is not part of this code because the dataset is not
in the repository. Only the fitted `v_max` and `k_max` are used.
