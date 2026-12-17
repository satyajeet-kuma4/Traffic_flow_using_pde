"""
Exact reference solution by the method of characteristics (slides 16-19).

PDE:      k_t + c(k) k_x = 0,   c(k) = V_MAX (1 - 2k/K_MAX)
Initial:  k(x, 0) = LAM * x        for 0 <= x <= X_C
Boundary: k(0, t) = 0              (empty road upstream)

Along a characteristic curve dx/dt = c(k), the density k is constant (dk/dt = 0).
So the characteristic starting at x0 is a straight line:

    x = x0 + c(LAM x0) t

Since c is linear in k, this is linear in x0 and can be solved for x0:

    x = x0 + V_MAX (1 - 2 LAM x0 / K_MAX) t
    =>  x0 = (x - V_MAX t) / (1 - 2 V_MAX LAM t / K_MAX)

and the solution is k(x, t) = k(x0, 0) = LAM * x0:

    k(x, t) = LAM (x - V_MAX t) / (1 - 2 V_MAX LAM t / K_MAX)     for V_MAX t <= x <= X_C
    k(x, t) = 0                                                   for x < V_MAX t

The second line comes from characteristics that start on the boundary x = 0 with k = 0
and travel at the free-flow speed V_MAX. With LAM = K_MAX / 2 the formula simplifies to

    k(x, t) = 59.5 (x - 1.45 t) / (1 - 1.45 t)

Running this file checks the formula numerically and saves it on the evaluation grid.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config as cfg


def exact_density(x, t):
    x, t = np.broadcast_arrays(np.asarray(x, float), np.asarray(t, float))
    denom = 1 - 2 * cfg.V_MAX * cfg.LAM * t / cfg.K_MAX
    k = cfg.LAM * (x - cfg.V_MAX * t) / denom
    return np.where(x < cfg.V_MAX * t, 0.0, k)


def check_formula():
    """Confirm the formula satisfies the PDE, the initial condition and the boundary condition."""
    rng = np.random.default_rng(cfg.SEED)
    t = rng.uniform(0.0, cfg.T_END, 2000)
    x = rng.uniform(cfg.V_MAX * t, cfg.X_C)        # points in the ramp region
    h = 1e-6
    k = exact_density(x, t)
    k_t = (exact_density(x, t + h) - exact_density(x, t - h)) / (2 * h)
    k_x = (exact_density(x + h, t) - exact_density(x - h, t)) / (2 * h)
    residual = np.abs(k_t + cfg.wave_speed(k) * k_x).max()

    xs = np.linspace(0, cfg.X_C, 101)
    ic_error = np.abs(exact_density(xs, 0.0) - cfg.initial_density(xs)).max()
    bc_error = np.abs(exact_density(0.0, np.linspace(0, cfg.T_END, 101))).max()
    return residual, ic_error, bc_error


def plot_characteristics(path):
    """Characteristic lines in the (x, t) plane: density is constant along each line."""
    fig, ax = plt.subplots(figsize=(7, 5))
    t = np.linspace(0, cfg.T_BREAK, 50)
    for x0 in np.linspace(0, cfg.X_C, 11):
        k0 = cfg.initial_density(x0)
        ax.plot(x0 + cfg.wave_speed(k0) * t, t, "b-", lw=1)
        ax.annotate(f"{k0:.0f}", (x0, 0), textcoords="offset points", xytext=(2, 4), fontsize=8)
    for t0 in np.linspace(0, cfg.T_BREAK, 8)[1:]:   # from the boundary x = 0, k = 0
        tt = np.linspace(t0, cfg.T_BREAK, 20)
        ax.plot(cfg.V_MAX * (tt - t0), tt, "g--", lw=1)
    ax.axhline(cfg.T_END, color="k", ls=":", label=f"end of simulation t = {cfg.T_END} min")
    ax.axhline(cfg.T_BREAK, color="r", ls="-", label=f"breaking time t* = {cfg.T_BREAK:.2f} min (shock)")
    ax.set(xlim=(0, cfg.X_C * 1.02), ylim=(0, cfg.T_BREAK * 1.05),
           xlabel="position x (km)", ylabel="time t (min)",
           title="Characteristics: blue from initial ramp (labels = k in veh/km),\n"
                 "green from empty-road boundary (k = 0)")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def main():
    os.makedirs(cfg.RESULTS_DIR, exist_ok=True)
    residual, ic_error, bc_error = check_formula()
    print("Exact solution  k(x,t) = LAM (x - V_MAX t) / (1 - 2 V_MAX LAM t / K_MAX)")
    print(f"  V_MAX = {cfg.V_MAX} km/min, K_MAX = {cfg.K_MAX} veh/km, LAM = {cfg.LAM} veh/km^2")
    print(f"  breaking time t* = {cfg.T_BREAK:.3f} min, simulated up to {cfg.T_END} min")
    print(f"  max PDE residual  {residual:.1e}   initial-condition error {ic_error:.1e}"
          f"   boundary error {bc_error:.1e}")

    x, t = cfg.eval_grid()
    X, T = np.meshgrid(x, t)
    k = exact_density(X, T)
    np.savez(os.path.join(cfg.RESULTS_DIR, "analytical.npz"), x=x, t=t, k=k)
    plot_characteristics(os.path.join(cfg.RESULTS_DIR, "characteristics.png"))
    print(f"Saved {cfg.RESULTS_DIR}/analytical.npz and characteristics.png")


if __name__ == "__main__":
    main()
