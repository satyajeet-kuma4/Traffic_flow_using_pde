"""
Verification: compare each neural solver against the exact method-of-characteristics solution.

Metrics over the whole space-time grid (x in [0, 1] km, t in [0, 0.5] min):
  * relative L2 error   ||k_nn - k_exact|| / ||k_exact||
  * max absolute error  max |k_nn - k_exact|   (veh/km)
  * final-time error    relative L2 at t = 0.5 min, where the ramp is steepest
  * flow error          max |q(k_nn) - q(k_exact)|  (veh/min), the quantity a traffic engineer uses

Outputs in results/: metrics.txt, density_heatmaps.png, snapshots.png, training_loss.png
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config as cfg

SOLVERS = {"PyTorch PINN": "pinn_pytorch.npz", "TensorFlow PINN": "pinn_tensorflow.npz"}


def load(name):
    path = os.path.join(cfg.RESULTS_DIR, name)
    return dict(np.load(path)) if os.path.exists(path) else None


def flow(k):
    return cfg.V_MAX * (k - k**2 / cfg.K_MAX)


def main():
    ref = load("analytical.npz")
    if ref is None:
        raise SystemExit("Run analytical_solution.py first.")
    x, t, k_ref = ref["x"], ref["t"], ref["k"]

    preds = {label: d for label, f in SOLVERS.items() if (d := load(f)) is not None}
    if not preds:
        raise SystemExit("Run pinn_pytorch.py and/or pinn_tensorflow.py first.")

    # ---- metrics table
    lines = [f"Reference: exact solution by the method of characteristics, grid {len(x)} x {len(t)}",
             f"V_MAX = {cfg.V_MAX} km/min, K_MAX = {cfg.K_MAX} veh/km, k(x,0) = {cfg.LAM} x", ""]
    header = (f"{'solver':<18}{'rel L2':>10}{'max abs':>10}{'rel L2 @T':>11}"
              f"{'max flow err':>14}{'train s':>9}")
    lines += [header, f"{'':<18}{'':>10}{'(veh/km)':>10}{'':>11}{'(veh/min)':>14}", "-" * len(header)]
    for label, d in preds.items():
        k = d["k"]
        rel = np.linalg.norm(k - k_ref) / np.linalg.norm(k_ref)
        mx = np.abs(k - k_ref).max()
        rel_T = np.linalg.norm(k[-1] - k_ref[-1]) / np.linalg.norm(k_ref[-1])
        q_err = np.abs(flow(k) - flow(k_ref)).max()
        lines.append(f"{label:<18}{rel:>10.2e}{mx:>10.2f}{rel_T:>11.2e}{q_err:>14.3f}"
                     f"{float(d['train_seconds']):>9.0f}")
    report = "\n".join(lines)
    print(report)
    with open(os.path.join(cfg.RESULTS_DIR, "metrics.txt"), "w") as fh:
        fh.write(report + "\n")

    # ---- space-time heatmaps: exact, prediction, |error|
    extent = [0, cfg.X_C, 0, cfg.T_END]
    fig, axes = plt.subplots(len(preds), 3, figsize=(14, 4 * len(preds)), squeeze=False)
    for row, (label, d) in enumerate(preds.items()):
        panels = [(k_ref, "Exact density k (veh/km)", "viridis"),
                  (d["k"], f"{label} density", "viridis"),
                  (np.abs(d["k"] - k_ref), f"{label} |error| (veh/km)", "magma")]
        for ax, (data, title, cmap) in zip(axes[row], panels):
            im = ax.imshow(data, origin="lower", aspect="auto", extent=extent, cmap=cmap)
            ax.plot(cfg.V_MAX * t, t, "w--", lw=0.8)  # edge of the empty-road region, x = V_MAX t
            ax.set(title=title, xlabel="position x (km)", ylabel="time t (min)",
                   xlim=(0, cfg.X_C), ylim=(0, cfg.T_END))
            fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(os.path.join(cfg.RESULTS_DIR, "density_heatmaps.png"), dpi=130)

    # ---- density profiles at selected times
    times = [0.0, cfg.T_END / 3, 2 * cfg.T_END / 3, cfg.T_END]
    fig, axes = plt.subplots(1, len(times), figsize=(16, 4), sharey=True)
    for ax, tq in zip(axes, times):
        i = int(np.argmin(np.abs(t - tq)))
        ax.plot(x, k_ref[i], "k-", lw=2.5, label="Exact (characteristics)")
        for (label, d), style in zip(preds.items(), ["--", ":"]):
            ax.plot(x, d["k"][i], style, lw=2, label=label)
        ax.set(title=f"t = {t[i]:.3f} min", xlabel="position x (km)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("density k (veh/km)")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(cfg.RESULTS_DIR, "snapshots.png"), dpi=130)

    # ---- training curves
    fig, ax = plt.subplots(figsize=(7, 4))
    for label, d in preds.items():
        ax.semilogy(d["loss"], label=label, alpha=0.8)
    ax.set(xlabel="training step", ylabel="mean squared PDE residual", title="PINN training loss")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(cfg.RESULTS_DIR, "training_loss.png"), dpi=130)
    print(f"Plots written to {cfg.RESULTS_DIR}/")


if __name__ == "__main__":
    main()
