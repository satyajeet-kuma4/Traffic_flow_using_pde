"""
Physics-informed neural network (PINN) solver for the LWR traffic PDE, in PyTorch.

    k_t + c(k) k_x = 0,   c(k) = V_MAX (1 - 2k / K_MAX),   x in [0, 1] km, t in [0, 0.5] min

The network learns k(x, t) without seeing any solution values. Its loss is the squared PDE
residual at random (x, t) points, with derivatives from automatic differentiation.

The network predicts the normalised density rho = k / K_MAX (values in [0, 0.5]), which keeps
numbers near 1 and makes training better behaved. The PDE in rho is

    rho_t + V_MAX (1 - 2 rho) rho_x = 0

Initial and boundary conditions are built into the output, so they hold exactly:

    rho(x, t) = rho0(x) + (t / T) * (x / X_C) * NN(x, t)

  * at t = 0 the correction vanishes, so rho = rho0(x) = LAM x / K_MAX   (initial ramp)
  * at x = 0 both terms vanish, so rho = 0                            (empty road upstream)

Output: results/pinn_pytorch.npz with k(x, t) on the shared evaluation grid.
"""
import os
import time
import numpy as np
import torch
import torch.nn as nn

import config as cfg

# Training hyper-parameters (identical in pinn_tensorflow.py)
HIDDEN = 64
LAYERS = 4
N_COLLOCATION = 4096
STEPS = 10000
LR = 1e-3
LR_DECAY = 0.1 ** (1 / STEPS)   # learning rate decays 10x over training

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class TrafficPINN(nn.Module):
    def __init__(self):
        super().__init__()
        layers, width_in = [], 2
        for _ in range(LAYERS):
            layers += [nn.Linear(width_in, HIDDEN), nn.Tanh()]
            width_in = HIDDEN
        layers.append(nn.Linear(width_in, 1))
        self.net = nn.Sequential(*layers)
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x, t):
        """Returns rho = k / K_MAX."""
        xi = x / cfg.X_C
        tau = t / cfg.T_END
        features = torch.cat([2 * xi - 1, 2 * tau - 1], dim=1)  # inputs scaled to [-1, 1]
        rho0 = cfg.LAM * x / cfg.K_MAX
        return rho0 + tau * xi * self.net(features)


def pde_residual(model, x, t):
    """r = rho_t + V_MAX (1 - 2 rho) rho_x."""
    x.requires_grad_(True)
    t.requires_grad_(True)
    rho = model(x, t)
    rho_t, rho_x = torch.autograd.grad(rho, (t, x), torch.ones_like(rho), create_graph=True)
    return rho_t + cfg.V_MAX * (1 - 2 * rho) * rho_x


def train(model):
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=LR_DECAY)
    history = []
    start = time.time()
    for step in range(1, STEPS + 1):
        # fresh random collocation points every step
        x = torch.rand(N_COLLOCATION, 1, device=device) * cfg.X_C
        t = torch.rand(N_COLLOCATION, 1, device=device) * cfg.T_END
        loss = pde_residual(model, x, t).pow(2).mean()

        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()

        history.append(loss.item())
        if step % 1000 == 0 or step == 1:
            print(f"step {step:6d}  PDE loss {loss.item():.3e}  ({time.time() - start:.0f}s)")
    return np.array(history), time.time() - start


def predict_k(model, x, t):
    X, T = np.meshgrid(x, t)  # shape (NT, NX)
    xs = torch.tensor(X.reshape(-1, 1), dtype=torch.float32, device=device)
    ts = torch.tensor(T.reshape(-1, 1), dtype=torch.float32, device=device)
    with torch.no_grad():
        rho = model(xs, ts).cpu().numpy().reshape(X.shape)
    return rho * cfg.K_MAX


def main():
    torch.manual_seed(cfg.SEED)
    os.makedirs(cfg.RESULTS_DIR, exist_ok=True)
    print(f"PyTorch {torch.__version__} on {device}")

    model = TrafficPINN().to(device)
    history, seconds = train(model)

    x, t = cfg.eval_grid()
    k = predict_k(model, x, t)
    np.savez(os.path.join(cfg.RESULTS_DIR, "pinn_pytorch.npz"),
             x=x, t=t, k=k, loss=history, train_seconds=seconds)
    torch.save(model.state_dict(), os.path.join(cfg.RESULTS_DIR, "pinn_pytorch.pt"))
    print(f"Saved {cfg.RESULTS_DIR}/pinn_pytorch.npz  (training {seconds:.0f}s)")


if __name__ == "__main__":
    main()
