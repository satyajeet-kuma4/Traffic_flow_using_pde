"""
Shared problem setup, taken from the presentation "Traffic Flow Modelling Using PDEs".

LWR model with the Greenshields speed-density relation:

    v(k) = V_MAX * (1 - k / K_MAX)                      speed (km/min)
    q(k) = k * v(k) = V_MAX * (k - k^2 / K_MAX)         flow (veh/min)

Conservation of vehicles gives the nonlinear homogeneous PDE

    dk/dt + c(k) * dk/dx = 0,      c(k) = dq/dk = V_MAX * (1 - 2k / K_MAX)

with k(x, t) the traffic density (veh/km), x in km, t in minutes.

V_MAX and K_MAX are the values fitted from the Indian road data in the presentation (slide 15).
"""
import numpy as np

# Fitted from the collected road data (slide 15)
V_MAX = 1.45     # free-flow speed, km/min (about 87 km/h)
K_MAX = 119.0    # jam density, veh/km

# Initial condition (slide 17): linear density ramp k(x, 0) = LAM * x on the road section [0, X_C],
# with k(0, 0) = 0 and k(X_C, 0) = K_MAX / 2 (the critical density, where flow is maximum)
X_C = 1.0                    # length of the road section, km
LAM = (K_MAX / 2) / X_C      # = 59.5 veh/km per km

# Boundary condition: cars entering at x = 0 come from an empty road, k(0, t) = 0

# Characteristics starting from the ramp all meet at x = X_C at the breaking time
#   T_BREAK = 1 / (-c'(k) * LAM) = K_MAX / (2 * V_MAX * LAM) = 0.69 min
# after which a shock forms and the smooth formula stops being valid. We simulate before that.
T_BREAK = K_MAX / (2 * V_MAX * LAM)
T_END = 0.5                  # minutes

# Evaluation grid shared by the analytical solution and both neural solvers
NX_EVAL = 201
NT_EVAL = 101

RESULTS_DIR = "results"
SEED = 0


def wave_speed(k):
    """c(k) = dq/dk: speed (km/min) at which a density value travels along the road."""
    return V_MAX * (1 - 2 * k / K_MAX)


def initial_density(x):
    return LAM * x


def eval_grid():
    x = np.linspace(0.0, X_C, NX_EVAL)
    t = np.linspace(0.0, T_END, NT_EVAL)
    return x, t
