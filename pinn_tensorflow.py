"""
Physics-informed neural network (PINN) solver for the LWR traffic PDE, in TensorFlow.

Same method, architecture and hyper-parameters as pinn_pytorch.py. Differences are only
in the framework API:
  * derivatives come from tf.GradientTape instead of torch.autograd.grad
  * the training step is compiled into a graph with @tf.function

Output: results/pinn_tensorflow.npz with k(x, t) on the shared evaluation grid.
"""
import os
import time
import numpy as np
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import tensorflow as tf

import config as cfg

HIDDEN = 64
LAYERS = 4
N_COLLOCATION = 4096
STEPS = 10000
LR = 1e-3
LR_DECAY = 0.1 ** (1 / STEPS)


class TrafficPINN(tf.keras.Model):
    def __init__(self):
        super().__init__()
        init = tf.keras.initializers.GlorotNormal(seed=cfg.SEED)
        self.hidden = [tf.keras.layers.Dense(HIDDEN, activation="tanh", kernel_initializer=init)
                       for _ in range(LAYERS)]
        self.out = tf.keras.layers.Dense(1, kernel_initializer=init)

    def call(self, x, t):
        """Returns rho = k / K_MAX, with rho(x, 0) = rho0(x) and rho(0, t) = 0 built in."""
        xi = x / cfg.X_C
        tau = t / cfg.T_END
        h = tf.concat([2 * xi - 1, 2 * tau - 1], axis=1)
        for layer in self.hidden:
            h = layer(h)
        rho0 = cfg.LAM * x / cfg.K_MAX
        return rho0 + tau * xi * self.out(h)


def pde_residual(model, x, t):
    """r = rho_t + V_MAX (1 - 2 rho) rho_x."""
    with tf.GradientTape(persistent=True) as tape:
        tape.watch([x, t])
        rho = model(x, t)
    rho_x = tape.gradient(rho, x)
    rho_t = tape.gradient(rho, t)
    del tape
    return rho_t + cfg.V_MAX * (1 - 2 * rho) * rho_x


def main():
    tf.random.set_seed(cfg.SEED)
    os.makedirs(cfg.RESULTS_DIR, exist_ok=True)
    print(f"TensorFlow {tf.__version__}, GPUs: {len(tf.config.list_physical_devices('GPU'))}")

    model = TrafficPINN()
    schedule = tf.keras.optimizers.schedules.ExponentialDecay(LR, decay_steps=1, decay_rate=LR_DECAY)
    opt = tf.keras.optimizers.Adam(learning_rate=schedule)

    @tf.function
    def train_step():
        x = tf.random.uniform((N_COLLOCATION, 1)) * cfg.X_C
        t = tf.random.uniform((N_COLLOCATION, 1)) * cfg.T_END
        with tf.GradientTape() as tape:
            loss = tf.reduce_mean(tf.square(pde_residual(model, x, t)))
        grads = tape.gradient(loss, model.trainable_variables)
        opt.apply_gradients(zip(grads, model.trainable_variables))
        return loss

    history = []
    start = time.time()
    for step in range(1, STEPS + 1):
        loss = float(train_step())
        history.append(loss)
        if step % 1000 == 0 or step == 1:
            print(f"step {step:6d}  PDE loss {loss:.3e}  ({time.time() - start:.0f}s)")
    seconds = time.time() - start

    x, t = cfg.eval_grid()
    X, T = np.meshgrid(x, t)
    rho = model(tf.constant(X.reshape(-1, 1), tf.float32),
                tf.constant(T.reshape(-1, 1), tf.float32)).numpy().reshape(X.shape)

    np.savez(os.path.join(cfg.RESULTS_DIR, "pinn_tensorflow.npz"),
             x=x, t=t, k=rho * cfg.K_MAX, loss=np.array(history), train_seconds=seconds)
    model.save_weights(os.path.join(cfg.RESULTS_DIR, "pinn_tensorflow.weights.h5"))
    print(f"Saved {cfg.RESULTS_DIR}/pinn_tensorflow.npz  (training {seconds:.0f}s)")


if __name__ == "__main__":
    main()
