"""Ready-made models used by the tutorials, examples and tests."""
import numpy as np

from .nonlinear import wrap


def constant_velocity(dt=1.0, q=1.0, dims=1):
    """(F, Q) for position/velocity motion driven by white acceleration of intensity ``q``.

    The state is ordered [p1, v1, p2, v2, ...].
    """
    F = np.array([[1, dt], [0, 1.0]])
    Q = q * np.array([[dt**3 / 3, dt**2 / 2], [dt**2 / 2, dt]])
    I = np.eye(dims)
    return np.kron(I, F), np.kron(I, Q)


def coordinated_turn(omega, dt=1.0):
    """F for a constant-rate turn (rad/s) on the state [px, vx, py, vy]."""
    if abs(omega) < 1e-9:
        return constant_velocity(dt, dims=2)[0]
    s, c = np.sin(omega * dt), np.cos(omega * dt)
    return np.array([[1, s / omega, 0, -(1 - c) / omega], [0, c, 0, -s],
                     [0, (1 - c) / omega, 1, s / omega], [0, s, 0, c]])


def range_bearing(sensor=(0.0, 0.0)):
    """(h, residual) measuring range and bearing of a [px, vx, py, vy] state."""
    sx, sy = sensor

    def h(x):
        dx, dy = x[..., 0] - sx, x[..., 2] - sy
        return np.stack([np.hypot(dx, dy), np.arctan2(dy, dx)], axis=-1)

    def residual(a, b):
        d = np.asarray(a) - np.asarray(b)
        return np.stack([d[..., 0], wrap(d[..., 1])], axis=-1)

    return h, residual


def growth_model():
    """(f, h) of the univariate nonstationary growth model, a standard bimodal benchmark.

    Use Q = 10, R = 1 and ``timed=True``. Squaring in h hides the sign of the state.
    """
    def f(x, k):
        return x / 2 + 25 * x / (1 + x**2) + 8 * np.cos(1.2 * k)

    def h(x):
        return x**2 / 20

    return f, h


def pendulum(dt=0.01, g=9.81, length=1.0, damping=0.1):
    """f for a damped pendulum [angle, rate], stepped with semi-implicit Euler."""
    def f(x):
        a, w = x[..., 0], x[..., 1]
        w2 = w + dt * (-(g / length) * np.sin(a) - damping * w)
        return np.stack([a + dt * w2, w2], axis=-1)

    return f
