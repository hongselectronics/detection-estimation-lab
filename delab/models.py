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


def kinematic(order=1, dt=1.0, q=1.0, noise="continuous", dims=1):
    """(F, Q, H) for motion with a constant position (order 0), velocity (1) or acceleration (2).

    Only position is measured. The state is [p, p', ...] for each dimension in turn.
    noise "continuous": white noise of intensity ``q`` drives the next derivative up all the time
          "piecewise":  that derivative takes a new random value of variance ``q`` each step and holds it
    """
    from math import factorial

    n = order + 1
    F = np.array([[dt ** (j - i) / factorial(j - i) if j >= i else 0.0 for j in range(n)] for i in range(n)])
    if noise == "piecewise":
        g = np.array([dt ** (n - i) / factorial(n - i) for i in range(n)])
        Q = q * np.outer(g, g)
    elif noise == "continuous":
        Q = np.array([[q * dt ** (2 * n - 1 - i - j) / (factorial(order - i) * factorial(order - j) * (2 * n - 1 - i - j))
                       for j in range(n)] for i in range(n)])
    else:
        raise ValueError(f"unknown noise model {noise!r}")
    H = np.zeros((1, n))
    H[0, 0] = 1.0
    I = np.eye(dims)
    return np.kron(I, F), np.kron(I, Q), np.kron(I, H)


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


def balloon_flight(n=120, dt=1.0, rate=5.0, sigma=15.0, wobble=0.0, gust=0.0, burst=None, fall=-15.0, start=1000.0, rng=None):
    """A weather balloon's altitude, its climb rate, and noisy altitude readings (the Start-here example).

    rate    climb rate in m/s
    sigma   standard deviation of the altitude readings, in m
    wobble  how unsteady the climb is: the rate wanders by this many m/s per root second
    gust    independent jitter in each step's climb, in m/s, that does not accumulate in the rate
    burst   step at which the balloon bursts and begins to fall at ``fall`` m/s (None: it never does)
    Returns (altitude, climb rate, readings), each of length ``n``.
    """
    rng = np.random.default_rng(rng)
    v = rate + np.cumsum(wobble * np.sqrt(dt) * rng.standard_normal(n)) + gust * rng.standard_normal(n)
    if burst is not None:
        v[burst:] = fall + (v[burst:] - v[burst])
    alt = start + np.r_[0.0, np.cumsum(v[:-1] * dt)]
    return alt, v, alt + sigma * rng.standard_normal(n)
