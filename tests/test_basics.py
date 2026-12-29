"""The first-steps functions, and the measurement handling added to the Kalman filter with them."""
import numpy as np
import pytest
from scipy.stats import norm

from delab import basics as bs, control, kalman as kal, models

RNG = 4


def test_gh_filter_equals_steady_state_kalman():
    """With Kalman's own steady-state gains the two filters are the same filter."""
    q, r = 0.05, 9.0
    F, Q = models.constant_velocity(1.0, q)
    H, R = np.array([[1.0, 0]]), np.array([[r]])
    _, z = kal.simulate(F, H, Q, R, [0, 1.0], 400, rng=RNG)
    g, h = bs.gh_from_noise(q, r)
    x, dx, _ = bs.gh_filter(z[:, 0], 0.0, 1.0, g, h)
    ref = kal.kf(z, F, H, Q, R, [0.0, 1.0], kal.steady_state(F, H, Q, R)[1])
    assert np.allclose(x[-100:], ref.x[-100:, 0], atol=1e-6) and np.allclose(dx[-100:], ref.x[-100:, 1], atol=1e-6)
    assert 0 < h < g < 1


def test_gh_filter_tracks_a_ramp_without_lag():
    z = 3.0 * np.arange(200) + 10
    x, dx, _ = bs.gh_filter(z, 0.0, 0.0, 0.3, 0.05)
    assert abs(x[-1] - z[-1]) < 1e-6 and abs(dx[-1] - 3.0) < 1e-6


def test_discrete_bayes_steps():
    b = np.array([0.1, 0.2, 0.3, 0.4])
    assert np.allclose(bs.bayes_update(b, [1, 1, 3, 1]), np.array([0.1, 0.2, 0.9, 0.4]) / 1.6)
    assert np.allclose(bs.bayes_predict(b, 1), [0.4, 0.1, 0.2, 0.3])                       # a loop: the end wraps round
    assert np.allclose(bs.bayes_predict(b, 1, wrap=False), np.array([0, 0.1, 0.2, 0.3]) / 0.6)
    blurred = bs.bayes_predict(b, 0, (0.25, 0.5, 0.25))
    assert np.isclose(blurred.sum(), 1) and np.isclose(blurred[1], 0.25 * 0.1 + 0.5 * 0.2 + 0.25 * 0.3)
    assert np.allclose(bs.bayes_predict(b, -1, wrap=False), np.array([0.2, 0.3, 0.4, 0]) / 0.9)


def test_gaussian_rules_match_the_histogram_filter():
    """On a fine grid the discrete Bayes filter and the two Gaussian formulas must agree."""
    grid = np.linspace(-30, 50, 8001)
    step = grid[1] - grid[0]
    prior = norm.pdf(grid, 4.0, 3.0) * step
    post = bs.bayes_update(prior, norm.pdf(9.0, grid, 2.0))
    m, v = bs.gaussian_multiply(4.0, 9.0, 9.0, 4.0)
    assert np.isclose(post @ grid, m, atol=1e-6) and np.isclose(post @ (grid - m) ** 2, v, atol=1e-6)
    kernel = norm.pdf(np.arange(-1500, 1501) * step, 0, 1.5) * step
    pred = bs.bayes_predict(post, int(round(7.0 / step)), kernel, wrap=False)
    m2, v2 = bs.gaussian_add(m, v, 7.0, 1.5**2)
    assert np.isclose(pred @ grid, m2, atol=1e-3) and np.isclose(pred @ (grid - m2) ** 2, v2, atol=1e-3)


def test_kalman_1d_equals_the_general_filter():
    rng = np.random.default_rng(RNG)
    z = np.cumsum(2.0 + 0.5 * rng.standard_normal(60)) + 3 * rng.standard_normal(60)
    z[[10, 11]] = np.nan
    a = bs.kalman_1d(z, 0.0, 100.0, 0.25, 9.0, u=2.0)
    b = kal.kf(z, [[1.0]], [[1.0]], [[0.25]], [[9.0]], [0.0], [[100.0]], B=[[1.0]], u=np.full(60, 2.0))
    assert np.allclose(a["x"], b.x[:, 0]) and np.allclose(a["P"], b.P[:, 0, 0]) and np.allclose(a["prior_P"], b.P_pred[:, 0, 0])
    assert a["K"][10] == 0 and np.all(np.diff(a["P"][20:]) <= 1e-12)


def test_covariance_ellipse():
    P = np.array([[4.0, 1.5], [1.5, 1.0]])
    e = bs.covariance_ellipse([1.0, 2.0], P, nsig=2.0) - [1.0, 2.0]
    assert np.allclose(np.einsum("ki,ij,kj->k", e, np.linalg.inv(P), e), 4.0)


@pytest.mark.parametrize("order", [0, 1, 2])
def test_kinematic_models(order):
    dt, q = 0.4, 1.7
    F, Q, H = models.kinematic(order, dt, q)
    A = np.diag(np.ones(order), 1)
    Qc = np.zeros((order + 1, order + 1))
    Qc[-1, -1] = q
    Fv, Qv = control.discretize_noise(A, Qc, dt)                       # Van Loan's method as an independent route
    assert np.allclose(F, Fv) and np.allclose(Q, Qv) and np.allclose(H, np.eye(order + 1)[:1])
    Fp, Qp, _ = models.kinematic(order, dt, q, noise="piecewise")
    g = np.linalg.matrix_power(F, 1)[:, -1] * 0 + [dt ** (order + 1 - i) / np.prod(np.arange(1, order + 2 - i)) for i in range(order + 1)]
    assert np.allclose(Qp, q * np.outer(g, g)) and np.linalg.matrix_rank(Qp) == 1
    F2, Q2, H2 = models.kinematic(order, dt, q, dims=2)
    assert F2.shape == (2 * order + 2,) * 2 and np.allclose(H2 @ H2.T, np.eye(2))
    if order == 1:
        assert np.allclose(Q, models.constant_velocity(dt, q)[1])


def test_gate_rejects_outliers_and_keeps_the_rest():
    F, Q, H = models.kinematic(1, 1.0, 0.01)
    R = np.array([[4.0]])
    x, y = kal.simulate(F, H, Q, R, [0, 1.0], 300, rng=RNG)
    bad = np.arange(20, 300, 23)
    y[bad] += 80.0
    start = ([0.0, 1.0], np.diag([25.0, 1.0]))
    plain, gated = kal.kf(y, F, H, Q, R, *start), kal.kf(y, F, H, Q, R, *start, gate=0.999)
    assert set(np.flatnonzero(gated.extra["rejected"])) == set(bad)
    rms = lambda t: np.sqrt(np.mean((t.x[10:, 0] - x[10:, 0]) ** 2))
    assert rms(gated) < 0.4 * rms(plain)
    y2 = y.copy()
    y2[bad] = np.nan                                                   # a rejected sample is treated exactly like a missing one
    assert np.allclose(gated.x, kal.kf(y2, F, H, Q, R, *start).x)


def test_partial_measurements_fuse_sensors_of_different_rates():
    """Two sensors, the second reporting every fifth step: same answer as processing them one at a time."""
    F, Q, _ = models.kinematic(1, 1.0, 0.05)
    H, R = np.array([[1.0, 0], [1.0, 0]]), np.diag([25.0, 1.0])
    x, y = kal.simulate(F, H, Q, R, [0, 0.5], 80, rng=RNG)
    y[np.arange(80) % 5 != 0, 1] = np.nan
    start = (np.array([0.0, 0.5]), np.diag([100.0, 4.0]))
    t = kal.kf(y, F, H, Q, R, *start)
    xk, Pk = start                                                     # reference: scalar updates written out by hand
    for k in range(80):
        if k:
            xk, Pk = F @ xk, F @ Pk @ F.T + Q
        for j in range(2):
            if np.isfinite(y[k, j]):
                h = H[j]
                g = Pk @ h / (h @ Pk @ h + R[j, j])
                xk, Pk = xk + g * (y[k, j] - h @ xk), Pk - np.outer(g, h @ Pk)
    assert np.allclose(t.x[-1], xk) and np.allclose(t.P[-1], Pk)
    both, one = t.nis[np.arange(80) % 5 == 0], t.nis[np.arange(80) % 5 != 0]
    assert np.isfinite(t.nis).all() and both.mean() > one.mean()        # two degrees of freedom against one
    only_gps = kal.kf(y[:, :1], F, H[:1], Q, R[:1, :1], *start)
    assert np.trace(t.P[-1]) < np.trace(only_gps.P[-1])
