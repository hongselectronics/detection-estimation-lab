"""Sequential Monte Carlo additions, checked against exact answers on models where those exist."""
import itertools

import numpy as np
import pytest
from scipy.stats import norm

from delab import kalman as kal, models, nonlinear as nl, particles as pt, signals as sig

RNG = 528
A, Qs, Rs = 0.9, 0.5, 0.1                       # scalar model with a precise sensor
F, H, Q, R = np.array([[A]]), np.array([[1.0]]), np.array([[Qs]]), np.array([[Rs]])
P0 = np.array([[Qs / (1 - A**2)]])               # stationary variance
f, h = (lambda x: A * x), (lambda x: x)
prior = lambda M, rng: rng.standard_normal((M, 1)) * np.sqrt(P0[0, 0])


@pytest.fixture(scope="module")
def data():
    x, y = kal.simulate(F, H, Q, R, [0.3], 40, rng=RNG)
    return x, y, kal.kf(y, F, H, Q, R, [0.0], P0)


def test_importance_sampling_reaches_a_rare_event():
    logp = lambda x: norm.logpdf(x[:, 0])
    x, w, log_z = pt.importance_sample(logp, lambda M, r: 4 + r.standard_normal((M, 1)), lambda x: norm.logpdf(x[:, 0], 4), 200_000, RNG)
    assert np.isclose(np.exp(log_z) * (w @ (x[:, 0] > 4)), sig.qfunc(4.0), rtol=0.03)
    x, w, log_z = pt.importance_sample(lambda x: -0.5 * x[:, 0] ** 2, lambda M, r: 2 * r.standard_normal((M, 1)),
                                       lambda x: norm.logpdf(x[:, 0], 0, 2), 200_000, RNG)
    assert np.isclose(log_z, 0.5 * np.log(2 * np.pi), atol=0.01) and np.isclose(w @ x[:, 0] ** 2, 1.0, atol=0.02)
    assert np.isclose(pt.ess(np.full(50, 0.02)), 50) and np.isclose(pt.ess(np.r_[1.0, np.zeros(9)]), 1)


@pytest.mark.parametrize("scheme", ["multinomial", "stratified", "systematic", "residual"])
def test_resampling_is_unbiased(scheme):
    rng = np.random.default_rng(RNG)
    w = rng.dirichlet(np.ones(30))
    counts = np.array([np.bincount(pt.resample(w, rng, scheme), minlength=30) for _ in range(4000)])
    assert np.all(counts.sum(1) == 30)
    assert np.allclose(counts.mean(0), 30 * w, atol=0.08)
    if scheme != "multinomial":                                           # the others stay close to M w on every draw
        dev = np.abs(counts - 30 * w)
        assert np.all(counts >= np.floor(30 * w)) if scheme == "residual" else np.all(dev < (1 if scheme == "systematic" else 2))
        multi = np.array([np.bincount(pt.resample(w, rng, "multinomial"), minlength=30) for _ in range(4000)])
        assert counts.var(0).sum() < 0.7 * multi.var(0).sum()


def test_kde():
    rng = np.random.default_rng(RNG)
    x = np.r_[rng.normal(-3, 0.5, 3000), rng.normal(3, 0.5, 3000)]
    w = np.full(6000, 1 / 6000)
    grid = np.linspace(-8, 8, 801)
    for bw in (None, 0.15):
        assert np.isclose(np.sum(pt.kde(x, w, grid, bw)) * 0.02, 1, atol=1e-3)
    truth = 0.5 * (norm.pdf(grid, -3, 0.5) + norm.pdf(grid, 3, 0.5))
    assert np.max(np.abs(pt.kde(x, w, grid, 0.15) - truth)) < 0.05
    assert np.max(np.abs(pt.kde(x, w, grid) - truth)) > 0.1                # the default rule oversmooths two modes


def own_prior(x_prev, y, k, rng):
    """The dynamics written as a user-supplied proposal: must reproduce the bootstrap filter."""
    z = rng.standard_normal(x_prev.shape)
    return A * x_prev + np.sqrt(Qs) * z, -0.5 * z[:, 0] ** 2 - 0.5 * np.log(2 * np.pi * Qs)


@pytest.mark.parametrize("proposal", ["prior", "linearized", own_prior, "fixed"])
def test_every_importance_density_converges_to_the_kalman_filter(data, proposal):
    x, y, ref = data
    q = pt.fixed_proposal([0.0], P0) if proposal == "fixed" else proposal
    t = pt.sir(y, f, h, Q, R, prior, M=20_000, proposal=q, rng=RNG)
    tol = 0.02 if proposal == "linearized" else 0.05
    assert np.sqrt(np.mean((t.x - ref.x) ** 2)) < tol
    assert np.isclose(np.mean(t.P[10:]), np.mean(ref.P[10:]), rtol=0.1)
    assert abs(t.loglik - ref.loglik) < (0.1 if proposal == "linearized" else 1.0)


def test_optimal_proposal_wastes_far_fewer_particles(data):
    _, y, _ = data
    e = {p: pt.sir(y, f, h, Q, R, prior, M=2000, proposal=p, ess_min=1.0, rng=RNG).extra["ess"][1:].mean() for p in ("prior", "linearized")}
    assert e["linearized"] > 1.5 * e["prior"]


def test_sis_without_resampling_degenerates(data):
    _, y, _ = data
    t = pt.sir(y, f, h, Q, R, prior, M=2000, ess_min=0.0, rng=RNG)
    assert t.extra["ess"][-1] < 20 < t.extra["ess"][0]


@pytest.mark.parametrize("lookahead,proposal", [("predictive", "prior"), ("predictive", "linearized")])
def test_auxiliary_filter(data, lookahead, proposal):
    _, y, ref = data
    t = pt.auxiliary_pf(y, f, h, Q, R, prior, M=20_000, lookahead=lookahead, proposal=proposal, rng=RNG)
    assert np.sqrt(np.mean((t.x - ref.x) ** 2)) < 0.02 and abs(t.loglik - ref.loglik) < 0.2
    if proposal == "linearized":                                          # fully adapted: every weight is equal
        assert np.allclose(t.extra["ess"][1:], 20_000)


def test_auxiliary_filter_original_recipe_with_small_process_noise():
    Qq = np.array([[0.01]])
    Pq = Qq / (1 - A**2)
    start = lambda M, rng: rng.standard_normal((M, 1)) * np.sqrt(Pq[0, 0])
    _, y = kal.simulate(F, H, Qq, R, [0.1], 60, rng=RNG)
    ref = kal.kf(y, F, H, Qq, R, [0.0], Pq)
    t = pt.auxiliary_pf(y, f, h, Qq, R, start, M=20_000, rng=RNG)
    assert np.sqrt(np.mean((t.x - ref.x) ** 2)) < 0.01 and abs(t.loglik - ref.loglik) < 0.2


def test_missing_measurements(data):
    _, y, _ = data
    y = y.copy()
    y[[7, 8, 20]] = np.nan
    ref = kal.kf(y, F, H, Q, R, [0.0], P0)
    for t in (pt.sir(y, f, h, Q, R, prior, M=20_000, rng=RNG), pt.auxiliary_pf(y, f, h, Q, R, prior, M=20_000, lookahead="predictive", rng=RNG)):
        assert np.sqrt(np.mean((t.x - ref.x) ** 2)) < 0.05 and abs(t.loglik - ref.loglik) < 1.0
    for t in (nl.ekf(y, f, h, Q, R, [0.0], P0), nl.ukf(y, f, h, Q, R, [0.0], P0)):
        assert np.allclose(t.x, ref.x) and np.allclose(t.P, ref.P)


def test_viterbi_against_brute_force():
    rng = np.random.default_rng(RNG)
    T, M = 5, 4
    y = rng.standard_normal((T, 1))
    clouds = [(rng.standard_normal((M, 1)) * 2, None) for _ in range(T)]
    logprior = lambda x: norm.logpdf(x[:, 0], 0, 2)

    def score(path):
        xs = np.array([clouds[k][0][i, 0] for k, i in enumerate(path)])
        return (norm.logpdf(xs[0], 0, 2) - 0.5 * np.sum((xs[1:] - A * xs[:-1]) ** 2) / Qs - 0.5 * np.sum((y[:, 0] - xs) ** 2) / Rs)

    best = max(itertools.product(range(M), repeat=T), key=score)
    path, _ = pt.particle_map(clouds, y, f, h, Q, R, logprior)
    assert np.allclose(path[:, 0], [clouds[k][0][i, 0] for k, i in enumerate(best)])


def test_particle_map_matches_smoother_on_gaussian_model(data):
    """For a linear Gaussian model the MAP sequence is the smoothed mean."""
    _, y, ref = data
    t = pt.sir(y, f, h, Q, R, prior, M=600, rng=RNG, keep=True)
    path, _ = pt.particle_map(t.extra["clouds"], y, f, h, Q, R, lambda x: norm.logpdf(x[:, 0], 0, np.sqrt(P0[0, 0])))
    s = kal.rts(ref, F)
    assert np.sqrt(np.mean((path - s.x) ** 2)) < 0.25 * np.sqrt(np.mean(s.P))


@pytest.mark.parametrize("sqrt", ["chol", "sym"])
def test_sigma_points_carry_the_first_two_moments(sqrt):
    x, P = np.array([1.0, -2.0, 0.5]), np.array([[2.0, 0.6, 0.1], [0.6, 1.0, -0.3], [0.1, -0.3, 0.5]])
    X, w = nl.sigma_points(x, P, 1.0, sqrt)
    assert np.allclose(w @ X, x) and np.allclose((X - x).T @ (w[:, None] * (X - x)), P)
    X, wm, wc = nl.scaled_sigma_points(x, P, 0.1, 2.0, 0.0, sqrt)
    assert np.allclose(wm @ X, x) and np.allclose((X - x).T @ (wc[:, None] * (X - x)), P) and np.isclose(wm.sum(), 1)
    G = np.array([[1.0, 2, 0], [0, -1, 3]])
    for kw in (dict(sqrt=sqrt), dict(sqrt=sqrt, alpha=0.5)):
        m, C = nl.unscented_transform(lambda z: z @ G.T, x, P, **kw)
        assert np.allclose(m, G @ x) and np.allclose(C, G @ P @ G.T)


def test_linearized_proposal_on_a_nonlinear_sensor():
    rng = np.random.default_rng(RNG)
    Fm, Qm = models.constant_velocity(1.0, 3.0, dims=2)
    hm, res = models.range_bearing()
    Rm = np.diag([0.5**2, 0.002**2])
    x = np.zeros((30, 4))
    x[0] = [100, 2, 50, 1]
    for k in range(1, 30):
        x[k] = Fm @ x[k - 1] + np.linalg.cholesky(Qm) @ rng.standard_normal(4)
    y = hm(x) + rng.standard_normal((30, 2)) * np.sqrt(np.diag(Rm))
    P0m = np.diag([4.0, 1, 4, 1])
    start = lambda M, r: x[0] + r.standard_normal((M, 4)) * np.sqrt(np.diag(P0m))
    kw = dict(M=1000, residual=res, ess_min=1.0, rng=RNG)
    a = pt.sir(y, lambda z: z @ Fm.T, hm, Qm, Rm, start, **kw)
    b = pt.sir(y, lambda z: z @ Fm.T, hm, Qm, Rm, start, proposal="linearized", **kw)
    assert b.extra["ess"][1:].mean() > 3 * a.extra["ess"][1:].mean()
    err = lambda t: np.sqrt(np.mean((t.x - x)[5:, [0, 2]] ** 2))
    assert err(b) < err(a) and err(b) < 0.5
