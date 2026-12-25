"""Each test checks the code against theory or against an independent route to the same answer."""
import numpy as np
import pytest
from scipy.stats import chi2, norm

from delab import control, detection as det, estimation as est, kalman as kal
from delab import models, nonlinear as nl, robust as rob, signals as sig

RNG = 12345


# ---------------------------------------------------------------- signals
def test_ar_autocorr_matches_psd_and_samples():
    a = [-0.9, 0.5]
    r = sig.ar_autocorr(a, 1.0, 60)
    f = np.linspace(-0.5, 0.5, 4001)
    psd = sig.ar_psd(a, 1.0, f)
    assert np.isclose(np.trapezoid(psd, f) if hasattr(np, "trapezoid") else np.trapz(psd, f), r[0], rtol=1e-4)
    x = sig.ar_process(a, 200_000, rng=RNG)
    assert np.allclose(sig.autocorr(x, 5), r[:5], atol=0.03)


def test_ar1_autocorr_closed_form():
    r = sig.ar_autocorr([-0.8], 2.0, 6)
    assert np.allclose(r, 2 / (1 - 0.64) * 0.8 ** np.arange(6))


def test_correlated_noise_covariance():
    C = np.array([[2, 0.7], [0.7, 1]])
    x = sig.correlated(C, 200_000, RNG)
    assert np.allclose(np.cov(x.T), C, atol=0.03)


# ---------------------------------------------------------------- estimation
def test_sinusoid_crlb_matches_numeric_fim():
    N, th, v = 200, np.array([1.3, 0.12, 0.4]), 0.5
    n = np.arange(N)
    C = est.crlb_signal(lambda t: t[0] * np.cos(2 * np.pi * t[1] * n + t[2]), th, v)
    b = est.crlb_sinusoid(th[0], v, N)
    assert np.allclose(np.diag(C), [b["A"], b["f"], b["phi"]], rtol=0.03)


def test_sinusoid_mle_attains_crlb():
    N, v, n = 64, 0.1, np.arange(64)
    rng = np.random.default_rng(RNG)
    s = np.cos(2 * np.pi * 0.1234 * n + 0.7)
    th = np.array([est.mle_sinusoid(s + sig.white(N, v, rng)) for _ in range(600)])
    b = est.crlb_sinusoid(1.0, v, N)
    assert np.isclose(th[:, 1].var(), b["f"], rtol=0.2)
    assert np.isclose(th[:, 0].var(), b["A"], rtol=0.2)
    assert np.allclose(th.mean(0), [1, 0.1234, 0.7], atol=0.02)


def test_fim_variance_parameter():
    # x ~ N(0, s I): Fisher information for s is N / (2 s^2)
    N, s = 7, 1.7
    J = est.fim_gaussian(np.zeros((N, 1)), s * np.eye(N), [np.eye(N)])
    assert np.isclose(J[0, 0], N / (2 * s**2))


def test_blue_equals_weighted_ls_and_beats_ols():
    rng = np.random.default_rng(RNG)
    H = np.column_stack([np.ones(30), np.arange(30)])
    C = sig.cov_toeplitz(sig.ar_autocorr([-0.9], 1, 30))
    x = H @ [1, 0.2] + sig.correlated(C, 1, rng)[0]
    th, cov = est.blue(x, H, C)
    assert np.allclose(th, est.least_squares(x, H, np.linalg.inv(C))[0])
    P = np.linalg.pinv(H)
    assert np.all(np.diag(P @ C @ P.T) >= np.diag(cov))


def test_rls_equals_batch():
    rng = np.random.default_rng(RNG)
    H = rng.standard_normal((50, 3))
    x = H @ [1, -2, 0.5] + 0.1 * rng.standard_normal(50)
    r = est.RLS(np.zeros(3), 1e9 * np.eye(3))
    for xi, h in zip(x, H):
        r.update(xi, h)
    assert np.allclose(r.theta, est.least_squares(x, H)[0], atol=1e-6)


def test_constrained_ls():
    rng = np.random.default_rng(RNG)
    H, x = rng.standard_normal((20, 3)), rng.standard_normal(20)
    th = est.constrained_ls(x, H, np.array([[1.0, 1, 1]]), np.array([2.0]))
    assert np.isclose(th.sum(), 2)
    # projected gradient vanishes at the optimum
    g = H.T @ (x - H @ th)
    assert np.allclose(g - g.mean(), 0, atol=1e-10)


def test_gauss_newton_recovers_exponential():
    n = np.arange(60)
    f = lambda t: t[0] * np.exp(-t[1] * n)
    x = f([2, 0.07]) + sig.white(60, 1e-6, RNG)
    assert np.allclose(est.gauss_newton(x, f, [1.0, 0.2]), [2, 0.07], atol=1e-3)


def test_yule_walker():
    a, v = est.yule_walker(sig.ar_process([-1.2, 0.8], 100_000, 2.0, rng=RNG), 2)
    assert np.allclose(a, [-1.2, 0.8], atol=0.02) and np.isclose(v, 2, rtol=0.03)


def test_em_gmm_monotone_and_accurate():
    rng = np.random.default_rng(RNG)
    x = np.r_[rng.normal(-2, 1, 4000), rng.normal(3, 0.5, 2000)]
    g = est.em_gmm(x, 2)
    assert np.all(np.diff(g.loglik) > -1e-6)
    assert np.allclose(np.sort(g.means), [-2, 3], atol=0.08)
    assert np.allclose(g.weights[np.argsort(g.means)], [2 / 3, 1 / 3], atol=0.02)


def test_bayes_linear_flat_prior_is_blue():
    H = np.column_stack([np.ones(10), np.arange(10)])
    x = H @ [1, 2] + sig.white(10, 0.1, RNG)
    m, P = est.bayes_linear(x, H, np.zeros(2), 1e8 * np.eye(2), 0.1 * np.eye(10))
    th, cov = est.blue(x, H, 0.1 * np.eye(10))
    assert np.allclose(m, th, atol=1e-5) and np.allclose(P, cov, atol=1e-5)


def test_wiener_fir_converges_to_steady_state_kalman():
    a, q, r = 0.9, 1.0, 2.0
    _, mmse = est.wiener_fir(sig.ar_autocorr([-a], q, 60), np.r_[r, np.zeros(59)], 60)
    K, P = kal.steady_state([[a]], [[1]], [[q]], [[r]])
    assert np.isclose(mmse, ((1 - K) * P)[0, 0], rtol=1e-6)


# ---------------------------------------------------------------- detection
def test_matched_filter_monte_carlo():
    rng = np.random.default_rng(RNG)
    s = 0.5 * np.sin(np.arange(25))
    pfa, M = 0.05, 100_000
    w = rng.standard_normal((M, 25))
    thr = sig.qinv(pfa) * np.sqrt(s @ s)
    assert np.isclose(np.mean(det.matched_filter(w, s) > thr), pfa, atol=0.003)
    assert np.isclose(np.mean(det.matched_filter(w + s, s) > thr), det.pd_known(det.deflection(s), pfa), atol=0.006)


def test_generalised_matched_filter_moments():
    s, C = np.ones(8), sig.cov_toeplitz(0.8 ** np.arange(8))
    d2 = det.deflection(s, C=C)
    t = det.matched_filter(sig.correlated(C, 100_000, RNG), s, C)
    assert np.isclose(t.var(), d2, rtol=0.02)


def test_energy_detector_monte_carlo():
    x = sig.white((100_000, 20), 2.0, RNG)
    thr, pd = det.energy_detector(2.0, 20, 0.02, var_s=1.5)
    assert np.isclose(np.mean((x**2).sum(1) > thr), 0.02, atol=0.002)
    assert np.isclose(np.mean((x**2 * 1.75).sum(1) > thr), pd, atol=0.006)


def test_estimator_correlator_white_signal_is_energy_detector():
    x = sig.white((5, 10), 1, RNG)
    assert np.allclose(det.estimator_correlator(x, 3 * np.eye(10), 1.0), 0.75 * (x**2).sum(1))


@pytest.mark.parametrize("known", [True, False])
def test_glrt_linear_performance(known):
    N, n = 24, np.arange(24)
    H = np.column_stack([np.cos(0.5 * n), np.sin(0.5 * n)])
    s = H @ [0.6, 0.3]
    w = sig.white((60_000, N), 1.0, RNG)
    thr, pd = det.glrt_linear_perf(0.05, 2, s @ s, None if known else N)
    v = 1.0 if known else None
    assert np.isclose(np.mean(det.glrt_linear(w, H, v) > thr), 0.05, atol=0.004)
    assert np.isclose(np.mean(det.glrt_linear(w + s, H, v) > thr), pd, atol=0.008)


def test_tone_detector_false_alarm_rate():
    rng = np.random.default_rng(RNG)
    fa = np.mean([det.tone_detector(rng.standard_normal(64), 1.0, 0.1)[0] for _ in range(8000)])
    assert np.isclose(fa, 0.1, atol=0.012)


@pytest.mark.parametrize("kind", ["ca", "go", "so", "os"])
def test_cfar_false_alarm_rate_is_constant(kind):
    p = np.random.default_rng(RNG).exponential(size=600_000)
    for scale in (1.0, 50.0):
        d, thr = det.cfar(scale * p, 24, 4, 1e-2, kind)
        assert np.isclose(d[np.isfinite(thr)].mean(), 1e-2, rtol=0.08)


def test_ca_cfar_pd():
    rng = np.random.default_rng(RNG)
    M, n, snr, pfa = 200_000, 16, 20.0, 1e-3
    z = rng.exponential(size=(M, n)).mean(1)
    hit = (1 + snr) * rng.exponential(size=M) > det.cfar_scale("ca", n, pfa) * z
    assert np.isclose(hit.mean(), det.pd_ca_cfar(snr, n, pfa), atol=0.005)


def test_laplace_lrt_beats_mean():
    rng = np.random.default_rng(RNG)
    w = rng.laplace(size=(40_000, 40))
    a, b = det.laplace_statistics(w, 0.4, 1.0), det.laplace_statistics(w + 0.4, 0.4, 1.0)
    pd = {k: np.mean(b[k] > np.quantile(a[k], 0.99)) for k in a}
    assert pd["lrt"] > pd["mean"] + 0.05 and pd["sign"] > pd["mean"]


def test_change_detection():
    rng = np.random.default_rng(RNG)
    x = rng.standard_normal(400)
    x[250:] += 1.5
    n, _, onset = det.cusum(x, 0, 1.5, 1.0, 10.0)
    assert 250 <= n < 275 and abs(onset - 250) <= 5
    assert abs(det.jump_glrt(x, 1.0)[0] - 250) <= 5


def test_bayes_threshold():
    assert np.isclose(det.bayes_threshold(0.5), 1.0) and np.isclose(det.bayes_threshold(0.8), 4.0)


# ---------------------------------------------------------------- Kalman family
@pytest.fixture(scope="module")
def cv():
    F, Q = models.constant_velocity(1.0, 0.1, dims=2)
    H = np.array([[1, 0, 0, 0], [0, 0, 1.0, 0]])
    R = np.array([[4, 1.0], [1.0, 3]])
    x0, P0 = np.array([0, 1, 0, -1.0]), np.diag([9.0, 1, 9, 1])
    rng = np.random.default_rng(RNG)
    x, y = kal.simulate(F, H, Q, R, x0 + np.sqrt(np.diag(P0)) * rng.standard_normal(4), 80, rng=rng)
    return dict(F=F, H=H, Q=Q, R=R, x0=x0, P0=P0, x=x, y=y)


def args(c):
    return c["y"], c["F"], c["H"], c["Q"], c["R"], c["x0"], c["P0"]


@pytest.mark.parametrize("form", [kal.kf_sequential, kal.information_filter, kal.kf_sqrt, kal.kf_ud])
def test_equivalent_forms(cv, form):
    a, b = kal.kf(*args(cv)), form(*args(cv))
    assert np.allclose(a.x, b.x, atol=1e-7) and np.allclose(a.P, b.P, atol=1e-7)


def test_udu():
    A = np.random.default_rng(0).standard_normal((5, 5))
    U, d = kal.udu(A @ A.T)
    assert np.allclose((U * d) @ U.T, A @ A.T) and np.allclose(np.tril(U, -1), 0)


def test_smoother_equals_batch_gaussian_posterior(cv):
    """Condition the full joint Gaussian directly and compare with KF + RTS."""
    T, n = 12, 4
    F, H, Q, R = (cv[k] for k in "FHQR")
    A = np.zeros((T * n, T * n))
    W = np.zeros_like(A)
    m = np.zeros(T * n)
    for k in range(T):
        m[k * n : (k + 1) * n] = np.linalg.matrix_power(F, k) @ cv["x0"]
        W[k * n : (k + 1) * n, k * n : (k + 1) * n] = cv["P0"] if k == 0 else Q
        for j in range(k + 1):
            A[k * n : (k + 1) * n, j * n : (j + 1) * n] = np.linalg.matrix_power(F, k - j)
    m_post, P_post = est.bayes_linear(cv["y"][:T].ravel(), np.kron(np.eye(T), H), m, A @ W @ A.T, np.kron(np.eye(T), R))
    f = kal.kf(cv["y"][:T], F, H, Q, R, cv["x0"], cv["P0"])
    s = kal.rts(f, F)
    assert np.allclose(s.x.ravel(), m_post, atol=1e-7)
    assert np.allclose(s.P[3], P_post[12:16, 12:16], atol=1e-7)
    assert np.allclose(f.x[-1], m_post[-4:], atol=1e-7)


def test_filter_consistency(cv):
    rng = np.random.default_rng(RNG)
    F, H, Q, R, x0, P0 = (cv[k] for k in ("F", "H", "Q", "R", "x0", "P0"))
    N, I = [], []
    for _ in range(200):
        x, y = kal.simulate(F, H, Q, R, x0 + np.sqrt(np.diag(P0)) * rng.standard_normal(4), 30, rng=rng)
        t = kal.kf(y, F, H, Q, R, x0, P0)
        N.append(kal.nees(x, t)), I.append(t.nis)
    for v, dof in ((N, 4), (I, 2)):
        lo, hi = kal.chi2_band(dof, 200, 0.999)
        inside = (np.mean(v, 0) > lo) & (np.mean(v, 0) < hi)
        assert inside.mean() > 0.95


def test_steady_state_gain(cv):
    K, P = kal.steady_state(cv["F"], cv["H"], cv["Q"], cv["R"])
    t = kal.kf(*args(cv))
    assert np.allclose(t.K[-1], K, atol=1e-6) and np.allclose(t.P_pred[-1], P, atol=1e-5)


def test_missing_measurement_only_predicts(cv):
    y = cv["y"].copy()
    y[10] = np.nan
    t = kal.kf(y, *args(cv)[1:])
    assert np.allclose(t.x[10], cv["F"] @ t.x[9])


def test_em_noise_improves_likelihood():
    F, H = np.array([[0.95]]), np.array([[1.0]])
    _, y = kal.simulate(F, H, [[0.5]], [[2.0]], [0], 3000, rng=RNG)
    Q, R, ll = kal.em_noise(y, F, H, [0], [[1]], [[5.0]], [[0.3]], iters=150)
    assert np.all(np.diff(ll) > -1e-6)
    assert np.isclose(Q[0, 0], 0.5, rtol=0.25) and np.isclose(R[0, 0], 2.0, rtol=0.1)


def test_imm_single_model_and_identification(cv):
    m = (cv["F"], cv["H"], cv["Q"], cv["R"])
    a = kal.imm(cv["y"], [m, m], [[0.9, 0.1], [0.1, 0.9]], cv["x0"], cv["P0"])
    assert np.allclose(a.x, kal.kf(*args(cv)).x)
    b = kal.imm(cv["y"], [m, (cv["F"], cv["H"], 100 * cv["Q"], cv["R"])], np.eye(2), cv["x0"], cv["P0"])
    assert b.extra["mu"][-1, 0] > 0.99


# ---------------------------------------------------------------- robust filters
def test_hinf_theta_zero_is_kalman(cv):
    a, b = kal.kf(*args(cv)), rob.hinf(*args(cv), theta=0.0)
    assert np.allclose(a.x, b.x, atol=1e-8) and np.allclose(a.P, b.P, atol=1e-8)
    with pytest.raises(ValueError):
        rob.hinf(*args(cv), theta=10.0)


def test_ufir_forms_agree_and_are_unbiased(cv):
    a, b = rob.ufir(cv["y"], cv["F"], cv["H"], 12), rob.ufir_batch(cv["y"], cv["F"], cv["H"], 12)
    assert np.allclose(a.x[11:], b.x[11:], atol=1e-7)
    x, y = kal.simulate(cv["F"], cv["H"], 0 * cv["Q"], 0 * cv["R"], [5, 1, 2, 3], 30)
    assert np.allclose(rob.ufir(y, cv["F"], cv["H"], 12).x[1:], x[1:], atol=1e-7)


def test_ml_fir_equals_kalman_without_prior(cv):
    N = 15
    a = rob.ml_fir(cv["y"], cv["F"], cv["H"], cv["Q"], cv["R"], N)
    k = 50
    b = kal.information_filter(cv["y"][k - N + 1 : k + 1], cv["F"], cv["H"], cv["Q"], cv["R"])
    assert np.allclose(a.x[k], b.x[-1], atol=1e-6) and np.allclose(a.P[k], b.P[-1], atol=1e-6)


def test_svsf_error_stays_bounded():
    F = np.array([[1, 0.1], [-0.3, 0.9]])
    x, y = kal.simulate(F, np.eye(2), 1e-4 * np.eye(2), 1e-2 * np.eye(2), [1, 0], 200, rng=RNG)
    t = rob.svsf(y, lambda z: 0.9 * F @ z, np.eye(2), [5, 5], psi=[0.5, 0.5])
    assert np.sqrt(np.mean((t.x[20:] - x[20:]) ** 2)) < 0.12


# ---------------------------------------------------------------- nonlinear filters
def test_nonlinear_filters_reduce_to_kalman(cv):
    f, h = (lambda z: z @ cv["F"].T), (lambda z: z @ cv["H"].T)
    ref = kal.kf(*args(cv))
    a = (cv["y"], f, h, cv["Q"], cv["R"], cv["x0"], cv["P0"])
    for t in (nl.ekf(*a), nl.ekf(*a, iters=3), nl.ukf(*a), nl.ckf(*a)):
        assert np.allclose(t.x, ref.x, atol=1e-5) and np.allclose(t.P, ref.P, atol=1e-5)
    pf = nl.particle_filter(*a, M=20_000, rng=RNG)
    assert np.sqrt(np.mean((pf.x - ref.x) ** 2)) < 0.15


def test_unscented_transform_polar():
    """The sigma-point mean of polar-to-Cartesian must beat first-order linearisation."""
    m, P = np.array([1.0, np.pi / 2]), np.diag([0.02**2, 0.26**2])
    g = lambda z: np.stack([z[..., 0] * np.cos(z[..., 1]), z[..., 0] * np.sin(z[..., 1])], -1)
    um, _ = nl.unscented_transform(g, m, P)
    truth = np.exp(-(0.26**2) / 2)  # exact E[r sin(theta)]
    assert abs(um[1] - truth) < 0.05 * abs(1 - truth)


def test_particle_filter_tracks_grid_truth_on_bimodal_model():
    f, h = models.growth_model()
    rng = np.random.default_rng(RNG)
    x = [0.1]
    for k in range(1, 40):
        x.append(f(x[-1], k) + np.sqrt(10) * rng.standard_normal())
    x = np.array(x)
    y = x**2 / 20 + rng.standard_normal(40)
    grid = np.linspace(-40, 40, 801)
    _, mean = nl.point_mass_filter(y, f, h, 10.0, 1.0, grid, norm.pdf(grid, 0, np.sqrt(5)), timed=True)
    pf = nl.particle_filter(y, f, h, [[10.0]], [[1.0]], [0], [[5.0]], M=5000, timed=True, rng=RNG)
    e = nl.ekf(y, f, h, [[10.0]], [[1.0]], [0], [[5.0]], timed=True)
    rms = lambda a: np.sqrt(np.mean((a - mean) ** 2))
    assert rms(pf.x[:, 0]) < 0.6 < rms(e.x[:, 0])


def test_pcrlb_equals_kalman_covariance_for_linear_model(cv):
    f, h = (lambda z: z @ cv["F"].T), (lambda z: z @ cv["H"].T)
    s = lambda M, rng: cv["x0"] + rng.standard_normal((M, 4)) * np.sqrt(np.diag(cv["P0"]))
    B = nl.pcrlb(f, h, cv["Q"], cv["R"], s, cv["P0"], 10, runs=3, rng=0)
    assert np.allclose(B, kal.kf(*args(cv)).P[:10], atol=1e-4)


# ---------------------------------------------------------------- control
def test_discretisation():
    A = np.array([[0, 1.0], [0, 0]])
    F, Qd = control.discretize_noise(A, np.diag([0, 0.3]), 0.5)
    F2, Q2 = models.constant_velocity(0.5, 0.3)
    assert np.allclose(F, F2) and np.allclose(Qd, Q2)
    assert np.allclose(control.c2d(A, [[0], [1]], 0.5)[1], [[0.125], [0.5]])


def test_lqr_and_observer_duality():
    F, G = control.c2d([[0, 1], [2, 0]], [[0], [1]], 0.05)
    K, _ = control.dlqr(F, G, np.eye(2), [[1]])
    assert np.max(np.abs(np.linalg.eigvals(F - G @ K))) < 1
    K, _ = control.dlqr(F, G, np.eye(2), [[1]], alpha=1.2)
    assert np.max(np.abs(np.linalg.eigvals(F - G @ K))) < 1 / 1.2
    H = np.array([[1.0, 0]])
    L = control.place_observer(F, H, [0.5, 0.6])
    assert np.allclose(np.sort(np.linalg.eigvals(F - L @ H).real), [0.5, 0.6])


def test_disturbance_observer_removes_offset():
    F, G = control.c2d([[0, 1], [0, -1]], [[0], [1]], 0.05)
    H = np.array([[1.0, 0]])
    K, _ = control.dlqr(F, G, np.diag([20, 1]), [[1]])
    a = control.simulate_loop(F, G, H, K, control.place_observer(F, H, [0.6, 0.65]), 1.0, 400, dist=0.8)
    Fa, _, Ha = control.augment_disturbance(F, G, H)
    b = control.simulate_loop(F, G, H, K, control.place_observer(Fa, Ha, [0.6, 0.65, 0.7]), 1.0, 400, dist=0.8,
                              use_disturbance=True)
    assert abs(a["y"][-1] - 1) > 0.05
    assert abs(b["y"][-1] - 1) < 1e-6 and np.isclose(b["d_hat"][-1], 0.8)


def test_coordinated_turn_keeps_speed():
    x = np.array([0, 3, 0, 4.0])
    for _ in range(50):
        x = models.coordinated_turn(0.1) @ x
    assert np.isclose(np.hypot(x[1], x[3]), 5)
