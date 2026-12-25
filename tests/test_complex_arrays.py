"""Complex data, sensor arrays and the v0.2 additions, each checked against theory or simulation."""
import numpy as np
import pytest
from scipy.stats import chi2

from delab import arrays as arr, control, detection as det, estimation as est, kalman as kal, models, signals as sig

RNG = 2027
DEG = np.pi / 180


# ---------------------------------------------------------------- complex estimation
def test_complex_tone_crlb_matches_numeric_fim():
    N, th, v = 50, np.array([1.3, 0.12, 0.4]), 0.5
    n = np.arange(N)
    J = est.jacobian(lambda t: t[0] * np.exp(1j * (2 * np.pi * t[1] * n + t[2])), th)
    C = np.linalg.inv(est.fim_cgaussian(J, v * np.eye(N)))
    b = est.crlb_ctone(th[0], v, N)
    assert np.allclose(np.diag(C), [b["A"], b["f"], b["phi"]], rtol=1e-5)


def test_complex_fim_variance_parameter():
    N, s = 6, 1.7      # x ~ CN(0, s I): information for s is N / s^2
    assert np.isclose(est.fim_cgaussian(np.zeros((N, 1)), s * np.eye(N), [np.eye(N)])[0, 0], N / s**2)


def test_complex_tone_mle_attains_crlb():
    N, v, n = 32, 0.2, np.arange(32)
    rng = np.random.default_rng(RNG)
    th = np.array([est.mle_ctone(1.5 * np.exp(1j * (2 * np.pi * -0.3127 * n + 0.7)) + sig.cwhite(N, v, rng)) for _ in range(800)])
    b = est.crlb_ctone(1.5, v, N)
    assert np.allclose(th.mean(0), [1.5, -0.3127, 0.7], atol=0.01)
    for i, k in enumerate("Af"):
        assert np.isclose(th[:, i].var(), b[k], rtol=0.2)


# ---------------------------------------------------------------- complex detection
def test_complex_matched_filter_known_and_unknown_phase():
    rng = np.random.default_rng(RNG)
    N, M, pfa = 16, 200_000, 0.01
    s = 0.45 * np.exp(2j * np.pi * 0.1 * np.arange(N))
    snr = det.deflection(s)                     # energy over complex noise variance
    w = sig.cwhite((M, N), 1.0, rng)
    t0, t1 = det.matched_filter(w, s), det.matched_filter(w + s, s)
    thr = sig.qinv(pfa) * np.sqrt(snr / 2)      # real part has variance E/2
    assert np.isclose(np.mean(t0.real > thr), pfa, rtol=0.08)
    assert np.isclose(np.mean(t1.real > thr), det.pd_coherent(snr, pfa), atol=0.005)
    g = chi2.isf(pfa, 2) / 2                    # |T|^2 / E is exponential under H0
    assert np.isclose(np.mean(np.abs(t0) ** 2 / snr > g), pfa, rtol=0.08)
    assert np.isclose(np.mean(np.abs(t1) ** 2 / snr > g), det.pd_noncoherent(snr, pfa), atol=0.005)


@pytest.mark.parametrize("sw", [0, 1, 2])
def test_noncoherent_integration(sw):
    rng = np.random.default_rng(RNG)
    n, M, snr, pfa = 8, 200_000, 2.0, 1e-2
    amp = {0: np.ones((M, 1)), 1: np.sqrt(rng.exponential(size=(M, 1))), 2: np.sqrt(rng.exponential(size=(M, n)))}[sw]
    x = np.sqrt(snr) * amp + sig.cwhite((M, n), 1.0, rng)
    hit = 2 * np.sum(np.abs(x) ** 2, axis=1) > chi2.isf(pfa, 2 * n)
    assert np.isclose(hit.mean(), det.pd_noncoherent(snr, pfa, n, sw), atol=0.005)


def test_swerling1_single_pulse_closed_form():
    assert np.allclose(det.pd_noncoherent([0.5, 5, 50], 1e-4, 1, 1), 1e-4 ** (1 / (1 + np.array([0.5, 5, 50]))), atol=2e-4)


@pytest.mark.parametrize("known", [True, False])
def test_complex_glrt(known):
    N, n = 20, np.arange(20)
    H = np.column_stack([np.exp(2j * np.pi * 0.1 * n), np.exp(2j * np.pi * 0.27 * n)])
    s = H @ [0.4 + 0.2j, -0.3j]
    lam = np.vdot(s, s).real
    w = sig.cwhite((60_000, N), 1.0, RNG)
    thr, pd = det.glrt_linear_perf(0.05, 2, lam, None if known else N, complex_data=True)
    v = 1.0 if known else None
    assert np.isclose(np.mean(det.glrt_linear(w, H, v) > thr), 0.05, atol=0.004)
    assert np.isclose(np.mean(det.glrt_linear(w + s, H, v) > thr), pd, atol=0.008)


def test_rao_test_laplace_and_gaussian():
    rng = np.random.default_rng(RNG)
    H = np.column_stack([np.ones(200), np.cos(0.3 * np.arange(200))])
    t = det.rao_linear(rng.laplace(size=(20_000, 200)), H, np.sign, 1.0)
    assert np.isclose(np.mean(t > chi2.isf(0.05, 2)), 0.05, atol=0.006)
    x = rng.standard_normal((5, 200))
    assert np.allclose(det.rao_linear(x, H, lambda w: w / 2.0, 0.5), det.glrt_linear(x, H, 2.0))
    assert np.isclose(det.rao_test([3.0], [[4.0]]), 2.25) and np.isclose(det.wald_test([0.5], [[8.0]]), 2.0)


# ---------------------------------------------------------------- arrays
def test_direction_finders_on_exact_covariance():
    true = np.array([-4.0, 5.0]) * DEG
    R = arr.covariance(true, [1.0, 2.0], 10, var=0.5)
    assert np.allclose(arr.root_music(R, 2), true, atol=1e-8)
    assert np.allclose(arr.esprit(R, 2), true, atol=1e-8)
    grid = np.linspace(-20, 20, 4001) * DEG
    P = arr.music(R, 2, grid)
    peaks = grid[1:-1][(P[1:-1] > P[:-2]) & (P[1:-1] > P[2:])]
    assert np.allclose(np.sort(peaks[np.argsort(P[1:-1][(P[1:-1] > P[:-2]) & (P[1:-1] > P[2:])])[-2:]]), true, atol=0.02 * DEG)
    one = arr.covariance([0.2], [3.0], 8)
    assert np.isclose(grid[np.argmax(arr.bartlett(one, grid))], 0.2, atol=0.01 * DEG)
    assert np.isclose(arr.capon(one, np.array([0.2]))[0], 3 + 1 / 8)      # source power plus noise through the beam


def test_sample_covariance_and_source_count():
    X = arr.snapshots(np.array([-10, 12.0]) * DEG, [2.0, 1.0], 8, 4000, rng=RNG)
    assert np.allclose(arr.scm(X), arr.covariance(np.array([-10, 12.0]) * DEG, [2.0, 1.0], 8), atol=0.35)
    assert arr.n_sources(arr.scm(X[:300]), 300) == 2 and arr.n_sources(arr.scm(X[:300]), 300, "aic") >= 2
    assert arr.n_sources(arr.scm(sig.cwhite((300, 8), 1.0, RNG)), 300) == 0


def test_doa_accuracy_reaches_crlb():
    rng = np.random.default_rng(RNG)
    m, n, snr, th = 8, 50, 1.0, 10 * DEG
    est_ = [arr.root_music(arr.scm(arr.snapshots([th], [snr], m, n, rng=rng)), 1)[0] for _ in range(1500)]
    assert np.isclose(np.mean((np.array(est_) - th) ** 2), arr.crlb_doa(th, snr, m, n), rtol=0.15)


def test_spatial_smoothing_repairs_coherent_sources():
    true = np.array([-8.0, 6.0]) * DEG
    R = arr.covariance(true, [1.0, 1.0], 10, var=0.1, coherent=True)
    assert np.sum(np.linalg.eigvalsh(R) > 0.1 + 1e-9) == 1                # signal part has collapsed to rank one
    assert np.allclose(arr.esprit(arr.spatial_smooth(R, 7), 2), true, atol=1e-7)


def test_mvdr_nulls_the_jammer_and_is_optimal():
    m, jam = 12, 20 * DEG
    Rn = arr.covariance([jam], [1000.0], m)
    w = arr.mvdr_weights(Rn, 0.0)
    assert np.isclose(np.vdot(w, arr.steering(0.0, m)), 1)
    assert arr.pattern(w, np.array([jam]))[0] < 1e-6
    a = arr.steering(0.0, m)
    best = np.vdot(a, np.linalg.solve(Rn, a)).real
    assert np.isclose(arr.sinr(w, 0.0, 1.0, Rn), best) and best > 0.95 * m
    assert arr.sinr(a / m, 0.0, 1.0, Rn) < 0.2 * best                     # the plain beamformer suffers


def test_sample_matrix_inversion_loss():
    """With K training snapshots the SINR loss is Beta(K-m+2, m-1), mean (K-m+2)/(K+1)."""
    rng = np.random.default_rng(RNG)
    m, K = 8, 16
    Rn = arr.covariance([0.4], [100.0], m)
    L = np.linalg.cholesky(Rn)
    best = arr.sinr(arr.mvdr_weights(Rn, 0.0), 0.0, 1.0, Rn)
    loss = [arr.sinr(arr.mvdr_weights(arr.scm(sig.cwhite((K, m), 1.0, rng) @ L.T), 0.0), 0.0, 1.0, Rn) / best for _ in range(3000)]
    assert np.isclose(np.mean(loss), (K - m + 2) / (K + 1), atol=0.01)


@pytest.mark.parametrize("jammer", [0.0, 1e4])
def test_adaptive_detectors_are_cfar(jammer):
    rng = np.random.default_rng(RNG)
    m, K, pfa, T = 6, 18, 0.02, 40_000
    L = np.linalg.cholesky(arr.covariance([0.5], [jammer], m))
    Z = sig.cwhite((T, K, m), 1.0, rng) @ L.T
    R = np.swapaxes(Z, 1, 2) @ Z.conj() / K
    x = sig.cwhite((T, m), 1.0, rng) @ L.T
    s = arr.steering(0.1, m)
    assert np.isclose(np.mean(arr.amf(x, s, R) > arr.adaptive_threshold("amf", m, K, pfa)), pfa, rtol=0.1)
    assert np.isclose(np.mean(arr.kelly(x, s, R, K) > arr.adaptive_threshold("kelly", m, K, pfa)), pfa, rtol=0.1)


# ---------------------------------------------------------------- Kalman additions
def test_fixed_lag_smoother():
    F, Q = models.constant_velocity(1.0, 0.1)
    H, R, x0, P0 = np.array([[1.0, 0]]), np.array([[4.0]]), np.zeros(2), 10 * np.eye(2)
    _, y = kal.simulate(F, H, Q, R, x0, 40, rng=RNG)
    f = kal.kf(y, F, H, Q, R, x0, P0)
    lag = kal.fixed_lag(f, F, 5)
    for k in (0, 12, 34):                       # equals a full smoother that stops at step k + 5
        part = kal.rts(kal.kf(y[: k + 6], F, H, Q, R, x0, P0), F)
        assert np.allclose(lag.x[k], part.x[k]) and np.allclose(lag.P[k], part.P[k])
    assert np.allclose(kal.fixed_lag(f, F, 0).x, f.x) and np.allclose(kal.fixed_lag(f, F, 99).x, kal.rts(f, F).x)
    assert np.all(np.trace(lag.P, axis1=1, axis2=2) <= np.trace(f.P, axis1=1, axis2=2) + 1e-12)


def test_continuous_filter_is_the_small_step_limit():
    A, C, Qc, Rc = np.array([[0, 1.0], [-2, -0.5]]), np.array([[1.0, 0]]), np.diag([0, 0.4]), np.array([[0.05]])
    K, P = kal.bucy_steady(A, C, Qc, Rc)
    assert np.allclose(A @ P + P @ A.T + Qc - K @ Rc @ K.T, 0, atol=1e-10)
    assert np.allclose(kal.riccati(A, C, Qc, Rc, np.eye(2), np.array([0, 60.0]))[-1], P, atol=1e-6)
    dt = 1e-3
    F, Qd = control.discretize_noise(A, Qc, dt)
    Kd, Pd = kal.steady_state(F, C, Qd, Rc / dt)
    assert np.allclose(Pd, P, rtol=0.01, atol=1e-4) and np.allclose(Kd / dt, K, rtol=0.02)
