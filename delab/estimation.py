"""Parameter estimation: bounds, classical estimators, EM and Bayesian estimators."""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_toeplitz, toeplitz
from scipy.optimize import minimize_scalar


def jacobian(fun, theta, eps=1e-6):
    """Central-difference Jacobian of ``fun`` (returns shape (len(fun), len(theta)))."""
    theta = np.atleast_1d(np.asarray(theta, float))
    cols = []
    for i in range(len(theta)):
        h = eps * max(1.0, abs(theta[i]))
        d = np.zeros_like(theta)
        d[i] = h
        cols.append((np.atleast_1d(fun(theta + d)) - np.atleast_1d(fun(theta - d))) / (2 * h))
    return np.stack(cols, axis=-1)


# ---------------------------------------------------------------- bounds
def fim_gaussian(dmu, C, dC=None):
    """Fisher information for x ~ N(mu(theta), C(theta)).

    dmu : (N, p) Jacobian of the mean; dC : optional list of p matrices dC/dtheta_i.
    """
    dmu = np.asarray(dmu, float)
    dmu = dmu[:, None] if dmu.ndim == 1 else dmu
    Ci = np.linalg.inv(C)
    J = dmu.T @ Ci @ dmu
    if dC is not None:
        A = [Ci @ D for D in dC]
        J = J + 0.5 * np.array([[np.trace(a @ b) for b in A] for a in A])
    return J


def crlb_signal(signal, theta, var):
    """CRLB matrix for x = signal(theta) + white Gaussian noise of variance ``var``."""
    J = jacobian(signal, theta)
    return var * np.linalg.inv(J.T @ J)


def crlb_sinusoid(A, var, N):
    """Large-sample CRLBs for A cos(2 pi f n + phi) in WGN: variances of A, f (cycles/sample), phi."""
    eta = A**2 / (2 * var)
    return dict(
        A=2 * var / N,
        f=12 / ((2 * np.pi) ** 2 * eta * N * (N**2 - 1)),
        phi=2 * (2 * N - 1) / (eta * N * (N + 1)),
    )


def fim_cgaussian(dmu, C, dC=None):
    """Fisher information for circular complex data x ~ CN(mu(theta), C(theta)), theta real."""
    dmu = np.asarray(dmu)
    dmu = dmu[:, None] if dmu.ndim == 1 else dmu
    Ci = np.linalg.inv(C)
    J = 2 * (dmu.conj().T @ Ci @ dmu).real
    if dC is not None:
        A = [Ci @ D for D in dC]
        J = J + np.array([[np.trace(a @ b).real for b in A] for a in A])
    return J


def crlb_ctone(A, var, N):
    """CRLBs for the complex tone A exp(j(2 pi f n + phi)) in circular noise of variance ``var``."""
    return dict(
        A=var / (2 * N),
        f=6 * var / ((2 * np.pi) ** 2 * A**2 * N * (N**2 - 1)),
        phi=var * (2 * N - 1) / (A**2 * N * (N + 1)),
    )


# ---------------------------------------------------------------- linear models
def least_squares(x, H, W=None):
    """(Weighted) least squares. Returns (theta_hat, minimum weighted squared error)."""
    H = np.asarray(H)
    if W is None:
        th = np.linalg.lstsq(H, x, rcond=None)[0]
        e = x - H @ th
        return th, np.vdot(e, e).real
    HW = H.conj().T @ W
    th = np.linalg.solve(HW @ H, HW @ x)
    e = x - H @ th
    return th, np.vdot(e, W @ e).real


def blue(x, H, C):
    """Best linear unbiased estimator for x = H theta + w, cov(w) = C.

    It is also the MVU estimator (and the MLE) when w is Gaussian. Returns (theta_hat, cov).
    """
    c = cho_factor(C)
    CiH = cho_solve(c, H)
    cov = np.linalg.inv(H.conj().T @ CiH)
    return cov @ (CiH.conj().T @ x), cov


def constrained_ls(x, H, A, b):
    """Least squares subject to A theta = b."""
    G = np.linalg.inv(H.T @ H)
    th = G @ H.T @ x
    return th - G @ A.T @ np.linalg.solve(A @ G @ A.T, A @ th - b)


class RLS:
    """Recursive least squares with exponential forgetting (``lam`` = 1 keeps all data)."""

    def __init__(self, theta0, P0, lam=1.0):
        self.theta = np.array(theta0, float)
        self.P = np.array(P0, float)
        self.lam = lam

    def update(self, x, h, var=1.0):
        """Absorb the scalar measurement x = h . theta + noise of variance ``var``."""
        h = np.asarray(h, float)
        P = self.P / self.lam
        K = P @ h / (var + h @ P @ h)
        self.theta = self.theta + K * (x - h @ self.theta)
        self.P = P - np.outer(K, h @ P)
        return self.theta


# ---------------------------------------------------------------- maximum likelihood
def gauss_newton(x, signal, theta0, jac=None, iters=50, tol=1e-10):
    """MLE of theta for x = signal(theta) + WGN by Gauss-Newton (here identical to Fisher scoring)."""
    th = np.atleast_1d(np.array(theta0, float))
    cost = np.sum((x - signal(th)) ** 2)
    for _ in range(iters):
        J = jacobian(signal, th) if jac is None else jac(th)
        step = np.linalg.lstsq(J, x - signal(th), rcond=None)[0]
        t = 1.0
        while t > 1e-6:  # backtrack so that the cost never increases
            new = th + t * step
            c = np.sum((x - signal(new)) ** 2)
            if c <= cost:
                break
            t /= 2
        else:
            break
        done = np.linalg.norm(new - th) < tol * (1 + np.linalg.norm(th))
        th, cost = new, c
        if done:
            break
    return th


def mle_sinusoid(x, pad=8):
    """MLE of (A, f, phi) for one real sinusoid A cos(2 pi f n + phi) in WGN.

    A zero-padded FFT finds the right peak; a bounded search then maximises the exact
    least-squares fit energy, so the result is not limited to the FFT grid.
    """
    x = np.asarray(x, float)
    N = len(x)
    n = np.arange(N)
    nfft = pad * N
    I = np.abs(np.fft.rfft(x, nfft)) ** 2
    k = 1 + np.argmax(I[1:-1])

    def basis(f):
        return np.column_stack([np.cos(2 * np.pi * f * n), np.sin(2 * np.pi * f * n)])

    def neg(f):
        H = basis(f)
        g = H.T @ x
        return -g @ np.linalg.solve(H.T @ H, g)

    lo, hi = max((k - 1) / nfft, 1e-9), min((k + 1) / nfft, 0.5 - 1e-9)
    f = minimize_scalar(neg, bounds=(lo, hi), method="bounded", options=dict(xatol=1e-12)).x
    a, b = np.linalg.lstsq(basis(f), x, rcond=None)[0]
    return np.hypot(a, b), f, np.arctan2(-b, a)


def mle_ctone(x, pad=8):
    """MLE of (A, f, phi) for one complex tone in circular white noise; f lies in [-0.5, 0.5)."""
    x = np.asarray(x, complex)
    N = len(x)
    n = np.arange(N)
    nfft = pad * N
    f0 = np.fft.fftfreq(nfft)[np.argmax(np.abs(np.fft.fft(x, nfft)))]
    corr = lambda f: np.exp(-2j * np.pi * f * n) @ x / N
    f = minimize_scalar(lambda f: -abs(corr(f)), bounds=(f0 - 1 / nfft, f0 + 1 / nfft), method="bounded",
                        options=dict(xatol=1e-12)).x
    c = corr(f)
    return abs(c), (f + 0.5) % 1 - 0.5, np.angle(c)


def yule_walker(x, p):
    """AR(p) parameters by matching sample autocorrelations. Returns (a[1..p], driving variance)."""
    from .signals import autocorr

    r = autocorr(x, p + 1)
    a = solve_toeplitz(r[:p], -r[1:])
    return a, r[0] + a @ r[1:]


@dataclass
class GMM:
    weights: np.ndarray
    means: np.ndarray
    vars: np.ndarray
    loglik: np.ndarray  # one value per EM iteration; it never decreases


def em_gmm(x, k, iters=200, rng=None, tol=1e-9):
    """Expectation-maximisation for a scalar Gaussian mixture with ``k`` components."""
    x = np.asarray(x, float)
    w = np.full(k, 1 / k)
    m = np.quantile(x, (np.arange(k) + 0.5) / k)
    if rng is not None:
        m = np.random.default_rng(rng).choice(x, k, replace=False)
    v = np.full(k, x.var())
    ll = []
    for _ in range(iters):
        logp = np.log(w) - 0.5 * np.log(2 * np.pi * v) - 0.5 * (x[:, None] - m) ** 2 / v
        top = logp.max(axis=1, keepdims=True)
        tot = top[:, 0] + np.log(np.exp(logp - top).sum(axis=1))
        ll.append(tot.sum())
        g = np.exp(logp - tot[:, None])  # E step: responsibilities
        Nk = g.sum(axis=0)               # M step: weighted moments
        w, m = Nk / len(x), (g * x[:, None]).sum(axis=0) / Nk
        v = np.maximum((g * (x[:, None] - m) ** 2).sum(axis=0) / Nk, 1e-9 * x.var())
        if len(ll) > 1 and ll[-1] - ll[-2] < tol * abs(ll[-1]):
            break
    return GMM(w, m, v, np.array(ll))


# ---------------------------------------------------------------- Bayesian
def bayes_linear(x, H, mu, Cth, Cw):
    """Posterior mean and covariance for x = H theta + w with theta ~ N(mu, Cth), w ~ N(0, Cw).

    The posterior is Gaussian, so its mean is the MMSE, MAP and LMMSE estimate at once.
    """
    S = H @ Cth @ H.T + Cw
    K = np.linalg.solve(S, H @ Cth).T
    return mu + K @ (x - H @ mu), Cth - K @ H @ Cth


def wiener_smoother(x, Cs, Cw):
    """Noncausal Wiener estimate of a zero-mean signal s from x = s + w, using the whole record."""
    return Cs @ np.linalg.solve(Cs + Cw, x)


def wiener_fir(rss, rww, order):
    """Causal FIR Wiener filter h[0..order-1] estimating s[n] from x[n], x[n-1], ...

    ``rss`` and ``rww`` are signal and noise autocorrelations. Returns (h, mmse).
    """
    r = np.asarray(rss, float)[:order]
    h = np.linalg.solve(toeplitz(r + np.asarray(rww, float)[:order]), r)
    return h, r[0] - h @ r
