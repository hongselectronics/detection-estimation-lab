"""Nonlinear filtering for x[k] = f(x[k-1]) + w,  y[k] = h(x[k]) + v.

``f`` and ``h`` act on the last axis, so the same function serves one state of shape (n,) and
a cloud of shape (M, n). A time-varying f may accept a second argument k (the index it
propagates *to*); pass ``timed=True`` in that case. ``residual`` lets angles wrap properly.
"""
import numpy as np

from .estimation import jacobian
from .kalman import Track, _prep


def wrap(a):
    """Wrap an angle to [-pi, pi)."""
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def _call(f, x, k, timed):
    return f(x, k) if timed else f(x)


def _sub(a, b):
    return a - b


def ekf(y, f, h, Q, R, x0, P0, F=None, H=None, iters=1, residual=_sub, timed=False):
    """Extended Kalman filter. ``iters`` > 1 relinearises the update (iterated EKF).

    Jacobian functions F(x), H(x) are optional; central differences are used otherwise.
    """
    y, Q, R = _prep(y, Q, R)
    T, n = len(y), len(x0)
    x, P = np.array(x0, float), np.atleast_2d(np.array(P0, float))
    o = Track(np.zeros((T, n)), np.zeros((T, n, n)), innov=np.zeros_like(y), S=np.zeros((T, len(R), len(R))))
    for k in range(T):
        if k:
            A = F(x) if F else jacobian(lambda z: _call(f, z, k, timed), x)
            x = _call(f, x, k, timed)
            P = A @ P @ A.T + Q
        if not np.all(np.isfinite(y[k])):          # nothing measured: keep the prediction
            o.x[k], o.P[k], o.innov[k] = x, P, np.nan
            continue
        xi = x
        for _ in range(iters):
            J = np.atleast_2d(H(xi) if H else jacobian(h, xi))
            S = J @ P @ J.T + R
            K = np.linalg.solve(S, J @ P).T
            xi = x + K @ (residual(y[k], h(xi)) - J @ (x - xi))
        o.innov[k], o.S[k] = residual(y[k], h(x)), S
        x = xi
        M = np.eye(n) - K @ J
        P = M @ P @ M.T + K @ R @ K.T
        o.x[k], o.P[k] = x, P
    return o


def _msqrt(A, kind):
    """Matrix square root S with S S' = A: lower-triangular Cholesky, or the symmetric root."""
    if kind == "chol":
        return np.linalg.cholesky(A)
    if kind != "sym":
        raise ValueError(f"unknown square root {kind!r}")
    w, V = np.linalg.eigh(A)
    return (V * np.sqrt(np.maximum(w, 0))) @ V.T


def sigma_points(x, P, kappa, sqrt="chol"):
    """2n+1 symmetric sigma points and weights. kappa = 0 reduces to the cubature rule.

    Any matrix square root gives points with the right mean and covariance; ``sqrt`` picks
    "chol" (cheap, the default) or "sym" (the symmetric root, which spreads points along the
    principal axes).
    """
    n = len(x)
    L = _msqrt((n + kappa) * P, sqrt)
    w = np.full(2 * n + 1, 0.5 / (n + kappa))
    w[0] = kappa / (n + kappa)
    return np.vstack([x, x + L.T, x - L.T]), w


def scaled_sigma_points(x, P, alpha=1e-3, beta=2.0, kappa=0.0, sqrt="chol"):
    """Scaled sigma points: returns (points, mean weights, covariance weights).

    alpha sets the spread (small values keep the points close to the mean, which protects against
    far-away nonlinearities); beta = 2 folds in the fourth moment of a Gaussian.
    """
    n = len(x)
    lam = alpha**2 * (n + kappa) - n
    L = _msqrt((n + lam) * P, sqrt)
    wm = np.full(2 * n + 1, 0.5 / (n + lam))
    wm[0] = lam / (n + lam)
    wc = wm.copy()
    wc[0] += 1 - alpha**2 + beta
    return np.vstack([x, x + L.T, x - L.T]), wm, wc


def unscented_transform(fun, x, P, kappa=None, sqrt="chol", alpha=None, beta=2.0):
    """Mean and covariance of fun(X) for X ~ N(x, P), by sigma points.

    Give ``alpha`` to use the scaled set of :func:`scaled_sigma_points`; otherwise the basic set
    with ``kappa`` (default 3 - n) is used.
    """
    x, P = np.atleast_1d(np.asarray(x, float)), np.atleast_2d(P)
    if alpha is None:
        X, wm = sigma_points(x, P, 3 - len(x) if kappa is None else kappa, sqrt)
        wc = wm
    else:
        X, wm, wc = scaled_sigma_points(x, P, alpha, beta, kappa or 0.0, sqrt)
    Z = fun(X)
    m = wm @ Z
    return m, (Z - m).T @ (wc[:, None] * (Z - m))


def ukf(y, f, h, Q, R, x0, P0, kappa=None, residual=_sub, timed=False):
    """Unscented Kalman filter with additive noise; default kappa = max(0, 3 - n)."""
    y, Q, R = _prep(y, Q, R)
    T, n = len(y), len(x0)
    kappa = max(0.0, 3.0 - n) if kappa is None else kappa
    x, P = np.array(x0, float), np.atleast_2d(np.array(P0, float))
    o = Track(np.zeros((T, n)), np.zeros((T, n, n)), innov=np.zeros_like(y), S=np.zeros((T, len(R), len(R))))
    for k in range(T):
        if k:
            X, w = sigma_points(x, P, kappa)
            X = _call(f, X, k, timed)
            x = w @ X
            P = (X - x).T @ (w[:, None] * (X - x)) + Q
        if not np.all(np.isfinite(y[k])):
            o.x[k], o.P[k], o.innov[k] = x, P, np.nan
            continue
        X, w = sigma_points(x, P, kappa)
        Z = h(X)
        z = Z[0] + w @ residual(Z, Z[0])  # average residuals, so wrapped angles are safe
        dZ, dX = residual(Z, z), X - x
        S = dZ.T @ (w[:, None] * dZ) + R
        K = np.linalg.solve(S, dZ.T @ (w[:, None] * dX)).T
        e = residual(y[k], z)
        x, P = x + K @ e, P - K @ S @ K.T
        P = (P + P.T) / 2
        o.x[k], o.P[k], o.innov[k], o.S[k] = x, P, e, S
    return o


def ckf(y, f, h, Q, R, x0, P0, **kw):
    """Cubature Kalman filter: the third-degree spherical-radial rule (all weights positive)."""
    return ukf(y, f, h, Q, R, x0, P0, kappa=0.0, **kw)


def systematic_resample(w, rng):
    """Indices of a low-variance resample with probabilities ``w``."""
    c = np.cumsum(w)
    c[-1] = 1.0
    return np.searchsorted(c, (rng.random() + np.arange(len(w))) / len(w))


def particle_filter(y, f, h, Q, R, x0, P0, M=1000, ess=0.5, roughen=0.0, residual=_sub,
                    timed=False, sampler=None, loglik=None, rng=None, keep=False):
    """Bootstrap particle filter: propagate through the model, weight by likelihood, resample.

    ess      resample when the effective sample size falls below this fraction of M
    roughen  jitter after resampling, as a fraction of sample spread, against impoverishment
    sampler  sampler(M, rng) -> (M, n) initial cloud (default N(x0, P0))
    loglik   loglik(y, X) -> (M,), for non-Gaussian measurement noise
    keep     store every cloud and its weights in ``extra``
    """
    rng = np.random.default_rng(rng)
    y, Q, R = _prep(y, Q, R)
    Lq = np.linalg.cholesky(Q + 1e-15 * np.eye(len(Q)))
    Ri = np.linalg.inv(R)
    if sampler:
        X = sampler(M, rng)
    else:
        X = np.asarray(x0, float) + rng.standard_normal((M, len(x0))) @ np.linalg.cholesky(np.atleast_2d(P0)).T
    n, T = X.shape[1], len(y)
    w = np.full(M, 1 / M)
    o = Track(np.zeros((T, n)), np.zeros((T, n, n)), extra=dict(ess=np.zeros(T), clouds=[]))
    for k in range(T):
        if k:
            X = _call(f, X, k, timed) + rng.standard_normal((M, n)) @ Lq.T
        if loglik:
            l = loglik(y[k], X)
        else:
            e = residual(y[k], h(X))
            l = -0.5 * np.einsum("ij,jk,ik->i", e, Ri, e)
        l = l + np.log(np.maximum(w, 1e-300))
        w = np.exp(l - l.max())
        w /= w.sum()
        o.x[k] = w @ X
        d = X - o.x[k]
        o.P[k] = d.T @ (w[:, None] * d)
        o.extra["ess"][k] = 1 / np.sum(w**2)
        if keep:
            o.extra["clouds"].append((X.copy(), w.copy()))
        if o.extra["ess"][k] < ess * M:
            X = X[systematic_resample(w, rng)]
            if roughen:
                X = X + roughen * np.ptp(X, axis=0) * M ** (-1 / n) * rng.standard_normal(X.shape)
            w = np.full(M, 1 / M)
    return o


def point_mass_filter(y, f, h, q, r, grid, prior, timed=False):
    """Bayes recursion on a grid for scalar states: slow, simple and essentially exact.

    Use it as the reference that the approximate filters are judged against.
    Returns (posterior densities with shape (T, len(grid)), posterior means).
    """
    y = np.asarray(y, float).ravel()
    grid = np.asarray(grid, float)
    dx = grid[1] - grid[0]
    p = np.asarray(prior, float)
    out = np.zeros((len(y), len(grid)))
    for k in range(len(y)):
        if k:
            m = _call(f, grid[:, None], k, timed)[:, 0]
            Kt = np.exp(-0.5 * (grid[:, None] - m) ** 2 / q) / np.sqrt(2 * np.pi * q)
            p = Kt @ p * dx
        l = -0.5 * (y[k] - h(grid[:, None])[:, 0]) ** 2 / r
        p = p * np.exp(l - l.max())
        p /= p.sum() * dx
        out[k] = p
    return out, out @ grid * dx


def pcrlb(f, h, Q, R, sampler, P0, T, runs=200, rng=None):
    """Posterior Cramer-Rao bound (T, n, n) by averaging Jacobians over simulated trajectories.

    ``sampler(M, rng)`` draws initial states consistent with covariance ``P0``.
    No filter can achieve a lower mean-square error matrix on this model.
    """
    rng = np.random.default_rng(rng)
    Q, R = np.atleast_2d(Q), np.atleast_2d(R)
    Qi, Ri, Lq = np.linalg.inv(Q), np.linalg.inv(R), np.linalg.cholesky(Q)
    X = sampler(runs, rng)

    def info(X):
        return np.mean([J.T @ Ri @ J for J in (np.atleast_2d(jacobian(h, x)) for x in X)], axis=0)

    J = np.linalg.inv(np.atleast_2d(P0)) + info(X)
    out = [np.linalg.inv(J)]
    for _ in range(1, T):
        A = np.array([jacobian(f, x) for x in X])
        D11 = np.mean(np.swapaxes(A, 1, 2) @ Qi @ A, axis=0)
        D12 = -np.mean(np.swapaxes(A, 1, 2), axis=0) @ Qi
        X = f(X) + rng.standard_normal(X.shape) @ Lq.T
        J = Qi + info(X) - D12.T @ np.linalg.solve(J + D11, D12)
        out.append(np.linalg.inv(J))
    return np.array(out)
