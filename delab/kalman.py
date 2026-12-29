"""Linear state estimation: the Kalman filter and its relatives.

Convention used everywhere:  x[k] = F x[k-1] + B u[k-1] + w,   y[k] = H x[k] + v,
with cov(w) = Q, cov(v) = R. ``x0, P0`` describe x[0] *before* y[0] is used, so the first
step is a measurement update. A row of NaN in ``y`` means "no measurement".
"""
from dataclasses import dataclass, field

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import solve_continuous_are, solve_discrete_are, solve_triangular
from scipy.stats import chi2


@dataclass
class Track:
    """Filter output. Arrays are indexed by time first."""
    x: np.ndarray                 # filtered mean
    P: np.ndarray                 # filtered covariance
    x_pred: np.ndarray = None     # one-step prediction
    P_pred: np.ndarray = None
    innov: np.ndarray = None      # y - H x_pred
    S: np.ndarray = None          # innovation covariance
    K: np.ndarray = None
    loglik: float = 0.0
    extra: dict = field(default_factory=dict)

    @property
    def nis(self):
        """Normalised innovation squared for each step; chi-square(m) if the filter is consistent.

        Where part of a measurement was missing, only the components that arrived are counted.
        """
        out = []
        for e, S in zip(self.innov, self.S):
            ok = np.isfinite(e)
            out.append(e[ok] @ np.linalg.solve(S[np.ix_(ok, ok)], e[ok]) if ok.any() else np.nan)
        return np.array(out)


def _prep(y, *mats):
    y = np.asarray(y, float)
    y = y[:, None] if y.ndim == 1 else y
    return [y] + [np.atleast_2d(np.asarray(m, float)) for m in mats]


def simulate(F, H, Q, R, x0, T, B=None, u=None, rng=None):
    """Draw a state trajectory and its measurements. ``x0`` is the exact initial state."""
    rng = np.random.default_rng(rng)
    F, H, Q, R = (np.atleast_2d(np.asarray(m, float)) for m in (F, H, Q, R))
    n, m = len(F), len(H)

    def root(C):
        w, V = np.linalg.eigh(C)
        return V * np.sqrt(np.maximum(w, 0))

    Lq, Lr = root(Q), root(R)
    x = np.zeros((T, n))
    x[0] = x0
    for k in range(1, T):
        x[k] = F @ x[k - 1] + Lq @ rng.standard_normal(n)
        if u is not None:
            x[k] += np.atleast_2d(B) @ np.atleast_1d(u[k - 1])
    return x, x @ H.T + rng.standard_normal((T, m)) @ Lr.T


def kf(y, F, H, Q, R, x0, P0, B=None, u=None, fading=1.0, gate=None):
    """Kalman filter with a Joseph-form update.

    fading  > 1 inflates the predicted covariance (alpha^2 F P F' + Q) so that old data are
            forgotten, trading noise for tolerance of model error.
    gate    probability, such as 0.999. A measurement whose normalised innovation squared lies
            beyond that chi-square quantile is treated as an outlier and skipped. The flags are
            returned in ``extra["rejected"]``.

    NaN marks missing data. If only some components of a measurement are NaN the others are still
    used, which is how sensors with different rates are fused.
    """
    y, F, H, Q, R = _prep(y, F, H, Q, R)
    T, m, n = len(y), y.shape[1], len(F)
    x, P = np.array(x0, float), np.atleast_2d(np.array(P0, float))
    o = Track(np.zeros((T, n)), np.zeros((T, n, n)), np.zeros((T, n)), np.zeros((T, n, n)),
              np.full((T, m), np.nan), np.zeros((T, m, m)), np.zeros((T, n, m)), extra=dict(rejected=np.zeros(T, bool)))
    I = np.eye(n)
    for k in range(T):
        if k:
            x = F @ x
            if u is not None:
                x = x + np.atleast_2d(B) @ np.atleast_1d(u[k - 1])
            P = fading**2 * F @ P @ F.T + Q
        o.x_pred[k], o.P_pred[k] = x, P
        o.S[k] = H @ P @ H.T + R
        ok = np.isfinite(y[k])
        if ok.any():
            Hk, Rk, Sk = H[ok], R[np.ix_(ok, ok)], o.S[k][np.ix_(ok, ok)]
            e = y[k][ok] - Hk @ x
            d2 = e @ np.linalg.solve(Sk, e)
            o.innov[k][ok] = e
            if gate is not None and d2 > chi2.ppf(gate, ok.sum()):
                o.extra["rejected"][k] = True
            else:
                K = np.linalg.solve(Sk, Hk @ P).T
                x = x + K @ e
                A = I - K @ Hk
                P = A @ P @ A.T + K @ Rk @ K.T
                o.K[k][:, ok] = K
                o.loglik -= 0.5 * (d2 + np.linalg.slogdet(2 * np.pi * Sk)[1])
        o.x[k], o.P[k] = x, P
    return o


def rts(track, F):
    """Rauch-Tung-Striebel fixed-interval smoother run backwards over a :func:`kf` result."""
    F = np.atleast_2d(np.asarray(F, float))
    x, P = track.x.copy(), track.P.copy()
    J = np.zeros_like(P)
    for k in range(len(x) - 2, -1, -1):
        J[k] = np.linalg.solve(track.P_pred[k + 1], F @ track.P[k]).T
        x[k] += J[k] @ (x[k + 1] - track.x_pred[k + 1])
        P[k] += J[k] @ (P[k + 1] - track.P_pred[k + 1]) @ J[k].T
    return Track(x, P, extra=dict(J=J))


def fixed_lag(track, F, lag):
    """Fixed-lag smoother over a :func:`kf` result.

    Entry k is the estimate of x[k] from the data up to step k + lag, which is what a system
    that can tolerate ``lag`` steps of delay would report. The final ``lag`` entries use
    whatever data remain. ``lag`` = 0 returns the filter; a lag beyond the record returns :func:`rts`.
    """
    F = np.atleast_2d(np.asarray(F, float))
    T = len(track.x)
    J = [np.linalg.solve(track.P_pred[k + 1], F @ track.P[k]).T for k in range(T - 1)]
    x, P = track.x.copy(), track.P.copy()
    for k in range(T):                       # k is the time being estimated
        end = min(k + lag, T - 1)            # the last measurement it may use
        xs, Ps = track.x[end], track.P[end]
        for j in range(end - 1, k - 1, -1):
            xs = track.x[j] + J[j] @ (xs - track.x_pred[j + 1])
            Ps = track.P[j] + J[j] @ (Ps - track.P_pred[j + 1]) @ J[j].T
        x[k], P[k] = xs, Ps
    return Track(x, P)


def steady_state(F, H, Q, R):
    """Steady-state (filter gain K, predicted covariance) from the discrete Riccati equation."""
    F, H, Q, R = (np.atleast_2d(np.asarray(m, float)) for m in (F, H, Q, R))
    P = solve_discrete_are(F.T, H.T, Q, R)
    return np.linalg.solve(H @ P @ H.T + R, H @ P).T, P


# ---------------------------------------------------------------- continuous time
def bucy_steady(A, C, Qc, Rc):
    """Steady-state Kalman-Bucy filter for dx/dt = A x + w, y = C x + v. Returns (gain, covariance).

    Qc and Rc are noise intensities (power spectral densities), not sample variances.
    """
    A, C, Qc, Rc = (np.atleast_2d(np.asarray(m, float)) for m in (A, C, Qc, Rc))
    P = solve_continuous_are(A.T, C.T, Qc, Rc)
    return P @ C.T @ np.linalg.inv(Rc), P


def riccati(A, C, Qc, Rc, P0, t):
    """Integrate the filter Riccati equation dP/dt = AP + PA' + Qc - P C' Rc^-1 C P.

    ``t`` is an increasing array of times with P(t[0]) = P0. Returns P at each time.
    """
    A, C, Qc, Rc, P0 = (np.atleast_2d(np.asarray(m, float)) for m in (A, C, Qc, Rc, P0))
    n = len(A)
    G = C.T @ np.linalg.inv(Rc) @ C

    def rhs(_, p):
        P = p.reshape(n, n)
        return (A @ P + P @ A.T + Qc - P @ G @ P).ravel()

    sol = solve_ivp(rhs, (t[0], t[-1]), P0.ravel(), t_eval=t, rtol=1e-9, atol=1e-12, method="LSODA")
    return sol.y.T.reshape(-1, n, n)


# ---------------------------------------------------------------- equivalent forms, better numerics
def _whiten(y, H, R):
    """Turn a correlated vector measurement into independent unit-variance scalars."""
    L = np.linalg.cholesky(R)
    return solve_triangular(L, y.T, lower=True).T, solve_triangular(L, H, lower=True)


def kf_sequential(y, F, H, Q, R, x0, P0):
    """Process each measurement component as a scalar: no matrix inversion in the loop."""
    y, F, H, Q, R = _prep(y, F, H, Q, R)
    y, H = _whiten(y, H, R)
    x, P = np.array(x0, float), np.atleast_2d(np.array(P0, float))
    X, PP = [], []
    for k in range(len(y)):
        if k:
            x, P = F @ x, F @ P @ F.T + Q
        for yi, h in zip(y[k], H):
            Ph = P @ h
            K = Ph / (h @ Ph + 1.0)
            x = x + K * (yi - h @ x)
            P = P - np.outer(K, Ph)
        X.append(x), PP.append(P)
    return Track(np.array(X), np.array(PP))


def information_filter(y, F, H, Q, R, x0=None, P0=None):
    """Carry the inverse covariance. Omit ``x0, P0`` to start from no prior knowledge at all.

    Needs invertible F and Q. Estimates are NaN until the state becomes observable.
    """
    y, F, H, Q, R = _prep(y, F, H, Q, R)
    n = len(F)
    Y = np.zeros((n, n)) if P0 is None else np.linalg.inv(np.atleast_2d(P0))
    z = np.zeros(n) if P0 is None else Y @ np.asarray(x0, float)
    Qi, Ri, Fi = np.linalg.inv(Q), np.linalg.inv(R), np.linalg.inv(F)
    X, PP = np.full((len(y), n), np.nan), np.full((len(y), n, n), np.nan)
    for k in range(len(y)):
        if k:
            M = Fi.T @ Y @ Fi
            G = M @ np.linalg.inv(M + Qi)
            Y, z = M - G @ M, (np.eye(n) - G) @ Fi.T @ z
        Y, z = Y + H.T @ Ri @ H, z + H.T @ Ri @ y[k]
        if np.linalg.cond(Y) < 1e13:
            PP[k] = np.linalg.inv(Y)
            X[k] = PP[k] @ z
    return Track(X, PP)


def kf_sqrt(y, F, H, Q, R, x0, P0, dtype=float):
    """Square-root filter: propagates S with P = S S' through QR, so P can never go indefinite."""
    y, F, H, Q, R = (a.astype(dtype) for a in _prep(y, F, H, Q, R))
    n, m = len(F), len(H)

    def low(A):  # lower-triangular L with L L' = A A'
        return np.linalg.qr(A.T, mode="r").T

    def root(C):
        w, V = np.linalg.eigh(C)
        return (V * np.sqrt(np.maximum(w, 0))).astype(dtype)

    x, S = np.array(x0, dtype), root(np.atleast_2d(np.asarray(P0, dtype)))
    Rq, Rr = root(Q), root(R)
    X, PP = [], []
    for k in range(len(y)):
        if k:
            x, S = F @ x, low(np.hstack([F @ S, Rq]))
        A = low(np.block([[Rr, H @ S], [np.zeros((n, m), dtype), S]]))
        x = x + A[m:, :m] @ np.linalg.solve(A[:m, :m], y[k] - H @ x)
        S = A[m:, m:]
        X.append(x), PP.append(S.astype(float) @ S.T.astype(float))
    return Track(np.array(X), np.array(PP))


def udu(P):
    """Factor P = U diag(d) U' with U unit upper triangular."""
    P = np.array(P, float)
    n = len(P)
    U, d = np.eye(n), np.zeros(n)
    for j in range(n - 1, -1, -1):
        d[j] = P[j, j]
        if d[j] > 0:
            U[:j, j] = P[:j, j] / d[j]
        P[:j, :j] -= d[j] * np.outer(U[:j, j], U[:j, j])
    return U, d


def kf_ud(y, F, H, Q, R, x0, P0):
    """U-D filter: Bierman measurement update and Thornton time update, free of square roots."""
    y, F, H, Q, R = _prep(y, F, H, Q, R)
    y, H = _whiten(y, H, R)
    n = len(F)
    x = np.array(x0, float)
    U, d = udu(np.atleast_2d(P0))
    G, dq = udu(Q)
    X, PP = [], []
    for k in range(len(y)):
        if k:
            x = F @ x
            W, D = np.hstack([F @ U, G]), np.r_[d, dq]
            U, d = np.eye(n), np.zeros(n)
            for j in range(n - 1, -1, -1):  # weighted Gram-Schmidt from the last row up
                d[j] = W[j] ** 2 @ D
                if d[j] > 0:
                    U[:j, j] = W[:j] @ (D * W[j]) / d[j]
                    W[:j] -= np.outer(U[:j, j], W[j])
        for yi, h in zip(y[k], H):
            f = U.T @ h
            v = d * f
            a, b = 1.0, np.zeros(n)
            for j in range(n):
                a_old, a = a, a + f[j] * v[j]
                d[j] *= a_old / a
                u = U[:j, j].copy()
                U[:j, j] = u - b[:j] * f[j] / a_old
                b[:j] += u * v[j]
                b[j] = v[j]
            x = x + b / a * (yi - h @ x)
        X.append(x), PP.append((U * d) @ U.T)
    return Track(np.array(X), np.array(PP))


# ---------------------------------------------------------------- is the filter telling the truth?
def nees(x_true, track):
    """Normalised estimation error squared for each step; chi-square(n) if consistent."""
    return np.array([e @ np.linalg.solve(P, e) for e, P in zip(x_true - track.x, track.P)])


def chi2_band(dof, runs=1, prob=0.95):
    """Acceptance band for the average of ``runs`` independent chi-square(dof) variables."""
    a = (1 - prob) / 2
    return chi2.ppf([a, 1 - a], dof * runs) / runs


# ---------------------------------------------------------------- unknown noise levels, multiple models
def em_noise(y, F, H, x0, P0, Q0, R0, iters=50):
    """Learn Q and R from data by EM (smoother as E step). Returns (Q, R, log-likelihood history)."""
    y, F, H, Q, R = _prep(y, F, H, Q0, R0)
    T, ll = len(y), []
    for _ in range(iters):
        f = kf(y, F, H, Q, R, x0, P0)
        s = rts(f, F)
        ll.append(f.loglik)
        d = s.x[1:] - s.x[:-1] @ F.T
        Pl = s.P[1:] @ np.swapaxes(s.extra["J"][:-1], 1, 2)  # cov(x[k], x[k-1] | all data)
        cross = Pl @ F.T
        Q = (d.T @ d + (s.P[1:] - cross - np.swapaxes(cross, 1, 2) + F @ s.P[:-1] @ F.T).sum(0)) / (T - 1)
        e = y - s.x @ H.T
        R = (e.T @ e + (H @ s.P @ H.T).sum(0)) / T
        Q, R = (Q + Q.T) / 2, (R + R.T) / 2
    return Q, R, np.array(ll)


def imm(y, models, trans, x0, P0, mu0=None):
    """Interacting multiple-model filter over ``models`` = [(F, H, Q, R), ...].

    ``trans[i, j]`` is the probability of switching from model i to model j each step.
    Model probabilities are returned in ``extra['mu']``.
    """
    y = _prep(y)[0]
    M, n, T = len(models), len(x0), len(y)
    trans = np.asarray(trans, float)
    mu = np.full(M, 1 / M) if mu0 is None else np.array(mu0, float)
    xs = np.tile(np.asarray(x0, float), (M, 1))
    Ps = np.tile(np.atleast_2d(np.asarray(P0, float)), (M, 1, 1))
    X, PP, MU = np.zeros((T, n)), np.zeros((T, n, n)), np.zeros((T, M))
    for k in range(T):
        if k:  # mix the banks, then predict each model
            c = mu @ trans
            w = trans * mu[:, None] / c
            xm = w.T @ xs
            Pm = np.zeros_like(Ps)
            for j in range(M):
                d = xs - xm[j]
                Pm[j] = np.einsum("i,ijk->jk", w[:, j], Ps + d[:, :, None] * d[:, None, :])
            for j, (F, H, Q, R) in enumerate(models):
                xs[j], Ps[j] = F @ xm[j], F @ Pm[j] @ F.T + Q
            mu = c
        logl = np.zeros(M)
        for j, (F, H, Q, R) in enumerate(models):
            S = H @ Ps[j] @ H.T + R
            K = np.linalg.solve(S, H @ Ps[j]).T
            e = y[k] - H @ xs[j]
            xs[j] = xs[j] + K @ e
            A = np.eye(n) - K @ H
            Ps[j] = A @ Ps[j] @ A.T + K @ R @ K.T
            logl[j] = -0.5 * (e @ np.linalg.solve(S, e) + np.linalg.slogdet(2 * np.pi * S)[1])
        mu = mu * np.exp(logl - logl.max())
        mu /= mu.sum()
        X[k], MU[k] = mu @ xs, mu
        d = xs - X[k]
        PP[k] = np.einsum("i,ijk->jk", mu, Ps + d[:, :, None] * d[:, None, :])
    return Track(X, PP, extra=dict(mu=MU))
