"""Filters that tolerate wrong models or unknown noise statistics."""
import numpy as np

from .kalman import Track, _prep


def hinf(y, F, H, Q, R, x0, P0, theta, L=None, S=None):
    """Discrete-time H-infinity filter (game-theory form).

    Bounds the worst-case ratio of weighted estimation error energy to disturbance energy
    below 1/theta. Q, R, P0 are design weights, not covariances. theta = 0 gives the Kalman filter.
    Raises ValueError when ``theta`` is too large for a solution to exist.
    """
    y, F, H, Q, R = _prep(y, F, H, Q, R)
    n = len(F)
    L = np.eye(n) if L is None else np.atleast_2d(L)
    Sb = L.T @ (np.eye(len(L)) if S is None else np.atleast_2d(S)) @ L
    HRi = H.T @ np.linalg.inv(R)
    x, P = np.array(x0, float), np.atleast_2d(np.array(P0, float))
    T = len(y)
    X, PP, XP = np.zeros((T, n)), np.zeros((T, n, n)), np.zeros((T, n))
    for k in range(T):
        M = np.linalg.inv(P) - theta * Sb + HRi @ H
        M = (M + M.T) / 2
        if np.linalg.eigvalsh(M)[0] <= 0:
            raise ValueError(f"no H-infinity solution at step {k}: reduce theta")
        A = np.linalg.inv(M)               # = P (I - theta Sb P + H'R^-1 H P)^-1
        XP[k], PP[k] = x, A
        X[k] = x + A @ HRi @ (y[k] - H @ x)
        x = F @ X[k]
        P = F @ A @ F.T + Q
    return Track(X, PP, x_pred=XP)


def _horizon(F, H, N):
    """Stack H F^-(N-1), ..., H F^-1, H: maps the newest state to N noise-free measurements."""
    Fi = np.linalg.inv(F)
    rows = [H]
    for _ in range(N - 1):
        rows.append(rows[-1] @ Fi)
    return np.vstack(rows[::-1])


def ufir_batch(y, F, H, N):
    """Unbiased FIR filter, batch form: plain least squares over the last N measurements.

    Uses no noise statistics and no initial state. While fewer than N samples exist the window
    grows; estimates are NaN until the state is observable. Needs an invertible F.
    """
    y, F, H = _prep(y, F, H)
    n, T = len(F), len(y)
    X = np.full((T, n), np.nan)
    gains = {}
    for k in range(T):
        L = min(N, k + 1)
        if L not in gains:
            C = _horizon(F, H, L)
            gains[L] = np.linalg.pinv(C) if np.linalg.matrix_rank(C) == n else None
        if gains[L] is not None:
            X[k] = gains[L] @ y[k - L + 1 : k + 1].ravel()
    return Track(X, None)


def ufir(y, F, H, N):
    """Unbiased FIR filter, iterative form (predict/correct recursions like a Kalman filter).

    The matrix G is the generalised noise power gain; it plays the role of P but involves no
    noise statistics. Agrees with :func:`ufir_batch` on full windows of N points.
    """
    y, F, H = _prep(y, F, H)
    n, T = len(F), len(y)
    X = np.full((T, n), np.nan)
    Fi = np.linalg.inv(F)
    s = next((L for L in range(1, N + 1) if np.linalg.matrix_rank(_horizon(F, H, L)) == n), None)
    if s is None:
        raise ValueError("state is not observable within N samples")
    C = _horizon(F, H, s)
    G0, pin = np.linalg.inv(C.T @ C), np.linalg.pinv(C)
    HH = H.T @ H
    for k in range(s - 1, T):
        m = max(0, k - N + 1)
        x, G = pin @ y[m : m + s].ravel(), G0
        for i in range(m + s, k + 1):
            x = F @ x
            G = np.linalg.inv(HH + Fi.T @ np.linalg.inv(G) @ Fi)
            x = x + G @ H.T @ (y[i] - H @ x)
        X[k] = x
    return Track(X, None)


def ml_fir(y, F, H, Q, R, N):
    """Maximum-likelihood FIR filter: weighted least squares over the window using Q and R.

    Equals a Kalman filter restarted with no prior at the beginning of every window.
    """
    y, F, H, Q, R = _prep(y, F, H, Q, R)
    n, m, T = len(F), len(H), len(y)
    Fi = np.linalg.inv(F)
    X, PP, cache = np.full((T, n), np.nan), np.full((T, n, n), np.nan), {}

    def gain(L):
        C = _horizon(F, H, L)
        if np.linalg.matrix_rank(C) < n:
            return None
        V = np.kron(np.eye(L), R)  # noise covariance of the stacked window, referred to x[k]
        for j in range(1, L):      # process noise entering between samples j-1 and j
            D = np.zeros((L * m, n))
            A = Fi
            for i in range(j - 1, -1, -1):
                D[i * m : (i + 1) * m] = -H @ A
                A = A @ Fi
            V += D @ Q @ D.T
        ViC = np.linalg.solve(V, C)
        P = np.linalg.inv(C.T @ ViC)
        return P @ ViC.T, P

    for k in range(T):
        L = min(N, k + 1)
        if L not in cache:
            cache[L] = gain(L)
        if cache[L] is not None:
            X[k], PP[k] = cache[L][0] @ y[k - L + 1 : k + 1].ravel(), cache[L][1]
    return Track(X, PP)


def svsf(y, f, C, x0, gamma=0.1, psi=None):
    """Smooth variable structure filter: a sliding-mode style corrector.

    f     : function propagating the state one step (may be nonlinear or imprecise)
    C     : measurement matrix (all states should be measured, directly or via a pseudo-inverse)
    gamma : convergence rate in [0, 1)
    psi   : smoothing boundary width per measurement; None keeps the raw (chattering) switch
    """
    y, C = _prep(y, C)
    Ci = np.linalg.pinv(C)
    x = np.array(x0, float)
    X = np.zeros((len(y), len(x)))
    e_post = np.zeros(y.shape[1])
    for k in range(len(y)):
        if k:
            x = f(x)
        e = y[k] - C @ x
        sw = np.sign(e) if psi is None else np.clip(e / np.asarray(psi, float), -1, 1)
        x = x + Ci @ ((np.abs(e) + gamma * np.abs(e_post)) * sw)
        e_post = y[k] - C @ x
        X[k] = x
    return Track(X, None)
