"""State feedback, observers and LQG: what the state estimate is used for."""
import numpy as np
from scipy.linalg import expm, solve_discrete_are
from scipy.signal import place_poles


def c2d(A, B, dt):
    """Zero-order-hold discretisation of dx/dt = A x + B u."""
    A, B = np.atleast_2d(A), np.atleast_2d(B)
    n, m = B.shape
    M = expm(np.block([[A, B], [np.zeros((m, n + m))]]) * dt)
    return M[:n, :n], M[:n, n:]


def discretize_noise(A, Qc, dt):
    """Van Loan's method: (F, Qd) for dx/dt = A x + w with noise intensity Qc."""
    n = len(A)
    M = expm(np.block([[-A, Qc], [np.zeros((n, n)), A.T]]) * dt)
    F = M[n:, n:].T
    Qd = F @ M[:n, n:]
    return F, (Qd + Qd.T) / 2


def controllability(F, G):
    n = len(F)
    return np.hstack([np.linalg.matrix_power(F, i) @ G for i in range(n)])


def observability(F, H):
    n = len(F)
    return np.vstack([H @ np.linalg.matrix_power(F, i) for i in range(n)])


def dlqr(F, G, Q, R, alpha=1.0):
    """Discrete LQR gain for u = -K x. ``alpha`` > 1 forces all closed-loop poles inside 1/alpha."""
    F, G, Q, R = (np.atleast_2d(np.asarray(m, float)) for m in (F, G, Q, R))
    Fa, Ga = alpha * F, alpha * G
    P = solve_discrete_are(Fa, Ga, Q, R)
    return np.linalg.solve(R + Ga.T @ P @ Ga, Ga.T @ P @ Fa), P


def place_observer(F, H, poles):
    """Predictor-observer gain L so that F - L H has the given poles (pole placement by duality)."""
    return place_poles(np.asarray(F).T, np.asarray(H).T, poles).gain_matrix.T


def augment_disturbance(F, G, H):
    """Append a constant input disturbance d (u + d enters the plant) as an extra state."""
    n, m = G.shape
    Fa = np.block([[F, G], [np.zeros((m, n)), np.eye(m)]])
    return Fa, np.vstack([G, np.zeros((m, m))]), np.hstack([H, np.zeros((len(H), m))])


def simulate_loop(F, G, H, K, L, ref, T, dist=None, u_max=np.inf, Q=None, R=None,
                  use_disturbance=False, rng=None):
    """Single-input output-feedback loop: observer x^ + L(y - H x^), control u = -K(x^ - x_ref) + u_ref.

    With ``use_disturbance`` the observer must be designed (gain L) on the model from
    :func:`augment_disturbance`; its disturbance estimate is then subtracted from the input,
    which removes steady-state error. The observer is fed the *saturated* input, which is what
    prevents windup. Returns dict(x, y, u, d_hat, xhat).
    """
    rng = np.random.default_rng(rng)
    n = len(F)
    Fo, Go, Ho = augment_disturbance(F, G, H) if use_disturbance else (F, G, H)
    # steady state (x_ref, u_ref) that gives unit output
    ss = np.linalg.solve(np.block([[F - np.eye(n), G], [H, np.zeros((1, 1))]]), np.r_[np.zeros(n), 1.0])
    Lq = np.zeros((n, n)) if Q is None else np.linalg.cholesky(Q + 1e-15 * np.eye(n))
    sr = 0.0 if R is None else np.sqrt(np.squeeze(R))
    ref = np.broadcast_to(ref, T)
    dist = np.zeros(T) if dist is None else np.broadcast_to(dist, T)
    x, xh = np.zeros(n), np.zeros(len(Fo))
    out = dict(x=np.zeros((T, n)), y=np.zeros(T), u=np.zeros(T), d_hat=np.zeros(T), xhat=np.zeros((T, n)))
    for k in range(T):
        y = (H @ x)[0] + sr * rng.standard_normal()
        d_hat = xh[n] if use_disturbance else 0.0
        u = (-(K @ (xh[:n] - ss[:n] * ref[k]))[0] + ss[n] * ref[k]) - d_hat
        u = float(np.clip(u, -u_max, u_max))
        for key, v in zip(("x", "y", "u", "d_hat", "xhat"), (x, y, u, d_hat, xh[:n])):
            out[key][k] = v
        xh = Fo @ xh + Go[:, 0] * u + L[:, 0] * (y - (Ho @ xh)[0])
        x = F @ x + G[:, 0] * (u + dist[k]) + Lq @ rng.standard_normal(n)
    return out
