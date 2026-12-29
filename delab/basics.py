"""First steps: the g-h filter, the discrete Bayes filter and one-dimensional Gaussians.

These are the ideas the Kalman filter is assembled from, written to be read before anything else
in the toolbox. Everything here is scalar or a plain histogram.
"""
import numpy as np

from .kalman import steady_state
from .models import constant_velocity


def gh_filter(z, x0, dx0, g, h, dt=1.0):
    """g-h (alpha-beta) filter. Returns (estimates, rate estimates, predictions).

    Each step predicts with the current rate, then moves the estimate a fraction ``g`` of the
    way to the measurement and corrects the rate by a fraction ``h`` of the same surprise.
    """
    x, dx = float(x0), float(dx0)
    xs, dxs, preds = [], [], []
    for zk in np.asarray(z, float):
        pred = x + dx * dt
        r = zk - pred                      # the residual: how wrong the prediction was
        x = pred + g * r
        dx = dx + h * r / dt
        xs.append(x), dxs.append(dx), preds.append(pred)
    return np.array(xs), np.array(dxs), np.array(preds)


def gh_from_noise(q, r, dt=1.0):
    """The (g, h) that a Kalman filter settles to for a constant-velocity model.

    q is the intensity of the random acceleration and r the measurement variance. This is the
    link between the two filters: Kalman computes the gains that the g-h filter asks you to pick.
    """
    F, Q = constant_velocity(dt, q)
    K, _ = steady_state(F, [[1.0, 0.0]], Q, [[r]])
    return float(K[0, 0]), float(K[1, 0] * dt)


def bayes_update(belief, likelihood):
    """Discrete Bayes update: multiply the belief by the likelihood of the reading, then normalise."""
    post = np.asarray(belief, float) * np.asarray(likelihood, float)
    return post / post.sum()


def bayes_predict(belief, move, kernel=(1.0,), wrap=True):
    """Discrete Bayes prediction: shift the belief by ``move`` cells and blur it with ``kernel``.

    ``kernel`` holds the probabilities of landing short, on target and long, centred on its
    middle entry; it must sum to one. With ``wrap`` the world is a loop.
    """
    belief, kernel = np.asarray(belief, float), np.asarray(kernel, float)
    c = len(kernel) // 2
    out = np.zeros_like(belief)
    for j, p in enumerate(kernel):
        s = move + j - c
        if wrap:
            out += p * np.roll(belief, s)
        elif s >= 0:
            out[s:] += p * belief[: len(belief) - s]
        else:
            out[:s] += p * belief[-s:]
    return out / out.sum()


def gaussian_multiply(m1, v1, m2, v2):
    """Mean and variance of the product of two Gaussian densities (the measurement update)."""
    return (v2 * m1 + v1 * m2) / (v1 + v2), v1 * v2 / (v1 + v2)


def gaussian_add(m1, v1, m2, v2):
    """Mean and variance of the sum of two independent Gaussian variables (the prediction)."""
    return m1 + m2, v1 + v2


def kalman_1d(z, x0, P0, q, r, u=0.0):
    """One-dimensional Kalman filter for x[k] = x[k-1] + u + noise(q), z[k] = x[k] + noise(r).

    ``u`` is the known movement per step, a number or one value per step. A NaN measurement is
    skipped. Returns a dict of arrays: x and P after each update, prior_x and prior_P before it,
    and the Kalman gain K.
    """
    z = np.asarray(z, float)
    u = np.broadcast_to(u, len(z))
    x, P = float(x0), float(P0)
    out = dict(x=[], P=[], prior_x=[], prior_P=[], K=[])
    for k, zk in enumerate(z):
        if k:
            x, P = gaussian_add(x, P, u[k - 1], q)
        out["prior_x"].append(x), out["prior_P"].append(P)
        K = P / (P + r) if np.isfinite(zk) else 0.0
        if np.isfinite(zk):
            x, P = x + K * (zk - x), (1 - K) * P
        out["x"].append(x), out["P"].append(P), out["K"].append(K)
    return {k: np.array(v) for k, v in out.items()}


def covariance_ellipse(mean, P, nsig=1.0, n=120):
    """Points on the ``nsig``-sigma ellipse of a 2-D Gaussian, as an array of shape (n, 2)."""
    a = np.linspace(0, 2 * np.pi, n)
    return np.asarray(mean, float) + nsig * np.column_stack([np.cos(a), np.sin(a)]) @ np.linalg.cholesky(np.atleast_2d(P)).T
