"""Sequential Monte Carlo in depth: importance sampling, resampling schemes, importance densities,
the auxiliary particle filter, kernel density estimates and particle MAP (Viterbi) sequences.

The model is that of :mod:`delab.nonlinear`:  x[k] = f(x[k-1]) + w,  y[k] = h(x[k]) + v, with
w ~ N(0, Q) and, unless ``loglik`` is supplied, v ~ N(0, R). ``f`` and ``h`` act on the last axis.
A row of NaN in ``y`` means "no measurement".
"""
import numpy as np

from .kalman import Track, _prep
from .nonlinear import _call, _sub


def ess(w):
    """Effective sample size of normalised weights: M when uniform, 1 when one weight has it all."""
    return 1.0 / np.sum(np.square(w))


def normalize(logw):
    """Turn log-weights into (normalised weights, log of their mean before normalising)."""
    top = np.max(logw)
    w = np.exp(logw - top)
    s = w.sum()
    return w / s, top + np.log(s / len(w))


def importance_sample(logtarget, sample, logproposal, M, rng=None):
    """Self-normalised importance sampling.

    logtarget   log of the target density, possibly missing its normalising constant
    sample      sample(M, rng) -> M draws from the proposal
    logproposal log density of the proposal
    Returns (x, w, log_Z): the draws, their normalised weights, and the log of the estimated
    normalising constant of the target. E[g(X)] is then estimated by ``w @ g(x)``.
    """
    rng = np.random.default_rng(rng)
    x = sample(M, rng)
    w, log_z = normalize(logtarget(x) - logproposal(x))
    return x, w, log_z


def resample(w, rng=None, scheme="systematic"):
    """Indices of a resampled population. Every scheme keeps particle i an average of M w[i] times.

    multinomial  M independent draws: simplest, noisiest
    stratified   one draw in each of M equal strata
    systematic   one draw, repeated at spacing 1/M: the usual choice
    residual     floor(M w[i]) copies for certain, the remainder by multinomial draws
    """
    rng = np.random.default_rng(rng)
    w = np.asarray(w, float)
    M = len(w)

    def draw(p, u):
        c = np.cumsum(p)
        c[-1] = 1.0
        return np.searchsorted(c, u)

    if scheme == "multinomial":
        return draw(w, rng.random(M))
    if scheme == "stratified":
        return draw(w, (np.arange(M) + rng.random(M)) / M)
    if scheme == "systematic":
        return draw(w, (np.arange(M) + rng.random()) / M)
    if scheme != "residual":
        raise ValueError(f"unknown resampling scheme {scheme!r}")
    n = np.floor(M * w).astype(int)
    idx, rest = np.repeat(np.arange(M), n), M - n.sum()
    if rest:
        r = M * w - n
        idx = np.concatenate([idx, draw(r / r.sum(), rng.random(rest))])
    return idx


def kde(x, w, grid, bandwidth=None):
    """Weighted Gaussian kernel density estimate of scalar particles, evaluated on ``grid``.

    The default bandwidth is Silverman's rule with the effective sample size. It assumes one
    hump and smooths away separate modes; pass a smaller ``bandwidth`` when you expect several.
    """
    x, w, grid = np.ravel(x), np.ravel(w), np.asarray(grid, float)
    if bandwidth is None:
        m = w @ x
        order = np.argsort(x)
        q25, q75 = np.interp([0.25, 0.75], np.cumsum(w[order]), x[order])
        bandwidth = 0.9 * min(np.sqrt(w @ (x - m) ** 2), (q75 - q25) / 1.34) * ess(w) ** -0.2
    z = (grid[:, None] - x) / bandwidth
    return np.exp(-0.5 * z**2) @ w / (bandwidth * np.sqrt(2 * np.pi))


# ---------------------------------------------------------------- pieces shared by the filters
def _gauss_logpdf(e, Ci, logdet):
    return -0.5 * (np.einsum("...i,ij,...j->...", e, Ci, e) + logdet)


def _loglik(y, h, R, residual, loglik):
    """Return a function X -> log p(y | X) for one measurement, or None when y is missing."""
    if not np.all(np.isfinite(y)):
        return None
    if loglik is not None:
        return lambda X: loglik(y, X)
    Ri, logdet = np.linalg.inv(R), np.linalg.slogdet(2 * np.pi * R)[1]
    return lambda X: _gauss_logpdf(residual(y, h(X)), Ri, logdet)


def _jac(h, X, residual, eps=1e-6):
    """Jacobian of h at every particle, shape (M, m, n), by central differences on the whole cloud."""
    cols = []
    for i in range(X.shape[1]):
        d = np.zeros_like(X)
        d[:, i] = eps * np.maximum(1.0, np.abs(X[:, i]))
        cols.append(residual(h(X + d), h(X - d)) / (2 * d[:, i : i + 1]))
    return np.stack(cols, axis=-1)


def _linearise(h, mu, y, residual):
    """Jacobian of h at each predicted particle and the residual y - h(mu)."""
    return _jac(h, mu, residual), residual(y, h(mu))


def _predictive(H, e, Q, R):
    """log p(y | x[k-1]) for each particle, with h linearised: N(e; 0, H Q H' + R)."""
    S = np.einsum("aij,jk,alk->ail", H, Q, H) + R
    return -0.5 * (np.einsum("ai,ai->a", e, np.linalg.solve(S, e[..., None])[..., 0]) + np.linalg.slogdet(2 * np.pi * S)[1])


def _optimal(mu, H, e, Qi, Ri, rng):
    """Draw from the Gaussian approximation to p(x[k] | x[k-1], y[k]); returns (draws, log density)."""
    M, n = mu.shape
    S = np.linalg.inv(Qi + np.einsum("aji,jk,akl->ail", H, Ri, H))
    m = mu + np.einsum("aij,akj,kl,al->ai", S, H, Ri, e)
    L = np.linalg.cholesky(S)
    z = rng.standard_normal((M, n))
    logq = -0.5 * np.sum(z**2, axis=1) - np.sum(np.log(np.diagonal(L, axis1=1, axis2=2)), axis=1) - 0.5 * n * np.log(2 * np.pi)
    return m + np.einsum("aij,aj->ai", L, z), logq


def fixed_proposal(mean, cov):
    """An importance density N(mean, cov) that ignores both the last state and the measurement.

    It is the simplest density to reason about and almost always a poor one: use it to see why
    a proposal has to follow the state.
    """
    mean, L = np.asarray(mean, float), np.linalg.cholesky(np.atleast_2d(cov))
    const = np.sum(np.log(np.diag(L))) + 0.5 * len(mean) * np.log(2 * np.pi)

    def proposal(x_prev, y, k, rng):
        z = rng.standard_normal(x_prev.shape)
        return mean + z @ L.T, -0.5 * np.sum(z**2, axis=1) - const

    return proposal


def _summarise(o, k, X, w, keep):
    o.x[k] = w @ X
    d = X - o.x[k]
    o.P[k] = d.T @ (w[:, None] * d)
    o.extra["ess"][k] = ess(w)
    if keep:
        o.extra["clouds"].append((X.copy(), w.copy()))


# ---------------------------------------------------------------- particle filters
def sir(y, f, h, Q, R, sampler, M=1000, proposal="prior", scheme="systematic", ess_min=0.5,
        residual=_sub, timed=False, loglik=None, rng=None, keep=False):
    """Sequential importance sampling with resampling, for a choice of importance density.

    sampler   sampler(M, rng) -> (M, n) draws of x[0] from its prior
    proposal  "prior"       draw from the dynamics and weight by the likelihood (bootstrap filter)
              "linearized"  Gaussian approximation to p(x[k] | x[k-1], y[k]) from linearising h
                            about f(x[k-1]); it is exactly the optimal density when h is linear
              callable      proposal(x_prev, y, k, rng) -> (x, log q(x | x_prev, y))
    ess_min   resample when the effective sample size drops below this fraction of M
              (0 never resamples, which is plain sequential importance sampling; 1 always does)
    keep      store every cloud and its weights, before resampling, in ``extra["clouds"]``

    Returns a Track with the weighted mean and covariance, ``loglik`` (an estimate of the log
    marginal likelihood of the data) and ``extra["ess"]``.
    """
    rng = np.random.default_rng(rng)
    y, Q, R = _prep(y, Q, R)
    n, T = len(Q), len(y)
    Lq = np.linalg.cholesky(Q)
    Qi, Ri, logdet_q = np.linalg.inv(Q), np.linalg.inv(R), np.linalg.slogdet(2 * np.pi * Q)[1]
    X = sampler(M, rng)
    logw = np.full(M, -np.log(M))
    o = Track(np.zeros((T, n)), np.zeros((T, n, n)), extra=dict(ess=np.zeros(T), clouds=[]))
    for k in range(T):
        ll = _loglik(y[k], h, R, residual, loglik)
        inc = np.zeros(M)
        if k:
            mu = _call(f, X, k, timed)
            if ll is None or proposal == "prior":
                X = mu + rng.standard_normal((M, n)) @ Lq.T
            else:
                if proposal == "linearized":
                    X, logq = _optimal(mu, *_linearise(h, mu, y[k], residual), Qi, Ri, rng)
                else:
                    X, logq = proposal(X, y[k], k, rng)
                inc = _gauss_logpdf(X - mu, Qi, logdet_q) - logq
        if ll is not None:
            inc = inc + ll(X)
            w, step = normalize(logw + inc)
            o.loglik += step + np.log(M)          # log of the sum over particles of W[k-1] * increment
            logw = np.log(np.maximum(w, 1e-300))
        else:
            w = np.exp(logw)
        _summarise(o, k, X, w, keep)
        if o.extra["ess"][k] < ess_min * M:
            X = X[resample(w, rng, scheme)]
            logw = np.full(M, -np.log(M))
    return o


def auxiliary_pf(y, f, h, Q, R, sampler, M=1000, lookahead="mean", proposal="prior", scheme="systematic",
                 residual=_sub, timed=False, loglik=None, rng=None, keep=False):
    """Auxiliary particle filter: look at the next measurement before choosing whom to propagate.

    Each particle is scored by how well it is expected to explain y[k]. Survivors are drawn in
    proportion to weight times score, moved forward, and reweighted by what the score got wrong.

    lookahead "mean"        score = likelihood at the predicted state f(x), the original recipe.
                            Good when process noise is small; poor, even harmful, when it is not.
              "predictive"  score = p(y[k] | x[k-1]) with h linearised, which allows for process noise
    proposal  "prior" or "linearized", as in :func:`sir`. With lookahead "predictive" and proposal
              "linearized" the filter is fully adapted: for a linear sensor every weight is equal.
    """
    rng = np.random.default_rng(rng)
    y, Q, R = _prep(y, Q, R)
    n, T = len(Q), len(y)
    Lq = np.linalg.cholesky(Q)
    Qi, Ri, logdet_q = np.linalg.inv(Q), np.linalg.inv(R), np.linalg.slogdet(2 * np.pi * Q)[1]
    X = sampler(M, rng)
    w = np.full(M, 1.0 / M)
    o = Track(np.zeros((T, n)), np.zeros((T, n, n)), extra=dict(ess=np.zeros(T), clouds=[]))
    for k in range(T):
        ll = _loglik(y[k], h, R, residual, loglik)
        if k:
            mu = _call(f, X, k, timed)
            if ll is None:
                X = mu + rng.standard_normal((M, n)) @ Lq.T
            else:
                lin = _linearise(h, mu, y[k], residual) if "predictive" in lookahead or proposal == "linearized" else None
                score = _predictive(*lin, Q, R) if lookahead == "predictive" else ll(mu)
                lam, first = normalize(np.log(np.maximum(w, 1e-300)) + score)
                a = resample(lam, rng, scheme)
                if proposal == "linearized":
                    X, logq = _optimal(mu[a], lin[0][a], lin[1][a], Qi, Ri, rng)
                    fix = _gauss_logpdf(X - mu[a], Qi, logdet_q) - logq
                else:
                    X, fix = mu[a] + rng.standard_normal((M, n)) @ Lq.T, 0.0
                w, second = normalize(ll(X) + fix - score[a])
                o.loglik += first + np.log(M) + second
        elif ll is not None:
            w, step = normalize(ll(X))
            o.loglik += step
        _summarise(o, k, X, w, keep)
    return o


def particle_map(clouds, y, f, h, Q, R, logprior, residual=_sub, timed=False, loglik=None):
    """Most probable state *sequence*, searched over the particle positions by the Viterbi algorithm.

    clouds    list of (particles, weights) from ``sir(..., keep=True)``; only positions are used
    logprior  function giving log p(x[0]) up to a constant
    Returns (path with shape (T, n), log posterior of that path up to a constant). The cost is
    T M^2, so thin the clouds first if M is large. Unlike the posterior mean, the result is
    always a state the model considers plausible, which matters when the posterior has several peaks.
    """
    y, Q, R = _prep(y, Q, R)
    Qi = np.linalg.inv(Q)
    X = clouds[0][0]
    ll = _loglik(y[0], h, R, residual, loglik)
    delta = logprior(X) + (ll(X) if ll else 0.0)
    back = []
    for k in range(1, len(clouds)):
        Xn = clouds[k][0]
        d = Xn[:, None, :] - _call(f, X, k, timed)[None, :, :]
        score = delta[None, :] - 0.5 * np.einsum("abi,ij,abj->ab", d, Qi, d)
        best = np.argmax(score, axis=1)
        ll = _loglik(y[k], h, R, residual, loglik)
        delta = score[np.arange(len(Xn)), best] + (ll(Xn) if ll else 0.0)
        back.append(best)
        X = Xn
    i = int(np.argmax(delta))
    path = [clouds[-1][0][i]]
    for k in range(len(clouds) - 2, -1, -1):
        i = back[k][i]
        path.append(clouds[k][0][i])
    return np.array(path[::-1]), float(np.max(delta))
