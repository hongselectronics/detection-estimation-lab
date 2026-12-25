"""Sensor arrays: beamforming, direction finding and adaptive detection on a uniform line array.

Snapshots are rows, so ``X`` has shape (snapshots, elements). Angles are in radians from broadside
and ``d`` is the element spacing in wavelengths. Noise is circular complex with variance ``var``
per element.
"""
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.stats import beta as beta_dist

from .signals import cwhite


def steering(theta, m, d=0.5):
    """Steering vector(s) a(theta) with elements exp(j 2 pi d k sin(theta)), k = 0..m-1."""
    theta = np.asarray(theta, float)
    return np.exp(2j * np.pi * d * np.sin(theta)[..., None] * np.arange(m))


def covariance(thetas, powers, m, var=1.0, d=0.5, coherent=False):
    """Exact array covariance for plane waves in white noise.

    ``coherent`` makes every source a scaled copy of one waveform (multipath), so the signal
    part has rank one however many arrivals there are.
    """
    A = steering(np.atleast_1d(thetas), m, d)
    p = np.broadcast_to(np.asarray(powers, float), len(A))
    if coherent:
        c = np.sqrt(p) * np.exp(1j * np.arange(len(A)))
        S = np.outer(c, c.conj())
    else:
        S = np.diag(p)
    return A.T @ S @ A.conj() + var * np.eye(m)


def snapshots(thetas, powers, m, n, var=1.0, d=0.5, coherent=False, rng=None):
    """Simulate ``n`` snapshots of plane waves from ``thetas`` with the given powers."""
    rng = np.random.default_rng(rng)
    A = steering(np.atleast_1d(thetas), m, d)
    s = cwhite((n, len(A)), 1.0, rng)
    if coherent:
        s = s[:, :1] * np.exp(1j * np.arange(len(A)))
    return (s * np.sqrt(np.broadcast_to(powers, len(A)))) @ A + cwhite((n, m), var, rng)


def scm(X):
    """Sample covariance matrix, the average of x x^H over snapshots."""
    X = np.asarray(X)
    return X.T @ X.conj() / len(X)


def _quad(A, M):
    return np.einsum("gi,ij,gj->g", A.conj(), M, A).real


# ---------------------------------------------------------------- spatial spectra
def bartlett(R, grid, d=0.5):
    """Conventional beamformer power at each angle in ``grid``. Resolution is one beamwidth."""
    m = len(R)
    return _quad(steering(grid, m, d), R) / m**2


def capon(R, grid, d=0.5, loading=0.0):
    """Minimum-variance (Capon) spectrum 1 / (a^H R^-1 a)."""
    m = len(R)
    return 1 / _quad(steering(grid, m, d), np.linalg.inv(R + loading * np.eye(m)))


def music(R, k, grid, d=0.5):
    """MUSIC pseudo-spectrum for ``k`` sources. Peaks mark directions; heights are not powers."""
    m = len(R)
    En = np.linalg.eigh(R)[1][:, : m - k]
    return 1 / np.sum(np.abs(steering(grid, m, d).conj() @ En) ** 2, axis=1)


def _angles(z, d):
    return np.sort(np.arcsin(np.clip(np.angle(z) / (2 * np.pi * d), -1, 1)))


def root_music(R, k, d=0.5):
    """Directions of ``k`` sources from the roots of the MUSIC polynomial (no grid needed)."""
    m = len(R)
    En = np.linalg.eigh(R)[1][:, : m - k]
    C = En @ En.conj().T
    z = np.roots([np.trace(C, offset=l) for l in range(m - 1, -m, -1)])
    z = z[np.abs(z) < 1]
    return _angles(z[np.argsort(1 - np.abs(z))[:k]], d)


def esprit(R, k, d=0.5):
    """Directions of ``k`` sources from the shift between two overlapping subarrays."""
    Es = np.linalg.eigh(R)[1][:, -k:]
    return _angles(np.linalg.eigvals(np.linalg.lstsq(Es[:-1], Es[1:], rcond=None)[0]), d)


def n_sources(R, n, criterion="mdl"):
    """Estimate the number of sources from the eigenvalues of a covariance of ``n`` snapshots."""
    lam = np.maximum(np.sort(np.linalg.eigvalsh(R))[::-1], 1e-300)
    m = len(lam)
    score = []
    for k in range(m):
        tail = lam[k:]
        L = -n * (m - k) * (np.mean(np.log(tail)) - np.log(np.mean(tail)))
        free = k * (2 * m - k)
        score.append(L + 0.5 * free * np.log(n) if criterion == "mdl" else 2 * L + 2 * free)
    return int(np.argmin(score))


def spatial_smooth(R, sub, forward_backward=True):
    """Average the covariance over overlapping subarrays of ``sub`` elements.

    This restores the rank that coherent arrivals destroy, at the price of a shorter array.
    """
    m = len(R)
    Rs = np.mean([R[i : i + sub, i : i + sub] for i in range(m - sub + 1)], axis=0)
    return (Rs + Rs[::-1, ::-1].conj()) / 2 if forward_backward else Rs


def crlb_doa(theta, snr, m, n, d=0.5, stochastic=True):
    """CRLB (rad^2) on the direction of a single source; ``snr`` is per element, linear.

    ``stochastic`` treats the waveform as random noise, which adds the factor 1 + 1/(m snr).
    """
    v = 6 / (n * snr * m * (m**2 - 1))
    if stochastic:
        v = v * (1 + 1 / (m * snr))
    return v / (2 * np.pi * d * np.cos(theta)) ** 2


# ---------------------------------------------------------------- adaptive beamforming
def mvdr_weights(R, theta, d=0.5, loading=0.0):
    """Weights that pass direction ``theta`` with unit gain and minimise everything else.

    Form the beam with ``X @ w.conj()``. ``loading`` adds a multiple of the identity to R,
    the standard protection against too few snapshots and pointing errors.
    """
    m = len(R)
    a = steering(theta, m, d)
    w = np.linalg.solve(R + loading * np.eye(m), a)
    return w / (a.conj() @ w)


def pattern(w, grid, d=0.5):
    """Power response |w^H a(theta)|^2 of a weight vector over ``grid``."""
    return np.abs(steering(grid, len(w), d) @ np.conj(w)) ** 2


def sinr(w, theta, power, Rn, d=0.5):
    """Output signal to interference-plus-noise ratio for a source at ``theta``; Rn excludes it."""
    a = steering(theta, len(w), d)
    return power * np.abs(np.vdot(w, a)) ** 2 / np.vdot(w, Rn @ w).real


# ---------------------------------------------------------------- adaptive detection
def _parts(x, s, R):
    x = np.asarray(x)
    s = np.broadcast_to(s, x.shape)
    Rs = np.linalg.solve(R, s[..., None])[..., 0]
    return np.abs(np.sum(Rs.conj() * x, axis=-1)) ** 2, np.sum(Rs.conj() * s, axis=-1).real


def amf(x, s, R):
    """Adaptive matched filter |s^H R^-1 x|^2 / (s^H R^-1 s), with R estimated from training data."""
    num, den = _parts(x, s, R)
    return num / den


def kelly(x, s, R, K):
    """Kelly's GLRT for a signal along ``s``; R is the sample covariance of ``K`` training snapshots."""
    x = np.asarray(x)
    num, den = _parts(x, s, R)
    xRx = np.sum(x.conj() * np.linalg.solve(R, x[..., None])[..., 0], axis=-1).real
    return num / (den * (K + xRx))


def adaptive_threshold(kind, m, K, pfa):
    """Threshold for :func:`amf` or :func:`kelly` with ``m`` elements and ``K`` training snapshots.

    Neither threshold depends on the true covariance: both detectors are CFAR.
    """
    L = K - m + 1
    if kind == "kelly":
        return 1 - pfa ** (1 / L)
    if kind != "amf":
        raise ValueError(f"unknown detector {kind!r}")
    rho = beta_dist(L + 1, m - 1)
    f = lambda le: quad(lambda r: (1 + np.exp(le) * r) ** -L * rho.pdf(r), 0, 1)[0] - pfa
    return K * np.exp(brentq(f, -10, 15))
