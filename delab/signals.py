"""Random signals: generation, second-order statistics and Gaussian tail helpers."""
import numpy as np
from scipy.linalg import toeplitz
from scipy.signal import lfilter
from scipy.stats import norm


def qfunc(x):
    """Right-tail probability of a standard normal, Q(x) = P(Z > x)."""
    return norm.sf(x)


def qinv(p):
    """Inverse of :func:`qfunc`."""
    return norm.isf(p)


def white(n, var=1.0, rng=None):
    """Real white Gaussian noise. ``n`` may be an int or a shape tuple."""
    return np.sqrt(var) * np.random.default_rng(rng).standard_normal(n)


def cwhite(n, var=1.0, rng=None):
    """Circular complex white Gaussian noise with total variance ``var``."""
    rng = np.random.default_rng(rng)
    return np.sqrt(var / 2) * (rng.standard_normal(n) + 1j * rng.standard_normal(n))


def correlated(C, n=1, rng=None):
    """``n`` draws (rows) from N(0, C), built by colouring white noise with a Cholesky factor."""
    L = np.linalg.cholesky(np.atleast_2d(C))
    return np.random.default_rng(rng).standard_normal((n, L.shape[0])) @ L.T


def ar_process(a, n, var=1.0, burn=1000, rng=None):
    """Autoregressive process x[n] = -a1 x[n-1] - ... - ap x[n-p] + u[n], var(u) = ``var``.

    ``a`` holds [a1, ..., ap] in the sign convention of A(z) = 1 + a1 z^-1 + ...
    """
    u = white(n + burn, var, rng)
    return lfilter([1.0], np.r_[1.0, a], u)[burn:]


def ar_psd(a, var, f):
    """PSD of an AR process at normalised frequencies ``f`` (cycles/sample)."""
    a = np.r_[1.0, a]
    E = np.exp(-2j * np.pi * np.outer(f, np.arange(len(a))))
    return var / np.abs(E @ a) ** 2


def ar_autocorr(a, var, nlags):
    """Exact autocorrelation r[0..nlags-1] of a stable AR process (solves Yule-Walker)."""
    a = np.r_[1.0, np.atleast_1d(a)]
    p = len(a) - 1
    M = np.zeros((p + 1, p + 1))
    for k in range(p + 1):
        for i in range(p + 1):
            M[k, abs(k - i)] += a[i]
    r = list(np.linalg.solve(M, np.r_[var, np.zeros(p)]))
    while len(r) < nlags:
        r.append(-np.dot(a[1:], r[-1:-p - 1:-1]))
    return np.array(r[:nlags])


def autocorr(x, nlags, unbiased=False):
    """Sample autocorrelation for lags 0..nlags-1. The biased form is always a valid ACF."""
    x = np.asarray(x)
    N = len(x)
    r = np.array([np.vdot(x[: N - k], x[k:]) for k in range(nlags)])
    r = r / (N - np.arange(nlags)) if unbiased else r / N
    return r if np.iscomplexobj(x) else r.real


def cov_toeplitz(r):
    """Covariance matrix of a wide-sense stationary process from its autocorrelation."""
    return toeplitz(r)


def periodogram(x, nfft=None):
    """Return (f, I) with I(f) = |sum x[n] exp(-j 2 pi f n)|^2 / N. Real input gives f in [0, 0.5]."""
    x = np.asarray(x)
    nfft = nfft or len(x)
    if np.iscomplexobj(x):
        X, f = np.fft.fftshift(np.fft.fft(x, nfft)), np.fft.fftshift(np.fft.fftfreq(nfft))
    else:
        X, f = np.fft.rfft(x, nfft), np.fft.rfftfreq(nfft)
    return f, np.abs(X) ** 2 / len(x)
