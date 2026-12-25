"""Detection theory: test statistics, thresholds and exact performance."""
from math import comb

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import brentq
from scipy.stats import chi2, f as fdist, ncf, ncx2

from .signals import qfunc, qinv


# ---------------------------------------------------------------- ROC helpers
def roc(t0, t1, n=400):
    """Empirical ROC (pfa, pd) from statistics simulated under H0 and H1."""
    t0, t1 = np.sort(t0), np.sort(t1)
    pfa = np.logspace(-np.log10(len(t0)), 0, n)
    thr = np.quantile(t0, 1 - pfa)
    return pfa, 1 - np.searchsorted(t1, thr, side="right") / len(t1)


def bayes_threshold(p0, c00=0.0, c01=1.0, c10=1.0, c11=0.0):
    """Likelihood-ratio threshold that minimises Bayes risk; cij = cost of deciding i when j is true."""
    return (c10 - c00) * p0 / ((c01 - c11) * (1 - p0))


# ---------------------------------------------------------------- known signals
def matched_filter(x, s, C=None):
    """Statistic s^H C^-1 x (C = noise covariance; white when omitted). ``x`` may hold rows of data.

    Complex data give a complex result: take ``.real`` when the phase is known and
    ``abs() ** 2`` when it is not.
    """
    w = np.asarray(s) if C is None else cho_solve(cho_factor(C), s)
    return np.asarray(x) @ np.conj(w)


def deflection(s, var=1.0, C=None):
    """d^2, the squared mean shift over variance: energy/noise ratio for a known signal."""
    s = np.asarray(s)
    return np.vdot(s, s).real / var if C is None else np.vdot(s, cho_solve(cho_factor(C), s)).real


def pd_known(d2, pfa):
    """Pd of the clairvoyant matched filter: Q(Qinv(pfa) - d)."""
    return qfunc(qinv(pfa) - np.sqrt(d2))


def pd_coherent(snr, pfa, n=1):
    """Pd for ``n`` pulses added in phase, phase known; ``snr`` = pulse energy / complex noise variance."""
    return qfunc(qinv(pfa) - np.sqrt(2 * n * np.asarray(snr, float)))


def pd_noncoherent(snr, pfa, n=1, swerling=0):
    """Pd when the phase is unknown and ``n`` pulse magnitudes-squared are summed.

    swerling 0: steady target. 1: Rayleigh amplitude, fixed over the n pulses.
    2: Rayleigh amplitude, independent from pulse to pulse. ``snr`` is the mean per pulse.
    """
    snr = np.asarray(snr, float)
    thr = chi2.isf(pfa, 2 * n)
    if swerling == 0:
        return ncx2.sf(thr, 2 * n, np.maximum(2 * n * snr, 1e-12))
    if swerling == 2:
        return chi2.sf(thr / (1 + snr), 2 * n)
    if swerling != 1:
        raise ValueError("swerling must be 0, 1 or 2")
    u, w = np.polynomial.laguerre.laggauss(80)     # average the steady-target Pd over exponential power
    return np.sum(w * ncx2.sf(thr, 2 * n, np.maximum(2 * n * snr[..., None] * u, 1e-12)), axis=-1)


# ---------------------------------------------------------------- random signals
def energy_detector(var, N, pfa, var_s=None):
    """Threshold on sum x^2 for the energy detector and, given signal variance, its Pd."""
    thr = var * chi2.isf(pfa, N)
    return thr if var_s is None else (thr, chi2.sf(thr / (var + var_s), N))


def estimator_correlator(x, Cs, var):
    """x' Cs (Cs + var I)^-1 x : correlate the data with the Wiener estimate of the signal."""
    x = np.atleast_2d(x)
    W = Cs @ np.linalg.inv(Cs + var * np.eye(len(Cs)))
    return np.einsum("ij,jk,ik->i", x, W, x)


# ---------------------------------------------------------------- unknown parameters (GLRT)
def glrt_linear(x, H, var=None):
    """GLRT for theta = 0 against theta != 0 in x = H theta + WGN.

    Known ``var``: chi-square statistic. Unknown: F statistic, which is CFAR in the noise power.
    ``x`` may hold one record per row. Complex data are handled (the known-variance statistic is
    then doubled so that it is chi-square with 2p degrees of freedom).
    """
    x = np.atleast_2d(x)
    N, p = H.shape
    Qh, _ = np.linalg.qr(H)
    Es = np.sum(np.abs(x @ Qh.conj()) ** 2, axis=1)
    if var is not None:
        return (2 if np.iscomplexobj(x) or np.iscomplexobj(H) else 1) * Es / var
    return (Es / p) / ((np.sum(np.abs(x) ** 2, axis=1) - Es) / (N - p))


def glrt_linear_perf(pfa, p, lam, N=None, complex_data=False):
    """(threshold, Pd) for :func:`glrt_linear`. Give ``N`` for the unknown-variance form.

    lam = |H theta|^2 / var is the noncentrality parameter. A complex problem is a real one
    with twice the parameters, samples and noncentrality; ``complex_data`` applies that.
    """
    if complex_data:
        p, lam, N = 2 * p, 2 * np.asarray(lam), None if N is None else 2 * N
    if N is None:
        thr = chi2.isf(pfa, p)
        return thr, ncx2.sf(thr, p, lam) if np.any(np.asarray(lam) > 0) else chi2.sf(thr, p)
    thr = fdist.isf(pfa, p, N - p)
    return thr, ncf.sf(thr, p, N - p, lam)


def pd_unknown_phase(enr, pfa):
    """Pd for a sinusoid of known frequency, unknown amplitude and phase; enr = N A^2 / (2 var)."""
    return glrt_linear_perf(pfa, 2, enr)[1]


def tone_detector(x, var, pfa):
    """GLRT for a real tone of unknown frequency: the periodogram peak on the FFT grid.

    Returns (detected, frequency, statistic, threshold). The threshold covers the number of
    bins searched, so ``pfa`` is the false-alarm rate of the whole search.
    """
    x = np.asarray(x, float)
    N = len(x)
    I = np.abs(np.fft.rfft(x)) ** 2 / N / var
    last = (N - 1) // 2
    k = 1 + np.argmax(I[1 : last + 1])
    thr = -np.log(-np.expm1(np.log1p(-pfa) / last))
    return bool(I[k] > thr), k / N, I[k], thr


# ---------------------------------------------------------------- Rao and Wald tests
def rao_test(score, fim):
    """Rao (score) test statistic g' I^-1 g, both evaluated under H0. No MLE is needed."""
    score = np.atleast_1d(score)
    return score @ np.linalg.solve(np.atleast_2d(fim), score)


def wald_test(theta_hat, fim, theta0=0.0):
    """Wald test statistic (theta^ - theta0)' I(theta^) (theta^ - theta0)."""
    e = np.atleast_1d(theta_hat) - theta0
    return e @ np.atleast_2d(fim) @ e


def rao_linear(x, H, score, info):
    """Rao test for theta = 0 in x = H theta + IID noise with any smooth PDF p(w).

    score : the function -p'(w)/p(w), applied to each sample (w / var for Gaussian noise)
    info  : its mean square, the Fisher information for a shift in one sample
    The statistic is asymptotically chi-square with p degrees of freedom under H0.
    """
    Qh, _ = np.linalg.qr(H)
    return np.sum((score(np.atleast_2d(x)) @ Qh) ** 2, axis=1) / info


# ---------------------------------------------------------------- CFAR
def _pfa_so(T, n):
    return 2 * sum(comb(n - 1 + i, i) * (2 + T) ** -(n + i) for i in range(n))


def cfar_scale(kind, n_train, pfa, k=None):
    """Multiplier on the noise estimate giving ``pfa`` in exponential (square-law) noise.

    ``n_train`` counts all training cells. kind: 'ca', 'go', 'so' or 'os' (k-th ordered cell).
    """
    n = n_train // 2
    if kind == "ca":
        return n_train * (pfa ** (-1 / n_train) - 1)
    if kind == "so":
        g = lambda T: np.log(_pfa_so(T, n)) - np.log(pfa)
    elif kind == "go":
        g = lambda T: np.log(max(2 * (1 + T) ** -n - _pfa_so(T, n), 1e-300)) - np.log(pfa)
    elif kind == "os":
        k = k or int(0.75 * n_train)
        i = np.arange(k)
        g = lambda T: -np.sum(np.log1p(T / (n_train - i))) - np.log(pfa)
    else:
        raise ValueError(f"unknown CFAR kind {kind!r}")
    T = brentq(g, 1e-9, 1e4)
    return T if kind == "os" else T * n


def cfar(power, n_train=32, n_guard=4, pfa=1e-4, kind="ca", k=None):
    """Sliding-window CFAR on a 1-D square-law power profile.

    ``n_train`` and ``n_guard`` are totals, split evenly either side of the test cell.
    Returns (detections, threshold); cells without a full window get a NaN threshold.
    """
    p = np.asarray(power, float)
    nt, ng = n_train // 2, n_guard // 2
    n_train = 2 * nt
    k = k or int(0.75 * n_train)
    a = cfar_scale(kind, n_train, pfa, k)
    thr = np.full(len(p), np.nan)
    w = np.lib.stride_tricks.sliding_window_view(p, 2 * (nt + ng) + 1)
    lead, lag = w[:, :nt], w[:, -nt:]
    if kind == "ca":
        z = (lead.sum(1) + lag.sum(1)) / n_train
    elif kind == "go":
        z = np.maximum(lead.mean(1), lag.mean(1))
    elif kind == "so":
        z = np.minimum(lead.mean(1), lag.mean(1))
    else:
        z = np.partition(np.hstack([lead, lag]), k - 1, axis=1)[:, k - 1]
    thr[nt + ng : len(p) - nt - ng] = a * z
    with np.errstate(invalid="ignore"):
        return p > thr, thr


def pd_ca_cfar(snr, n_train, pfa):
    """Pd of cell-averaging CFAR against a Swerling 1 target (linear ``snr``)."""
    a = pfa ** (-1 / n_train) - 1
    return (1 + a / (1 + np.asarray(snr))) ** -float(n_train)


# ---------------------------------------------------------------- non-Gaussian noise, change detection
def laplace_statistics(x, A, scale):
    """Three detectors for a DC level A in Laplacian noise: LRT, weak-signal (sign) and sample mean."""
    x = np.atleast_2d(x)
    return dict(
        lrt=np.sum(np.abs(x) - np.abs(x - A), axis=1) / scale,
        sign=np.sum(np.sign(x), axis=1),
        mean=x.mean(axis=1),
    )


def cusum(x, mu0, mu1, var, thr):
    """Page's test for a known mean change. Returns (alarm index or None, statistic, onset estimate)."""
    s = (mu1 - mu0) / var * (np.asarray(x, float) - (mu0 + mu1) / 2)
    g = np.zeros(len(s))
    onset, start, run = None, 0, 0.0
    for n, v in enumerate(s):
        if run + v <= 0:
            run, start = 0.0, n + 1
        else:
            run += v
        g[n] = run
        if run > thr:
            onset = start
            return n, g[: n + 1], onset
    return None, g, onset


def jump_glrt(x, var, guard=1):
    """GLRT for one jump between two unknown DC levels at an unknown time.

    Returns (time index of the first sample after the jump, statistic for every candidate time).
    """
    x = np.asarray(x, float)
    N = len(x)
    n0 = np.arange(guard, N - guard + 1)
    c = np.cumsum(x)
    m1, m2 = c[n0 - 1] / n0, (c[-1] - c[n0 - 1]) / (N - n0)
    t = np.full(N, 0.0)
    t[n0] = (m1 - m2) ** 2 * n0 * (N - n0) / (N * var)
    return int(np.argmax(t)), t
