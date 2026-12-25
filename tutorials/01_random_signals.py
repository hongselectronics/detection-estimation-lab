# %% [markdown]
# # 1. Random signals and second-order statistics
#
# Almost everything in this lab rests on two facts: a zero-mean Gaussian process is completely
# described by its autocorrelation, and a linear filter changes that autocorrelation in a
# predictable way. This tutorial makes noise, colours it, and measures what came out.
#
# **Read alongside:** Kay I, App. 1 · Kay II, Ch. 2 · Simon, Ch. 2 · Shmaliy & Zhao, Ch. 2

# %%
import numpy as np
from delab import signals as sig
from delab import plotstyle as ps

plt = ps.use()
rng = np.random.default_rng(1)

# %% [markdown]
# ## Colouring white noise
#
# An autoregressive process feeds its own past back:
#
# $$x[n] = -\sum_{i=1}^{p} a_i\,x[n-i] + u[n], \qquad u[n]\sim\mathcal N(0,\sigma_u^2)$$
#
# Its power spectral density follows from the filter alone:
#
# $$P_{xx}(f) = \frac{\sigma_u^2}{\left|1+\sum_i a_i e^{-j2\pi f i}\right|^2}$$
#
# Complex poles near the unit circle give a narrow resonance.

# %%
pole = 0.95 * np.exp(2j * np.pi * 0.15)
a = np.real(np.poly([pole, pole.conj()]))[1:]
x = sig.ar_process(a, 4096, rng=rng)

f = np.linspace(0, 0.5, 600)
fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.5))
ax[0].plot(x[:200], color=ps.BLUE)
ax[0].set(title="A resonant AR(2) process", xlabel="sample", ylabel="x[n]")
fp, I = sig.periodogram(x)
ax[1].plot(fp, 10 * np.log10(I + 1e-12), color=ps.DATA, lw=0.6, label="periodogram")
ax[1].plot(f, 10 * np.log10(sig.ar_psd(a, 1, f)), color=ps.INK, label="exact PSD")
ax[1].set(title="Spectrum", xlabel="frequency (cycles/sample)", ylabel="dB", ylim=(-30, 40))
ax[1].legend()
plt.show()

# %% [markdown]
# The raw periodogram never settles down. Each bin is (approximately) the true PSD multiplied by an
# exponential random variable, however long the record is. More data gives you more bins, not
# smoother ones, so you have to average.

# %%
for N in (256, 4096, 65536):
    y = sig.ar_process(a, N, rng=rng)
    fp, I = sig.periodogram(y)
    ratio = (I / sig.ar_psd(a, 1, fp))[1:-1]
    seg = y.reshape(16, -1)
    Is = np.mean([sig.periodogram(s)[1] for s in seg], axis=0)
    fs = np.arange(len(Is)) / seg.shape[1]
    r16 = (Is / sig.ar_psd(a, 1, fs))[1:-1]
    print(f"N={N:6d}: std/mean of one periodogram {ratio.std()/ratio.mean():.2f},  16-segment average {r16.std()/r16.mean():.2f}")

# %% [markdown]
# ## Autocorrelation: bias against variance
#
# Dividing by $N$ biases the estimate toward zero at large lags, and dividing by $N-k$ removes the
# bias. The biased version is still the usual choice: its matrix is always positive semidefinite, and its
# large-lag values are far less noisy.

# %%
short = sig.ar_process(a, 100, rng=rng)
lags = 95
fig, ax = plt.subplots()
ax.plot(sig.autocorr(short, lags, unbiased=True), color=ps.ORANGE, label="divide by N-k")
ax.plot(sig.autocorr(short, lags), color=ps.BLUE, label="divide by N")
ax.plot(sig.ar_autocorr(a, 1, lags), color=ps.INK, lw=1.2, ls="--", label="exact")
ax.set(title="Autocorrelation estimated from 100 samples", xlabel="lag", ylabel="r[k]")
ax.legend()
plt.show()
for name, u in (("divide by N", False), ("divide by N-k", True)):
    C = sig.cov_toeplitz(sig.autocorr(short, lags, unbiased=u))
    print(f"{name:14s} smallest eigenvalue of covariance matrix: {np.linalg.eigvalsh(C)[0]:9.3f}")

# %% [markdown]
# ## Try it
#
# 1. Move the pole radius to 0.99. How long must the record be before the spectral peak is resolved?
# 2. Use `sig.correlated` with a covariance built by `sig.cov_toeplitz` and confirm that it draws
#    from the same process as `sig.ar_process`.
# 3. Why does the unbiased estimate produce a negative eigenvalue, and what would break if you passed that
#    matrix to a generalised matched filter?
