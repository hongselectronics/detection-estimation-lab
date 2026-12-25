# %% [markdown]
# # 7. Random signals and unknown parameters
#
# Real signals rarely arrive with a known waveform. Either the signal is random (use its covariance), or it has unknown parameters (estimate them, then
# test). Each piece of missing knowledge costs detection performance, and this tutorial measures how much.
#
# **Read alongside:** Kay II, Ch. 5–8

# %%
import numpy as np
from scipy.stats import chi2
from delab import detection as det, signals as sig
from delab import plotstyle as ps

plt = ps.use()
rng = np.random.default_rng(7)

# %% [markdown]
# ## Random signal: energy detector or estimator-correlator
#
# If the signal looks like white noise, all you can measure is energy. If its samples are correlated, first form the Wiener estimate
# $\hat{\mathbf s}=\mathbf C_s(\mathbf C_s+\sigma^2\mathbf I)^{-1}\mathbf x$ and then correlate it with the data, just as a matched filter would.

# %%
N, M = 50, 20_000
Cs = 0.6 * sig.cov_toeplitz(0.95 ** np.arange(N))
w0, w1 = rng.standard_normal((M, N)), rng.standard_normal((M, N))
s = sig.correlated(Cs, M, rng)
fig, ax = plt.subplots()
ax.semilogx(*det.roc(det.estimator_correlator(w0, Cs, 1), det.estimator_correlator(w1 + s, Cs, 1)), color=ps.BLUE,
            label="estimator-correlator")
ax.semilogx(*det.roc((w0**2).sum(1), ((w1 + s) ** 2).sum(1)), color=ps.ORANGE, label="energy detector")
ax.set(title="A slowly varying random signal, -2.2 dB SNR", xlabel="$P_{FA}$", ylabel="$P_D$")
ax.legend()
plt.show()

# %% [markdown]
# ## The generalised likelihood ratio test
#
# Replace unknowns by their maximum likelihood estimates under each hypothesis. For the linear model with known noise variance,
#
# $$T=\frac{\|\mathbf H\hat{\boldsymbol\theta}\|^2}{\sigma^2}\;\sim\;\chi^2_p(\lambda),\qquad \lambda=\frac{\|\mathbf H\boldsymbol\theta\|^2}{\sigma^2}$$
#
# with $\lambda=0$ under $\mathcal H_0$. The more parameters $p$ you fit, the more noise energy leaks into the statistic.

# %%
enr = np.linspace(0, 20, 200)
lam = 10 ** (enr / 10)
pfa = 1e-3
fig, ax = plt.subplots()
ax.plot(enr, det.pd_known(lam, pfa), color=ps.INK, label="everything known")
for p, c in ((1, ps.BLUE), (2, ps.ORANGE), (10, ps.AQUA)):
    ax.plot(enr, det.glrt_linear_perf(pfa, p, lam)[1], color=c, label=f"{p} unknown parameter{'s' if p > 1 else ''}")
ax.set(title="The price of ignorance, $P_{FA}=10^{-3}$", xlabel="energy-to-noise ratio (dB)", ylabel="$P_D$")
ax.legend()
plt.show()
for p in (1, 2, 10):
    need = enr[np.searchsorted(det.glrt_linear_perf(pfa, p, lam)[1], 0.9)] - enr[np.searchsorted(det.pd_known(lam, pfa), 0.9)]
    print(f"{p:2d} unknown: {need:.1f} dB extra for Pd = 0.9")

# %% [markdown]
# ## A tone of unknown frequency
#
# Amplitude, phase and frequency unknown: the GLRT is the peak of the periodogram. Searching $M$ bins offers $M$ chances of a false alarm, so the
# threshold must rise. Without that correction the false-alarm rate is wildly wrong.

# %%
N, pfa = 256, 0.01
trials = [det.tone_detector(rng.standard_normal(N), 1.0, pfa) for _ in range(4000)]
peak = np.array([t[2] for t in trials])
print(f"single-bin threshold {-np.log(pfa):.2f} -> actual Pfa {np.mean(peak > -np.log(pfa)):.3f}")
print(f"search threshold     {trials[0][3]:.2f} -> actual Pfa {np.mean(peak > trials[0][3]):.4f}  (wanted {pfa})")

for f0, name in ((40 / N, "on a bin centre"), (40.5 / N, "halfway between bins")):
    n = np.arange(N)
    hit = np.mean([det.tone_detector(0.45 * np.cos(2 * np.pi * f0 * n + rng.uniform(0, 6.28)) + rng.standard_normal(N), 1.0, pfa)[0]
                   for _ in range(3000)])
    print(f"tone {name:22s} Pd = {hit:.2f}")

# %% [markdown]
# The second loss is *scalloping*: a tone between bins splits its energy. Zero-padding recovers most of it.
#
# ## Three tests that agree in the limit
#
# The GLRT needs the maximum likelihood estimate. Two relatives ask slightly different questions:
#
# - **Wald:** estimate the parameter, then ask how many standard errors it sits from zero, $T_W=\hat{\boldsymbol\theta}^T\mathbf I(\hat{\boldsymbol\theta})\hat{\boldsymbol\theta}$
# - **Rao:** stay at $\boldsymbol\theta=\mathbf 0$ and ask how steeply the likelihood climbs away from it, $T_R=\mathbf g^T\mathbf I^{-1}(\mathbf 0)\,\mathbf g$ with $\mathbf g$ the gradient of the log-likelihood
#
# Rao needs no estimate at all, which matters when the MLE is expensive. For large records all three are $\chi^2$ under $\mathcal H_0$ and
# perform alike. Here they look for a DC level of unknown size in Laplacian noise, where the MLE is the median and the Rao test only counts signs.

# %%
N, A = 200, 0.2
H1 = np.ones((N, 1))


def three_tests(x):
    med = np.median(x, axis=1)
    return {"GLRT": 2 * (np.abs(x).sum(1) - np.abs(x - med[:, None]).sum(1)), "Wald": N * med**2,
            "Rao": det.rao_linear(x, H1, np.sign, 1.0)}


t0, t1 = three_tests(rng.laplace(size=(20_000, N))), three_tests(A + rng.laplace(size=(20_000, N)))
thr = chi2.isf(0.01, 1)
print("test    Pfa (design 0.010)     Pd")
for k in t0:
    print(f"{k:5s} {np.mean(t0[k] > thr):12.4f} {np.mean(t1[k] > thr):13.3f}")

# %% [markdown]
# With 200 samples the agreement is only approximate. Wald runs above its design false-alarm rate, which flatters its detection
# figure, and Rao's count of signs moves in steps, so it lands just under. `det.roc` compares them fairly.
#
# ## Try it
#
# 1. Give the estimator-correlator the wrong correlation (0.5 instead of 0.95). Does it still beat the energy detector?
# 2. Add zero-padding to the tone search. The extra bins are correlated with the originals, so how should the threshold change?
# 3. Derive the GLRT for a DC level of known sign. Why does it do better than the two-sided version?
