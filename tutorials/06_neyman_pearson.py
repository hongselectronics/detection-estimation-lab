# %% [markdown]
# # 6. Neyman-Pearson detection and the matched filter
#
# Is there a signal, or only noise? Two mistakes are possible, a false alarm ($P_{FA}$) and a miss ($1-P_D$), and lowering one raises
# the other. Neyman and Pearson fix $P_{FA}$ and maximise $P_D$. The answer is always a threshold on the likelihood ratio:
#
# $$L(\mathbf x)=\frac{p(\mathbf x;\mathcal H_1)}{p(\mathbf x;\mathcal H_0)} \gtrless \gamma$$
#
# **Read alongside:** Kay II, Ch. 1, 3, 4

# %%
import numpy as np
from delab import detection as det, signals as sig
from delab import plotstyle as ps

plt = ps.use()
rng = np.random.default_rng(6)

# %% [markdown]
# ## The matched filter
#
# For a known signal in white Gaussian noise the likelihood ratio collapses to a correlation, $T=\sum x[n]s[n]$. Performance depends on
# one number, the energy-to-noise ratio $d^2=\mathcal E/\sigma^2$, and not on the shape of the signal:
#
# $$P_D = Q\!\left(Q^{-1}(P_{FA}) - \sqrt{\mathcal E/\sigma^2}\right)$$

# %%
N = 100
n = np.arange(N)
chirp = np.cos(2 * np.pi * (0.02 * n + 0.0012 * n**2)) * np.hanning(N)
chirp *= np.sqrt(9 / (chirp @ chirp))           # energy 9, so d = 3 in unit noise
burst = np.zeros(N)
burst[:9] = 1.0                                 # a completely different shape, same energy
W = rng.standard_normal((50_000, N))
fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.7))
b = np.linspace(-15, 25, 90)
ax[0].hist(W @ chirp, b, density=True, color=ps.H0, alpha=0.6, label="noise only")
ax[0].hist((W + chirp) @ chirp, b, density=True, color=ps.H1, alpha=0.6, label="signal present")
ax[0].set(title="Matched filter output", xlabel="T(x)", ylabel="density")
ax[0].legend()
for s, c, l in ((chirp, ps.BLUE, "chirp"), (burst, ps.ORANGE, "9-sample burst")):
    ax[1].semilogx(*det.roc(W @ s, (W + s) @ s), color=c, label=l)
p = np.logspace(-4, 0, 100)
ax[1].semilogx(p, det.pd_known(9, p), color=ps.INK, ls="--", lw=1.2, label="theory, d = 3")
ax[1].set(title="Same energy, same ROC", xlabel="$P_{FA}$", ylabel="$P_D$")
ax[1].legend()
plt.show()

# %% [markdown]
# ## Coloured noise: whiten first
#
# With covariance $\mathbf C$ the statistic becomes $\mathbf x^T\mathbf C^{-1}\mathbf s$. Now the signal's *shape* does matter, and the best shape puts its energy
# where the noise is weak (the eigenvector of $\mathbf C$ with the smallest eigenvalue).

# %%
C = sig.cov_toeplitz(sig.ar_autocorr([-0.9], 0.19, 32))   # unit variance, low-pass noise
k = np.arange(32)
print("noise is concentrated at low frequency; every signal has unit energy")
for f in (0.02, 0.1, 0.25, 0.45):
    s = np.cos(2 * np.pi * f * k)
    s /= np.linalg.norm(s)
    plain = (s @ s) ** 2 / (s @ C @ s)
    print(f"  tone at f={f:4.2f}:  d^2 plain correlator {plain:6.2f}   generalised matched filter {det.deflection(s, C=C):6.2f}")
w, V = np.linalg.eigh(C)
print(f"  best possible signal:                         {det.deflection(V[:, 0], C=C):6.2f}")

# %% [markdown]
# ## If you know the priors and costs
#
# Bayes detection keeps the same statistic and changes only the threshold. Minimum error probability uses
# $\gamma=P(\mathcal H_0)/P(\mathcal H_1)$.

# %%
d = 2.0
for p0 in (0.5, 0.9, 0.99):
    g = det.bayes_threshold(p0)
    t = np.log(g) / d + d / 2                    # threshold for T ~ N(0,1) or N(d,1)
    pe = p0 * sig.qfunc(t) + (1 - p0) * (1 - sig.qfunc(t - d))
    print(f"P(H0)={p0:4.2f}  threshold {t:5.2f}  Pfa {sig.qfunc(t):.4f}  Pd {sig.qfunc(t-d):.3f}  P(error) {pe:.4f}")

# %% [markdown]
# ## Try it
#
# 1. Mismatch the replica: correlate with a chirp whose rate is 10% off. How many dB of $d^2$ do you lose?
# 2. How much more energy is needed to go from $P_D=0.5$ to $0.9$ at $P_{FA}=10^{-6}$?
# 3. With $P(\mathcal H_0)=0.99$ the best detector has a low $P_D$. Assign a cost to misses that you find reasonable and recompute.
