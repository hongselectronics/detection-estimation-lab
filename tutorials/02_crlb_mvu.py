# %% [markdown]
# # 2. The Cramér-Rao bound: how good can an estimator be?
#
# Before designing an estimator, ask what the data allow. The Fisher information measures how sharply
# the likelihood changes with the parameter, and its inverse bounds the variance of *every* unbiased
# estimator:
#
# $$\operatorname{var}(\hat\theta_i) \ge \left[\mathbf I^{-1}(\boldsymbol\theta)\right]_{ii},
# \qquad [\mathbf I]_{ij} = -E\!\left[\frac{\partial^2 \ln p(\mathbf x;\boldsymbol\theta)}{\partial\theta_i\,\partial\theta_j}\right]$$
#
# **Read alongside:** Kay I, Ch. 2–3, 5 · Setoodeh, Habibi & Haykin, §4.4

# %%
import numpy as np
from delab import estimation as est, signals as sig
from delab import plotstyle as ps

plt = ps.use()
rng = np.random.default_rng(2)

# %% [markdown]
# ## A signal in white Gaussian noise
#
# When $x[n]=s[n;\boldsymbol\theta]+w[n]$ the information needs only the signal's sensitivity to each parameter:
#
# $$[\mathbf I]_{ij} = \frac{1}{\sigma^2}\sum_n \frac{\partial s[n]}{\partial\theta_i}\frac{\partial s[n]}{\partial\theta_j}$$
#
# So for a sinusoid, frequency sensitivity grows with $n$: late samples have had longer to accumulate phase.
# Summing $n^2$ is what gives the frequency bound its $1/N^3$ behaviour.

# %%
A, f0, phi, var = 1.0, 0.12, 0.4, 0.5
for N in (50, 100, 200, 400):
    n = np.arange(N)
    C = est.crlb_signal(lambda t: t[0] * np.cos(2 * np.pi * t[1] * n + t[2]), [A, f0, phi], var)
    print(f"N={N:4d}  sd(A) >= {C[0,0]**.5:.4f}   sd(f) >= {C[1,1]**.5:.2e}   sd(phase) >= {C[2,2]**.5:.4f} rad")

# %% [markdown]
# Doubling $N$ cuts the amplitude bound by $\sqrt2$ but the frequency bound by about $2\sqrt2$.
#
# ## Does anything reach the bound? The threshold effect
#
# The maximum likelihood estimator does, until the noise grows large enough for some *other* peak of the
# periodogram to win. Below that SNR the error jumps by orders of magnitude, and the CRLB, being a local
# bound, gives no warning.

# %%
N, M = 32, 400
n = np.arange(N)
snr_db = np.arange(-12, 13, 2)
rmse, bound = [], []
for s in snr_db:
    v = 1 / (2 * 10 ** (s / 10))
    fh = np.array([est.mle_sinusoid(np.cos(2 * np.pi * 0.21 * n + rng.uniform(0, 2 * np.pi)) + sig.white(N, v, rng))[1]
                   for _ in range(M)])
    rmse.append(np.sqrt(np.mean((fh - 0.21) ** 2)))
    bound.append(np.sqrt(est.crlb_sinusoid(1, v, N)["f"]))
fig, ax = plt.subplots()
ax.semilogy(snr_db, rmse, "o-", color=ps.BLUE, label="MLE, Monte Carlo")
ax.semilogy(snr_db, bound, color=ps.INK, ls="--", label="CRLB")
ax.set(title="Frequency estimation from 32 samples", xlabel="SNR (dB)", ylabel="RMS error (cycles/sample)")
ax.legend()
plt.show()

# %% [markdown]
# ## A biased estimator can win on mean-square error
#
# The bound covers unbiased estimators only. Shrinking the sample mean by a factor $a<1$ trades bias for variance:
# $\text{mse}(a) = a^2\sigma^2/N + (a-1)^2A^2$. The best $a$ depends on the unknown $A$, so it cannot be used
# directly. That dead end is why classical theory insists on unbiasedness, and it is also the opening for Bayesian
# estimation in tutorial 5.

# %%
a = np.linspace(0, 1.2, 200)
fig, ax = plt.subplots()
for A_, c in ((0.3, ps.BLUE), (0.6, ps.ORANGE), (1.2, ps.AQUA)):
    mse = a**2 * 0.1 + (a - 1) ** 2 * A_**2
    ax.plot(a, mse, color=c, label=f"A = {A_}")
    ax.plot(a[mse.argmin()], mse.min(), "o", color=c)
ax.axhline(0.1, color=ps.INK, ls="--", lw=1)
ax.text(0.01, 0.106, "unbiased (CRLB)", color=ps.INK)
ax.set(title="Mean-square error of a × (sample mean), σ²/N = 0.1", xlabel="a", ylabel="MSE", ylim=(0, 0.4))
ax.legend()
plt.show()

# %% [markdown]
# ## Try it
#
# 1. Assume the phase is known and drop it from the parameter vector. How much does the frequency bound improve, and
#    why does putting $n=0$ at the *centre* of the record remove the penalty?
# 2. Use `est.fim_gaussian` with `dC` to bound the variance of a noise-power estimate, then check it against
#    `x.var()` in simulation.
# 3. Repeat the threshold experiment with `N = 128`. Which way does the threshold move?
