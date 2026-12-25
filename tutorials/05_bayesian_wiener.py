# %% [markdown]
# # 5. Bayesian estimation and Wiener filtering
#
# Now the parameter is itself random, and prior knowledge enters through $p(\theta)$. The posterior is everything the data
# and prior say together, and the cost function decides which summary to report: the mean for squared error, the median for absolute error, the
# mode for hit-or-miss.
#
# **Read alongside:** Kay I, Ch. 10–12 · Simon, §3.4 · Setoodeh, Habibi & Haykin, §4.2

# %%
import numpy as np
from delab import estimation as est, signals as sig
from delab import plotstyle as ps

plt = ps.use()
rng = np.random.default_rng(5)

# %% [markdown]
# ## Prior meets data
#
# For a DC level $A\sim\mathcal N(\mu_A,\sigma_A^2)$ in white noise, the posterior mean is a weighted average:
#
# $$\hat A = \alpha\,\bar x + (1-\alpha)\,\mu_A,\qquad \alpha = \frac{\sigma_A^2}{\sigma_A^2+\sigma^2/N}$$
#
# With little data the prior dominates. As $N$ grows it washes out.

# %%
mu, sA2, var, A = 0.0, 1.0, 4.0, 1.6
grid = np.linspace(-3, 4, 500)
g = lambda m, v: np.exp(-0.5 * (grid - m) ** 2 / v) / np.sqrt(2 * np.pi * v)
x = A + sig.white(100, var, 1)
fig, ax = plt.subplots()
ax.plot(grid, g(mu, sA2), color=ps.DATA, label="prior")
for N, c in ((1, ps.AQUA), (10, ps.BLUE), (100, ps.ORANGE)):
    m, P = est.bayes_linear(x[:N], np.ones((N, 1)), np.array([mu]), np.array([[sA2]]), var * np.eye(N))
    ax.plot(grid, g(m[0], P[0, 0]), color=c, label=f"posterior, N = {N}")
ax.axvline(A, color=ps.INK, ls="--", lw=1)
ax.set(title="The posterior sharpens around the true level (dashed)", xlabel="A", ylabel="density")
ax.legend()
plt.show()

# %% [markdown]
# ## When the answers differ
#
# Gaussian posteriors are symmetric, so mean, median and mode coincide. Skewed ones are not. Below, an exponential prior is combined with
# one noisy reading.

# %%
grid = np.linspace(0, 6, 6001)
post = np.exp(-grid) * np.exp(-0.5 * (1.0 - grid) ** 2 / 1.0)
post /= post.sum() * (grid[1] - grid[0])
cdf = np.cumsum(post) * (grid[1] - grid[0])
summ = dict(MAP=grid[post.argmax()], median=grid[np.searchsorted(cdf, 0.5)], MMSE=(grid * post).sum() * (grid[1] - grid[0]))
print({k: round(float(v), 3) for k, v in summ.items()})

# %% [markdown]
# ## The Wiener filter: LMMSE for signals
#
# Treat a whole signal as the random parameter. If only second-order statistics are known, the best *linear* estimator is
#
# $$\hat{\mathbf s} = \mathbf C_s(\mathbf C_s + \mathbf C_w)^{-1}\mathbf x$$
#
# In frequency this is a gain $P_s/(P_s+P_w)$: pass what is mostly signal and suppress what is mostly noise.

# %%
N, a, q, r = 200, 0.95, 0.1, 1.0
Cs = sig.cov_toeplitz(sig.ar_autocorr([-a], q, N))
s = sig.correlated(Cs, 1, rng)[0]
x = s + sig.white(N, r, rng)
smooth = est.wiener_smoother(x, Cs, r * np.eye(N))
h, mmse = est.wiener_fir(sig.ar_autocorr([-a], q, 40), np.r_[r, np.zeros(39)], 40)
causal = np.convolve(x, h)[:N]
fig, ax = plt.subplots()
ax.plot(x, ".", color=ps.DATA, ms=4, label="data")
ax.plot(s, color=ps.INK, lw=1.3, label="signal")
ax.plot(causal, color=ps.ORANGE, label="causal Wiener")
ax.plot(smooth, color=ps.BLUE, label="Wiener smoother")
ax.set(title="Causal filtering lags; smoothing uses the future too", xlabel="sample")
ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.18))
plt.show()
S = sig.correlated(Cs, 2000, rng)
X = S + sig.white(S.shape, r, rng)
e1 = np.mean([(np.convolve(xx, h)[:N] - ss)[40:] ** 2 for xx, ss in zip(X, S)])
e2 = np.mean((X @ np.linalg.solve(Cs + r * np.eye(N), Cs) - S)[:, 40:-40] ** 2)
print(f"MSE  raw {r:.3f}   causal {e1:.3f} (theory {mmse:.3f})   smoother {e2:.3f}")

# %% [markdown]
# ## Try it
#
# 1. Give the first example a confident but wrong prior (`mu = -3`, `sA2 = 0.05`). How many samples does it take to recover?
# 2. Plot the magnitude response of `h`, and compare it with the noncausal gain $P_s/(P_s+P_w)$.
# 3. Compute the steady-state error of a Kalman filter for the same model with `delab.kalman.steady_state`. It should match the
#    causal Wiener filter. Why?
