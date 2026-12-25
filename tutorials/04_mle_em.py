# %% [markdown]
# # 4. Maximum likelihood, moments and EM
#
# When no efficient estimator exists in closed form, maximise the likelihood. For large records the MLE is
# unbiased, attains the CRLB and is Gaussian. The difficulty is purely computational: finding the *global* maximum.
#
# **Read alongside:** Kay I, Ch. 7, 9 · Setoodeh, Habibi & Haykin, Ch. 10

# %%
import numpy as np
from delab import estimation as est, signals as sig
from delab import plotstyle as ps

plt = ps.use()
rng = np.random.default_rng(4)

# %% [markdown]
# ## Good starts and bad starts
#
# A sinusoid's likelihood is a forest of local maxima across frequency. Gauss-Newton climbs whichever hill it starts on, so
# the usual recipe is a coarse FFT search followed by local refinement. That is what `est.mle_sinusoid` does.

# %%
N, f0 = 40, 0.17
n = np.arange(N)
model = lambda t: t[0] * np.cos(2 * np.pi * t[1] * n + t[2])
x = model([1, f0, 0.3]) + sig.white(N, 0.1, rng)

f = np.linspace(0.01, 0.49, 1500)
I = np.abs(np.exp(-2j * np.pi * np.outer(f, n)) @ x) ** 2 / N
fig, ax = plt.subplots()
ax.plot(f, I, color=ps.BLUE)
for start in (0.10, 0.165, 0.25):
    th = est.gauss_newton(x, model, [1, start, 0.0])
    ax.annotate("", (th[1] % 1, 0.4), (start, 2.4), arrowprops=dict(arrowstyle="->", color=ps.ORANGE, lw=1.6))
    ax.plot(start, 2.4, "o", color=ps.ORANGE)
    print(f"start f = {start:.3f}  ->  finished at f = {th[1]:.4f}   squared error {np.sum((x-model(th))**2):6.2f}")
ax.axvline(f0, color=ps.INK, ls="--", lw=1)
ax.set(title="Where Gauss-Newton ends up depends on where it starts", xlabel="frequency (cycles/sample)", ylabel="fit energy")
plt.show()
print("FFT-initialised MLE (A, f, phase):", np.round(est.mle_sinusoid(x), 4))

# %% [markdown]
# ## Method of moments: cheap and consistent
#
# Match sample moments to their formulas and solve. For AR processes this gives the Yule-Walker equations. Statistically it is not always
# efficient, but it needs no initial guess and makes an excellent starting point.

# %%
a, v = est.yule_walker(sig.ar_process([-1.2, 0.8], 2000, 1.5, rng=rng), 2)
print("AR estimate", np.round(a, 3), " driving variance", round(v, 3), "  (true: [-1.2, 0.8], 1.5)")

# %% [markdown]
# ## Expectation-maximisation: pretend the missing data are known
#
# In a Gaussian mixture we do not see which component produced each sample. EM alternates between
#
# - **E step:** the posterior probability $\gamma_{nk}$ that sample $n$ came from component $k$
# - **M step:** weighted means and variances using those probabilities
#
# Each pass can only raise the likelihood. The same idea will tune a Kalman filter's noise levels in tutorial 9.

# %%
x = np.r_[rng.normal(-1.5, 0.8, 700), rng.normal(2.0, 0.5, 300)]
g = est.em_gmm(x, 2)
grid = np.linspace(-5, 5, 400)
pdf = g.weights * np.exp(-0.5 * (grid[:, None] - g.means) ** 2 / g.vars) / np.sqrt(2 * np.pi * g.vars)
fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.5))
ax[0].hist(x, 50, density=True, color=ps.DATA, alpha=0.5)
ax[0].plot(grid, pdf[:, 0], color=ps.BLUE)
ax[0].plot(grid, pdf[:, 1], color=ps.ORANGE)
ax[0].set(title="Mixture recovered by EM", xlabel="x", ylabel="density")
ax[1].plot(g.loglik, color=ps.BLUE)
ax[1].set(title="The likelihood never falls", xlabel="EM iteration", ylabel="log-likelihood")
plt.show()
print("weights", np.round(g.weights, 3), " means", np.round(g.means, 3), " sd", np.round(np.sqrt(g.vars), 3))

# %% [markdown]
# ## Try it
#
# 1. Start EM from random samples (`rng=0`, `1`, `2`, ...). Does it always find the same answer?
# 2. Bring the two components closer until EM fails. How does the number of iterations change on the way?
# 3. Use `yule_walker` with an order that is too high. What do the extra coefficients do?
