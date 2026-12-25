# %% [markdown]
# # 3. Linear models: BLUE, least squares and recursion
#
# Many problems fit $\mathbf x = \mathbf H\boldsymbol\theta + \mathbf w$. With Gaussian noise of covariance $\mathbf C$
# the best unbiased estimator has a closed form:
#
# $$\hat{\boldsymbol\theta} = (\mathbf H^T\mathbf C^{-1}\mathbf H)^{-1}\mathbf H^T\mathbf C^{-1}\mathbf x,\qquad
# \mathbf C_{\hat\theta} = (\mathbf H^T\mathbf C^{-1}\mathbf H)^{-1}$$
#
# Without the Gaussian assumption the same formula is still the best *linear* unbiased estimator. Without any noise
# model at all, setting $\mathbf C=\mathbf I$ gives ordinary least squares.
#
# **Read alongside:** Kay I, Ch. 4, 6, 8 · Simon, Ch. 3

# %%
import numpy as np
from delab import estimation as est, signals as sig
from delab import plotstyle as ps

plt = ps.use()
rng = np.random.default_rng(3)

# %% [markdown]
# ## Correlated noise: what the weighting buys
#
# Fit a line through data with strongly correlated noise. Ordinary least squares is unbiased, but it reports
# the wrong uncertainty and wastes information.

# %%
N = 60
t = np.arange(N) / N
H = np.column_stack([np.ones(N), t])
C = sig.cov_toeplitz(sig.ar_autocorr([-0.95], 0.02, N))
X = H @ [1.0, 2.0] + sig.correlated(C, 4000, rng)
P = np.linalg.pinv(H)
ols = X @ P.T
gls = np.array([est.blue(x, H, C)[0] for x in X])
cov = est.blue(X[0], H, C)[1]
naive = C[0, 0] * np.linalg.inv(H.T @ H)
print("slope standard deviation")
print(f"  ordinary LS, actual          {ols[:,1].std():.3f}")
print(f"  ordinary LS, if noise were white {naive[1,1]**.5:.3f}   <- badly overconfident")
print(f"  BLUE, actual                 {gls[:,1].std():.3f}")
print(f"  BLUE, predicted              {cov[1,1]**.5:.3f}")

# %% [markdown]
# ## Geometry
#
# Least squares projects $\mathbf x$ onto the column space of $\mathbf H$. The residual is orthogonal to every
# column, which is the whole content of the normal equations.

# %%
x = X[0]
th, J = est.least_squares(x, H)
print("H' (x - H theta) =", np.round(H.T @ (x - H @ th), 12))

# %% [markdown]
# ## One sample at a time
#
# Recursive least squares never refits. It corrects the old estimate by a gain times the *innovation*, the part of the
# new sample that was not predictable:
#
# $$\hat{\boldsymbol\theta}_k = \hat{\boldsymbol\theta}_{k-1} + \mathbf K_k\,(x_k - \mathbf h_k^T\hat{\boldsymbol\theta}_{k-1})$$
#
# Look closely: this is already a Kalman filter for a state that does not move. If the parameters drift, a forgetting factor
# $\lambda<1$ stops the gain from dying.

# %%
T = 600
theta = np.where(np.arange(T) < 300, 1.0, -0.5)
regress = rng.standard_normal(T)
data = theta * regress + 0.4 * rng.standard_normal(T)
fig, ax = plt.subplots()
ax.plot(theta, color=ps.TRUTH, lw=1.2, label="true parameter")
for lam, c in ((1.0, ps.ORANGE), (0.95, ps.BLUE)):
    r = est.RLS([0.0], [[100.0]], lam)
    ax.plot([r.update(d, [h], 0.16)[0] for d, h in zip(data, regress)], color=c, label=f"RLS, λ = {lam}")
ax.set(title="Tracking a parameter that jumps", xlabel="sample", ylabel="θ")
ax.legend()
plt.show()

# %% [markdown]
# ## Try it
#
# 1. Plot the effective memory $1/(1-\lambda)$ against the steady-state jitter for several $\lambda$.
# 2. Use `est.constrained_ls` to force the fitted line through the origin, and compare the residual energy.
# 3. Overfit on purpose: raise the polynomial order and watch the residual fall while the parameter variance climbs.
