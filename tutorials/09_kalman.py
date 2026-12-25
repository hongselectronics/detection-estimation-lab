# %% [markdown]
# # 9. The Kalman filter
#
# Give the unknown parameter dynamics and recursive least squares becomes the Kalman filter. Each step alternates between
#
# $$\text{predict:}\quad \hat{\mathbf x}^-=\mathbf F\hat{\mathbf x},\quad \mathbf P^-=\mathbf F\mathbf P\mathbf F^T+\mathbf Q$$
# $$\text{update:}\quad \mathbf K=\mathbf P^-\mathbf H^T(\mathbf H\mathbf P^-\mathbf H^T+\mathbf R)^{-1},\quad
# \hat{\mathbf x}=\hat{\mathbf x}^-+\mathbf K(\mathbf y-\mathbf H\hat{\mathbf x}^-)$$
#
# It is the exact posterior mean for linear Gaussian models, and the best linear filter for any noise with those covariances.
#
# **Read alongside:** Kay I, Ch. 13 · Simon, Ch. 4, 5, 9, §10.1 · Wang & Guan, Ch. 7 · Shmaliy & Zhao, §3.2–3.3 · Setoodeh et al., §5.2–5.3

# %%
import numpy as np
from delab import kalman as kal, models
from delab import plotstyle as ps

plt = ps.use()
rng = np.random.default_rng(9)

# %% [markdown]
# ## Track a wandering target
#
# The filter sees position only. Velocity comes from the model's cross-covariance between the two.

# %%
F, Q = models.constant_velocity(dt=1.0, q=0.02)
H, R = np.array([[1.0, 0]]), np.array([[25.0]])
x0, P0 = np.array([0.0, 1.0]), np.diag([100.0, 1.0])
x, y = kal.simulate(F, H, Q, R, x0, 120, rng=rng)
f = kal.kf(y, F, H, Q, R, x0, P0)
s = kal.rts(f, F)
fig, ax = plt.subplots(1, 2, figsize=(9.8, 3.7))
sd = np.sqrt(f.P[:, 0, 0])
ax[0].plot(y[:, 0] - x[:, 0], ".", color=ps.DATA, label="measurement")
ax[0].fill_between(np.arange(120), -2 * sd, 2 * sd, color=ps.BLUE, alpha=0.15, lw=0)
ax[0].plot(f.x[:, 0] - x[:, 0], color=ps.BLUE, label="filter (±2σ band)")
ax[0].plot(s.x[:, 0] - x[:, 0], color=ps.ORANGE, label="smoother")
ax[0].set(title="Position error", xlabel="step")
ax[0].legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.2), columnspacing=1, handlelength=1.2)
ax[1].plot(x[:, 1], color=ps.INK, lw=1.2, label="truth")
ax[1].plot(f.x[:, 1], color=ps.BLUE, label="filter")
ax[1].plot(s.x[:, 1], color=ps.ORANGE, label="smoother")
ax[1].set(title="Velocity, never measured directly", xlabel="step")
ax[1].legend()
plt.show()

# %% [markdown]
# ## Is the filter telling the truth?
#
# A filter reports its own uncertainty, and you should check it. If the model is right, the normalised innovation squared
# $\text{NIS}=\boldsymbol\nu^T\mathbf S^{-1}\boldsymbol\nu$ is $\chi^2_m$ and averages $m$. You need no ground truth, only the innovations.

# %%
print("assumed Q      mean NIS (want 1.0)   95% band for 119 steps   true RMS error")
lo, hi = kal.chi2_band(1, 119)
for scale in (0.01, 1, 100):
    e, nis = [], []
    for seed in range(100):
        xx, yy = kal.simulate(F, H, Q, R, x0, 120, rng=seed)
        t = kal.kf(yy, F, H, scale * Q, R, x0, P0)
        nis.append(np.mean(t.nis[1:]))
        e.append(np.mean((t.x[20:, 0] - xx[20:, 0]) ** 2))
    print(f"{scale:6.2f} x true   {np.mean(nis):8.2f}               [{lo:.2f}, {hi:.2f}]             {np.mean(e)**.5:6.2f}")

# %% [markdown]
# Too little process noise makes the filter overconfident: NIS rises above the band and the error grows because it stops listening.
# Too much makes it jumpy.
#
# ## Let the data choose Q and R
#
# EM uses the smoother as its E step and re-estimates the noise levels from the smoothed states.

# %%
F1, H1 = np.array([[0.98]]), np.array([[1.0]])
_, y1 = kal.simulate(F1, H1, [[0.3]], [[4.0]], [0], 1500, rng=rng)
Qe, Re, ll = kal.em_noise(y1, F1, H1, [0], [[1]], [[3.0]], [[1.0]], iters=100)
print(f"EM estimate  Q = {Qe[0,0]:.3f} (true 0.3)   R = {Re[0,0]:.3f} (true 4.0)   log-likelihood {ll[0]:.1f} -> {ll[-1]:.1f}")

# %% [markdown]
# ## The gain settles down
#
# For a time-invariant model the covariance does not depend on the data at all. It converges to the solution of a Riccati equation, so
# a fixed gain computed offline is often good enough.

# %%
K, P = kal.steady_state(F, H, Q, R)
print("steady-state gain", np.round(K.ravel(), 4), "  running filter after 120 steps", np.round(f.K[-1].ravel(), 4))

# %% [markdown]
# ## Try it
#
# 1. Replace 20 measurements with `np.nan`. How fast does the band open, and how quickly does it close again?
# 2. Start the filter at the wrong place with a tiny `P0`. What does NIS show in the first few steps?
# 3. The smoother error is largest at the two ends of the record. Why?
