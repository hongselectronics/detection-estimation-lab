# %% [markdown]
# # Start here 4. Hidden variables
#
# The one-dimensional filter had to be told the climb rate. The g-h filter of tutorial 1 worked it out from altitude alone. This tutorial
# shows why that is possible, and the reason is the idea that makes Kalman filters worth the trouble: unknowns that are **correlated**
# share information.
#
# **Read alongside:** Labbe, *Kalman and Bayesian Filters in Python*, ch. 5 and 6

# %%
import numpy as np
from delab import basics as bs, kalman as kal, models
from delab import plotstyle as ps

plt = ps.use()
rms = lambda e: float(np.sqrt(np.mean(np.square(e))))

# %% [markdown]
# ## Belief in two dimensions
#
# The state is now a pair, altitude and climb rate. The belief is a bell-shaped hill over that plane, described by a mean
# $\hat{\mathbf x}$ and a **covariance matrix**
#
# $$\mathbf P=\begin{bmatrix}\sigma_{\text{alt}}^2 & \sigma_{\text{alt,rate}}\\ \sigma_{\text{alt,rate}} & \sigma_{\text{rate}}^2\end{bmatrix}$$
#
# The diagonal holds the two variances. The corner term says whether errors in the two tend to go together. Drawn as a contour of the hill,
# $\mathbf P$ is an ellipse: wide where you are unsure, and tilted when the two are correlated.
#
# ## Prediction tilts the ellipse
#
# Start knowing the altitude to 30 m and the climb rate to 2 m/s, with no connection between the two. Now the GPS drops out for twenty seconds.
# If the rate is really higher than you think, the balloon will be higher than you think. Your errors have become linked.

# %%
F, Q, H = models.kinematic(order=1, dt=1.0, q=0.05)
mean, P = np.array([1000.0, 5.0]), np.diag([30.0**2, 2.0**2])
m5, P5 = mean.copy(), P.copy()
for _ in range(20):
    m5, P5 = F @ m5, F @ P5 @ F.T + Q
print("F =\n", F)
print(f"correlation between altitude and rate errors: {P[0, 1] / np.sqrt(P[0, 0] * P[1, 1]):.2f} at the start, "
      f"{P5[0, 1] / np.sqrt(P5[0, 0] * P5[1, 1]):.2f} twenty seconds later")

# %% [markdown]
# ## A measurement of altitude then tells you about rate
#
# The GPS comes back and reports altitude only. But along a tilted ellipse, learning that the balloon is higher than expected makes a higher climb rate
# more likely too. The update slices the ellipse and both uncertainties shrink.

# %%
R = np.array([[15.0**2]])
z = 1150.0                                        # the reading: 50 m above the prediction
K = P5 @ H.T @ np.linalg.inv(H @ P5 @ H.T + R)
m_new, P_new = m5 + K @ (z - H @ m5), (np.eye(2) - K @ H) @ P5
fig, ax = plt.subplots(figsize=(8.4, 4))
for mu, C, c, label in ((mean, P, ps.DATA, "start"), (m5, P5, ps.ORANGE, "after 20 s of prediction"), (m_new, P_new, ps.BLUE, "after one altitude reading")):
    e = bs.covariance_ellipse(mu, C, nsig=2)
    ax.plot(e[:, 0], e[:, 1], color=c, label=label)
    ax.plot(*mu, "o", color=c)
ax.axvline(z, color=ps.INK, ls="--", lw=1)
ax.set(title="Two-sigma ellipses of the belief", xlabel="altitude (m)", ylabel="climb rate (m/s)", ylim=(0, 12.5))
ax.text(z + 4, 0.5, "GPS reading", color=ps.INK)
ax.legend(loc="upper left", ncol=3)
plt.show()
print(f"climb rate before the reading: {m5[1]:.2f} ± {np.sqrt(P5[1, 1]):.2f} m/s")
print(f"climb rate after it:           {m_new[1]:.2f} ± {np.sqrt(P_new[1, 1]):.2f} m/s   (and no sensor measured it)")

# %% [markdown]
# The climb rate is a **hidden variable**: never measured, but estimated through its link to something that is.
#
# ## The same two steps, with matrices
#
# Nothing new is needed for the full Kalman filter. Predict and update are the formulas of the last tutorial with matrices in place of numbers:
#
# $$\text{predict:}\quad \hat{\mathbf x}\leftarrow\mathbf F\hat{\mathbf x},\qquad \mathbf P\leftarrow\mathbf F\mathbf P\mathbf F^T+\mathbf Q$$
# $$\text{update:}\quad \mathbf K=\mathbf P\mathbf H^T(\mathbf H\mathbf P\mathbf H^T+\mathbf R)^{-1},\qquad
# \hat{\mathbf x}\leftarrow\hat{\mathbf x}+\mathbf K(\mathbf z-\mathbf H\hat{\mathbf x}),\qquad \mathbf P\leftarrow(\mathbf I-\mathbf K\mathbf H)\mathbf P$$
#
# | Symbol | In words | For the balloon |
# |---|---|---|
# | $\mathbf F$ | how the state moves in one step | altitude gains rate × 1 s; rate stays |
# | $\mathbf Q$ | how much the model can be wrong in one step | gusts changing the climb rate |
# | $\mathbf H$ | what the sensor sees of the state | altitude, not rate |
# | $\mathbf R$ | how noisy the sensor is | (15 m)² |
# | $\mathbf P$ | how unsure the filter is now | the ellipse |
# | $\mathbf K$ | how far to move toward each reading | computed, never chosen |
#
# `kal.kf` runs the loop.

# %%
alt, rate, zs = models.balloon_flight(n=120, rate=5.0, sigma=15.0, wobble=0.2, rng=3)
t = np.arange(120)
track = kal.kf(zs, F, H, Q, R, x0=[zs[0], 0.0], P0=np.diag([15.0**2, 10.0**2]))
differenced = np.diff(zs, prepend=zs[0])           # the naive way to get a rate: subtract successive readings
fig, ax = plt.subplots()
ax.plot(t, differenced, ".", color=ps.DATA, label="difference of successive GPS readings")
ax.plot(t, rate, color=ps.INK, lw=1.2, label="true climb rate")
ax.plot(t, track.x[:, 1], color=ps.BLUE, label="Kalman filter")
sd = np.sqrt(track.P[:, 1, 1])
ax.fill_between(t, track.x[:, 1] - 2 * sd, track.x[:, 1] + 2 * sd, color=ps.BLUE, alpha=0.15, lw=0)
ax.set(title="Climb rate from altitude readings alone", xlabel="seconds", ylabel="m/s", ylim=(-40, 50))
ax.legend(loc="lower right")
plt.show()
print(f"climb rate error after 20 s: differencing {rms(differenced[20:] - rate[20:]):.1f} m/s, Kalman filter {rms(track.x[20:, 1] - rate[20:]):.2f} m/s")
print(f"altitude error after 20 s:   GPS {rms(zs[20:] - alt[20:]):.1f} m, Kalman filter {rms(track.x[20:, 0] - alt[20:]):.1f} m")

# %% [markdown]
# Subtracting noisy readings doubles the noise. The filter does the opposite: it averages over as many readings as the model allows.
#
# ### Exercise: a second altimeter
#
# The balloon also carries a pressure altimeter good to 4 m. Write $\mathbf H$ and $\mathbf R$ for the pair of sensors and compare the
# altitude and climb-rate errors with GPS alone. Try it before reading on.
#
# ### Answer

# %%
rng = np.random.default_rng(3)
both = np.column_stack([zs, alt + 4.0 * rng.standard_normal(120)])
H2 = np.array([[1.0, 0.0], [1.0, 0.0]])            # both sensors see altitude and neither sees rate
R2 = np.diag([15.0**2, 4.0**2])                    # independent errors, so no off-diagonal terms
fused = kal.kf(both, F, H2, Q, R2, x0=[zs[0], 0.0], P0=np.diag([15.0**2, 10.0**2]))
print("                    altitude error   climb rate error")
for name, tr in (("GPS alone", track), ("GPS and pressure", fused)):
    print(f"{name:18s} {rms(tr.x[20:, 0] - alt[20:]):10.1f} m {rms(tr.x[20:, 1] - rate[20:]):14.2f} m/s")

# %% [markdown]
# Each sensor gets a row of $\mathbf H$ and an entry of $\mathbf R$, and the gain weighs them by their quality without being told to.
# A better altimeter improves the climb rate as well, through the same correlation.
#
# ## Next
#
# You now have the whole algorithm. What remains is the craft: choosing the model, setting the noise levels, and coping with data that
# misbehaves.
