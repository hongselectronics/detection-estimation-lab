# %% [markdown]
# # Start here 3. Bell curves instead of bar charts
#
# The histogram filter of the last tutorial keeps a probability for every possible value. If the belief is always shaped like a bell
# curve, two numbers describe all of it: a **mean** (the best guess) and a **variance** (how unsure). The two steps of the filter
# then become two small formulas, and the result is the Kalman filter in one dimension.
#
# **Read alongside:** Labbe, *Kalman and Bayesian Filters in Python*, ch. 3 and 4

# %%
import numpy as np
from scipy.stats import norm
from delab import basics as bs, models
from delab import plotstyle as ps

plt = ps.use()
rms = lambda e: float(np.sqrt(np.mean(np.square(e))))

# %% [markdown]
# ## Update: multiply two bell curves
#
# You believe the balloon is at 1000 m, give or take 30. The GPS says 1040 m, give or take 15. Multiplying the two curves, as the update
# step did with bars, gives another bell curve:
#
# $$\mu=\frac{\sigma_z^2\,\mu_0+\sigma_0^2\,z}{\sigma_0^2+\sigma_z^2},\qquad \sigma^2=\frac{\sigma_0^2\,\sigma_z^2}{\sigma_0^2+\sigma_z^2}$$
#
# The new mean is an average of the two, weighted toward whichever is more certain. The new variance is smaller than either, always.
# Two imperfect sources agree on more than one does alone.

# %%
m, v = bs.gaussian_multiply(1000.0, 30.0**2, 1040.0, 15.0**2)
x = np.linspace(900, 1120, 500)
fig, ax = plt.subplots()
ax.plot(x, norm.pdf(x, 1000, 30), color=ps.DATA, label="what you believed: 1000 ± 30")
ax.plot(x, norm.pdf(x, 1040, 15), color=ps.ORANGE, label="what the GPS says: 1040 ± 15")
ax.plot(x, norm.pdf(x, m, np.sqrt(v)), color=ps.BLUE, label=f"what you believe now: {m:.0f} ± {np.sqrt(v):.1f}")
ax.set(title="Combining a belief with a measurement", xlabel="altitude (m)", yticks=[])
ax.legend()
plt.show()

# %% [markdown]
# This is the same calculation as before, not an analogy to it. Run the histogram filter on a fine grid and the two answers agree.

# %%
grid = np.arange(800.0, 1250.0, 0.5)
post = bs.bayes_update(norm.pdf(grid, 1000, 30), norm.pdf(1040, grid, 15))
print(f"formula:   mean {m:.2f}, standard deviation {np.sqrt(v):.2f}")
print(f"histogram: mean {post @ grid:.2f}, standard deviation {np.sqrt(post @ (grid - post @ grid) ** 2):.2f}   ({len(grid)} bars)")

# %% [markdown]
# ## Predict: add two bell curves
#
# In one second the balloon climbs 5 m, give or take a metre of gusts. Adding an uncertain movement shifts the mean and *adds* the variances:
#
# $$\mu\leftarrow\mu+u,\qquad \sigma^2\leftarrow\sigma^2+q$$
#
# Prediction always makes you less sure, and measurement always makes you more sure. A filter is the balance between them.
#
# ## The gain appears by itself
#
# Rearrange the update formula and it reads
#
# $$\mu=\mu_0+K\,(z-\mu_0),\qquad K=\frac{\sigma_0^2}{\sigma_0^2+\sigma_z^2}$$
#
# That is the blend of tutorial 1, residual and all, with one difference: nobody chose $K$. It is the fraction of the total uncertainty
# that is yours. When you are unsure, $K$ is near 1 and you take the sensor's word. When you are confident, $K$ is small. This $K$ is the
# **Kalman gain**.

# %%
alt, _, z = models.balloon_flight(n=80, rate=5.0, sigma=15.0, gust=1.0, rng=2)
t = np.arange(80)
f = bs.kalman_1d(z, x0=900.0, P0=200.0**2, q=1.0, r=15.0**2, u=5.0)       # a poor first guess, and we say so
sd = np.sqrt(f["P"])
fig, ax = plt.subplots(1, 2, figsize=(9.8, 3.6))
ax[0].plot(t, z - alt, ".", color=ps.DATA, label="GPS")
ax[0].fill_between(t, -2 * sd, 2 * sd, color=ps.BLUE, alpha=0.15, lw=0, label="filter's own ±2σ")
ax[0].plot(t, f["x"] - alt, color=ps.BLUE, label="filter")
ax[0].set(title="Altitude error", xlabel="seconds", ylabel="metres", ylim=(-60, 60))
ax[0].legend(loc="lower right", fontsize=8)
ax[1].plot(t, f["K"], color=ps.BLUE)
ax[1].set(title="Kalman gain", xlabel="seconds", ylim=(0, 1.02))
plt.show()
print(f"gain: {f['K'][0]:.2f} at the first reading, {f['K'][-1]:.2f} once settled")
print(f"typical error: GPS {rms(z - alt):.1f} m, filter {rms(f['x'][10:] - alt[10:]):.1f} m")

# %% [markdown]
# The filter started 100 m off, said it was unsure, and so took the first reading almost at face value. Within a few seconds the gain
# settled. The settled value depends only on the two noise levels, which is why the g-h filter with the right fixed numbers does nearly as well.
#
# ## It knows how good it is
#
# The shaded band is the filter's own claim about its accuracy. A claim can be checked.

# %%
inside, runs = [], 300
for seed in range(runs):
    a, _, zz = models.balloon_flight(n=80, rate=5.0, sigma=15.0, gust=1.0, rng=seed)
    ff = bs.kalman_1d(zz, 900.0, 200.0**2, q=1.0, r=15.0**2, u=5.0)
    inside.append(np.abs(ff["x"] - a) < 2 * np.sqrt(ff["P"]))
print(f"the truth lies inside the ±2σ band {np.mean(inside):.0%} of the time over {runs} flights (a bell curve promises 95%)")

# %% [markdown]
# ## Lying to the filter
#
# That honesty depends on the numbers you give it. Tell it the climb is steadier than it is (a small $q$) and it stops listening to the
# sensor while still claiming to be sure. Tell it the wrong climb rate and it is confidently biased.

# %%
print("what the filter is told                      typical error   truth inside its ±2σ band")
cases = {"the truth (q = 1, climb 5 m/s)": (1.0, 5.0), "climb is very steady (q = 0.001)": (0.001, 5.0),
         "climb is wild (q = 100)": (100.0, 5.0), "climb rate is 3 m/s": (1.0, 3.0)}
for name, (q, u) in cases.items():
    err, ok = [], []
    for seed in range(100):
        a, _, zz = models.balloon_flight(n=80, rate=5.0, sigma=15.0, gust=1.0, rng=seed)
        ff = bs.kalman_1d(zz, 900.0, 200.0**2, q=q, r=15.0**2, u=u)
        err.append(ff["x"][10:] - a[10:]), ok.append(np.abs(ff["x"][10:] - a[10:]) < 2 * np.sqrt(ff["P"][10:]))
    print(f"{name:42s} {rms(err):10.1f} m {np.mean(ok):18.0%}")

# %% [markdown]
# A filter with a wild $q$ is honest but learns little. The dangerous cases are the confident ones. Tutorial 5 shows how to catch them
# without knowing the truth.
#
# ### Exercise: one wild reading
#
# At 40 s the GPS glitches and reports 300 m too high. How far does the estimate jump, and how long does the damage last? Work it out from
# the gain before running it.
#
# ### Answer

# %%
z_bad = z.copy()
z_bad[40] += 300
g = bs.kalman_1d(z_bad, 900.0, 200.0**2, q=1.0, r=15.0**2, u=5.0)
jump = g["x"] - f["x"]
print(f"gain at 40 s: {f['K'][40]:.2f}, so a 300 m error moves the estimate {f['K'][40] * 300:.0f} m. Measured: {jump[40]:.0f} m")
print(f"the damage halves about every {np.log(0.5) / np.log(1 - f['K'][-1]):.1f} s: {jump[45]:.0f} m is left after 5 s and {jump[55]:.1f} m after 15 s")

# %% [markdown]
# The estimate moves by the gain times the error, and each later step removes the same fraction of what is left. The filter recovers, but
# it has no way to know the reading was absurd. Refusing readings that are too surprising is called gating, and it is in tutorial 5.
#
# ## Next
#
# We told this filter the climb rate. A real one has to work it out, which means tracking two unknowns at once.
