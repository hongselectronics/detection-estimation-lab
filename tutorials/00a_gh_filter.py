# %% [markdown]
# # Start here 1. Two numbers that make a filter
#
# A weather balloon climbs at about 5 metres a second. Its GPS reports altitude once a second, give or take 15 metres. Where is the balloon?
#
# You have two sources of information and neither is good enough alone. The **measurement** is right on average but jumps about.
# The **prediction**, the last altitude plus 5 metres, is smooth but drifts if the climb rate is not quite what you assumed. Every filter
# in this lab is a way of blending those two. This tutorial builds the simplest one that works.
#
# Nothing is assumed beyond a little Python. The five Start-here tutorials follow the path that Roger Labbe's free book
# *Kalman and Bayesian Filters in Python* made familiar (blend, then beliefs, then Gaussians), told with their own example and code,
# and they lead into the rest of this lab.
#
# **Read alongside:** Labbe, *Kalman and Bayesian Filters in Python*, ch. 1

# %%
import numpy as np
from delab import basics as bs, models
from delab import plotstyle as ps

plt = ps.use()
rms = lambda e: float(np.sqrt(np.mean(np.square(e))))
alt, rate, z = models.balloon_flight(n=120, rate=5.0, sigma=15.0, rng=1)
t = np.arange(120)

# %% [markdown]
# ## Two bad answers
#
# Believe only the sensor, or believe only the model. For the model we guess a climb rate of 4 m/s, because nobody knows it exactly.

# %%
model_only = alt[0] + 4.0 * t
fig, ax = plt.subplots()
ax.plot(t, z - alt, ".", color=ps.DATA, label="sensor only")
ax.plot(t, model_only - alt, color=ps.ORANGE, label="model only, climb rate guessed as 4 m/s")
ax.axhline(0, color=ps.INK, lw=1)
ax.set(title="Error of each answer", xlabel="seconds", ylabel="metres")
ax.legend()
plt.show()
print(f"sensor only: typical error {rms(z - alt):.1f} m, and it never improves")
print(f"model only:  {abs(model_only[-1] - alt[-1]):.0f} m off after two minutes, and still growing")

# %% [markdown]
# ## Blend them
#
# Make a prediction, see how wrong it was, and move part of the way toward the measurement:
#
# $$\text{estimate} = \text{prediction} + g\,(\text{measurement} - \text{prediction})$$
#
# The bracket is the **residual**, the surprise in the new reading. With $g=0$ you ignore the sensor and with $g=1$ you ignore the model.

# %%
g, x, est = 0.2, z[0], []
for zk in z:
    prediction = x + 4.0                    # last estimate plus the guessed climb
    x = prediction + g * (zk - prediction)
    est.append(x)
est = np.array(est)
print(f"blend with g = 0.2: typical error {rms(est[20:] - alt[20:]):.1f} m, average error {np.mean(est[20:] - alt[20:]):+.1f} m")

# %% [markdown]
# Much less jumpy than the sensor, but it sits several metres low the whole time. The guessed climb rate is 1 m/s short, so every
# prediction starts 1 m behind, and with $g=0.2$ the filter makes up only a fifth of the gap each second. It never catches up.
#
# ## Let the surprises fix the rate too
#
# A prediction that is low again and again is saying something: the climb rate is too small. Use the same residual to nudge the rate,
#
# $$\text{rate} \leftarrow \text{rate} + h\,\frac{\text{residual}}{\Delta t}$$
#
# and that is the whole **g-h filter**. `bs.gh_filter` is the dozen lines you would write yourself.

# %%
x, dx, _ = bs.gh_filter(z, z[0], 4.0, g=0.2, h=0.02)
fig, ax = plt.subplots(1, 2, figsize=(9.8, 3.6))
ax[0].plot(t, z - alt, ".", color=ps.DATA, label="sensor")
ax[0].plot(t, x - alt, color=ps.BLUE, label="g-h filter")
ax[0].axhline(0, color=ps.INK, lw=1)
ax[0].set(title="Altitude error", xlabel="seconds", ylabel="metres")
ax[0].legend()
ax[1].plot(t, rate, color=ps.INK, lw=1.2, label="true climb rate")
ax[1].plot(t, dx, color=ps.BLUE, label="filter's estimate")
ax[1].set(title="Climb rate, which no sensor measures", xlabel="seconds", ylabel="m/s", ylim=(0, 10))
ax[1].legend()
plt.show()
print(f"g-h filter: typical error {rms(x[20:] - alt[20:]):.1f} m, average error {np.mean(x[20:] - alt[20:]):+.1f} m")

# %% [markdown]
# The filter has worked out the climb rate from altitude readings alone. Estimating something you cannot measure, through its effect on
# something you can, is the most useful trick in this subject. Tutorial 4 returns to it.
#
# ## What the two numbers do
#
# Small values trust the model: they smooth heavily and are slow to shake off an error. Large values chase the sensor.

# %%
settings = {"cautious (g 0.05, h 0.002)": (0.05, 0.002), "moderate (g 0.2, h 0.02)": (0.2, 0.02), "eager (g 0.8, h 0.5)": (0.8, 0.5)}
print("setting                        typical error in steady climb")
for name, (g, h) in settings.items():
    print(f"{name:30s} {rms(bs.gh_filter(z, z[0], 5.0, g, h)[0][20:] - alt[20:]):6.1f} m")

# %% [markdown]
# The middle setting does best on this steady climb. But the best setting depends on what the balloon does next, and balloons burst.

# %%
alt2, rate2, z2 = models.balloon_flight(n=120, rate=5.0, sigma=15.0, burst=70, rng=1)
fig, ax = plt.subplots()
ax.plot(t, z2, ".", color=ps.DATA, label="sensor")
ax.plot(t, alt2, color=ps.INK, lw=1.2, label="truth")
print("setting                        steady climb    20 s after the burst")
for (name, (g, h)), c in zip(settings.items(), (ps.ORANGE, ps.BLUE, ps.AQUA)):
    e = bs.gh_filter(z2, z2[0], 5.0, g, h)[0] - alt2
    ax.plot(t, e + alt2, color=c, label=name)
    print(f"{name:30s} {rms(e[20:70]):6.1f} m {rms(e[70:90]):16.1f} m")
ax.set(title="The balloon bursts at 70 s", xlabel="seconds", ylabel="altitude (m)", xlim=(50, 120), ylim=(900, 1500))
ax.legend()
plt.show()

# %% [markdown]
# No setting wins both columns. Gains that smooth well react slowly, and gains that react quickly pass the noise through. Choosing
# $g$ and $h$ by hand means deciding in advance how much the world will surprise you.
#
# ## Where good numbers come from
#
# If you can say how noisy the sensor is and how unsteady the climb is, the best gains follow from those two facts. Working them out
# is exactly what a Kalman filter does. `bs.gh_from_noise` returns the values it settles on.

# %%
print("unsteadiness of the climb      g       h      (sensor noise 15 m)")
for q, label in ((0.001, "very steady"), (0.1, "some gusts"), (10.0, "violent")):
    g, h = bs.gh_from_noise(q, 15.0**2)
    print(f"{label:24s} {g:8.3f} {h:7.4f}")

# %% [markdown]
# ### Exercise: a bad first guess
#
# Start the filter 500 m too high with a climb rate of zero. After how long does each setting stay within 40 m of the truth? Does it
# overshoot? Try it before reading on.
#
# ### Answer

# %%
print("setting                        within 40 m for good after    largest overshoot below the truth")
for name, (g, h) in settings.items():
    e = bs.gh_filter(z, alt[0] + 500, 0.0, g, h)[0] - alt
    late = np.flatnonzero(np.abs(e) > 40)
    print(f"{name:30s} {late[-1] + 1 if len(late) else 0:14d} s {max(0.0, -e.min()):28.0f} m")

# %% [markdown]
# The eager filter is back within a few seconds. The others take far longer and swing well past the truth on the way, because the
# 500 m of surprise was also fed into the rate estimate and has to be worked back out. A Kalman filter avoids this by starting
# with large gains, since it knows its first guess is poor, and lowering them as it grows confident.
#
# ## Next
#
# The g-h filter carries one number for each quantity and has no idea how sure it is. The next tutorial keeps a whole distribution
# of belief, which is what makes that kind of self-adjustment possible.
