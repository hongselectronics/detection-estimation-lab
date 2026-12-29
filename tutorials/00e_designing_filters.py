# %% [markdown]
# # Start here 5. Designing a filter that survives real data
#
# The equations of the Kalman filter fit on one line. Getting one to work on real data is mostly a matter of five decisions, and this
# tutorial takes them in turn: how much to trust the model, which model, what to do with bad readings, how to combine sensors, and what to
# do when the world stops matching the model. Each comes with a check that needs no knowledge of the truth.
#
# **Read alongside:** Labbe, *Kalman and Bayesian Filters in Python*, ch. 7 and 8

# %%
import numpy as np
from delab import kalman as kal, models
from delab import plotstyle as ps

plt = ps.use()
rms = lambda e: float(np.sqrt(np.mean(np.square(e))))
alt, rate, z = models.balloon_flight(n=300, rate=5.0, sigma=15.0, wobble=0.3, rng=5)
t = np.arange(300)
R = np.array([[15.0**2]])


def run(order, q, y=z, **kw):
    """Kalman filter with a kinematic model of the given order, started from the first reading."""
    F, Q, H = models.kinematic(order, 1.0, q)
    x0 = np.r_[np.nanmean(y[0]), np.zeros(order)]                  # the first reading, from whichever sensor has one
    P0 = np.diag([15.0**2, 10.0**2, 1.0][: order + 1])
    Hn, Rn = (H, R) if np.ndim(y) == 1 else (kw.pop("H"), kw.pop("R"))
    return kal.kf(y, F, Hn, Q, Rn, x0, P0, **kw)


# %% [markdown]
# ## 1. Let the data set the process noise
#
# The sensor's noise usually comes from a datasheet. The process noise $q$, how unsteady the climb is, rarely comes from anywhere. Guessing
# it is the commonest reason a filter disappoints.
#
# The filter itself can score a guess. At every step it predicts the next reading and says how sure it is, so it assigns a probability to
# the data that actually arrived. Multiply those along the record and you have the **likelihood** of the data under that $q$. Try several
# values and keep the one that makes the data least surprising.

# %%
qs = np.logspace(-4, 2, 25)
loglik = np.array([run(1, q).loglik for q in qs])
error = np.array([rms(run(1, q).x[20:, 0] - alt[20:]) for q in qs])       # needs the truth: only possible in simulation
fig, ax = plt.subplots(1, 2, figsize=(9.8, 3.5))
ax[0].semilogx(qs, loglik, "o-", color=ps.BLUE)
ax[0].axvline(qs[loglik.argmax()], color=ps.INK, ls="--", lw=1)
ax[0].set(title="How well each q explains the data", xlabel="process noise q", ylabel="log-likelihood", ylim=(loglik.max() - 40, loglik.max() + 3))
ax[1].semilogx(qs, error, "o-", color=ps.ORANGE)
ax[1].axvline(qs[loglik.argmax()], color=ps.INK, ls="--", lw=1)
ax[1].set(title="Actual altitude error", xlabel="process noise q", ylabel="metres", ylim=(0, 16))
plt.show()
q_best = qs[loglik.argmax()]
print(f"most likely q: {q_best:.3f}   (the simulation used {0.3**2:.3f})")
print(f"altitude error at that q: {error[loglik.argmax()]:.2f} m   (best possible on this grid: {error.min():.2f} m; raw GPS: {rms(z - alt):.1f} m)")

# %% [markdown]
# The likelihood peaks close to where the true error is smallest, and it was computed from the readings alone. Tutorial 9 automates the search.
#
# ## 2. Use the simplest model that passes its own test
#
# Should the model assume a constant altitude, a constant climb rate, or a constant acceleration? Fit each as well as it can be fitted and
# compare. The second check is the **normalised innovation squared** (NIS): each surprise divided by the surprise the filter expected.
# It should average 1. Well above 1, the filter is overconfident. Well below, it is too cautious.

# %%
print("model                  best q    log-likelihood   mean NIS   altitude error   rate error")
for order, name in enumerate(("constant altitude", "constant rate", "constant acceleration")):
    ll = [run(order, q).loglik for q in qs]
    tr = run(order, qs[int(np.argmax(ll))])
    rate_err = f"{rms(tr.x[20:, 1] - rate[20:]):8.2f} m/s" if order else "      none"
    print(f"{name:22s} {qs[int(np.argmax(ll))]:8.3g} {max(ll):14.1f} {np.nanmean(tr.nis[5:]):10.2f} {rms(tr.x[20:, 0] - alt[20:]):12.2f} m {rate_err}")

# %% [markdown]
# A constant-altitude model has to treat the whole climb as noise. It ends up about a metre worse and cannot report a climb rate
# at all. Adding acceleration buys nothing here and costs a little, because there is one more quantity to estimate from the same data.
# The likelihood ranks the three correctly without seeing the truth, and every one of them passes the NIS check once its $q$ is tuned:
# NIS tells you whether a filter is honest, and the likelihood tells you which honest filter is best.
#
# ## 3. Refuse readings that cannot be right
#
# Real sensors glitch. The filter knows how large a surprise is plausible, so it can refuse the implausible ones. With `gate=0.999` it
# skips any reading that a correct filter would see less than one time in a thousand.

# %%
rng = np.random.default_rng(8)
glitch = rng.random(300) < 0.04
z_bad = z + glitch * rng.choice([-1, 1], 300) * rng.uniform(150, 400, 300)
plain, gated = run(1, q_best, z_bad), run(1, q_best, z_bad, gate=0.999)
fig, ax = plt.subplots()
ax.plot(t, z_bad - alt, ".", color=ps.DATA, label="GPS, with glitches")
ax.plot(t, plain.x[:, 0] - alt, color=ps.ORANGE, label="no gate")
ax.plot(t, gated.x[:, 0] - alt, color=ps.BLUE, label="with gate")
ax.set(title="Altitude error", xlabel="seconds", ylabel="metres", ylim=(-120, 120))
ax.legend(loc="lower right", ncol=3)
plt.show()
found = gated.extra["rejected"]
print(f"glitches injected: {glitch.sum()}   rejected by the gate: {found.sum()}   glitches caught: {(found & glitch).sum()}   good readings refused: {(found & ~glitch).sum()}")
print(f"altitude error: {rms(plain.x[20:, 0] - alt[20:]):.1f} m without the gate, {rms(gated.x[20:, 0] - alt[20:]):.1f} m with it")

# %% [markdown]
# ## 4. Combine sensors, even at different rates
#
# Suppose a ground radar also measures altitude, to 3 m, but only every tenth second. Give each sensor a row of $\mathbf H$ and mark the
# missing radar readings as `nan`. The filter uses whatever arrives.

# %%
radar = np.where(t % 10 == 0, alt + 3.0 * rng.standard_normal(300), np.nan)
H2, R2 = np.array([[1.0, 0.0], [1.0, 0.0]]), np.diag([15.0**2, 3.0**2])
both = run(1, q_best, np.column_stack([z, radar]), H=H2, R=R2)
gps_only = run(1, q_best)
radar_only = run(1, q_best, np.column_stack([np.full(300, np.nan), radar]), H=H2, R=R2)
print("sensors                         altitude error   climb rate error")
for name, tr in (("GPS every second", gps_only), ("radar every tenth second", radar_only), ("both", both)):
    print(f"{name:30s} {rms(tr.x[20:, 0] - alt[20:]):10.2f} m {rms(tr.x[20:, 1] - rate[20:]):14.2f} m/s")

# %% [markdown]
# The fused filter beats both, and between radar fixes it coasts on the GPS. Nothing in the code decides which sensor to believe.
# The gain does, from the two noise levels.
#
# ## 5. Know what happens when the model breaks
#
# At 200 s the balloon bursts. The model says climb rates change slowly, and now one has changed by 20 m/s in a second.

# %%
alt_b, rate_b, z_b = models.balloon_flight(n=300, rate=5.0, sigma=15.0, wobble=0.3, burst=200, rng=5)
designs = {"tuned for steady flight": dict(q=q_best), "same, with the gate on": dict(q=q_best, gate=0.999),
           "process noise raised 100 times": dict(q=100 * q_best), "fading memory (1.05)": dict(q=q_best, fading=1.05)}
fig, ax = plt.subplots()
print("design                           error in steady flight   error in the 30 s after the burst")
for (name, kw), c in zip(designs.items(), (ps.BLUE, ps.ORANGE, ps.AQUA, ps.VIOLET)):
    tr = run(1, kw.pop("q"), z_b, **kw)
    e = tr.x[:, 0] - alt_b
    ax.plot(t, e, color=c, label=name)
    print(f"{name:32s} {rms(e[20:200]):14.1f} m {rms(e[200:230]):24.1f} m")
ax.axvline(200, color=ps.INK, ls="--", lw=1)
ax.set(title="Altitude error around the burst", xlabel="seconds", ylabel="metres", xlim=(170, 300), ylim=(-50, 400))
ax.legend(loc="upper right")
plt.show()
steady = run(1, q_best, z_b)
print(f"mean NIS of the steady-flight design: {np.nanmean(steady.nis[20:200]):.2f} before the burst, {np.nanmean(steady.nis[200:215]):.1f} in the 15 s after")

# %% [markdown]
# Three lessons are in that table.
#
# - The well-tuned filter lags badly, and its NIS jumps far above 1. That jump is the alarm, and it needs no knowledge of the truth.
# - The gate makes it much worse. Once the balloon is falling, every honest reading looks like a glitch and is refused, so the filter
#   never finds out. A gate protects a filter whose model is right and blinds one whose model is wrong.
# - Raising the process noise a hundredfold recovers quickly, but costs about 40% more error in steady flight, every second of
#   the mission. A fading memory is a milder version of the same trade.
#
# The better answer is to run both models at once and let the data say which applies. That is the interacting multiple-model filter of tutorial 11.
#
# ## A short checklist
#
# 1. Write down the state, $\mathbf F$ and $\mathbf H$ for the simplest model that could work.
# 2. Take $\mathbf R$ from the sensor's datasheet, or from a stretch of data where the truth is known.
# 3. Choose $q$ by likelihood. Then check that the mean NIS is near 1.
# 4. Start with an honest $\mathbf P_0$. If you do not know the starting state, say so with a large one.
# 5. Add a gate if the sensor glitches, and watch the fraction it rejects. A gate that fires often is reporting a wrong model.
# 6. Plot the innovations. They should look like noise. Any pattern in them is information the model failed to use.
#
# ### Exercise: the datasheet is wrong
#
# Suppose you do not trust the 15 m figure for the GPS. Using only the readings, estimate the sensor noise as well as the process
# noise. (Hint: tutorial 9 has a function for it.)
#
# ### Answer

# %%
F, Q, H = models.kinematic(1, 1.0, 1.0)
Q_hat, R_hat, _ = kal.em_noise(z, F, H, [z[0], 0.0], np.diag([400.0, 100.0]), Q0=Q, R0=[[50.0**2]], iters=200)
print(f"estimated sensor noise: {np.sqrt(R_hat[0, 0]):.1f} m   (true 15.0 m; the starting guess was 50 m)")
print(f"estimated climb-rate noise: {np.sqrt(Q_hat[1, 1]):.2f} m/s per step   (true 0.30)")

# %% [markdown]
# `kal.em_noise` alternates between smoothing the data with the current noise levels and re-estimating the levels from the smoothed
# result. Sensor noise and process noise can be told apart because they leave different fingerprints: sensor noise is independent from
# one reading to the next, while process noise accumulates.
#
# ## Where next
#
# | If you want | Go to |
# |---|---|
# | The Kalman filter derived properly, with smoothing and consistency tests | Tutorial 9 |
# | Filters that stay accurate in single precision | Tutorial 10 |
# | Models that switch, and filters for when the model is simply wrong | Tutorial 11 |
# | Sensors that are not linear: radar, bearings, anything with an angle | Tutorial 12 |
# | Beliefs that are not bell-shaped | Tutorial 15 |
# | Why any of this is optimal, and what "optimal" means | Tutorials 2 to 5 |
