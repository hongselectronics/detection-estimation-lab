# %% [markdown]
# # Start here 2. Beliefs you can count
#
# A train runs round a loop of 24 track sections. Its one sensor says whether it is in a tunnel, and that sensor is wrong one time in
# ten. Ten of the sections are tunnels. Where is the train?
#
# A single number cannot answer that, because "probably in one of three places" is a perfectly good state of knowledge. So keep one
# probability for every section. That list is the **belief**, and a filter is a rule for updating it.
#
# **Read alongside:** Labbe, *Kalman and Bayesian Filters in Python*, ch. 2

# %%
import numpy as np
from delab import basics as bs
from delab import plotstyle as ps

plt = ps.use()
N = 24
tunnel = np.zeros(N, bool)
tunnel[[1, 2, 3, 7, 12, 13, 18, 19, 20, 21]] = True
P_RIGHT = 0.9
ODOMETER = (0.05, 0.9, 0.05)                    # chance of moving 0, 1 or 2 sections in a tick
belief = np.full(N, 1 / N)                      # no idea at all: every section equally likely


def bars(ax, b, title):
    ax.bar(np.arange(N), b, color=np.where(tunnel, ps.INK, ps.BLUE), width=0.85)
    ax.set(title=title, xlabel="track section (dark bars are tunnels)", ylim=(0, max(0.2, 1.1 * b.max())))


# %% [markdown]
# ## A reading reshapes the belief
#
# The sensor says "tunnel". For each section ask: how likely is that reading if the train were here? In a tunnel section it is 0.9, and
# anywhere else it is 0.1. Multiply the belief by those numbers and rescale so that it sums to one. That is Bayes' rule, and it is the
# whole of the **update** step.

# %%
likelihood = lambda says_tunnel: np.where(tunnel == says_tunnel, P_RIGHT, 1 - P_RIGHT)
after = bs.bayes_update(belief, likelihood(True))
fig, ax = plt.subplots(1, 2, figsize=(9.8, 3.2))
bars(ax[0], belief, "Before any reading")
bars(ax[1], after, 'After one reading of "tunnel"')
plt.show()
print(f"probability of being in a tunnel: {belief[tunnel].sum():.2f} before, {after[tunnel].sum():.2f} after")

# %% [markdown]
# One reading cannot say *which* tunnel. Movement can.
#
# ## Movement shifts the belief, and blurs it
#
# The train moves on one section each tick, but the odometer is imperfect: one time in twenty it has not moved, and one time in twenty it has moved
# two. So slide the whole belief along by one and spread each bar a little over its neighbours. That is the **predict** step. It always
# loses some certainty, just as the update always gains some.

# %%
moved = bs.bayes_predict(after, 1, kernel=ODOMETER)
fig, ax = plt.subplots(figsize=(6, 3.2))
bars(ax, moved, "The same belief one tick later")
plt.show()

# %% [markdown]
# ## Repeat
#
# Update, predict, update, predict. Here is a train that starts in section 20, with a sensor that really does get it wrong sometimes.

# %%
rng = np.random.default_rng(7)
T, pos = 40, 20
truth, wrong, history = [], [], []
belief = np.full(N, 1 / N)
for k in range(T):
    truth.append(pos)
    reading = tunnel[pos] if rng.random() < P_RIGHT else not tunnel[pos]
    wrong.append(reading != tunnel[pos])
    belief = bs.bayes_update(belief, likelihood(reading))
    history.append(belief)
    belief = bs.bayes_predict(belief, 1, kernel=ODOMETER)
    pos = (pos + rng.choice([0, 1, 2], p=ODOMETER)) % N
history, truth, wrong = np.array(history), np.array(truth), np.array(wrong)

fig, ax = plt.subplots(figsize=(9.5, 4))
ax.imshow(history.T, origin="lower", aspect="auto", cmap="Blues", extent=(-0.5, T - 0.5, -0.5, N - 0.5))
ax.plot(truth, "o", color=ps.ORANGE, ms=4, label="where the train really is")
ax.grid(False)
ax.set(title="Belief over time (darker is more probable)", xlabel="tick", ylabel="track section")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16))
plt.show()
on_truth = history[np.arange(T), truth]
near = sum(history[np.arange(T), (truth + d) % N] for d in (-1, 0, 1))        # belief within one section of the truth
print(f"more than half the belief is first within one section of the train at tick {int(np.argmax(near > 0.5))}"
      if (near > 0.5).any() else "the filter never localised the train")
print(f"over the last 20 ticks: {on_truth[-20:].mean():.0%} of the belief on the exact section, {near[-20:].mean():.0%} within one section")
print(f"the most probable section was the right one on {np.mean(history.argmax(1)[-20:] == truth[-20:]):.0%} of those ticks")

# %% [markdown]
# The belief starts spread over the whole loop, breaks into a few candidates that travel together, and narrows to one neighbourhood
# when the pattern of tunnels and open track fits nowhere else. It rarely claims a single section with certainty, and it should not:
# a yes-or-no sensor and a slipping odometer do not carry that much information. The belief says how much is known, no more.
#
# ## A wrong reading does little harm
#
# The sensor lied a few times in that run. Each lie knocks the belief back, and the next honest readings repair it.

# %%
fig, ax = plt.subplots()
ax.plot(near, color=ps.BLUE, label="belief within one section of the truth")
ax.plot(np.flatnonzero(wrong), near[wrong], "v", color=ps.ORANGE, ms=8, label="the sensor was wrong here")
ax.set(title="Confidence in the right answer", xlabel="tick", ylim=(0, 1))
ax.legend(loc="lower right")
plt.show()

# %% [markdown]
# No reading is ever taken as the truth, only as evidence, so a filter built this way is robust without any special handling of bad data.
#
# ## Why not always do this?
#
# It took 24 numbers to locate a train on a small loop. A balloon's altitude to the nearest metre, up to 30 km, needs 30,000. Add its climb
# rate in 100 steps and you need 3 million, and each predict step touches all of them. Add wind and the count passes anything a computer can
# hold. There are two ways out:
#
# - **Assume a shape.** If the belief is always a bell curve, two numbers describe it. That is the Kalman filter, next.
# - **Keep only samples.** Represent the belief by a few thousand guesses. That is the particle filter of tutorials 12 and 15.
#
# The histogram method itself is still used when the state is small. Tutorial 12 uses it, under the name point-mass filter, as the exact answer that
# other filters are judged against.
#
# ### Exercise: a useless sensor
#
# Set `P_RIGHT = 0.5` and run the loop again. What happens to the belief, and why?
#
# ### Answer

# %%
flat = np.full(N, 0.5)                           # the likelihood when the sensor is a coin toss
b = bs.bayes_update(after, flat)
print("largest change in the belief from an update with a coin-toss sensor:", np.abs(b - after).max())
for _ in range(400):
    b = bs.bayes_predict(b, 1, kernel=ODOMETER)
print(f"after 400 predictions with no information: belief ranges from {b.min():.4f} to {b.max():.4f} (uniform is {1 / N:.4f})")

# %% [markdown]
# A reading that is equally likely everywhere multiplies every bar by the same number, and rescaling undoes it. The update does nothing, the
# predictions keep blurring, and the belief drifts back to "no idea". Information comes only from readings that are more likely in some
# places than in others.
#
# ## Next
#
# Replace the bar chart with a bell curve.
