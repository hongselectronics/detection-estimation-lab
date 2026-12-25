# %% [markdown]
# Radiosonde descent: when does it land, and how sure are we?
#
# Under a parachute, terminal speed falls as the air thickens: v(h) = v0 exp(h / 2Hs). The filter
# estimates altitude and ln(v0) from noisy altitude reports. The signal is lost behind the horizon
# at 1500 m, and the filter then has to predict the landing with an honest error bar.
# Simulated data, a deliberately simple atmosphere, and a flat ground at 300 m.

# %%
import numpy as np
from delab import nonlinear as nl
from delab import plotstyle as ps

HS, DT, GROUND, LOST = 7400.0, 5.0, 300.0, 1500.0
fall = lambda x: np.stack([x[..., 0] - DT * np.exp(x[..., 1] + x[..., 0] / (2 * HS)), x[..., 1]], axis=-1)
h = lambda x: x[..., :1]
Q = np.diag([5.0**2, 0.004**2])          # gusts, and a slowly wandering fall rate
R = np.array([[15.0**2]])
x0, P0 = np.array([28000.0, np.log(6.0)]), np.diag([500.0**2, 0.3**2])


def fly(rng):
    x = [x0 + np.sqrt(np.diag(P0)) * rng.standard_normal(2)]
    while x[-1][0] > GROUND:
        x.append(fall(x[-1]) + np.sqrt(np.diag(Q)) * rng.standard_normal(2))
    return np.array(x)


def landing_time(x, P, rng, M=1000):
    """Fly many samples of the final estimate down to the ground; return their landing times."""
    X = x + rng.standard_normal((M, 2)) @ np.linalg.cholesky(P).T
    t, k = np.zeros(M), 0
    while np.any(t == 0):
        k += 1
        prev, X = X, fall(X) + rng.standard_normal((M, 2)) * np.sqrt(np.diag(Q))
        now = (X[:, 0] <= GROUND) & (t == 0)
        t[now] = (k - 1 + (prev[now, 0] - GROUND) / (prev[now, 0] - X[now, 0])) * DT
    return t


# %% Is the 90% interval really right 90% of the time?
rng = np.random.default_rng(1)
inside, err, width = [], [], []
for run in range(200):
    x = fly(rng)
    seen = int(np.argmax(x[:, 0] < LOST))
    y = x[:seen, :1] + 15 * rng.standard_normal((seen, 1))
    t = nl.ukf(y, fall, h, Q, R, x0, P0)
    T = landing_time(t.x[-1], t.P[-1], rng)
    a, b = x[-2, 0], x[-1, 0]
    actual = (len(x) - 2 - (seen - 1) + (a - GROUND) / (a - b)) * DT
    lo, hi = np.quantile(T, [0.05, 0.95])
    inside.append(lo < actual < hi), err.append(np.median(T) - actual), width.append(hi - lo)
print(f"200 flights: 90% interval contained the landing {np.mean(inside):.0%} of the time")
print(f"median interval width {np.median(width):.0f} s, RMS error of the median prediction {np.sqrt(np.mean(np.square(err))):.1f} s, "
      f"after {np.median([actual]):.0f} s without signal")

# %%
plt = ps.use()
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
s = np.arange(len(x)) * DT / 60
ax[0].plot(s, x[:, 0] / 1000, color=ps.TRUTH, label="true altitude")
ax[0].plot(s[:seen], y[:, 0] / 1000, ".", ms=3, color=ps.DATA, label="reports")
ax[0].axhline(LOST / 1000, color=ps.ORANGE, ls="--", lw=1, label="signal lost")
ax[0].set(title="One descent", xlabel="minutes", ylabel="altitude (km)")
ax[0].legend()
ax[1].hist(T, 40, color=ps.BLUE, alpha=0.7)
ax[1].axvline(actual, color=ps.INK, ls="--")
ax[1].set(title="Predicted landing time (dashed: actual)", xlabel="seconds after signal loss", yticks=[])
plt.show()
