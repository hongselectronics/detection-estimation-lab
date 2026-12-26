# %% [markdown]
# 2D inertial tracker: a gyro and a two-axis accelerometer, corrected by position fixes.
#
# A vehicle drives a winding path. Its inertial unit reports turn rate and body-frame acceleration 50 times
# a second, each with a constant bias. Integrating those alone (dead reckoning) drifts without limit. An
# extended Kalman filter integrates the same data but also estimates the three biases, using a position
# fix once a second. After a minute the fixes drop out for 15 seconds, which shows how well the calibrated
# unit coasts. Simulated data. The state is [x, y, vx, vy, heading, gyro bias, accel bias x, accel bias y].

# %%
import numpy as np

from delab import nonlinear as nl, plotstyle as ps

DT, T = 0.02, 4500
SIG_GYRO, SIG_ACC, SIG_FIX = 0.005, 0.05, 1.5          # rad/s, m/s^2 and m, per sample
BIAS = np.array([0.02, 0.15, -0.10])                   # gyro (rad/s), accelerometer x and y (m/s^2)
OUTAGE = (60.0, 75.0)
t = np.arange(T) * DT
out = (t >= OUTAGE[0]) & (t < OUTAGE[1])


def mechanise(x, gyro, acc):
    """One step of inertial navigation: remove the bias estimates, rotate to the world frame, integrate."""
    px, py, vx, vy, th, bg, bax, bay = np.moveaxis(x, -1, 0)
    ax, ay = acc[0] - bax, acc[1] - bay
    awx, awy = np.cos(th) * ax - np.sin(th) * ay, np.sin(th) * ax + np.cos(th) * ay
    return np.stack([px + vx * DT + 0.5 * awx * DT**2, py + vy * DT + 0.5 * awy * DT**2, vx + awx * DT, vy + awy * DT,
                     th + (gyro - bg) * DT, bg, bax, bay], axis=-1)


def integrate(x0, gyro, acc):
    x = np.zeros((T, 8))
    x[0] = x0
    for k in range(1, T):
        x[k] = mechanise(x[k - 1], gyro[k - 1], acc[k - 1])
    return x


def run(seed):
    """Simulate one drive. Returns truth, the fixes, dead reckoning and the filter's track."""
    rng = np.random.default_rng(seed)
    turn = 0.35 * np.sin(2 * np.pi * t / 23) + 0.15 * np.sin(2 * np.pi * t / 7)
    push = 0.8 * np.sin(2 * np.pi * t / 11)
    body_acc = np.stack([push, (5 + np.cumsum(push) * DT) * turn], axis=1)     # forward and centripetal
    truth = integrate([0, 0, 5.0, 0, 0, 0, 0, 0], turn, body_acc)
    gyro = turn + BIAS[0] + SIG_GYRO * rng.standard_normal(T)
    acc = body_acc + BIAS[1:] + SIG_ACC * rng.standard_normal((T, 2))
    fixes = np.full((T, 2), np.nan)
    has_fix = (np.arange(T) % 50 == 0) & ~out
    fixes[has_fix] = truth[has_fix, :2] + SIG_FIX * rng.standard_normal((has_fix.sum(), 2))
    dead = integrate(truth[0], gyro, acc)               # no corrections, no bias estimates
    # Sensor noise enters through the integration, so it sets the process noise.
    Q = np.diag([1e-8, 1e-8, (SIG_ACC * DT) ** 2, (SIG_ACC * DT) ** 2, (SIG_GYRO * DT) ** 2, 1e-12, 1e-10, 1e-10])
    x0 = np.array([0, 0, 5.0, 0, 0.05, 0, 0, 0])        # heading starts 3 degrees wrong, biases unknown
    P0 = np.diag([4, 4, 1, 1, 0.1**2, 0.05**2, 0.3**2, 0.3**2])
    ekf = nl.ekf(fixes, lambda x, k: mechanise(x, gyro[k - 1], acc[k - 1]), lambda x: x[..., :2], Q, SIG_FIX**2 * np.eye(2),
                 x0, P0, timed=True)
    return truth, fixes, dead, ekf


# %% Five drives for the statistics
runs = [run(seed) for seed in range(5)]
dist = lambda a, b: np.hypot(*(a[:, :2] - b[:, :2]).T)
rms = lambda v: np.sqrt(np.mean(np.square(v)))
err = np.array([dist(ekf.x, truth) for truth, _, _, ekf in runs])
dead_err = np.array([dist(dead, truth) for truth, _, dead, _ in runs])
inside = []
for truth, _, _, ekf in runs:
    e = ekf.x[:, :2] - truth[:, :2]
    inside.append(np.einsum("ki,kij,kj->k", e, np.linalg.inv(ekf.P[:, :2, :2]), e)[t > 10] < 5.99)
coast = [np.hypot(*((dead[out][-1] - dead[out][0]) - (truth[out][-1] - truth[out][0]))[:2]) for truth, _, dead, _ in runs]
print(f"dead reckoning: {dead_err[:, np.searchsorted(t, 10)].mean():.1f} m off after 10 s, {dead_err[:, -1].mean():.0f} m after {T * DT:.0f} s")
print(f"filter with fixes: {rms(err[:, t < 20]):.2f} m RMS in the first 20 s while it learns the biases, "
      f"{rms(err[:, (t >= 30) & (t < 60)]):.2f} m once it has (a single fix: {SIG_FIX * 2**0.5:.2f} m)")
print(f"15 s without fixes: the filter's error grew to {err[:, out][:, -1].mean():.1f} m; "
      f"uncalibrated dead reckoning drifted {np.mean(coast):.0f} m in the same 15 s")
print(f"position error inside the filter's own 95% ellipse {np.mean(inside):.0%} of the time")
truth, fixes, dead, ekf = runs[0]
print("biases, first drive   gyro (rad/s)   accel x   accel y (m/s^2)")
print(f"  true      {BIAS[0]:20.4f} {BIAS[1]:9.3f} {BIAS[2]:9.3f}")
print(f"  estimated {ekf.x[-1, 5]:20.4f} {ekf.x[-1, 6]:9.3f} {ekf.x[-1, 7]:9.3f}")

# %%
plt = ps.use()
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(truth[:, 1], truth[:, 0], color=ps.TRUTH, lw=1.4, label="truth")           # y across, since the drive runs along y
ax[0].plot(dead[:, 1], dead[:, 0], color=ps.ORANGE, lw=1.2, label="dead reckoning")
ax[0].plot(fixes[:, 1], fixes[:, 0], ".", color=ps.DATA, ms=4, label="position fixes")
ax[0].plot(ekf.x[:, 1], ekf.x[:, 0], color=ps.BLUE, lw=1.4, label="filter")
ax[0].set(title="Path, first drive", xlabel="y (m)", ylabel="x (m)", aspect="equal", xlim=(truth[:, 1].min() - 25, truth[:, 1].max() + 25),
          ylim=(truth[:, 0].min() - 60, truth[:, 0].max() + 90))
ax[0].legend(fontsize=8, ncol=2, loc="upper left")
ax[1].semilogy(t, np.maximum(dead_err[0], 1e-2), color=ps.ORANGE, label="dead reckoning")
ax[1].semilogy(t, np.maximum(err[0], 1e-2), color=ps.BLUE, label="filter")
ax[1].semilogy(t, 2 * np.sqrt(ekf.P[:, 0, 0] + ekf.P[:, 1, 1]), color=ps.BLUE, lw=0.8, ls="--", label="filter's own 2σ")
ax[1].axvspan(*OUTAGE, color=ps.GRID, zorder=0)
ax[1].set(title="Position error (no fixes in the shaded 15 s)", xlabel="time (s)", ylabel="metres")
ax[1].legend(fontsize=8)
plt.show()
