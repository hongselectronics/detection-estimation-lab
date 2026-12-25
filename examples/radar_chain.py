# %% [markdown]
# Radar chain: matched filter -> CFAR -> tracker.
# One weak target closes at constant speed through a noise floor with a clutter step.
# Combines tutorials 6, 8 and 9.

# %%
import numpy as np
from delab import detection as det, kalman as kal, models, signals as sig
from delab import plotstyle as ps

rng = np.random.default_rng(0)
CELLS, SCANS, L = 600, 60, 64
n = np.arange(L)
pulse = np.exp(1j * np.pi * 0.8 * (n - L / 2) ** 2 / L) * np.hamming(L)   # tapered chirp: low range sidelobes
pulse /= np.linalg.norm(pulse)
floor = np.where(np.arange(CELLS + L) < 250, 1.0, 5.0)                   # 7 dB clutter step
snr = 10 ** (17 / 10)                                                    # after the matched filter, at the target
truth = 520 - 6.3 * np.arange(SCANS)

# %% Detect: compress each echo, then threshold against the local noise
hits, power = [], []
for r in truth:
    x = sig.cwhite(CELLS + L, 1.0, rng) * np.sqrt(floor)
    i = int(round(r))
    x[i : i + L] += np.sqrt(snr * floor[i]) * np.exp(2j * np.pi * rng.random()) * pulse
    y = np.abs(np.correlate(x, pulse, "valid"))[:CELLS] ** 2             # noise power per cell equals the floor
    d, _ = det.cfar(y, 32, 8, 1e-4, "os")
    idx = np.flatnonzero(d)
    hits.append(np.array([k for k in idx if y[k] == y[max(0, k - 3) : k + 4].max()]))  # keep local peaks
    power.append(y)

# %% Track: gate each scan's detections with the filter's own innovation covariance
F, Q = models.constant_velocity(1.0, 0.01)
H, R = np.array([[1.0, 0]]), np.array([[1.0]])
x, P = np.array([520.0, 0.0]), np.diag([25.0, 100.0])
track, used = [], []
for k, h in enumerate(hits):
    if k:
        x, P = F @ x, F @ P @ F.T + Q
    S = (H @ P @ H.T + R)[0, 0]
    ok = h[(h - x[0]) ** 2 / S < 9.0] if len(h) else h                   # 3-sigma gate
    if len(ok):
        z = ok[np.argmin(np.abs(ok - x[0]))]
        K = P @ H.T / S
        x, P = x + K[:, 0] * (z - x[0]), P - K @ H @ P
    used.append(len(ok) > 0)
    track.append(x.copy())
track = np.array(track)
false = sum(np.sum(np.abs(h - r) > 3) for h, r in zip(hits, truth))
print(f"target detected on {np.mean([np.any(np.abs(h - r) <= 3) for h, r in zip(hits, truth)]):.0%} of scans, "
      f"{false} false alarms in {SCANS * CELLS} cells")
print(f"range RMS error {np.sqrt(np.mean((track[10:, 0] - truth[10:]) ** 2)):.2f} cells, "
      f"closing speed estimate {-track[-1, 1]:.2f} (true 6.30)")

# %%
plt = ps.use()
fig, ax = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
ax[0].imshow(10 * np.log10(np.array(power)), aspect="auto", origin="lower", cmap="Greys", vmin=-5, vmax=22)
ax[0].grid(False)
ax[0].set(title="Matched filter output (dB)", xlabel="range cell", ylabel="scan")
for k, h in enumerate(hits):
    ax[1].plot(h, np.full(len(h), k), ".", color=ps.DATA)
ax[1].plot(track[:, 0], np.arange(SCANS), color=ps.BLUE, label="track")
ax[1].plot([], [], ".", color=ps.DATA, label="CFAR detections")
ax[1].set(title="After CFAR and tracking", xlabel="range cell")
ax[1].legend()
plt.show()
