# %% [markdown]
# # 8. Unknown noise: CFAR, heavy tails and change detection
#
# A threshold computed for the wrong noise power is useless: when the noise is 3 dB stronger than assumed, a $10^{-6}$ false-alarm design fails by
# orders of magnitude. Detectors that estimate the noise as they go keep a **constant false alarm rate**.
#
# **Read alongside:** Kay II, Ch. 9, 10, 12

# %%
import numpy as np
from delab import detection as det, signals as sig
from delab import plotstyle as ps

plt = ps.use()
rng = np.random.default_rng(8)
print(f"design Pfa 1e-06 with fixed threshold; noise 3 dB up -> {1e-6 ** (1/2):.1e}")

# %% [markdown]
# ## Cell-averaging CFAR
#
# Estimate the noise around each cell from $N$ neighbours, skipping guard cells the target may have leaked into. For square-law
# detected Gaussian noise the multiplier follows exactly:
#
# $$\alpha = N\left(P_{FA}^{-1/N}-1\right)$$

# %%
cells = 400
noise = np.where(np.arange(cells) < 220, 1.0, 20.0)          # clutter edge, 13 dB
p = noise * rng.exponential(size=cells)
targets = {60: 40, 120: 45, 126: 200, 300: 900}
for c, power in targets.items():
    p[c] += power
fig, ax = plt.subplots(figsize=(9.5, 4))
ax.plot(10 * np.log10(p), color=ps.DATA, lw=0.9, label="received power")
for kind, c in (("ca", ps.BLUE), ("go", ps.ORANGE), ("os", ps.AQUA)):
    d, thr = det.cfar(p, 24, 4, 1e-4, kind)
    ax.plot(10 * np.log10(thr), color=c, lw=1.4, label=kind.upper())
    print(f"{kind.upper()}: detections at {np.flatnonzero(d)}")
ax.plot(list(targets), [10 * np.log10(p[c]) + 1.5 for c in targets], "v", color=ps.INK, label="targets")
ax.set(title="Three CFAR thresholds on one range profile", xlabel="range cell", ylabel="dB", ylim=(-15, 35))
ax.legend(ncol=5, loc="lower center")
plt.show()

# %% [markdown]
# No version wins everywhere. Cell averaging is best in uniform noise, "greatest of" protects against false alarms at the clutter edge, and
# ordered statistics (OS) still see the weaker of two close targets, which the strong neighbour hides from the averaging versions.
#
# Estimating the noise costs sensitivity, the **CFAR loss**, and it shrinks as more cells are averaged:

# %%
snr = np.linspace(0, 40, 4001)
fixed = (1e-6) ** (1 / (1 + 10 ** (snr / 10)))
ref = snr[np.searchsorted(fixed, 0.5)]
for N in (8, 16, 32, 64):
    print(f"N={N:3d} training cells: CFAR loss {snr[np.searchsorted(det.pd_ca_cfar(10**(snr/10), N, 1e-6), 0.5)] - ref:.2f} dB")

# %% [markdown]
# ## Heavy-tailed noise
#
# Averaging is only optimal for Gaussian noise. With Laplacian noise, large samples say little, so the likelihood ratio *clips* them. For weak signals
# even counting signs beats the sample mean.

# %%
N, A = 40, 0.35
w = rng.laplace(size=(40_000, N))
t0, t1 = det.laplace_statistics(w, A, 1.0), det.laplace_statistics(w[::-1] + A, A, 1.0)
fig, ax = plt.subplots()
for k, c, l in (("lrt", ps.BLUE, "likelihood ratio (clipping)"), ("sign", ps.AQUA, "sign detector"), ("mean", ps.ORANGE, "sample mean")):
    jitter = 1e-3 * rng.standard_normal(len(w)) if k == "sign" else 0   # break ties between integer counts
    ax.semilogx(*det.roc(t0[k] + jitter, t1[k] + jitter), color=c, label=l)
ax.set(title="Weak DC level in Laplacian noise", xlabel="$P_{FA}$", ylabel="$P_D$")
ax.legend()
plt.show()

# %% [markdown]
# ## When did it change?
#
# Page's cumulative-sum test accumulates log-likelihood ratios and resets at zero. The statistic drifts down before a change and up
# after it, so the alarm comes quickly.

# %%
x = rng.standard_normal(300)
x[180:] += 1.0
alarm, g, onset = det.cusum(x, 0, 1.0, 1.0, thr=8)
n0, T = det.jump_glrt(x, 1.0)
fig, ax = plt.subplots(2, 1, figsize=(8.4, 4.4), sharex=True)
ax[0].plot(x, color=ps.DATA, lw=0.9)
ax[0].set(title="A change you can barely see", ylabel="x[n]")
ax[1].plot(g, color=ps.BLUE)
ax[1].axhline(8, color=ps.INK, ls="--", lw=1)
ax[1].axvline(180, color=ps.INK, lw=1)
ax[1].set(title="CUSUM statistic, stopped at the alarm", xlabel="sample")
plt.show()
print(f"true change 180; alarm at {alarm}; CUSUM onset estimate {onset}; offline GLRT estimate {n0}")

# %% [markdown]
# ## Try it
#
# 1. Slide the two close targets apart, one cell at a time. When does CA-CFAR start seeing both?
# 2. Measure the false alarm rate of each CFAR in the ten cells either side of the clutter edge, over many noise draws.
# 3. Trade CUSUM threshold against average detection delay, and against mean time between false alarms.
