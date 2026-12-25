# %% [markdown]
# # 14. Complex data and sensor arrays
#
# A receiver that mixes to baseband hands you $I + jQ$, not a real waveform. Almost every result so far carries over with a
# transpose changed to a conjugate transpose, and a few constants change. Then a row of antennas turns out to be the same
# mathematics again: direction of arrival is a frequency measured across space instead of time.
#
# **Read alongside:** Kay I, Ch. 15 · Kay II, Ch. 13

# %%
import numpy as np
from delab import arrays as arr, detection as det, estimation as est, signals as sig
from delab import plotstyle as ps

plt = ps.use()
rng = np.random.default_rng(14)
deg = np.degrees

# %% [markdown]
# ## A tone in circular noise
#
# Circular complex noise has independent real and imaginary parts, each with half the variance $\sigma^2$. A complex tone
# $A e^{j(2\pi f n+\phi)}$ is one rotating phasor: it has no mirror image at $-f$, so $f$ can lie anywhere in $(-\tfrac12,\tfrac12)$.
# Its bounds are
#
# $$\operatorname{var}(\hat f)\ge\frac{6\sigma^2}{(2\pi)^2A^2N(N^2-1)},\qquad \operatorname{var}(\hat A)\ge\frac{\sigma^2}{2N}$$
#
# At equal signal-to-noise ratio that frequency bound is half the one for a real tone (tutorial 2), because every IQ sample is two
# real measurements. The MLE is again the peak of the periodogram, and it again breaks down below a threshold SNR.

# %%
N, M, f0 = 32, 300, -0.21
n = np.arange(N)
snr_db = np.arange(-14, 11, 2)
rmse, bound = [], []
for s in snr_db:
    v = 10 ** (-s / 10)
    fh = [est.mle_ctone(np.exp(1j * (2 * np.pi * f0 * n + rng.uniform(0, 2 * np.pi))) + sig.cwhite(N, v, rng))[1] for _ in range(M)]
    rmse.append(np.sqrt(np.mean((np.array(fh) - f0) ** 2)))
    bound.append(np.sqrt(est.crlb_ctone(1, v, N)["f"]))
fig, ax = plt.subplots()
ax.semilogy(snr_db, rmse, "o-", color=ps.BLUE, label="MLE, Monte Carlo")
ax.semilogy(snr_db, bound, color=ps.INK, ls="--", label="CRLB")
ax.set(title="Frequency of a complex tone from 32 IQ samples", xlabel="SNR (dB)", ylabel="RMS error (cycles/sample)")
ax.legend()
plt.show()

# %% [markdown]
# ## What not knowing the phase costs
#
# With the phase known you correlate and keep the real part. Without it, the real part could be anything, so you take the
# magnitude: $T=|\mathbf s^H\mathbf x|^2$. Under noise alone $T$ is exponential, which is why so many radar thresholds are logarithms.
# A target whose echo strength fluctuates (Swerling 1) costs far more than the unknown phase does.

# %%
pfa = 1e-6
db = np.linspace(0, 25, 500)
snr = 10 ** (db / 10)
curves = {"phase known": (det.pd_coherent(snr, pfa), ps.INK), "phase unknown": (det.pd_noncoherent(snr, pfa), ps.BLUE),
          "phase unknown, fluctuating target": (det.pd_noncoherent(snr, pfa, swerling=1), ps.ORANGE)}
fig, ax = plt.subplots()
for name, (pd, c) in curves.items():
    ax.plot(db, pd, color=c, label=name)
    print(f"{name:34s} needs {db[np.searchsorted(pd, 0.9)]:5.1f} dB for Pd = 0.9")
ax.set(title="One pulse, $P_{FA}=10^{-6}$", xlabel="energy / noise variance (dB)", ylabel="$P_D$")
ax.legend()
plt.show()

# %% [markdown]
# Adding $n$ pulses *in phase* buys exactly $10\log_{10}n$ dB. If the phase changes from pulse to pulse you can only add magnitudes, and
# the gain falls short. The shortfall is the integration loss.

# %%
db = np.linspace(-25, 20, 4000)
snr = 10 ** (db / 10)
need = lambda pd: db[np.searchsorted(pd, 0.9)]
one = need(det.pd_noncoherent(snr, pfa))
print("pulses   coherent gain   noncoherent gain   loss")
for k in (10, 100, 1000):
    c, nc = need(det.pd_coherent(snr, pfa)) - need(det.pd_coherent(snr, pfa, k)), one - need(det.pd_noncoherent(snr, pfa, k))
    print(f"{k:5d} {c:12.1f} dB {nc:14.1f} dB {c - nc:9.1f} dB")

# %% [markdown]
# ## An array measures frequency across space
#
# A plane wave from angle $\theta$ reaches each element of a line array a little later than the last. For half-wavelength spacing,
# element $k$ sees the phase $\pi k\sin\theta$, so a snapshot across the array is a complex tone with spatial frequency
# $\tfrac12\sin\theta$. Everything about tones now applies: the plain beamformer is a periodogram, and its resolution is one beamwidth,
# about $100^\circ/m$ for $m$ elements.
#
# Two transmitters $9^\circ$ apart on a 10-element array sit inside one beamwidth.

# %%
m, snaps = 10, 200
true = np.radians([-4.0, 5.0])
X = arr.snapshots(true, [3.0, 3.0], m, snaps, rng=rng)        # each about 5 dB above the noise at one element
R = arr.scm(X)
grid = np.radians(np.linspace(-40, 40, 1601))
fig, ax = plt.subplots()
for name, P, c in (("beamformer", arr.bartlett(R, grid), ps.ORANGE), ("Capon", arr.capon(R, grid), ps.AQUA), ("MUSIC", arr.music(R, 2, grid), ps.BLUE)):
    ax.plot(deg(grid), 10 * np.log10(P / P.max()), color=c, label=name)
for t in true:
    ax.axvline(deg(t), color=ps.INK, ls="--", lw=1)
ax.set(title="Spatial spectra of the same 200 snapshots (true directions dashed)", xlabel="angle (degrees)", ylabel="dB below peak", ylim=(-45, 2))
ax.legend()
plt.show()
print("sources detected from the eigenvalues (MDL):", arr.n_sources(R, snaps))
print("root-MUSIC:", np.round(deg(arr.root_music(R, 2)), 2), "  ESPRIT:", np.round(deg(arr.esprit(R, 2)), 2), "  truth: [-4.  5.]")

# %% [markdown]
# Capon and MUSIC resolve the pair because they use the *structure* of the covariance matrix, not only the power in each direction.
# MUSIC splits its eigenvectors into a signal subspace and a noise subspace and looks for steering vectors orthogonal to the noise.
#
# How accurate can a direction be? The bound has the same shape as the frequency bound, with the array length cubed:
#
# $$\operatorname{var}(\hat\theta)\ge\frac{6}{n\,\text{SNR}\,m(m^2-1)}\cdot\frac{1+1/(m\,\text{SNR})}{(\pi\cos\theta)^2}$$

# %%
th, n_snap = np.radians(10.0), 50
print("SNR per element   root-MUSIC RMS error   bound")
for s_db in (-10, 0, 10, 20):
    s = 10 ** (s_db / 10)
    e = [arr.root_music(arr.scm(arr.snapshots([th], [s], m, n_snap, rng=rng)), 1)[0] - th for _ in range(400)]
    print(f"{s_db:8d} dB {deg(np.sqrt(np.mean(np.square(e)))):17.3f}° {deg(np.sqrt(arr.crlb_doa(th, s, m, n_snap))):12.3f}°")

# %% [markdown]
# ## Multipath breaks the subspace
#
# If the second arrival is a reflection of the first, the two are perfectly correlated. The signal part of the covariance then has rank one
# however many paths there are, and the subspace split fails. Averaging the covariance over overlapping subarrays restores the rank,
# at the price of a shorter array.

# %%
Xc = arr.snapshots(true, [3.0, 3.0], m, snaps, coherent=True, rng=rng)
Rc = arr.scm(Xc)
top = lambda M: np.round(np.sort(np.linalg.eigvalsh(M))[::-1][:3], 2)
print("largest eigenvalues, independent sources:", top(R))
print("largest eigenvalues, coherent sources:   ", top(Rc), " <- only one stands out")
print("root-MUSIC on coherent data:             ", np.round(deg(arr.root_music(Rc, 2)), 2))
print("after smoothing over 7-element subarrays:", np.round(deg(arr.root_music(arr.spatial_smooth(Rc, 7), 2)), 2))

# %% [markdown]
# ## Adaptive beamforming: put a null on the jammer
#
# The MVDR beamformer keeps unit gain toward the target and minimises everything else:
#
# $$\mathbf w=\frac{\mathbf R^{-1}\mathbf a(\theta_0)}{\mathbf a^H(\theta_0)\mathbf R^{-1}\mathbf a(\theta_0)}$$
#
# It is the generalised matched filter of tutorial 6 with space in place of time. Against a jammer 30 dB above the noise it gives
# up almost nothing.

# %%
m, jam = 12, np.radians(18.0)
Rn = arr.covariance([jam], [1000.0], m)
w_conv, w_mvdr = arr.steering(0.0, m) / m, arr.mvdr_weights(Rn, 0.0)
wide = np.radians(np.linspace(-90, 90, 1801))
fig, ax = plt.subplots()
ax.plot(deg(wide), 10 * np.log10(arr.pattern(w_conv, wide) + 1e-12), color=ps.ORANGE, label="plain beamformer")
ax.plot(deg(wide), 10 * np.log10(arr.pattern(w_mvdr, wide) + 1e-12), color=ps.BLUE, label="MVDR")
ax.axvline(deg(jam), color=ps.INK, ls="--", lw=1)
ax.set(title="Beam patterns; jammer at 18° (dashed)", xlabel="angle (degrees)", ylabel="gain (dB)", ylim=(-80, 3))
ax.legend()
plt.show()
for name, w in (("plain", w_conv), ("MVDR", w_mvdr)):
    print(f"{name:6s} output SINR {10 * np.log10(arr.sinr(w, 0.0, 1.0, Rn)):6.1f} dB   (no jammer at all: {10 * np.log10(m):.1f} dB)")

# %% [markdown]
# In practice $\mathbf R$ is estimated from $K$ snapshots, and the estimate is noisy. The fraction of the ideal SINR that survives
# follows a Beta distribution with mean $(K-m+2)/(K+1)$, so about $2m$ snapshots cost 3 dB. Adding a small multiple of the
# identity to $\hat{\mathbf R}$ (diagonal loading) recovers most of it.

# %%
best = arr.sinr(w_mvdr, 0.0, 1.0, Rn)
L = np.linalg.cholesky(Rn)
Ks = np.array([12, 14, 18, 24, 36, 48, 72])
loss = np.zeros((2, len(Ks)))
for i, K in enumerate(Ks):
    for _ in range(300):
        Rh = arr.scm(sig.cwhite((K, m), 1.0, rng) @ L.T)
        for j, load in enumerate((0.0, 10.0)):
            loss[j, i] += arr.sinr(arr.mvdr_weights(Rh, 0.0, loading=load), 0.0, 1.0, Rn) / best / 300
fig, ax = plt.subplots()
ax.plot(Ks, 10 * np.log10(loss[0]), "o-", color=ps.ORANGE, label="sample covariance")
ax.plot(Ks, 10 * np.log10(loss[1]), "o-", color=ps.BLUE, label="with diagonal loading")
ax.plot(Ks, 10 * np.log10((Ks - m + 2) / (Ks + 1)), color=ps.INK, ls="--", label="theory, no loading")
ax.set(title="SINR lost to a noisy covariance estimate, 12 elements", xlabel="training snapshots K", ylabel="loss (dB)")
ax.legend()
plt.show()

# %% [markdown]
# ## Detection when the covariance is unknown
#
# Plug the estimated covariance into the matched filter and the threshold must account for the estimate's randomness. The adaptive
# matched filter and Kelly's GLRT both have false-alarm rates that depend only on $m$ and $K$, never on the interference itself.
# This is CFAR again (tutorial 8), now against any spatial structure.

# %%
m, K, pfa, T = 8, 24, 1e-2, 40_000
s = arr.steering(0.0, m)
print("environment              AMF Pfa    Kelly Pfa   (design 0.010)")
for name, power in (("white noise only", 0.0), ("jammer 40 dB above noise", 1e4)):
    L = np.linalg.cholesky(arr.covariance([0.4], [power], m))
    Z = sig.cwhite((T, K, m), 1.0, rng) @ L.T
    Rh = np.swapaxes(Z, 1, 2) @ Z.conj() / K
    x = sig.cwhite((T, m), 1.0, rng) @ L.T
    a = np.mean(arr.amf(x, s, Rh) > arr.adaptive_threshold("amf", m, K, pfa))
    k = np.mean(arr.kelly(x, s, Rh, K) > arr.adaptive_threshold("kelly", m, K, pfa))
    print(f"{name:24s} {a:.4f}     {k:.4f}")

# %% [markdown]
# ## Try it
#
# 1. Halve the number of snapshots in the two-transmitter example until MUSIC stops resolving them. Does Capon fail earlier or later?
# 2. Give MUSIC the wrong number of sources (1, then 3). Which mistake is worse?
# 3. Point the MVDR beam 2° off the true target direction and include the target in the covariance. The beamformer nulls the
#    signal you wanted. Then add diagonal loading.
# 4. Space the elements a full wavelength apart (`d=1.0`). Where does the second, false peak appear, and why?
