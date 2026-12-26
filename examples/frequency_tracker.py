# %% [markdown]
# Frequency tracker: follow a tone whose frequency wanders, sample by sample and in real time.
#
# The state is [phase, frequency, frequency rate, amplitude] and the measurement is amplitude * cos(phase)
# in noise. Three filters are compared with the obvious alternative, a spectral peak search on the most
# recent block of samples. A block must be long to beat the noise and short to keep up with the
# frequency, and it cannot be both. Simulated data.

# %%
import numpy as np

from delab import estimation as est, nonlinear as nl, particles as pt, plotstyle as ps

ACQ = 128                                                # samples used to get started
F = np.array([[1.0, 1, 0.5, 0], [0, 1, 1, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
f = lambda x: x @ F.T
h = lambda x: (x[..., 3] * np.cos(x[..., 0]))[..., None]


def simulate(n=3000, snr_db=5.0, rng=None):
    """A unit tone whose frequency sweeps slowly and jitters. Returns (samples, frequency in cycles/sample)."""
    rng = np.random.default_rng(rng)
    freq = 0.06 + 0.02 * np.sin(2 * np.pi * np.arange(n) / 1500) + np.cumsum(2e-5 * rng.standard_normal(n))
    phase = 2 * np.pi * np.cumsum(freq) + rng.uniform(0, 2 * np.pi)
    return np.cos(phase) + np.sqrt(0.5 / 10 ** (snr_db / 10)) * rng.standard_normal(n), freq


def acquire(y):
    """Starting state, its uncertainty, and the noise level, from a peak search on the first block."""
    n = np.arange(ACQ)
    A, f0, phi = est.mle_sinusoid(y[:ACQ])
    var = np.mean((y[:ACQ] - A * np.cos(2 * np.pi * f0 * n + phi)) ** 2)
    return np.array([phi, 2 * np.pi * f0, 0.0, A]), np.diag([0.5**2, (np.pi / ACQ) ** 2, 1e-6, 0.2**2]), var


def track(y, method="ekf", q_rate=1e-9, M=1000, rng=None):
    """Real-time frequency estimate (cycles/sample) at every sample, by "ekf", "ukf" or "particle".

    q_rate is the variance of the step-to-step change in frequency rate: larger follows faster
    manoeuvres and passes more noise.
    """
    x0, P0, var = acquire(y)
    Q, R = np.diag([1e-10, 1e-14, q_rate, 1e-6]), np.array([[var]])
    if method == "ekf":
        jac = lambda x: np.array([[-x[3] * np.sin(x[0]), 0.0, 0.0, np.cos(x[0])]])
        out = nl.ekf(y, f, h, Q, R, x0, P0, F=lambda x: F, H=jac)
    elif method == "ukf":
        out = nl.ukf(y, f, h, Q, R, x0, P0)
    else:
        start = lambda M, r: x0 + r.standard_normal((M, 4)) * np.sqrt(np.diag(P0))
        out = pt.sir(y, f, h, Q, R, start, M=M, rng=rng)
    return out.x[:, 1] / (2 * np.pi)


def block_peak(y, block, centred=False, hop=8):
    """Spectral peak of each block of samples, reported at the block's end (real time) or its centre (hindsight)."""
    starts = np.arange(0, len(y) - block + 1, hop)
    peaks = [est.mle_sinusoid(y[s : s + block])[1] for s in starts]
    return np.interp(np.arange(len(y)), starts + (block / 2 if centred else block - 1), peaks)


# %% Compare over several runs at three noise levels
if __name__ == "__main__":
    methods = {"last 64 samples": lambda y: block_peak(y, 64), "last 128 samples": lambda y: block_peak(y, 128),
               "extended Kalman": lambda y: track(y, "ekf"), "unscented Kalman": lambda y: track(y, "ukf"),
               "particle (1000)": lambda y: track(y, "particle", rng=1), "128, with hindsight": lambda y: block_peak(y, 128, centred=True)}
    keep = slice(2 * ACQ, -ACQ)                          # score the stretch where every method has data
    print("frequency RMS error in thousandths of a cycle per sample, 4 runs each. The last column is not real time.")
    print(f"{'SNR':>8s}" + "".join(f"{m:>21s}" for m in methods))
    for snr in (10, 0, -5):
        errs = {m: [] for m in methods}
        for seed in range(4):
            y, freq = simulate(snr_db=snr, rng=seed)
            for m, run in methods.items():
                errs[m].append((run(y) - freq)[keep])
        print(f"{snr:5d} dB" + "".join(f"{1e3 * np.sqrt(np.mean(np.square(v))):21.2f}" for v in errs.values()))

    # %%
    y, freq = simulate(snr_db=0, rng=3)
    plt = ps.use()
    fig, ax = plt.subplots(figsize=(9.5, 4))
    ax.plot(freq, color=ps.TRUTH, lw=1.4, label="true frequency")
    ax.plot(block_peak(y, 128), color=ps.ORANGE, lw=1.2, label="peak of the last 128 samples")
    ax.plot(track(y, "ekf"), color=ps.BLUE, lw=1.2, label="extended Kalman filter")
    ax.set(title="A wandering tone at 0 dB SNR, tracked in real time", xlabel="sample", ylabel="frequency (cycles/sample)", ylim=(0.03, 0.09))
    ax.legend()
    plt.show()
