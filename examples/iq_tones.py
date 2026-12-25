"""Find narrowband signals in an IQ recording with a false-alarm rate you choose.

    python examples/iq_tones.py                              (synthetic demo)
    python examples/iq_tones.py capture.cf32 --fs 2.4e6 --fc 403e6

Reads interleaved 32-bit float IQ (.cf32, .fc32, GNU Radio), interleaved signed 16-bit (.cs16, .sc16) or a complex .npy array.
Each block is windowed and transformed, then an ordered-statistic CFAR runs across frequency. The
local noise estimate copes with a sloping or stepped noise floor. A line must repeat in several
blocks to be reported.
"""
import argparse

import numpy as np

from delab import detection as det, signals as sig


def load(path):
    if path.endswith(".npy"):
        return np.load(path).astype(np.complex64)
    if path.endswith((".cs16", ".sc16")):
        a = np.fromfile(path, np.int16).astype(np.float32) / 32768
    else:
        a = np.fromfile(path, np.float32)
    return a[: len(a) // 2 * 2].view(np.complex64)


def find_tones(iq, nfft=4096, pfa=1e-6, min_fraction=0.25):
    """Return a list of (frequency in cycles/sample, SNR in dB in one bin, fraction of blocks)."""
    w = np.hanning(nfft)
    w /= np.linalg.norm(w)
    blocks = iq[: len(iq) // nfft * nfft].reshape(-1, nfft)
    if len(blocks) == 0:
        raise SystemExit(f"recording is shorter than one block of {nfft} samples")
    P = np.abs(np.fft.fftshift(np.fft.fft(blocks * w, axis=1), axes=1)) ** 2
    count, excess = np.zeros(nfft), np.zeros(nfft)
    pad = 40
    for p in P:
        q = np.r_[p[-pad:], p, p[:pad]]          # frequency is circular, so wrap the ends
        d, thr = det.cfar(q, 48, 8, pfa, "os")
        count += d[pad:-pad]
    mean = P.mean(0)
    floor = np.array([np.median(np.take(mean, range(k - 40, k + 41), mode="wrap")) for k in range(nfft)])
    excess = mean / floor
    found = []
    for k in np.flatnonzero(count >= max(1, min_fraction * len(P))):
        near = np.arange(k - 4, k + 5) % nfft
        if mean[k] < mean[near].max():
            continue                             # shoulder of a stronger bin
        a, b, c = np.log(np.take(mean, [k - 1, k, k + 1], mode="wrap"))
        off = 0.5 * (a - c) / (a - 2 * b + c)    # parabola through three log-power bins
        found.append(((k + off) / nfft - 0.5, 10 * np.log10(max(excess[k] - 1, 1e-3)), count[k] / len(P)))
    return found


def demo(n=200_000, rng=3):
    """Coloured noise with three tones, one of them on for only 40% of the time."""
    r = np.random.default_rng(rng)
    x = sig.cwhite(n, 1.0, r)
    x = x + 0.8 * np.concatenate([[0], x[:-1]])  # sloping noise floor
    t = np.arange(n)
    for f, a in ((-0.3127, 0.09), (0.0551, 0.15), (0.2203, 0.15)):
        x += a * np.exp(2j * np.pi * f * t) * ((t < 0.4 * n) if f == 0.2203 else 1)
    return x


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file", nargs="?")
    ap.add_argument("--fs", type=float, default=1.0, help="sample rate in Hz")
    ap.add_argument("--fc", type=float, default=0.0, help="centre frequency in Hz")
    ap.add_argument("--nfft", type=int, default=4096)
    ap.add_argument("--pfa", type=float, default=1e-6, help="false-alarm probability per bin per block")
    a = ap.parse_args()
    iq = load(a.file) if a.file else demo()
    if not a.file:
        print("synthetic recording: tones at -0.3127, 0.0551 and 0.2203 (the last one on 40% of the time)")
    print(f"{'frequency':>16s} {'SNR/bin (dB)':>13s} {'present':>8s}")
    for f, s, c in find_tones(iq, a.nfft, a.pfa):
        print(f"{a.fc + f * a.fs:16.6f} {s:13.1f} {c:8.0%}")
