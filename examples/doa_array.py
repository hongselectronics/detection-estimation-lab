"""Find the directions of signals in a multichannel IQ recording from a uniform line array.

    python examples/doa_array.py                            (synthetic demo)
    python examples/doa_array.py capture.npy --spacing 0.4

The recording is a complex .npy array of shape (channels, samples). The channels must be sampled
coherently and phase-calibrated, and the signals must share one narrow band (filter first if they
do not). ``--spacing`` is the element spacing in wavelengths at the signal frequency.
"""
import argparse

import numpy as np

from delab import arrays as arr


def find_directions(X, d=0.5, k=None, smooth=None):
    """Return (angles in degrees, powers in dB above the noise floor) for snapshots X (samples, channels).

    k      number of sources; estimated from the eigenvalues (MDL) when omitted
    smooth subarray size for spatial smoothing; use it when multipath is expected
    """
    R = arr.scm(X)
    if k is None:
        k = arr.n_sources(R, len(X))
    Rs = arr.spatial_smooth(R, smooth) if smooth else R
    if k == 0 or k >= len(Rs):
        return np.array([]), np.array([])
    theta = arr.root_music(Rs, k, d)
    noise = np.linalg.eigvalsh(R)[: len(R) - k].mean()
    A = arr.steering(theta, len(R), d).T                      # powers by least squares on R - noise
    S = np.linalg.pinv(A) @ (R - noise * np.eye(len(R))) @ np.linalg.pinv(A).conj().T
    return np.degrees(theta), 10 * np.log10(np.maximum(np.diag(S).real, 1e-12) / noise)


def demo(rng=7):
    """Five channels, three signals: two well apart and one weak signal close to a strong one."""
    return arr.snapshots(np.radians([-35.0, 8.0, 19.0]), [4.0, 10.0, 0.5], 5, 4000, d=0.45, rng=rng)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file", nargs="?")
    ap.add_argument("--spacing", type=float, default=0.45, help="element spacing in wavelengths")
    ap.add_argument("--sources", type=int, help="number of sources (default: estimate it)")
    ap.add_argument("--smooth", type=int, help="subarray size for spatial smoothing")
    a = ap.parse_args()
    X = np.load(a.file).T if a.file else demo()
    if not a.file:
        print("synthetic recording: signals at -35.0, 8.0 and 19.0 degrees with 6, 10 and -3 dB SNR per channel")
    theta, power = find_directions(X, a.spacing, a.sources, a.smooth)
    print(f"{len(theta)} signal(s) found in {len(X)} snapshots from {X.shape[1]} channels")
    print(f"{'direction (deg)':>16s} {'SNR per channel (dB)':>22s}")
    for t, p in zip(theta, power):
        print(f"{t:16.2f} {p:22.1f}")
