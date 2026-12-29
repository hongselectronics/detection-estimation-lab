# Detection & Estimation Lab

Tutorials, a Python toolbox and interactive demos for stochastic signal processing: detection theory,
estimation theory, and Kalman, robust and nonlinear filtering.

[![tests](https://github.com/hongselectronics/detection-estimation-lab/actions/workflows/tests.yml/badge.svg)](https://github.com/hongselectronics/detection-estimation-lab/actions/workflows/tests.yml)

**[Open the interactive demos](https://hongselectronics.github.io/detection-estimation-lab/)** · [API reference](https://hongselectronics.github.io/detection-estimation-lab/api.html)

[![Two overlapping distributions with a threshold between them, and the ROC curve](docs/img/preview.png)](https://hongselectronics.github.io/detection-estimation-lab/)

I built this to learn the material properly while reading six textbooks. [BOOKS.md](BOOKS.md) maps every chapter to
a tutorial and a function, and says what is not covered yet.

## New to filtering?

Begin with the five **Start here** tutorials. They need no background beyond a little Python, use one example throughout (a weather
balloon with a noisy GPS), and end with a filter you could put on real data. Each has an exercise with a worked answer.

| | Topic | You will build |
|---|---|---|
| S1 | Two numbers that make a filter | the g-h filter |
| S2 | Beliefs you can count | a discrete Bayes filter that finds a train on a loop |
| S3 | Bell curves instead of bar charts | the one-dimensional Kalman filter |
| S4 | Hidden variables | the full Kalman filter, estimating a climb rate nobody measures |
| S5 | Designing a filter that survives real data | tuning by likelihood, outlier gating, sensor fusion |

They follow the path that Roger Labbe's free book *Kalman and Bayesian Filters in Python* made familiar, with their own example, code and
text, and then hand over to the full course below.

## Start

```
pip install -e ".[dev]"
pytest
```

```python
from delab import kalman, models

F, Q = models.constant_velocity(dt=1.0, q=0.02)
x, y = kalman.simulate(F, [[1, 0]], Q, [[25]], [0, 1], T=100, rng=0)
track = kalman.kf(y, F, [[1, 0]], Q, [[25]], x0=[0, 1], P0=[[100, 0], [0, 1]])
print(track.x[-1], track.nis.mean())
```

**In Spyder:** open any file in `tutorials/` and press Shift+Enter to run it one cell at a time. VS Code reads the same
cells. The executed versions are in `notebooks/`, and every tutorial page on the site has a link that opens its notebook in Colab,
where the toolbox installs itself.

## The full course

| | Topic | Covers |
|---|---|---|
| 1 | Random signals | AR processes, spectra, autocorrelation |
| 2 | Cramér-Rao bound | Fisher information, threshold effect, useful bias |
| 3 | Linear models | BLUE, least squares, recursion, forgetting |
| 4 | Maximum likelihood | local maxima, moments, EM |
| 5 | Bayesian estimation | priors, MMSE and MAP, Wiener filters |
| 6 | Neyman-Pearson | matched filter, coloured noise, Bayes risk |
| 7 | Unknown signals | energy detector, estimator-correlator, GLRT, Rao and Wald tests |
| 8 | Unknown noise | CFAR, heavy tails, change detection |
| 9 | Kalman filter | tuning, consistency, smoothing, learning Q and R, continuous time |
| 10 | Numerics | square root, U-D, information and fading-memory forms |
| 11 | Wrong models | H∞, unbiased FIR, SVSF, IMM |
| 12 | Nonlinear filters | EKF, UKF, CKF, sigma-point choices, particles, posterior CRLB |
| 13 | Feedback | observers, LQR, LQG, disturbance rejection |
| 14 | Complex data and arrays | IQ tones, unknown phase, beamforming, MUSIC, adaptive detection |
| 15 | Particle filters in depth | importance sampling, resampling, proposal densities, auxiliary filter, MAP paths |

## Examples

- `examples/radar_chain.py`: pulse compression, CFAR and tracking of one target through a clutter step
- `examples/iq_tones.py`: find narrowband signals in an IQ recording (`.cf32`, `.cs16`, `.npy`) at a false-alarm rate you choose
- `examples/doa_array.py`: directions of arrival from a coherent multichannel recording (`.npy`), by root-MUSIC
- `examples/imu_tracker.py`: 2D inertial navigation with a biased gyro and accelerometer, corrected by position fixes (EKF)
- `examples/frequency_tracker.py`: follow a wandering tone in real time with EKF, UKF and particle filters, against a block peak search
- `examples/sonde_descent.py`: predict a radiosonde landing after losing signal, and check that the error bars are honest

## How the code is checked

The tests compare each algorithm with theory or with a second route to the same answer. For instance, the smoother must
equal direct conditioning of the joint Gaussian, all four alternative Kalman forms must agree, H∞ at θ = 0 must be the Kalman filter, and
every CFAR variant must deliver its design false-alarm rate, the adaptive array detectors must hold theirs whatever the interference, and every particle filter must converge to the Kalman filter, likelihood included. The g-h filter
with Kalman's steady-state gains must equal the Kalman filter, and the Gaussian update must equal a histogram filter on a fine grid. The JavaScript behind the demos is tested against the Python.

## Layout

```
delab/       the toolbox
tutorials/   source of every tutorial (edit these)
notebooks/   executed notebooks (generated)
docs/        the website, served by GitHub Pages
tools/       build_tutorials.py, build_index.py and build_api.py regenerate notebooks/ and docs/
```

After changing a tutorial: `pip install -e ".[docs]"`, then `python tools/build_tutorials.py 9` to rebuild number 9.
After changing a docstring: `python tools/build_api.py`. Changes are listed in [CHANGELOG.md](CHANGELOG.md).

## References

- S. M. Kay, *Fundamentals of Statistical Signal Processing*, Vol. I: *Estimation Theory* (1993); Vol. II: *Detection Theory* (1998)
- R. Labbe, *Kalman and Bayesian Filters in Python* (free online; the Start-here series follows its opening chapters)
- D. Simon, *Optimal State Estimation: Kalman, H∞, and Nonlinear Approaches* (2006)
- Y. S. Shmaliy and S. Zhao, *Optimal and Robust State Estimation* (2022)
- P. Setoodeh, S. Habibi and S. Haykin, *Nonlinear Filters* (2022)
- L. Wang and R. Guan, *State Feedback Control and Kalman Filtering with MATLAB/Simulink Tutorials* (2023)

Tutorial 15 also draws on four papers:

- M. S. Arulampalam, S. Maskell, N. Gordon and T. Clapp, "A tutorial on particle filters for online nonlinear/non-Gaussian Bayesian tracking", *IEEE Trans. Signal Processing* 50(2), 2002
- A. Doucet, S. Godsill and C. Andrieu, "On sequential Monte Carlo sampling methods for Bayesian filtering", *Statistics and Computing* 10, 2000
- M. K. Pitt and N. Shephard, "Filtering via simulation: auxiliary particle filters", *J. American Statistical Association* 94(446), 1999
- S. Godsill, A. Doucet and M. West, "Maximum a posteriori sequence estimation using Monte Carlo particle filters", *Annals of the Institute of Statistical Mathematics* 53(1), 2001

These are independent study notes. The text, code and figures are original, and nothing from the books is reproduced. Buy or borrow the books: the
tutorials assume you have them open.

MIT licence. Bundled in `docs/vendor`: KaTeX (MIT) and Archivo (SIL Open Font License).
