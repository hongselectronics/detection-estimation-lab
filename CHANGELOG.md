# Changelog

## 0.3.0 (2026-12-26)

Added
- `delab.particles`: importance sampling, four resampling schemes, a general particle filter (`sir`) with prior, linearized (optimal
  for a linear sensor), fixed or user-supplied importance densities, the auxiliary particle filter with two look-ahead scores and
  full adaptation, weighted kernel density estimates, and MAP sequence estimation over particles by the Viterbi algorithm (`particle_map`).
  The filters return an estimate of the log marginal likelihood.
- `nonlinear.scaled_sigma_points`; `sigma_points` and `unscented_transform` take a choice of matrix square root.
- `ekf` and `ukf` skip the update on a row of NaN, as `kf` does.
- Tutorial 15, *Particle filters in depth*. A new section on sigma-point choices in tutorial 12.
- `examples/imu_tracker.py` and `examples/frequency_tracker.py`.

## 0.2.0 (2026-12-25)

Added
- `delab.arrays`: steering vectors, beamformer, Capon and MUSIC spectra, root-MUSIC, ESPRIT, source counting (AIC, MDL),
  spatial smoothing, the single-source direction bound, MVDR weights, and the adaptive matched filter and Kelly GLRT with
  their exact thresholds.
- Complex data: `fim_cgaussian`, `crlb_ctone`, `mle_ctone`, `pd_coherent`, `pd_noncoherent` (steady, Swerling 1 and 2 targets).
  `matched_filter`, `deflection`, `glrt_linear` and `glrt_linear_perf` now accept complex data.
- Detection: `rao_test`, `wald_test`, `rao_linear`.
- Kalman: `fixed_lag` smoother, `bucy_steady` and `riccati` for the continuous-time filter.
- Tutorial 14, *Complex data and sensor arrays*. New sections in tutorial 7 (Rao and Wald tests) and tutorial 9
  (fixed-lag smoothing, continuous time).
- Site: a direction-finding demo, an API reference page, and "Run in Colab" links on every tutorial.
- `examples/doa_array.py`: directions of arrival from a multichannel recording.
- Linting with ruff; CI also runs on Windows.

Changed
- `matched_filter` conjugates the replica. Results for real data are unchanged.

## 0.1.0 (2026-12-25)

First release: toolbox, 13 tutorials, 8 demos, 3 examples.
