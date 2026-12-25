# Changelog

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
