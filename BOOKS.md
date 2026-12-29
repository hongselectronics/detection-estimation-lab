# Book-to-code map

Where each chapter is covered. "Not yet" means exactly that.

## Labbe, *Kalman and Bayesian Filters in Python* (free online book)

| Chapters | Tutorial | Code |
|---|---|---|
| 1: g-h filter | S1 | `basics.gh_filter`, `gh_from_noise` |
| 2: discrete Bayes filter | S2 | `bayes_update`, `bayes_predict` |
| 3–4: Gaussians, one-dimensional Kalman filter | S3 | `gaussian_multiply`, `gaussian_add`, `kalman_1d` |
| 5–6: multivariate Gaussians and Kalman filter | S4 | `covariance_ellipse`, `kalman.kf` |
| 7: Kalman filter math, process noise design | S5, 9 | `models.kinematic`, `control.discretize_noise` |
| 8: designing filters (order, bad data, fusion, performance) | S5 | `kf(gate=...)`, partial measurements, `Track.nis` (control inputs: `kf(B=, u=)`, no worked example yet) |
| 9–11: nonlinear filtering, UKF, EKF | 12 | `ekf`, `ukf`, `scaled_sigma_points` (robot localisation with landmarks: not yet) |
| 12: particle filters | 12, 15 | `particles` module |
| 13: smoothing | 9 | `rts`, `fixed_lag` |
| 14: adaptive filtering | 10, 11 | `kf(fading=...)`, `imm` (adjustable process noise from the innovations: not yet) |
| Appendices: H∞, ensemble Kalman, least squares | 3, 11 | `robust.hinf`, `estimation.RLS` (ensemble Kalman filter: not yet) |

## Kay, *Fundamentals of Statistical Signal Processing, Vol. I: Estimation Theory* (1993)

| Chapters | Tutorial | Code |
|---|---|---|
| 2–3, 5: unbiased estimation, CRLB, sufficiency | 2 | `estimation.fim_gaussian`, `crlb_signal`, `crlb_sinusoid` (sufficient statistics: not yet) |
| 4, 6, 8: linear model, BLUE, least squares | 3 | `least_squares`, `blue`, `constrained_ls`, `RLS`, `gauss_newton` |
| 7, 9: maximum likelihood, moments | 4 | `mle_sinusoid`, `gauss_newton`, `em_gmm`, `yule_walker` |
| 10–12: Bayesian, MMSE, MAP, Wiener | 5 | `bayes_linear`, `wiener_fir`, `wiener_smoother` |
| 13: Kalman filters | 9, 12 | `kalman.kf`, `nonlinear.ekf` |
| 15: complex data | 14 | `signals.cwhite`, `fim_cgaussian`, `crlb_ctone`, `mle_ctone`; `blue` and `least_squares` accept complex data |

## Kay, *Vol. II: Detection Theory* (1998)

| Chapters | Tutorial | Code |
|---|---|---|
| 2: PDFs, Monte Carlo | 1 | `signals`, `detection.roc` |
| 3–4: Neyman-Pearson, matched filters | 6 | `matched_filter`, `deflection`, `pd_known`, `bayes_threshold` |
| 5: random signals | 7 | `energy_detector`, `estimator_correlator` |
| 6–7: composite tests, unknown parameters | 7 | `glrt_linear`, `glrt_linear_perf`, `tone_detector`, `rao_test`, `wald_test` (locally most powerful test: not yet) |
| 8: random signals, unknown parameters | – | not yet |
| 9: unknown noise | 8 | `glrt_linear` with unknown variance, `cfar`, `pd_ca_cfar` |
| 10: non-Gaussian noise | 7, 8 | `laplace_statistics`, `rao_linear` |
| 12: model change | 8 | `cusum`, `jump_glrt` (segmentation by dynamic programming: not yet) |
| 13: complex data, arrays | 14 | `pd_coherent`, `pd_noncoherent`, complex `matched_filter` and `glrt_linear`, the `arrays` module (broadband arrays: not yet) |

## Simon, *Optimal State Estimation* (2006)

| Chapters | Tutorial | Code |
|---|---|---|
| 1–4: background, least squares, propagation | 1, 3, 13 | `signals`, `estimation`, `control.discretize_noise` |
| 5: Kalman filter | 9 | `kf`, `nees`, `chi2_band` |
| 6: sequential, information, square root, U-D | 10 | `kf_sequential`, `information_filter`, `kf_sqrt`, `kf_ud` |
| 7: steady state, fading memory | 9, 10 | `steady_state`, `kf(fading=...)` (coloured noise, constraints: not yet) |
| 8: continuous-time filter | 9 | `bucy_steady`, `riccati` (steady state and covariance only; no continuous-time simulator) |
| 9: smoothing | 9 | `rts`, `fixed_lag` (fixed-point: not yet) |
| 10: verification, multiple models | 9, 11 | `Track.nis`, `imm` |
| 11: H∞ filter | 11 | `robust.hinf` |
| 12: mixed and constrained H∞ | – | not yet |
| 13–15: EKF, UKF, particle filter | 12, 15 | `ekf`, `ukf`, `scaled_sigma_points`, `particle_filter`, the `particles` module |

## Shmaliy & Zhao, *Optimal and Robust State Estimation* (2022)

| Chapters | Tutorial | Code |
|---|---|---|
| 2–3: background, Kalman, smoothing | 1, 9 | `signals`, `kalman` |
| 4: optimal FIR, maximum-likelihood FIR | 11 | `robust.ml_fir` (OFIR with known initial statistics: not yet) |
| 6: unbiased FIR | 11 | `robust.ufir`, `ufir_batch` |
| 5, 7: FIR smoothing and prediction | – | not yet |
| 8–9: robust FIR under disturbances and uncertainty | – | not yet (tutorial 11 covers the recursive H∞ filter only) |
| 10–11: fusion, delays, applications | – | not yet |

## Setoodeh, Habibi & Haykin, *Nonlinear Filters* (2022)

| Chapters | Tutorial | Code |
|---|---|---|
| 2–3: observability, observers | 13 | `control.observability`, `place_observer` |
| 4: Bayesian filtering, posterior CRLB | 12 | `point_mass_filter`, `pcrlb` |
| 5: Gaussian filters | 10, 12 | `ekf`, `ukf`, `ckf`, `information_filter` |
| 6: particle filter | 12, 15 | `particle_filter`, `sir`, `auxiliary_pf`, `resample` |
| 7: smooth variable-structure filter | 11 | `robust.svsf` |
| 10: expectation-maximisation | 4, 9 | `em_gmm`, `em_noise` |
| 8–9, 11–12: deep learning, reinforcement learning, nonparametric Bayes | – | not yet |

## Wang & Guan, *State Feedback Control and Kalman Filtering with MATLAB/Simulink Tutorials* (2023)

| Chapters | Tutorial | Code |
|---|---|---|
| 1, 3–4: state feedback, discretisation, LQR | 13 | `c2d`, `dlqr`, `place_observer` |
| 5: disturbance rejection, anti-windup | 13 | `augment_disturbance`, `simulate_loop` |
| 2, 6: multivariable integral control, repetitive control | – | not yet |
| 7: Kalman filter, EKF, fading memory | 9, 10, 12 | `kf`, `ekf` (multi-rate: pass NaN for missing samples) |
| 8: sequential and U-D filters | 10 | `kf_sequential`, `kf_ud` |

Kay's Volume III, *Practical Algorithm Development*, is not covered.

Tutorial 14 also goes beyond the books in places: MUSIC, ESPRIT, MVDR with diagonal loading, and the adaptive matched filter and
Kelly detector are standard array-processing results that Kay's Chapter 13 leads up to but does not develop.

Tutorial 15 follows the particle-filter literature more than any one of the books: importance densities, the auxiliary particle
filter and MAP sequence estimation by the Viterbi algorithm come from the papers listed at the end of that tutorial. The two case
studies in `examples/` (`imu_tracker.py`, `frequency_tracker.py`) are standard exercises for a state-space tracking course.

## Simon's MATLAB examples

Dan Simon publishes MATLAB examples with *Optimal State Estimation*. This table says where this repo demonstrates the same idea in
Python, written independently. "Not yet" marks the ones still to do.

| Simon's example | Topic | Here |
|---|---|---|
| DiscreteKFEx1, DiscreteKFAlt | Kalman filter basics | S3, S4, tutorial 9 |
| DiscreteKFEx2 | a filter with the wrong model | S5, tutorial 9 |
| Chemical | recursive least squares | tutorial 3 |
| ContEx | continuous-time Kalman filter | tutorial 9 |
| FixIntSmooth, FixLagSmooth | fixed-interval and fixed-lag smoothing | tutorial 9 |
| FixPtSmooth | fixed-point smoothing | not yet |
| Multiple | multiple-model estimation | tutorial 11 |
| HinfEx1a, HinfEx1b | discrete H∞ filter | tutorial 11 |
| HinfContEx1a, HinfContEx1b | continuous H∞ filter | not yet |
| AddHinfEx1, AddHinfEx3, AddHinfConstr, AddHinfConstrMonte | mixed, robust and constrained H∞ | not yet |
| Colored, Correlated | coloured and correlated noise | not yet |
| Schmidt, Reduced | consider states and reduced-order filters | not yet |
| Robust | robust Kalman filter | not yet |
| KalmanConstrained | state constraints | not yet |
| UnscentedEx | unscented transform | tutorial 12 |
| ExtendedBody, HybridBody, Hybrid2, HybridUKF, HybridSimplex | falling body with continuous dynamics: hybrid EKF, second-order EKF, UKF variants | not yet (EKF and UKF exist; this benchmark and the hybrid forms do not) |
| MotorKalman, MotorSim | stepper motor EKF | not yet |
| Parameter | parameter estimation with an EKF | not yet |
| LinearSimEx1 | numerical integration | not yet |
| ParticleEx1 | bootstrap particle filter | tutorials 12, 15 |
| ParticleEx2, ParticleEx3 | roughening, regularised particle filter | roughening in tutorial 15's notes; regularised filter not yet |
| ParticleEx4, ParticleEx5 | auxiliary and EKF-proposal particle filters | tutorial 15 |
