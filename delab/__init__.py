"""delab: a small, readable toolbox for detection, estimation and state filtering.

Modules
-------
basics       g-h filter, discrete Bayes filter, one-dimensional Gaussians and Kalman filter
signals      noise generation, autocorrelation, spectra, the Q function
estimation   CRLB, MVU/BLUE/least squares, MLE, EM, Bayesian and Wiener estimators
detection    Neyman-Pearson, matched filter, energy detector, GLRT, CFAR, change detection
kalman       Kalman filter family, smoothing, consistency checks, IMM, EM tuning
robust       H-infinity, unbiased FIR, ML FIR and smooth variable structure filters
nonlinear    EKF, UKF, CKF, particle filter, point-mass filter, posterior CRLB
particles    importance sampling, resampling, proposal densities, auxiliary filter, particle MAP
arrays       beamforming, MUSIC, ESPRIT, MVDR and adaptive detection on a line array
control      discretisation, LQR, observers, LQG and disturbance rejection
models       ready-made motion and benchmark models
"""
from . import arrays, basics, control, detection, estimation, kalman, models, nonlinear, particles, robust, signals

__version__ = "0.4.0"
__all__ = ["basics", "signals", "estimation", "detection", "kalman", "robust", "nonlinear", "particles", "arrays", "control", "models"]
