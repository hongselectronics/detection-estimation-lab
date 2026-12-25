# %% [markdown]
# # 11. When the model is wrong: H∞, FIR, SVSF and multiple models
#
# The Kalman filter is optimal *for the model you gave it*. These filters give up some of that optimality to survive modelling errors.
#
# | Filter | Idea | Needs Q, R? |
# |---|---|---|
# | H∞ | bound the worst case, not the average | as design weights |
# | UFIR | least squares over the last N points | no |
# | SVSF | push the estimate toward the measurement with a bounded switch | no |
# | IMM | run several models and weigh them by likelihood | yes, per model |
#
# **Read alongside:** Simon, §10.2, Ch. 11 · Shmaliy & Zhao, Ch. 4, 6, 8 · Setoodeh et al., Ch. 7

# %%
import numpy as np
from delab import kalman as kal, models, robust as rob
from delab import plotstyle as ps

plt = ps.use()
rms = lambda e: float(np.sqrt(np.mean(e**2)))

# %% [markdown]
# ## H∞: prepare for an adversary
#
# Treat noise as an opponent with limited energy and require
#
# $$\frac{\sum\|\mathbf x-\hat{\mathbf x}\|^2}{\text{disturbance energy}} < \frac1\theta$$
#
# The recursion is the Kalman filter with one extra term, $-\theta\bar{\mathbf S}$, that keeps the covariance (and so the gain) larger. At $\theta=0$ it *is* the
# Kalman filter. Too large a $\theta$ asks for the impossible, and no solution exists.

# %%
F, Q = models.constant_velocity(1.0, 0.001)
H, R, x0, P0 = np.array([[1.0, 0]]), np.array([[1.0]]), np.zeros(2), np.eye(2)
print("theta   nominal RMS   RMS with an unmodelled constant acceleration of 0.02")
for th in (0.0, 0.1, 0.2, 0.3):
    a, b = [], []
    for seed in range(100):
        x, y = kal.simulate(F, H, Q, R, x0, 100, rng=seed)
        xb, yb = kal.simulate(F, H, Q, R, x0, 100, B=np.array([[0.5], [1.0]]), u=np.full(100, 0.02), rng=seed)
        a.append(rob.hinf(y, F, H, Q, R, x0, P0, th).x[20:, 0] - x[20:, 0])
        b.append(rob.hinf(yb, F, H, Q, R, x0, P0, th).x[20:, 0] - xb[20:, 0])
    print(f"{th:4.2f}   {rms(np.array(a)):8.3f}      {rms(np.array(b)):8.3f}")

# %% [markdown]
# A little accuracy is lost when the model is right, and much more is saved when it is wrong.
#
# ## UFIR: a finite memory cannot be poisoned for long
#
# The unbiased FIR filter ignores noise statistics and initial conditions and fits the last $N$ measurements. Small $N$ is noisy, large $N$ is biased by process noise,
# and there is an optimum between them.

# %%
F, Q = models.constant_velocity(1.0, 0.01)
R = np.array([[9.0]])
runs = [kal.simulate(F, H, Q, R, x0, 200, rng=s) for s in range(30)]
Ns = np.unique(np.round(np.geomspace(3, 100, 16)).astype(int))
err = [rms(np.array([rob.ufir_batch(y, F, H, N).x[100:, 0] - x[100:, 0] for x, y in runs])) for N in Ns]
best = rms(np.array([kal.kf(y, F, H, Q, R, x0, P0).x[100:, 0] - x[100:, 0] for x, y in runs]))
fig, ax = plt.subplots()
ax.semilogx(Ns, err, "o-", color=ps.BLUE, label="UFIR")
ax.axhline(best, color=ps.INK, ls="--", lw=1.2, label="Kalman, exact Q and R")
ax.set(title="Choosing the averaging horizon", xlabel="horizon N", ylabel="position RMS error", ylim=(0, None))
ax.legend()
plt.show()
Nopt = int(Ns[np.argmin(err)])
print("best horizon", Nopt)

# %% [markdown]
# Now give the Kalman filter badly wrong noise levels and disturb the target for a few steps. UFIR's settings do not change.

# %%
rng = np.random.default_rng(11)
T = 300
x = np.zeros((T, 2))
Lq = np.linalg.cholesky(Q)
for k in range(1, T):
    kick = np.array([0, 3.0]) if 150 <= k < 155 else 0
    x[k] = F @ x[k - 1] + Lq @ rng.standard_normal(2) + kick
y = x[:, :1] + 3 * rng.standard_normal((T, 1))
filters = {
    "Kalman, exact noise": (kal.kf(y, F, H, Q, R, x0, P0).x, ps.INK),
    "Kalman, Q 100× too small": (kal.kf(y, F, H, Q / 100, R, x0, P0).x, ps.ORANGE),
    f"UFIR, N = {Nopt}": (rob.ufir(y, F, H, Nopt).x, ps.BLUE),
}
fig, ax = plt.subplots()
for name, (est, c) in filters.items():
    ax.plot(est[:, 0] - x[:, 0], color=c, lw=1.6, label=name)
    e = est[:, 0] - x[:, 0]
    print(f"{name:26s} RMS before {rms(e[50:150]):5.2f}   during and after {rms(e[150:220]):6.2f}")
ax.set(title="Position error; velocity kicked during steps 150-154", xlabel="step", xlim=(100, 260))
ax.legend()
plt.show()

# %% [markdown]
# ## SVSF: switching with a soft edge
#
# The corrective term always points toward the measurement and is large enough to guarantee convergence. The raw version chatters; replacing
# $\operatorname{sign}(e)$ with a saturation of width $\psi$ removes the chatter inside the boundary layer.

# %%
A = np.array([[1, 0.05], [-0.4, 0.95]])
xs, ys = kal.simulate(A, np.eye(2), 1e-5 * np.eye(2), 0.01 * np.eye(2), [1, 0], 200, rng=2)
wrong = lambda z: A @ z * np.array([1.0, 0.8])         # model error in the second state
for psi in (None, 0.2, 0.5, 1.0):
    t = rob.svsf(ys, wrong, np.eye(2), [0, 0], gamma=0.1, psi=None if psi is None else [psi, psi])
    print(f"boundary {str(psi):5s} RMS error {rms(t.x[20:] - xs[20:]):.3f}")
print(f"raw measurement RMS error {rms(ys[20:] - xs[20:]):.3f}")

# %% [markdown]
# With no boundary layer the SVSF simply hugs the noisy measurements (slightly overshooting them). A sensible boundary filters; one that is too
# wide starts to trust the wrong model.
#
# ## IMM: hedge between models
#
# *This goes a step beyond Simon's static multiple-model estimator by letting the active model switch.* A target flies straight, turns, and flies straight again.

# %%
rng = np.random.default_rng(3)
H2 = np.array([[1, 0, 0, 0], [0, 0, 1.0, 0]])
R2 = 100 * np.eye(2)
CV, CT = models.constant_velocity(1.0, dims=2)[0], models.coordinated_turn(0.12)
x = np.zeros((150, 4))
x[0] = [0, 20, 0, 0]
for k in range(1, 150):
    x[k] = (CT if 60 <= k < 90 else CV) @ x[k - 1]
y = x[:, [0, 2]] + 10 * rng.standard_normal((150, 2))
q = models.constant_velocity(1.0, 0.05, dims=2)[1]
bank = [(CV, H2, q, R2), (CT, H2, q, R2), (models.coordinated_turn(-0.12), H2, q, R2)]
trans = np.full((3, 3), 0.02) + 0.94 * np.eye(3)
start = (np.array([0, 20, 0, 0.0]), np.diag([100, 25, 100, 25.0]))
im = kal.imm(y, bank, trans, *start)
single = kal.kf(y, CV, H2, q, R2, *start)
pos = lambda t: np.hypot(*(t.x[:, [0, 2]] - x[:, [0, 2]]).T)
fig, ax = plt.subplots(1, 2, figsize=(9.8, 3.6))
ax[0].plot(pos(single), color=ps.ORANGE, label="constant velocity only")
ax[0].plot(pos(im), color=ps.BLUE, label="IMM")
ax[0].axvspan(60, 90, color=ps.GRID, zorder=0)
ax[0].set(title="Position error (turn shaded)", xlabel="step")
ax[0].legend()
for i, (c, l) in enumerate(((ps.INK, "straight"), (ps.BLUE, "left turn"), (ps.ORANGE, "right turn"))):
    ax[1].plot(im.extra["mu"][:, i], color=c, label=l)
ax[1].set(title="Model probability", xlabel="step")
ax[1].legend(loc="center right")
plt.show()
print(f"RMS error during turn: single model {rms(pos(single)[60:90]):.1f}, IMM {rms(pos(im)[60:90]):.1f}")

# %% [markdown]
# ## Try it
#
# 1. Increase `theta` until `rob.hinf` raises an error. How does the error behave just below the limit?
# 2. Compare `rob.ml_fir` with UFIR at the same horizon. When does knowing Q and R help?
# 3. Give the IMM a turn rate that is wrong by a factor of two. Does it still beat the single model?
