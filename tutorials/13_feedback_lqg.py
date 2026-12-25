# %% [markdown]
# # 13. Using the estimate: observers, LQR and LQG
#
# Estimates are usually wanted for doing something. For linear systems a remarkable fact holds: design the controller as if the state were known, design the estimator
# as if there were no controller, connect them, and the poles of the result are simply both sets together.
#
# **Read alongside:** Wang & Guan, Ch. 1, 3–5, 7 · Setoodeh et al., Ch. 2–3 · Simon, Ch. 1

# %%
import numpy as np
from delab import control as ctl, kalman as kal
from delab import plotstyle as ps

plt = ps.use()

# %% [markdown]
# ## A motor positioning loop
#
# Position is measured and velocity is not. First check that velocity can be recovered at all.

# %%
dt = 0.02
F, G = ctl.c2d([[0, 1], [0, -2.0]], [[0], [10.0]], dt)
H = np.array([[1.0, 0]])
print("observability rank", np.linalg.matrix_rank(ctl.observability(F, H)), "  controllability rank",
      np.linalg.matrix_rank(ctl.controllability(F, G)))

# %% [markdown]
# ## Separation in action
#
# LQR picks the feedback gain by weighing state error against effort:
# $J=\sum \mathbf x^T\mathbf Q\mathbf x + u^TRu$. It solves the *same* Riccati equation as the Kalman filter, transposed.

# %%
K, _ = ctl.dlqr(F, G, np.diag([50, 0.1]), [[1.0]])
L = ctl.place_observer(F, H, [0.6, 0.65])
closed = np.block([[F, -G @ K], [L @ H, F - G @ K - L @ H]])
fmt = lambda M: np.round(np.sort_complex(np.linalg.eigvals(M).astype(complex)), 4)
print("controller poles ", fmt(F - G @ K))
print("observer poles   ", fmt(F - L @ H))
print("combined system  ", fmt(closed))

# %% [markdown]
# ## The disturbance the model forgot
#
# A constant load torque leaves plain state feedback with a steady offset. Adding the disturbance to the state vector lets the observer estimate it and
# the controller cancel it, which has the effect of integral action.

# %%
T = 300
load = np.where(np.arange(T) > 120, -0.6, 0.0)
Fa, Ga, Ha = ctl.augment_disturbance(F, G, H)
La = ctl.place_observer(Fa, Ha, [0.7, 0.75, 0.8])
plain = ctl.simulate_loop(F, G, H, K, L, 1.0, T, dist=load)
dob = ctl.simulate_loop(F, G, H, K, La, 1.0, T, dist=load, use_disturbance=True)
t = np.arange(T) * dt
fig, ax = plt.subplots(1, 2, figsize=(9.8, 3.6))
ax[0].plot(t, plain["y"], color=ps.ORANGE, label="state feedback only")
ax[0].plot(t, dob["y"], color=ps.BLUE, label="with disturbance observer")
ax[0].axhline(1, color=ps.INK, ls="--", lw=1)
ax[0].set(title="Position; load applied at 2.4 s", xlabel="time (s)", ylim=(0, 1.2))
ax[0].legend(loc="lower right")
ax[1].plot(t, load, color=ps.INK, lw=1.2, label="true load")
ax[1].plot(t, dob["d_hat"], color=ps.BLUE, label="estimate")
ax[1].set(title="Estimated load", xlabel="time (s)")
ax[1].legend()
plt.show()
print(f"final position: without {plain['y'][-1]:.3f}, with {dob['y'][-1]:.3f}")

# %% [markdown]
# ## Choosing observer speed: ask the noise
#
# Fast observer poles react quickly and pass more measurement noise to the actuator. A Kalman gain makes that trade from the noise levels instead of by taste.

# %%
Qn, Rn = np.diag([1e-8, 1e-4]), np.array([[1e-4]])
Kf, _ = kal.steady_state(F, H, Qn, Rn)
designs = {"slow observer (0.95)": ctl.place_observer(F, H, [0.95, 0.94]), "fast observer (0.2)": ctl.place_observer(F, H, [0.2, 0.25]),
           "Kalman gain (LQG)": F @ Kf}
print("regulating to zero, 20 runs            position RMS     actuator RMS")
for name, gain in designs.items():
    r = [ctl.simulate_loop(F, G, H, K, gain, 0.0, 1000, Q=Qn, R=Rn, rng=s) for s in range(20)]
    print(f"  {name:24s} {np.sqrt(np.mean([(a['x'][200:,0])**2 for a in r])):18.4f} {np.sqrt(np.mean([a['u'][200:]**2 for a in r])):16.4f}")

# %% [markdown]
# The fast observer holds position slightly tighter but works the actuator far harder to do it. The Kalman gain gives most of the accuracy at a fraction of the effort.
#
# ## Try it
#
# 1. Limit the actuator with `u_max=1.0` and command a large step. The observer is told the *saturated* input. What would happen if it were not?
# 2. Demand a decay rate with `ctl.dlqr(..., alpha=1.1)` and look at where the poles land.
# 3. Replace the constant load with a slow sine. How large is the residual error, and what model would remove it?
