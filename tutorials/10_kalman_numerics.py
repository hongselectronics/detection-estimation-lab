# %% [markdown]
# # 10. Kalman filters that survive finite precision
#
# The equations of tutorial 9 are exact on paper. In a computer the covariance can lose symmetry, then positive definiteness, and then the filter diverges.
# Several algebraically identical forms avoid this, and each has a second use.
#
# | Form | Why use it |
# |---|---|
# | sequential | no matrix inverse; one scalar at a time |
# | information | start with no prior; fuse many sensors by adding |
# | square root | half the word length for the same accuracy |
# | U-D | same benefit as square root, without square roots |
#
# **Read alongside:** Simon, Ch. 6, §7.4 · Wang & Guan, §7.5, Ch. 8 · Setoodeh et al., §5.4

# %%
import numpy as np
from delab import kalman as kal, models
from delab import plotstyle as ps

plt = ps.use()
rng = np.random.default_rng(10)

F, Q = models.constant_velocity(1.0, 0.05, dims=2)
H = np.array([[1, 0, 0, 0], [0, 0, 1.0, 0]])
R = np.array([[4, 1.0], [1.0, 3]])
x0, P0 = np.zeros(4), 10 * np.eye(4)
x, y = kal.simulate(F, H, Q, R, x0, 200, rng=rng)
ref = kal.kf(y, F, H, Q, R, x0, P0)
for form in (kal.kf_sequential, kal.information_filter, kal.kf_sqrt, kal.kf_ud):
    print(f"{form.__name__:20s} largest difference from the standard filter {np.abs(form(y, F, H, Q, R, x0, P0).x - ref.x).max():.1e}")

# %% [markdown]
# ## Break it on purpose
#
# Take precise measurements of a poorly known position-velocity-acceleration state, in single precision. The textbook update $\mathbf P=(\mathbf I-\mathbf K\mathbf H)\mathbf P^-$ subtracts nearly equal
# numbers. The square-root filter never forms that difference.

# %%
def textbook32(y, F, H, Q, R, x0, P0):
    y, F, H, Q, R, x, P = (np.asarray(a, np.float32) for a in (y, F, H, Q, R, x0, P0))
    out = []
    for k in range(len(y)):
        if k:
            x, P = F @ x, F @ P @ F.T + Q
        K = P @ H.T @ np.linalg.inv(H @ P @ H.T + R)
        x = x + K @ (y[k] - H @ x)
        P = P - K @ H @ P
        out.append(P)
    return np.array(out, float)


dt = 0.1
F1, H1 = np.array([[1, dt, dt**2 / 2], [0, 1, dt], [0, 0, 1]]), np.array([[1.0, 0, 0]])
Q1, R1, P1, z0 = 1e-10 * np.eye(3), np.array([[1e-4]]), 1e4 * np.eye(3), np.zeros(3)
x1, y1 = kal.simulate(F1, H1, Q1, R1, [0, 1, 0.1], 60, rng=1)
eig = lambda P: np.linalg.eigvalsh((P + np.swapaxes(P, 1, 2)) / 2)[:, 0]
bad = eig(textbook32(y1, F1, H1, Q1, R1, z0, P1))
good = eig(kal.kf_sqrt(y1, F1, H1, Q1, R1, z0, P1, dtype=np.float32).P)
exact = eig(kal.kf_sqrt(y1, F1, H1, Q1, R1, z0, P1).P)
fig, ax = plt.subplots()
ax.plot(exact, color=ps.INK, lw=3, alpha=0.3, label="double precision")
ax.plot(good, color=ps.BLUE, label="square root, 32-bit")
ax.plot(bad, color=ps.ORANGE, label="textbook, 32-bit")
ax.axhline(0, color=ps.MUTED, lw=0.8)
ax.set_yscale("symlog", linthresh=1e-10)
ax.set(title="Smallest eigenvalue of P: below zero is impossible", xlabel="step", ylabel="eigenvalue")
ax.legend()
plt.show()
print(f"steps with a negative eigenvalue: textbook {np.sum(bad < 0)}, square root {np.sum(good < 0)}  (of {len(bad)})")

# %% [markdown]
# ## Starting from nothing
#
# An information filter can begin with zero information, which a covariance filter cannot express. The estimate appears as soon as the
# state is observable: two position fixes give a velocity.

# %%
t = kal.information_filter(y, F, H, Q, R)
print("first estimates with no prior:\n", np.round(t.x[:3], 2), "\ntruth:\n", np.round(x[:3], 2))

# %% [markdown]
# ## Fading memory: insurance against a wrong model
#
# Suppose the target accelerates but the filter believes in constant velocity. Inflating $\mathbf P^-$ by $\alpha^2$ each step weights recent data more heavily.

# %%
T = 150
k = np.arange(T)
truth = 0.01 * k**2
meas = truth + 3 * rng.standard_normal(T)
F2, _ = models.constant_velocity(1.0)
fig, ax = plt.subplots()
for a, c in ((1.0, ps.ORANGE), (1.05, ps.BLUE), (1.2, ps.AQUA)):
    e = kal.kf(meas, F2, [[1, 0]], 1e-6 * np.eye(2), [[9]], [0, 0], 100 * np.eye(2), fading=a).x[:, 0] - truth
    ax.plot(e, color=c, label=f"α = {a}")
    print(f"alpha = {a:4.2f}  RMS error after step 50: {np.sqrt(np.mean(e[50:]**2)):6.2f}")
ax.set(title="Position error under unmodelled acceleration", xlabel="step")
ax.legend()
plt.show()

# %% [markdown]
# ## Try it
#
# 1. Add the Joseph-form update to `textbook32`. Does it fix the negative eigenvalues here, or only delay them?
# 2. Fuse three sensors by summing $\mathbf H_i^T\mathbf R_i^{-1}\mathbf H_i$ in an information filter, and confirm it equals one stacked update.
# 3. Find the fading factor that minimises error for this acceleration. How does it depend on the measurement noise?
