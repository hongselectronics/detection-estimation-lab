# %% [markdown]
# # 12. Nonlinear filtering: EKF, UKF, CKF and particles
#
# The exact answer is Bayes' rule applied forever:
#
# $$p(\mathbf x_k|\mathbf y_{1:k}) \propto p(\mathbf y_k|\mathbf x_k)\int p(\mathbf x_k|\mathbf x_{k-1})\,p(\mathbf x_{k-1}|\mathbf y_{1:k-1})\,d\mathbf x_{k-1}$$
#
# That integral rarely has a closed form. The EKF approximates the *functions* by tangents, sigma-point filters approximate the *distribution* by a few
# chosen points, and particle filters use many random ones.
#
# **Read alongside:** Simon, Ch. 13–15 · Setoodeh et al., Ch. 4–6 · Wang & Guan, §7.4 · Kay I, §13.7

# %%
import numpy as np
from scipy.stats import norm
from delab import models, nonlinear as nl
from delab import plotstyle as ps

plt = ps.use()
rng = np.random.default_rng(12)

# %% [markdown]
# ## Pushing a Gaussian through a curve
#
# Convert a radar measurement (accurate range, poor bearing) to Cartesian. The true cloud is a banana. Linearising puts its mean in the wrong
# place, while sigma points get it nearly right.

# %%
m, P = np.array([1.0, np.pi / 2]), np.diag([0.02**2, 0.3**2])
g = lambda z: np.stack([z[..., 0] * np.cos(z[..., 1]), z[..., 0] * np.sin(z[..., 1])], -1)
cloud = g(m + rng.standard_normal((4000, 2)) * np.sqrt(np.diag(P)))
um, uP = nl.unscented_transform(g, m, P)


def ellipse(mu, C, k=2):
    a = np.linspace(0, 2 * np.pi, 100)
    return (mu + k * np.column_stack([np.cos(a), np.sin(a)]) @ np.linalg.cholesky(C).T).T


J = np.array([[0, -1.0], [1, 0]])
fig, ax = plt.subplots(figsize=(8.4, 3.8))
ax.plot(*cloud.T, ".", ms=2, color=ps.DATA)
ax.plot(*ellipse(cloud.mean(0), np.cov(cloud.T)), color=ps.INK, label="true mean and covariance")
ax.plot(*ellipse(g(m), J @ P @ J.T), color=ps.ORANGE, label="linearised (EKF)")
ax.plot(*ellipse(um, uP), color=ps.BLUE, ls="--", label="unscented")
for mu, c in ((cloud.mean(0), ps.INK), (g(m), ps.ORANGE), (um, ps.BLUE)):
    ax.plot(*mu, "o", color=c)
ax.set(title="Two-sigma ellipses after a polar-to-Cartesian transform", xlabel="x", ylabel="y")
ax.legend(loc="lower center")
plt.show()
print(f"mean of y: true {np.exp(-0.045):.4f}   linearised {g(m)[1]:.4f}   unscented {um[1]:.4f}")

# %% [markdown]
# ## Which square root, and how far out?
#
# Sigma points are the mean plus and minus the columns of a square root of $(n+\kappa)\mathbf P$. Every square root reproduces the input
# mean and covariance exactly, so the choice shows only after the nonlinearity. The scaled set adds $\alpha$, which pulls the points toward
# the mean, and $\beta$, which corrects the covariance for a Gaussian's fourth moment. Here the range and bearing errors are correlated.

# %%
sd = np.array([0.05, 0.3])
Pc = np.outer(sd, sd) * np.array([[1, 0.8], [0.8, 1]])
big = g(m + rng.standard_normal((1_000_000, 2)) @ np.linalg.cholesky(Pc).T)
print(f"{'sigma points':36s} mean of y   variance of x   variance of y")
print(f"{'truth (a million samples)':36s} {big[:, 1].mean():8.4f} {big[:, 0].var():13.4f} {big[:, 1].var():15.5f}")
choices = {"Cholesky root, kappa = 1": dict(), "symmetric root, kappa = 1": dict(sqrt="sym"), "Cholesky root, kappa = 0 (cubature)": dict(kappa=0.0),
           "scaled, alpha = 0.001, beta = 2": dict(alpha=1e-3), "scaled, alpha = 1, beta = 2": dict(alpha=1.0)}
for name, kw in choices.items():
    um, uP = nl.unscented_transform(g, m, Pc, **kw)
    print(f"{name:36s} {um[1]:8.4f} {uP[0, 0]:13.4f} {uP[1, 1]:15.5f}")

# %% [markdown]
# The mean hardly notices. The small variance does: the two Cholesky sets miss it by about half, while the symmetric root lands almost
# exactly and the scaled sets with $\beta=2$ come within about 15%. No choice is best for every problem, which is why these are tuning
# parameters. A sampled truth like this one is the way to check them.

# %% [markdown]
# ## A tracking problem, with the bound for company
#
# A target passes a range-and-bearing sensor. The posterior CRLB says what the best conceivable filter could do.

# %%
F, Q = models.constant_velocity(1.0, 0.01, dims=2)
f = lambda z: z @ F.T
h, res = models.range_bearing()
R = np.diag([5.0**2, 0.03**2])
x0, P0 = np.array([-200, 6, 150, 0.0]), np.diag([400, 1, 400, 0.25])
T, M = 60, 60
errs = {k: [] for k in ("EKF", "UKF", "CKF", "Particle")}
for run in range(M):
    x = np.zeros((T, 4))
    x[0] = x0 + np.sqrt(np.diag(P0)) * rng.standard_normal(4)
    for k in range(1, T):
        x[k] = F @ x[k - 1] + np.linalg.cholesky(Q) @ rng.standard_normal(4)
    y = h(x) + rng.standard_normal((T, 2)) * np.sqrt(np.diag(R))
    args = (y, f, h, Q, R, x0, P0)
    for name, t in (("EKF", nl.ekf(*args, residual=res)), ("UKF", nl.ukf(*args, residual=res)), ("CKF", nl.ckf(*args, residual=res)),
                    ("Particle", nl.particle_filter(*args, M=2000, residual=res, roughen=0.05, rng=rng))):
        errs[name].append(np.sum((t.x - x)[:, [0, 2]] ** 2, axis=1))
B = nl.pcrlb(f, h, Q, R, lambda M, r: x0 + r.standard_normal((M, 4)) * np.sqrt(np.diag(P0)), P0, T, runs=200, rng=1)
fig, ax = plt.subplots()
for (name, e), c, lw in zip(errs.items(), (ps.ORANGE, ps.BLUE, ps.AQUA, ps.VIOLET), (6, 3.5, 1.2, 1.6)):
    ax.plot(np.sqrt(np.mean(e, 0)), color=c, lw=lw, label=name)   # widths differ because the first three overlap
ax.plot(np.sqrt(B[:, 0, 0] + B[:, 2, 2]), color=ps.INK, ls="--", label="posterior CRLB")
ax.set(title="Position RMS error over 60 runs", xlabel="step", ylabel="error", ylim=(0, None))
ax.legend(ncol=5, loc="upper center")
plt.show()

# %% [markdown]
# This problem is only mildly nonlinear, so the three Gaussian filters are indistinguishable and the extra cost of particles buys nothing. Always try the cheap
# filter first.
#
# ## Where Gaussian filters break
#
# The growth model measures $x^2/20$, so the sign of the state is ambiguous and the posterior often has two peaks. A point-mass filter on a fine grid
# gives essentially the exact posterior to judge against.

# %%
f, h = models.growth_model()
grid = np.linspace(-35, 35, 701)
score = {k: [] for k in ("grid (reference)", "particle", "UKF", "EKF")}
for run in range(20):
    x = [rng.normal(0, 5**0.5)]
    for k in range(1, 60):
        x.append(f(x[-1], k) + 10**0.5 * rng.standard_normal())
    x = np.array(x)
    y = x**2 / 20 + rng.standard_normal(60)
    a = (y, f, h, [[10.0]], [[1.0]], [0.0], [[5.0]])
    post, mean = nl.point_mass_filter(y, f, h, 10.0, 1.0, grid, norm.pdf(grid, 0, 5**0.5), timed=True)
    pf = nl.particle_filter(*a, M=1000, timed=True, rng=rng)
    uk, ek = nl.ukf(*a, timed=True), nl.ekf(*a, timed=True)
    for name, e in (("grid (reference)", mean), ("particle", pf.x[:, 0]), ("UKF", uk.x[:, 0]), ("EKF", ek.x[:, 0])):
        score[name].append(np.mean((e - x) ** 2))
for k, v in score.items():
    print(f"{k:18s} RMS error {np.mean(v)**.5:5.2f}")
fig, ax = plt.subplots(figsize=(9, 3.8))
ax.imshow(np.sqrt(post.T), origin="lower", aspect="auto", extent=(-0.5, 59.5, -35, 35), cmap="Blues")
ax.plot(x, color=ps.INK, lw=1.2, label="truth")
ax.plot(ek.x[:, 0], color=ps.ORANGE, lw=1.4, label="EKF")
ax.grid(False)
ax.set(title="Exact posterior (shading), often two-peaked", xlabel="step", ylabel="state", ylim=(-35, 35))
ax.legend(loc="lower right", ncol=2)
plt.show()

# %% [markdown]
# ## Try it
#
# 1. Move the target's closest approach from 150 to 20. Which filter suffers first? The bound also drops sharply; which few paths cause that?
# 2. Drop the particle count to 50 and plot `extra["ess"]`. Then add roughening.
# 3. Try `nl.ekf(..., iters=5)` on the range-bearing problem with an accurate bearing. When does relinearising help?
