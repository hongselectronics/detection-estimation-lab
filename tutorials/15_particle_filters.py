# %% [markdown]
# # 15. Particle filters in depth
#
# Tutorial 12 used a particle filter as a black box. This one opens it. A particle filter is importance sampling done over and
# over, and each design choice in it (what to propose, when to resample, what to report) follows from that one idea.
#
# **Read alongside:** Simon, Ch. 15 · Setoodeh, Habibi & Haykin, Ch. 6 · Arulampalam, Maskell, Gordon & Clapp, "A tutorial on particle
# filters for online nonlinear/non-Gaussian Bayesian tracking", *IEEE Trans. Signal Processing* 50(2), 2002

# %%
import numpy as np
from scipy.stats import norm
from delab import kalman as kal, models, nonlinear as nl, particles as pt
from delab import plotstyle as ps

plt = ps.use()
rng = np.random.default_rng(15)
rms = lambda e: float(np.sqrt(np.mean(np.square(e))))

# %% [markdown]
# ## Monte Carlo integration, and where it wastes effort
#
# Any expectation is an integral, and any integral can be estimated by averaging over random draws:
#
# $$E[g(X)]=\int g(x)\,p(x)\,dx\;\approx\;\frac1M\sum_{i=1}^M g(x_i),\qquad x_i\sim p$$
#
# The error falls as $1/\sqrt M$ in any number of dimensions. But when $g$ lives where $p$ almost never goes, nearly every draw is
# wasted. **Importance sampling** draws from another density $q$ that does go there and corrects with weights $p(x_i)/q(x_i)$.
#
# The probability that a standard normal exceeds 4 is about 3 in 100,000.

# %%
M, exact = 10_000, norm.sf(4)
logp = lambda x: norm.logpdf(x[:, 0])
plain, weighted = [], []
for _ in range(200):
    plain.append(np.mean(rng.standard_normal(M) > 4))
    x, w, log_z = pt.importance_sample(logp, lambda M, r: 4 + r.standard_normal((M, 1)), lambda x: norm.logpdf(x[:, 0], 4), M, rng)
    weighted.append(np.exp(log_z) * (w @ (x[:, 0] > 4)))
print(f"exact                      {exact:.3e}")
print(f"plain Monte Carlo          typical error {rms(np.array(plain) - exact) / exact:6.0%}   ({np.mean(np.array(plain) == 0):.0%} of runs saw no event at all)")
print(f"importance sampling        typical error {rms(np.array(weighted) - exact) / exact:6.1%}   (same 10,000 draws, centred on 4)")

# %% [markdown]
# ## A density as a pile of weighted spikes
#
# The weighted draws are more than a way to compute one integral. They *are* an approximation of the target,
#
# $$p(x)\approx\sum_i w_i\,\delta(x-x_i),\qquad w_i\propto\frac{p(x_i)}{q(x_i)},\qquad \sum_i w_i=1$$
#
# Normalising the weights means the target is needed only up to a constant, which is exactly the situation with a posterior. The
# **effective sample size** $1/\sum w_i^2$ says how many equally weighted draws the set is worth.

# %%
target = lambda x: np.log(5.0 * (0.7 * norm.pdf(x[:, 0], -2, 0.6) + 0.3 * norm.pdf(x[:, 0], 3, 0.9)))   # the factor 5 is "unknown"
x, w, log_z = pt.importance_sample(target, lambda M, r: 3 * r.standard_normal((M, 1)), lambda x: norm.logpdf(x[:, 0], 0, 3), 2000, rng)
grid = np.linspace(-6, 7, 600)
true = 0.7 * norm.pdf(grid, -2, 0.6) + 0.3 * norm.pdf(grid, 3, 0.9)
fig, ax = plt.subplots()
show = slice(0, 300)
ax.vlines(x[show, 0], 0, w[show] / w.max() * 0.25, color=ps.DATA, lw=0.8, label="weighted draws (300 of 2,000)")
ax.plot(grid, true, color=ps.INK, ls="--", label="target")
ax.plot(grid, pt.kde(x[:, 0], w, grid, 0.2), color=ps.BLUE, label="kernel density estimate")
ax.set(title="Draws from a broad Gaussian, reweighted to a two-peaked target", xlabel="x", ylabel="density")
ax.legend()
plt.show()
print(f"effective sample size {pt.ess(w):.0f} of 2000   estimated constant {np.exp(log_z):.2f} (true 5)   mean {w @ x[:, 0]:.2f} (true -0.50)")

# %% [markdown]
# A kernel density estimate replaces each spike with a small bump so that the cloud can be drawn, or sampled from, as a smooth
# density. Its bandwidth matters: too wide and the two peaks merge.
#
# ## Doing it sequentially, and why the weights collapse
#
# In tracking, the target is the posterior of the whole path, and it grows by one state every step. Extend each particle with a
# draw from an importance density $q(x_k|x_{k-1},y_k)$ and multiply its weight:
#
# $$w_k\;\propto\;w_{k-1}\,\frac{p(y_k|x_k)\;p(x_k|x_{k-1})}{q(x_k|x_{k-1},y_k)}$$
#
# That recursion is the whole of sequential importance sampling. It fails within a few steps, because weights that multiply
# spread without limit until one particle holds everything. Resampling cures it: copy the heavy particles, drop the light ones,
# and reset the weights.

# %%
A, Qs, Rs = 0.9, 0.5, 0.1
F, H, Q, R = np.array([[A]]), np.array([[1.0]]), np.array([[Qs]]), np.array([[Rs]])
P0 = Q / (1 - A**2)
f, h = (lambda x: A * x), (lambda x: x)
prior = lambda M, r: r.standard_normal((M, 1)) * np.sqrt(P0[0, 0])
xs, ys = kal.simulate(F, H, Q, R, [0.5], 50, rng=rng)
exact = kal.kf(ys, F, H, Q, R, [0.0], P0)
sis = pt.sir(ys, f, h, Q, R, prior, M=1000, ess_min=0.0, rng=rng)
sirf = pt.sir(ys, f, h, Q, R, prior, M=1000, ess_min=0.5, rng=rng)
fig, ax = plt.subplots()
ax.semilogy(sis.extra["ess"], color=ps.ORANGE, label="no resampling")
ax.semilogy(sirf.extra["ess"], color=ps.BLUE, label="resample when below half")
ax.set(title="Effective sample size of 1,000 particles", xlabel="step", ylabel="effective particles", ylim=(0.8, 1500))
ax.legend()
plt.show()
print(f"error against the exact (Kalman) answer:  no resampling {rms(sis.x[10:] - exact.x[10:]):.3f}   with resampling {rms(sirf.x[10:] - exact.x[10:]):.3f}")

# %% [markdown]
# ## Four ways to resample
#
# Every scheme keeps particle $i$ an average of $Mw_i$ times, so none adds bias. They differ in how much the number of copies
# jitters around that average, and that jitter is extra noise in the filter.

# %%
w = rng.dirichlet(np.ones(100))
print("scheme        variance of the number of copies (summed over 100 particles)")
for scheme in ("multinomial", "residual", "stratified", "systematic"):
    counts = np.array([np.bincount(pt.resample(w, rng, scheme), minlength=100) for _ in range(5000)])
    print(f"{scheme:12s} {counts.var(0).sum():8.1f}      mean absolute bias {np.abs(counts.mean(0) - 100 * w).mean():.3f}")

# %% [markdown]
# Systematic resampling is the usual choice: one random number, the least jitter, and the same cost as the others.
#
# ## Choosing the importance density
#
# The bootstrap filter proposes from the dynamics, $q=p(x_k|x_{k-1})$, and never looks at $y_k$ until it is time to weigh. When
# the sensor is much more precise than the dynamics, most proposals land where the likelihood is negligible.
#
# The **optimal** importance density is $p(x_k|x_{k-1},y_k)$: it gives the least weight variance possible. For a linear sensor with
# Gaussian noise it is itself Gaussian, and for a nonlinear sensor it can be approximated by linearising $h$ about each particle's prediction.
# A **fixed** density that ignores both the past and the data is the other extreme.

# %%
def trial(proposal, Rv, runs=20, M=500):
    Rm = np.array([[Rv]])
    e, s = [], []
    for seed in range(runs):
        _, y = kal.simulate(F, H, Q, Rm, [0.5], 50, rng=seed)
        ref = kal.kf(y, F, H, Q, Rm, [0.0], P0)
        t = pt.sir(y, f, h, Q, Rm, prior, M=M, proposal=proposal, ess_min=1.0, rng=seed)
        e.append(t.x[5:] - ref.x[5:]), s.append(t.extra["ess"][1:].mean() / M)
    return np.mean(s), rms(e)


print("sensor noise variance     importance density   effective fraction   error vs exact filter")
for Rv in (0.1, 0.001):
    for name, q in (("prior", "prior"), ("optimal", "linearized"), ("fixed", pt.fixed_proposal([0.0], P0))):
        frac, err = trial(q, Rv)
        print(f"{Rv:12g} {name:>24s} {frac:16.0%} {err:20.4f}")

# %% [markdown]
# The same idea works on the range-and-bearing tracker of tutorial 12 when the sensor is precise. Linearising $h$ about each predicted
# particle gives a proposal that is no longer optimal, only much better informed than the prior.

# %%
Fm, Qm = models.constant_velocity(1.0, 3.0, dims=2)
hm, res = models.range_bearing()
Rm = np.diag([0.5**2, 0.002**2])
truth = np.zeros((40, 4))
truth[0] = [100, 2, 50, 1]
for k in range(1, 40):
    truth[k] = Fm @ truth[k - 1] + np.linalg.cholesky(Qm) @ rng.standard_normal(4)
ym = hm(truth) + rng.standard_normal((40, 2)) * np.sqrt(np.diag(Rm))
start = lambda M, r: truth[0] + r.standard_normal((M, 4)) * np.array([2.0, 1, 2, 1])
for name in ("prior", "linearized"):
    t = pt.sir(ym, lambda z: z @ Fm.T, hm, Qm, Rm, start, M=1000, proposal=name, residual=res, ess_min=1.0, rng=1)
    print(f"{name:11s} effective fraction {t.extra['ess'][1:].mean() / 1000:5.1%}   position error {rms((t.x - truth)[5:, [0, 2]]):.2f} m")

# %% [markdown]
# ## The auxiliary particle filter
#
# Another way to use $y_k$ early: resample *before* moving, favouring the particles whose futures look promising. Score each
# particle, draw survivors in proportion to weight times score, propagate them, and correct the weights for whatever the score got wrong.
#
# The original recipe scores a particle by the likelihood at its predicted state, $p(y_k|f(x_{k-1}))$. That is a good guide when process
# noise is small and a misleading one when it is not, because the state will not be at its prediction. Scoring with the predictive
# likelihood $p(y_k|x_{k-1})$ allows for the process noise. Combine that score with the optimal proposal and the filter is **fully adapted**:
# for a linear sensor every particle ends up with the same weight.

# %%
def compare(Qv, runs=20, M=500):
    Qm_, Pm = np.array([[Qv]]), np.array([[Qv / (1 - A**2)]])
    pr = lambda M, r: r.standard_normal((M, 1)) * np.sqrt(Pm[0, 0])
    kinds = {"bootstrap": lambda y, s: pt.sir(y, f, h, Qm_, R, pr, M=M, ess_min=1.0, rng=s),
             "auxiliary, score at the prediction": lambda y, s: pt.auxiliary_pf(y, f, h, Qm_, R, pr, M=M, rng=s),
             "auxiliary, predictive score": lambda y, s: pt.auxiliary_pf(y, f, h, Qm_, R, pr, M=M, lookahead="predictive", rng=s),
             "fully adapted": lambda y, s: pt.auxiliary_pf(y, f, h, Qm_, R, pr, M=M, lookahead="predictive", proposal="linearized", rng=s)}
    for name, run in kinds.items():
        e, s = [], []
        for seed in range(runs):
            _, y = kal.simulate(F, H, Qm_, R, [0.2], 50, rng=seed)
            t = run(y, seed)
            e.append(t.x[5:] - kal.kf(y, F, H, Qm_, R, [0.0], Pm).x[5:]), s.append(t.extra["ess"][1:].mean() / M)
        print(f"   {name:36s} effective fraction {np.mean(s):5.0%}   error vs exact filter {rms(e):.4f}")


for Qv, label in ((0.005, "small process noise (0.005), sensor noise 0.1"), (0.5, "large process noise (0.5), sensor noise 0.1")):
    print(label)
    compare(Qv)

# %% [markdown]
# ## What should the filter report?
#
# The growth model of tutorial 12 measures $x^2/20$, so the sign of the state is often in doubt and the posterior has two peaks. The
# posterior mean then sits in the valley between them, at a value the state almost never takes.
#
# One alternative is the most probable *path*. Treat the particles at each step as the states of a trellis and run the Viterbi algorithm
# over them: the best path into each particle is the best path into some particle of the previous step, plus one transition.

# %%
fg, hg = models.growth_model()
Qg, Rg, Pg = np.array([[10.0]]), np.array([[1.0]]), 5.0
T = 60
xg = [rng.normal(0, Pg**0.5)]
for k in range(1, T):
    xg.append(fg(xg[-1], k) + 10**0.5 * rng.standard_normal())
xg = np.array(xg)
yg = xg**2 / 20 + rng.standard_normal(T)
grid = np.linspace(-35, 35, 701)
post, grid_mean = nl.point_mass_filter(yg, fg, hg, 10.0, 1.0, grid, norm.pdf(grid, 0, Pg**0.5), timed=True)   # exact, for reference
pf = pt.sir(yg, fg, hg, Qg, Rg, lambda M, r: r.standard_normal((M, 1)) * Pg**0.5, M=800, timed=True, keep=True, rng=rng)
path, _ = pt.particle_map(pf.extra["clouds"], yg, fg, hg, Qg, Rg, lambda x: norm.logpdf(x[:, 0], 0, Pg**0.5), timed=True)

left = post[:, grid < 0].sum(1) * (grid[1] - grid[0])
k = int(np.argmin(np.abs(left - 0.5) + (np.abs(pf.x[:, 0]) > 3)))              # a step where the two signs are about equally likely
X, w = pf.extra["clouds"][k]
fig, ax = plt.subplots(1, 2, figsize=(10, 3.9), gridspec_kw=dict(width_ratios=[1, 1.5]))
ax[0].plot(grid, post[k], color=ps.INK, ls="--", label="exact posterior")
ax[0].plot(grid, pt.kde(X[:, 0], w, grid, 0.6), color=ps.BLUE, label="particles, narrow kernel")
ax[0].plot(grid, pt.kde(X[:, 0], w, grid), color=ps.ORANGE, label="particles, default kernel")
ax[0].axvline(pf.x[k, 0], color=ps.MUTED, lw=1)
ax[0].text(pf.x[k, 0], ax[0].get_ylim()[1] * 0.93, " posterior mean", color=ps.MUTED)
ax[0].set(title=f"Step {k}: two peaks", xlabel="state", ylabel="density", xlim=(-52, 30))
ax[0].legend(loc="upper left", fontsize=8)
ax[1].imshow(np.sqrt(post.T), origin="lower", aspect="auto", extent=(-0.5, T - 0.5, -35, 35), cmap="Greys")
ax[1].plot(xg, color=ps.INK, lw=1.2, label="truth")
ax[1].plot(pf.x[:, 0], color=ps.ORANGE, lw=1.5, label="posterior mean")
ax[1].plot(path[:, 0], color=ps.BLUE, lw=1.5, label="most probable path")
ax[1].grid(False)
ax[1].set(title="Exact posterior (shading) and two summaries of it", xlabel="step", ylim=(-35, 35))
ax[1].legend(loc="lower right", ncol=3, fontsize=8)
plt.show()

rel = lambda est: np.array([np.interp(est[i], grid, post[i]) / post[i].max() for i in range(T)])
print("estimate               RMS error   steps where the estimate sits below 5% of the posterior peak")
for name, est in (("posterior mean", pf.x[:, 0]), ("most probable path", path[:, 0])):
    print(f"{name:20s} {rms(est - xg):10.2f} {np.mean(rel(est) < 0.05):12.0%}")

# %% [markdown]
# The comparison is not like for like in one respect: the path uses the whole record, as any smoother does, while the mean at each
# step uses only the data so far. And by definition nothing beats the posterior mean on squared error when it is averaged over many runs.
# The point is narrower. When a decision needs a state the system could really be in, a mean taken across two peaks is the wrong summary.
#
# ## Habits that save time
#
# - Keep weights as logarithms and subtract the maximum before exponentiating. `pt.normalize` does this.
# - Resample only when the effective sample size is low (`ess_min=0.5`). Resampling every step throws away information for no gain.
# - Watch `extra["ess"]` first when a filter misbehaves. A run of single-digit values means the proposal is not reaching the likelihood.
# - If the process noise is tiny, resampled copies never separate again. Add roughening (`nl.particle_filter(roughen=...)`) or a better proposal.
# - Check a new filter on a linear model against `kal.kf`, including `loglik`. Every filter in `delab.particles` is tested that way.
# - Wrap angles in the residual, never in the state mean. `models.range_bearing` returns a residual that does it.
# - Particle counts grow fast with dimension. Past five or six states, use Gaussian filters for whatever part of the model allows it.
#
# ## Papers behind this tutorial
#
# - A. Doucet, S. Godsill and C. Andrieu, "On sequential Monte Carlo sampling methods for Bayesian filtering", *Statistics and Computing* 10, 2000 (the optimal importance density)
# - M. K. Pitt and N. Shephard, "Filtering via simulation: auxiliary particle filters", *Journal of the American Statistical Association* 94(446), 1999
# - S. Godsill, A. Doucet and M. West, "Maximum a posteriori sequence estimation using Monte Carlo particle filters", *Annals of the Institute of Statistical Mathematics* 53(1), 2001
#
# ## Try it
#
# 1. In the rare-event example, move the proposal's centre from 4 to 6. Why does the error grow again?
# 2. Use `ess_min=1.0` and then `0.1` in the degeneracy example. How does the error against the Kalman filter change?
# 3. Run the fully adapted filter with 20 particles. How close does it come to the bootstrap filter with 500?
# 4. Thin the clouds to every fourth particle before calling `pt.particle_map`. How much does the path change, and how much faster is it?
