"""The browser demos have their own JavaScript arithmetic. Check it against the Python toolbox."""
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from delab import detection as det, estimation as est, kalman as kal, models, robust as rob, signals as sig

CORE = Path(__file__).resolve().parents[1] / "docs" / "js" / "core.js"
pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not installed")


def js(expr, **data):
    """Evaluate a JavaScript expression with ``C`` = the demo core and ``d`` = the keyword data (sent on stdin)."""
    code = f"const C=require({json.dumps(str(CORE))}),d=JSON.parse(require('fs').readFileSync(0,'utf8'));console.log(JSON.stringify({expr}))"
    r = subprocess.run(["node", "-e", code], input=json.dumps(data), capture_output=True, text=True, check=True)
    return json.loads(r.stdout)


def test_q_function():
    x = [-3, -0.5, 0, 1, 2.9, 3.1, 6]
    assert np.allclose(js("d.x.map(C.qfunc)", x=x), sig.qfunc(np.array(x)), rtol=1e-8)
    p = [1e-6, 0.01, 0.5, 0.9]
    assert np.allclose(js("d.p.map(C.qinv)", p=p), sig.qinv(np.array(p)), atol=1e-7)


@pytest.mark.parametrize("kind", ["ca", "go", "so", "os"])
def test_cfar(kind):
    p = np.random.default_rng(0).exponential(size=80)
    s = js(f"C.cfarScale('{kind}',24,1e-4)")
    assert np.isclose(s, det.cfar_scale(kind, 24, 1e-4), rtol=1e-6)
    t = js(f"Array.from(C.cfar(d.p,24,4,{s},'{kind}'))", p=p.tolist())
    assert np.allclose(np.array(t, float), det.cfar(p, 24, 4, 1e-4, kind)[1], equal_nan=True)


def test_frequency_estimator():
    x = np.cos(2 * np.pi * 0.21 * np.arange(40) + 1) + 0.3 * sig.white(40, 1, 1)
    assert np.isclose(js("C.mleFrequency(d.x)", x=x.tolist()), est.mle_sinusoid(x)[1], atol=1e-6)
    assert np.isclose(js("C.crlbFrequency(1.5,0.4,50)"), est.crlb_sinusoid(1.5, 0.4, 50)["f"])


@pytest.mark.parametrize("theta", [0.0, 0.05])
def test_kalman_hinf_smoother(theta):
    F, Q = models.constant_velocity(0.5, 0.2)
    y = np.cumsum(np.random.default_rng(3).standard_normal(40))
    a = (y, F, [[1, 0]], Q, [[4.0]], [y[0], 0], np.diag([50, 3.0]))
    r = js(f"(()=>{{const f=C.kfAxis(d.y,.5,.2,4,50,3,{theta});return [f.map(o=>o.x),f.map(o=>o.P),f.map(o=>o.nis),C.rtsAxis(f,.5,.2)]}})()", y=y.tolist())  # noqa: E501
    t = rob.hinf(*a, theta=theta)
    assert np.allclose(r[0], t.x) and np.allclose(r[1], t.P[:, [0, 0, 1], [0, 1, 1]])
    if theta == 0:
        k = kal.kf(*a)
        assert np.allclose(r[2], k.nis) and np.allclose(r[3], kal.rts(k, F).x)


def test_ufir():
    y = np.random.default_rng(4).standard_normal(30)
    F = models.constant_velocity(1.0)[0]
    assert np.allclose(js("C.ufirAxis(d.y,9)", y=y.tolist())[1:], rob.ufir_batch(y, F, [[1, 0]], 9).x[1:, 0])


def test_array_spectra():
    from delab import arrays as arr

    m, deg = 8, np.pi / 180
    X = arr.snapshots(np.array([4.0, 15.0]) * deg, [10.0, 6.0], m, 60, rng=5)
    grid = np.linspace(-50, 50, 41) * deg
    rows = np.hstack([X.real, X.imag]).tolist()
    r = js("C.spatialSpectra(C.arrayCov(d.X,8),8,2,d.g)", X=rows, g=grid.tolist())
    R = arr.scm(X)
    assert np.allclose(r["bartlett"], arr.bartlett(R, grid)) and np.allclose(r["capon"], arr.capon(R, grid))
    assert np.allclose(r["music"], arr.music(R, 2, grid), rtol=1e-6)
    ev = js("C.symEig(C.arrayCov(d.X,8)).val", X=rows)
    assert np.allclose(ev[::2], np.linalg.eigvalsh(R)[::-1]) and np.allclose(ev[1::2], ev[::2])


def test_first_steps():
    from delab import basics as bs

    z = (np.cumsum(np.full(60, 5.0)) + 15 * np.random.default_rng(2).standard_normal(60)).tolist()
    r = js("C.ghFilter(d.z, d.z[0], 4, 0.2, 0.02)", z=z)
    x, dx, _ = bs.gh_filter(z, z[0], 4.0, 0.2, 0.02)
    assert np.allclose(r["x"], x) and np.allclose(r["dx"], dx)
    for q in (0.001, 0.1, 10.0):
        assert np.allclose(js(f"C.ghFromNoise({q}, 225)"), bs.gh_from_noise(q, 225.0), rtol=1e-6)
    b = np.random.default_rng(3).dirichlet(np.ones(24))
    lik = np.where(np.arange(24) % 5 == 0, 0.9, 0.1)
    assert np.allclose(js("C.bayesUpdate(d.b, d.l)", b=b.tolist(), l=lik.tolist()), bs.bayes_update(b, lik))
    for move in (1, -2):
        assert np.allclose(js(f"C.bayesPredict(d.b, {move}, [0.05, 0.9, 0.05])", b=b.tolist()), bs.bayes_predict(b, move, (0.05, 0.9, 0.05)))
