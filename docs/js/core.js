/* Numerical core of the demos. No DOM here, so Node can test it against the Python package. */
(function (root) {
  "use strict";
  function rng(seed) {
    let a = seed >>> 0, spare = null;
    const u = () => { a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
    const n = () => { if (spare !== null) { const s = spare; spare = null; return s; }
      const r = Math.sqrt(-2 * Math.log(1 - u())), p = 2 * Math.PI * u(); spare = r * Math.sin(p); return r * Math.cos(p); };
    return { u, n, exp: () => -Math.log(1 - u()) };
  }
  /* Q function: continued fraction in the tail, series near zero. */
  function qfunc(x) {
    if (x < 0) return 1 - qfunc(-x);
    const phi = Math.exp(-x * x / 2) / Math.sqrt(2 * Math.PI);
    if (x < 3) { let t = x, s = x; for (let k = 1; k < 80; k++) { t *= x * x / (2 * k + 1); s += t; } return 0.5 - phi * s; }
    let f = 0; for (let k = 80; k > 0; k--) f = k / (x + f);
    return phi / (x + f);
  }
  function bisect(f, lo, hi, n = 200) { // f decreasing in x
    for (let i = 0; i < n; i++) { const m = (lo + hi) / 2; if (f(m) > 0) lo = m; else hi = m; } return (lo + hi) / 2; }
  const qinv = p => bisect(x => qfunc(x) - p, -10, 10, 80);
  const gauss = (x, m, v) => Math.exp(-0.5 * (x - m) ** 2 / v) / Math.sqrt(2 * Math.PI * v);

  function fft(re, im) { // in place, power-of-two length
    const n = re.length;
    for (let i = 1, j = 0; i < n; i++) { let b = n >> 1; for (; j & b; b >>= 1) j ^= b; j ^= b;
      if (i < j) { [re[i], re[j]] = [re[j], re[i]]; [im[i], im[j]] = [im[j], im[i]]; } }
    for (let L = 2; L <= n; L <<= 1) { const w = -2 * Math.PI / L;
      for (let k = 0; k < L / 2; k++) { const c = Math.cos(w * k), s = Math.sin(w * k);
        for (let i = k; i < n; i += L) { const j = i + L / 2, a = re[j] * c - im[j] * s, b = re[j] * s + im[j] * c;
          re[j] = re[i] - a; im[j] = im[i] - b; re[i] += a; im[i] += b; } } }
  }
  /* Energy captured by the best-fitting sinusoid at frequency f. */
  function fitEnergy(x, f) {
    let cc = 0, ss = 0, cs = 0, xc = 0, xs = 0;
    for (let n = 0; n < x.length; n++) { const c = Math.cos(2 * Math.PI * f * n), s = Math.sin(2 * Math.PI * f * n);
      cc += c * c; ss += s * s; cs += c * s; xc += x[n] * c; xs += x[n] * s; }
    const d = cc * ss - cs * cs; return d < 1e-9 ? 0 : (ss * xc * xc - 2 * cs * xc * xs + cc * xs * xs) / d;
  }
  function mleFrequency(x) {
    let n = 1; while (n < 8 * x.length) n <<= 1;
    const re = new Float64Array(n), im = new Float64Array(n); re.set(x); fft(re, im);
    let k = 1, best = -1; for (let i = 1; i < n / 2; i++) { const p = re[i] ** 2 + im[i] ** 2; if (p > best) { best = p; k = i; } }
    let lo = (k - 1) / n, hi = (k + 1) / n; const g = (Math.sqrt(5) - 1) / 2;
    let a = hi - g * (hi - lo), b = lo + g * (hi - lo), fa = fitEnergy(x, a), fb = fitEnergy(x, b);
    for (let i = 0; i < 40; i++) if (fa > fb) { hi = b; b = a; fb = fa; a = hi - g * (hi - lo); fa = fitEnergy(x, a); }
      else { lo = a; a = b; fa = fb; b = lo + g * (hi - lo); fb = fitEnergy(x, b); }
    return (lo + hi) / 2;
  }
  const crlbFrequency = (A, v, N) => 12 / ((2 * Math.PI) ** 2 * (A * A / (2 * v)) * N * (N * N - 1));

  /* CFAR */
  function pfaSO(T, n) { let s = 0, c = 1; for (let i = 0; i < n; i++) { if (i) c *= (n - 1 + i) / i; s += c * Math.pow(2 + T, -(n + i)); } return 2 * s; }
  function cfarScale(kind, N, pfa, k) {
    const n = N / 2;
    if (kind === "ca") return N * (Math.pow(pfa, -1 / N) - 1);
    if (kind === "so") return n * bisect(T => pfaSO(T, n) - pfa, 1e-9, 1e4);
    if (kind === "go") return n * bisect(T => 2 * Math.pow(1 + T, -n) - pfaSO(T, n) - pfa, 1e-9, 1e4);
    k = k || Math.floor(0.75 * N);
    return bisect(T => { let s = 0; for (let i = 0; i < k; i++) s -= Math.log1p(T / (N - i)); return s - Math.log(pfa); }, 1e-9, 1e4);
  }
  function cfar(p, N, guard, scale, kind) { // N, guard: totals, both even
    const nt = N / 2, g = guard / 2, k = Math.floor(0.75 * N), out = new Float64Array(p.length).fill(NaN);
    for (let i = nt + g; i < p.length - nt - g; i++) {
      let a = 0, b = 0; const cells = [];
      for (let j = 1; j <= nt; j++) { a += p[i - g - j]; b += p[i + g + j]; if (kind === "os") cells.push(p[i - g - j], p[i + g + j]); }
      out[i] = scale * (kind === "ca" ? (a + b) / N : kind === "go" ? Math.max(a, b) / nt : kind === "so" ? Math.min(a, b) / nt : cells.sort((x, y) => x - y)[k - 1]);
    }
    return out;
  }

  /* One axis of constant-velocity motion: state [p, v], covariance [a, b, c] = [[a, b], [b, c]] */
  const cvQ = (dt, q) => [q * dt ** 3 / 3, q * dt * dt / 2, q * dt];
  function kfAxis(ys, dt, q, r, p0 = 1e4, v0 = 1e2, theta = 0) { // theta > 0 gives the H-infinity filter
    const Q = cvQ(dt, q); let x = [ys[0], 0], P = [p0, 0, v0]; const out = [];
    for (let i = 0; i < ys.length; i++) {
      if (i) { x = [x[0] + dt * x[1], x[1]]; const [a, b, c] = P; P = [a + 2 * dt * b + dt * dt * c + Q[0], b + dt * c + Q[1], c + Q[2]]; }
      const pred = x.slice(), S = P[0] + r, e = ys[i] - x[0];
      const d = P[0] * P[2] - P[1] * P[1];           // information form, minus theta I
      const m = [P[2] / d - theta + 1 / r, -P[1] / d, P[0] / d - theta], D = m[0] * m[2] - m[1] * m[1];
      if (!(m[0] > 0 && D > 0)) return null;           // theta too large: no solution
      P = [m[2] / D, -m[1] / D, m[0] / D];
      x = [x[0] + P[0] / r * e, x[1] + P[1] / r * e];
      out.push({ x, P, pred, nis: e * e / S, gain: P[0] / r });
    }
    return out;
  }
  function rtsAxis(f, dt, q) {
    const Q = cvQ(dt, q), out = f.map(o => o.x.slice());
    for (let i = f.length - 2; i >= 0; i--) {
      const [a, b, c] = f[i].P, A = a + 2 * dt * b + dt * dt * c + Q[0], B = b + dt * c + Q[1], C = c + Q[2], D = A * C - B * B;
      const h = [a + dt * b, b, b + dt * c, c];       // P F'
      const J = [(h[0] * C - h[1] * B) / D, (h[1] * A - h[0] * B) / D, (h[2] * C - h[3] * B) / D, (h[3] * A - h[2] * B) / D];
      const e0 = out[i + 1][0] - f[i + 1].pred[0], e1 = out[i + 1][1] - f[i + 1].pred[1];
      out[i][0] += J[0] * e0 + J[1] * e1; out[i][1] += J[2] * e0 + J[3] * e1;
    }
    return out;
  }
  /* Unbiased FIR filter for the same model: the end point of a line fitted to the last N samples. */
  function ufirAxis(ys, N) {
    return ys.map((_, k) => { const L = Math.min(N, k + 1); if (L < 2) return ys[k];
      let s = 0; for (let i = 0; i < L; i++) s += 2 * (2 * L - 1 - 3 * i) / (L * (L + 1)) * ys[k - i]; return s; });
  }
  function systematic(w, u) { // indices of a systematic resample
    const M = w.length, idx = new Int32Array(M); let c = w[0], j = 0;
    for (let i = 0; i < M; i++) { const t = (u + i) / M; while (t > c && j < M - 1) c += w[++j]; idx[i] = j; } return idx;
  }
  const api = { rng, qfunc, qinv, gauss, fft, fitEnergy, mleFrequency, crlbFrequency, cfarScale, cfar, kfAxis, rtsAxis, ufirAxis, systematic };
  if (typeof module !== "undefined" && module.exports) module.exports = api; else root.Core = api;
})(this);
