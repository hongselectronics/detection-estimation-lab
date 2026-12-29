/* The eleven demos. All arithmetic comes from core.js; this file only wires it to the page. */
(function () {
  "use strict";
  const C = window.Core, $ = id => document.getElementById(id), css = window.cssVar;
  const lin = (a, b, n) => Array.from({ length: n }, (_, i) => a + (b - a) * i / (n - 1));
  const pow10 = v => "10" + String(v).replace(/./g, c => "⁰¹²³⁴⁵⁶⁷⁸⁹"[c] || { "-": "⁻", ".": "·" }[c]);
  const pct = p => p >= 0.0995 ? (100 * p).toFixed(0) + "%" : p >= 0.001 ? (100 * p).toFixed(1) + "%" : p > 0 ? (100 * p).toPrecision(2) + "%" : "0%";
  const rms = a => Math.sqrt(a.reduce((s, v) => s + v * v, 0) / a.length);
  /* Bind a range input, show its value, and return a reader. */
  function slider(id, on, show = v => v) {
    const el = $(id), out = $(id + "-v"), up = () => { out.textContent = show(+el.value); el.setAttribute("aria-valuetext", out.textContent); };
    el.addEventListener("input", () => { up(); on(); }); up(); return () => +el.value;
  }
  const click = (id, f) => $(id).addEventListener("click", f);
  const whenVisible = (id, f) => new IntersectionObserver(es => es.forEach(e => f(e.isIntersecting)), { rootMargin: "80px" }).observe($(id));
  let seed = 7; const fresh = () => C.rng(seed = (seed * 48271 + 11) % 2147483647);

  /* ------------------------------------------------ threshold */
  (function () {
    let t = 1.3, trials = null; const xs = lin(-4, 9, 400), BIN = 0.25;
    const A = new Plot($("th-a"), { h: 340, x: [-4, 9], y: [0, 0.46], pad: [18, 12, 40, 34], xl: "test statistic" });
    const B = new Plot($("th-b"), { h: 340, x: [0, 1], y: [0, 1], xl: "false-alarm probability", yl: "detection probability", pad: [18, 12, 40, 50] });
    const d = slider("th-d", () => { trials = null; draw(); }, v => v.toFixed(1));
    function draw() {
      const D = d(), pfa = C.qfunc(t), pd = C.qfunc(t - D);
      A.draw(p => {
        const h0 = xs.map(x => C.gauss(x, 0, 1)), h1 = xs.map(x => C.gauss(x, D, 1)), r = xs.filter(x => x >= t);
        if (trials) [[trials[0], "blue", -1], [trials[1], "orange", 1]].forEach(([v, c, side]) => {
          const n = {}; v.forEach(x => { const k = Math.floor(x / BIN); n[k] = (n[k] || 0) + 1; });
          p.g.fillStyle = css(c); p.g.globalAlpha = 0.45;
          for (const k in n) { const w = (p.X(BIN) - p.X(0)) / 2 - 1, x0 = p.X(k * BIN) + (side > 0 ? w + 1 : 0), y = p.Y(n[k] / v.length / BIN); p.g.fillRect(x0, y, w, p.Y(0) - y); }
          p.g.globalAlpha = 1;
        });
        if (r.length > 1) { p.area(r, 0, r.map(x => C.gauss(x, D, 1)), "orange", 0.22); p.area(r, 0, r.map(x => C.gauss(x, 0, 1)), "blue", 0.5); }
        p.line(xs, h0, "blue", { w: 2.5 }); p.line(xs, h1, "orange", { w: 2.5 });
        p.vline(t, "ink", { w: 2.5 }); const y = 0.43; p.g.fillStyle = css("ink"); p.g.beginPath(); p.g.arc(p.X(t), p.Y(y), 9, 0, 7); p.g.fill();
        const off = p.ix(p.X(t) + 15) - t; p.text("say “noise”", t - off, y, "soft", "right"); p.text("say “signal”", t + off, y, "soft");
      });
      B.draw(p => { const u = lin(-5, 9, 200); p.line([0, 1], [0, 1], "data", { w: 1.2, dash: [4, 4] });
        p.line(u.map(C.qfunc), u.map(v => C.qfunc(v - D)), "orange", { w: 2.5 }); p.ring(pfa, pd, "ink", 8); });
      $("th-pfa").textContent = pct(pfa); $("th-pd").textContent = pct(pd);
      $("th-emp").textContent = trials ? pct(trials[0].filter(x => x > t).length / 500) + " false alarms, " + pct(trials[1].filter(x => x > t).length / 500) + " detected" : "not run yet";
    }
    const move = e => { t = Math.max(-3.8, Math.min(8.8, A.at(e).x)); draw(); }, a = $("th-a"); let on = false;
    a.addEventListener("pointerdown", e => { on = true; a.setPointerCapture(e.pointerId); move(e); }); a.addEventListener("pointermove", e => on && move(e));
    ["pointerup", "pointercancel"].forEach(k => a.addEventListener(k, () => on = false));
    a.addEventListener("keydown", e => { const s = { ArrowLeft: -0.1, ArrowRight: 0.1 }[e.key]; if (s) { e.preventDefault(); t += s; draw(); } });
    $("th-b").addEventListener("click", e => { const p = Math.max(1e-4, Math.min(0.9999, B.at(e).x)); t = C.qinv(p); draw(); });
    click("th-draw", () => { const r = fresh(); trials = [0, d()].map(m => Array.from({ length: 500 }, () => m + r.n())); draw(); });
    click("th-clear", () => { trials = null; draw(); }); draw();
  })();

  /* ------------------------------------------------ pulse */
  (function () {
    const N = 1024; let pos = 610, w, show = false; const noise = () => { const r = fresh(); w = Array.from({ length: N }, r.n); }; noise();
    const A = new Plot($("pu-a"), { h: 200, x: [0, N], y: [-4.5, 4.5], pad: [8, 12, 24, 46] });
    const B = new Plot($("pu-b"), { h: 230, x: [0, N], xl: "sample", yl: "output / σ", pad: [8, 12, 40, 46], hover: true });
    const s = slider("pu-s", draw, v => v.toFixed(1)), l = slider("pu-l", draw);
    const thr = C.qinv(1e-3 / N);
    function draw() {
      const L = l(), a = Math.sqrt(2 * Math.pow(10, s() / 10)), P = Math.min(pos, N - L);
      const ref = Array.from({ length: L }, (_, n) => Math.cos(2 * Math.PI * (0.03 * n + 0.15 * n * n / L)));
      const E = ref.reduce((q, v) => q + v * v, 0), x = w.slice(); ref.forEach((v, n) => x[P + n] += a * v);
      const y = new Array(N).fill(NaN); let best = 0;
      for (let k = 0; k <= N - L; k++) { let q = 0; for (let n = 0; n < L; n++) q += x[k + n] * ref[n]; y[k] = q / Math.sqrt(E); if (y[k] > y[best]) best = k; }
      A.draw(p => { p.line(null, x, "data", { w: 1 }); if (show) p.line(ref.map((_, n) => P + n), ref.map(v => a * v), "orange", { w: 2 }); });
      const top = Math.max(8, y[best] * 1.15); B.set({ y: [-top * 0.45, top] });
      B.draw(p => { p.hline(thr, "ink", { dash: [6, 4] }); p.line(null, y, "blue", { w: 1.5, name: "output" }); if (y[best] > thr) p.ring(best, y[best], "orange"); });
      $("pu-e").textContent = (10 * Math.log10(a * a * E)).toFixed(1) + " dB"; $("pu-p").textContent = best; $("pu-t").textContent = show ? P : "press Reveal";
      $("pu-v").textContent = y[best] <= thr ? "nothing crosses the threshold" : Math.abs(best - P) <= 3 ? "found it" : "crossed in the wrong place";
      $("pu-show").textContent = show ? "Hide pulse" : "Reveal pulse";
    }
    click("pu-new", () => { noise(); draw(); }); click("pu-show", () => { show = !show; draw(); });
    $("pu-a").addEventListener("click", e => { pos = Math.max(0, Math.min(N - l(), Math.round(A.at(e).x - l() / 2))); draw(); }); draw();
  })();

  /* ------------------------------------------------ cfar */
  (function () {
    const N = 300, EDGE = 180; let targets = [{ c: 50, p: 17 }, { c: 108, p: 17 }, { c: 115, p: 24 }, { c: 235, p: 34 }], z;
    const noise = r => Array.from({ length: N }, r.exp); z = noise(fresh());
    const A = new Plot($("cf-a"), { h: 330, x: [0, N], y: [-15, 45], xl: "range cell", yl: "power (dB)", pad: [8, 12, 40, 48], hover: true });
    const n = slider("cf-n", draw), g = slider("cf-g", draw), pf = slider("cf-p", draw, v => v % 1 ? "3×" + pow10(Math.floor(v)) : pow10(v)), e = slider("cf-e", draw);
    const level = i => i >= EDGE ? Math.pow(10, e() / 10) : 1, db = v => 10 * Math.log10(v);
    let job = 0;
    function draw() {
      const K = $("cf-k").value, P = Math.pow(10, pf()), S = C.cfarScale(K, n(), P);
      const x = z.map((v, i) => v * level(i));
      targets.forEach(t => { const q = Math.pow(10, t.p / 10); x[t.c] += q; [t.c - 1, t.c + 1].forEach(i => { if (i >= 0 && i < N) x[i] += 0.2 * q; }); }); // energy leaks into the next cells
      const T = C.cfar(x, n(), g(), S, K), hit = x.map((v, i) => v > T[i]), near = i => targets.some(t => Math.abs(t.c - i) <= 1);
      A.draw(p => {
        p.vline(EDGE, "rule", { dash: [3, 4] }); p.line(null, x.map(db), "data", { w: 1.1, name: "power" }); p.line(null, Array.from(T, db), "blue", { w: 2.2, name: "threshold" });
        const h = x.map((_, i) => i).filter(i => hit[i]); p.dots(h, h.map(i => db(x[i])), "orange", 4.5);
        targets.forEach(t => { const X = p.X(t.c), Y = p.Y(db(x[t.c])) - 16, G = p.g; G.beginPath(); G.moveTo(X, Y + 7); G.lineTo(X - 6, Y - 4); G.lineTo(X + 6, Y - 4); G.closePath(); G.lineWidth = 1.8; G.strokeStyle = G.fillStyle = css("ink"); hit[t.c] ? G.fill() : G.stroke(); });
      });
      $("cf-f").textContent = targets.filter(t => hit[t.c]).length + " of " + targets.length;
      $("cf-fa").textContent = hit.filter((v, i) => v && !near(i)).length;
      clearTimeout(job); $("cf-e2").textContent = $("cf-e3").textContent = "measuring"; job = setTimeout(() => { // noise only, many draws
        const r = C.rng(99); let a = 0, na = 0, b = 0, nb = 0; const runs = K === "os" ? 250 : 1500;
        for (let k = 0; k < runs; k++) { const v = noise(r).map((q, i) => q * level(i)), u = C.cfar(v, n(), g(), S, K);
          for (let i = 0; i < N; i++) if (u[i] === u[i]) { const f = v[i] > u[i]; if (i >= EDGE && i < EDGE + 8) { na++; a += f; } else if (Math.abs(i - EDGE) > 40) { nb++; b += f; } } }
        $("cf-e2").textContent = a ? pct(a / na) : "under " + (1 / na).toExponential(0); $("cf-e3").textContent = b ? pct(b / nb) : "under " + (1 / nb).toExponential(0);
      }, 250);
    }
    $("cf-k").addEventListener("change", draw); click("cf-new", () => { z = noise(fresh()); draw(); });
    $("cf-a").addEventListener("click", ev => { const q = A.at(ev), c = Math.round(q.x), k = targets.findIndex(t => Math.abs(t.c - c) <= 3);
      if (k >= 0) targets.splice(k, 1); else if (c > 1 && c < N - 2) targets.push({ c, p: Math.max(5, Math.min(43, q.y)) }); draw(); }); draw();
  })();

  /* ------------------------------------------------ bound */
  (function () {
    const F0 = 0.21, TR = 300, S = lin(-15, 15, 16); let rec = null, ph = 0, mc = null, visible = false, busy = false;
    const A = new Plot($("bo-a"), { h: 300, x: [0, 0.5], xl: "frequency (cycles per sample)", yl: "fit energy", pad: [10, 12, 40, 50], hover: true });
    const B = new Plot($("bo-b"), { h: 300, x: [-15, 15], y: [1e-4, 1], logy: true, xl: "SNR (dB)", yl: "RMS error", pad: [10, 14, 40, 50], hover: true });
    const n = slider("bo-n", () => { draw(); restart(); }), s = slider("bo-s", draw), v = d => 1 / (2 * Math.pow(10, d / 10));
    function draw() {
      const N = n(); if (!rec) { const r = fresh(); rec = Array.from({ length: 128 }, r.n); ph = 6.28 * r.u(); }
      const sg = Math.sqrt(v(s())), x = Array.from({ length: N }, (_, i) => Math.cos(2 * Math.PI * F0 * i + ph) + sg * rec[i]), f = lin(0.004, 0.496, 500), I = f.map(q => C.fitEnergy(x, q)), h = C.mleFrequency(x);
      A.set({ y: [0, Math.max(...I) * 1.15] }); A.draw(p => { p.vline(F0, "ink", { dash: [5, 4] }); p.line(f, I, "blue", { w: 2, name: "fit" }); p.ring(h, C.fitEnergy(x, h), "blue"); });
      $("bo-m").textContent = Math.abs(h - F0).toExponential(1) + " cycles per sample"; $("bo-c").textContent = Math.sqrt(C.crlbFrequency(1, v(s()), N)).toExponential(1); right();
    }
    function right() {
      const N = n(), b = S.map(d => Math.sqrt(C.crlbFrequency(1, v(d), N))), y = mc ? mc.sum.map(q => mc.k ? Math.sqrt(q / mc.k) : NaN) : [];
      B.draw(p => { p.vline(s(), "rule", { w: 6 }); p.line(S, b, "ink", { dash: [6, 4], name: "bound" }); p.line(S, y, "blue", { w: 2.2, name: "estimator" }); if (y.length && y[0] === y[0]) p.dots(S, y, "blue", 3.5); });
      $("bo-t").textContent = mc ? mc.k : 0;
    }
    function restart() { mc = { N: n(), k: 0, sum: S.map(() => 0), r: C.rng(5) }; if (visible && !busy) { busy = true; requestAnimationFrame(step); } }
    function step() { // simulate a few trials per frame so that the page stays responsive
      const t0 = performance.now(), m = mc;
      while (m.k < TR && performance.now() - t0 < 10) {
        S.forEach((d, j) => { const q = 6.28 * m.r.u(), a = Math.sqrt(v(d)), x = Array.from({ length: m.N }, (_, i) => Math.cos(2 * Math.PI * F0 * i + q) + a * m.r.n()); m.sum[j] += (C.mleFrequency(x) - F0) ** 2; }); m.k++; }
      right(); busy = visible && mc.k < TR; if (busy) requestAnimationFrame(step);
    }
    click("bo-new", () => { rec = null; draw(); });
    $("bo-b").addEventListener("click", e => { $("bo-s").value = Math.round(B.at(e).x); $("bo-s").dispatchEvent(new Event("input")); });
    whenVisible("bound", on => { visible = on; if (on) { if (!mc) restart(); else if (!busy && mc.k < TR) { busy = true; requestAnimationFrame(step); } } }); draw();
  })();

  /* ------------------------------------------------ array */
  (function () {
    const grid = lin(-60, 60, 481), rad = Math.PI / 180, R2 = Math.SQRT1_2; let sd = 31;
    const P = new Plot($("ar-a"), { h: 330, x: [-60, 60], y: [-40, 3], xl: "direction (degrees)", yl: "dB below peak", pad: [10, 12, 40, 50], hover: true });
    const m = slider("ar-m", draw), sep = slider("ar-s", draw, v => v + "°"), snr = slider("ar-p", draw, v => v + " dB"), n = slider("ar-n", draw);
    function verdict(y, deg) { // did the two strongest peaks land on the two true directions?
      const tol = Math.max(1.5, (deg[1] - deg[0]) / 4), pk = [];
      for (let i = 1; i < y.length - 1; i++) if (y[i] > y[i - 1] && y[i] >= y[i + 1]) pk.push(i);
      pk.sort((a, b) => y[b] - y[a]); const top = pk.slice(0, 2).map(i => grid[i]).sort((a, b) => a - b);
      if (top.length === 2 && Math.abs(top[0] - deg[0]) <= tol && Math.abs(top[1] - deg[1]) <= tol) return "both found";
      return pk.filter(i => grid[i] > deg[0] - tol && grid[i] < deg[1] + tol).length === 1 ? "one merged peak" : "wrong directions";
    }
    function draw() {
      const M = m(), g = Math.pow(10, snr() / 20), deg = [10 - sep() / 2, 10 + sep() / 2], A = deg.map(t => C.steer(t * rad, M)), coh = $("ar-c").value === "1", r = C.rng(sd), X = [];
      for (let t = 0; t < n(); t++) {
        const x = new Float64Array(2 * M), s = [[r.n() * R2, r.n() * R2], [r.n() * R2, r.n() * R2]];
        if (coh) s[1] = [s[0][0] * Math.cos(1) - s[0][1] * Math.sin(1), s[0][0] * Math.sin(1) + s[0][1] * Math.cos(1)]; // a delayed copy
        for (let k = 0; k < 2; k++) for (let i = 0; i < M; i++) { x[i] += g * (s[k][0] * A[k][i] - s[k][1] * A[k][M + i]); x[M + i] += g * (s[k][0] * A[k][M + i] + s[k][1] * A[k][i]); }
        for (let i = 0; i < 2 * M; i++) x[i] += r.n() * R2; X.push(x);
      }
      const S = C.spatialSpectra(C.arrayCov(X, M), M, 2, grid.map(v => v * rad)), dB = y => { const top = Math.max(...y); return y.map(v => 10 * Math.log10(v / top)); };
      const B = dB(S.bartlett), Cp = dB(S.capon), Mu = dB(S.music);
      P.draw(p => { deg.forEach(t => p.vline(t, "ink", { dash: [5, 4] })); p.line(grid, B, "orange", { w: 2.2, name: "beamformer" }); p.line(grid, Cp, "aqua", { w: 2.2, name: "Capon" }); p.line(grid, Mu, "blue", { w: 2.4, name: "MUSIC" }); });
      $("ar-bw").textContent = (101.5 / M).toFixed(1) + "°"; $("ar-1").textContent = verdict(B, deg); $("ar-2").textContent = verdict(Cp, deg); $("ar-3").textContent = verdict(Mu, deg);
    }
    $("ar-c").addEventListener("change", draw); click("ar-new", () => { sd = (sd * 48271 + 7) % 2147483647; draw(); }); draw();
  })();

  /* ------------------------------------------------ bayes */
  (function () {
    let A0 = 1.5, z = [], r = fresh(); const xs = lin(-5, 5, 600);
    const P = new Plot($("ba-a"), { h: 300, x: [-5, 5], xl: "level", yl: "density", pad: [10, 12, 40, 50], hover: true });
    const m = slider("ba-m", draw, v => v.toFixed(1)), s = slider("ba-s", draw, v => v.toFixed(1)), q = slider("ba-r", draw, v => v.toFixed(1));
    function draw() {
      const N = z.length, v0 = s() ** 2, vr = q() ** 2, xb = N ? A0 + q() * z.reduce((a, b) => a + b, 0) / N : NaN, a = N ? v0 / (v0 + vr / N) : 0, pm = N ? a * xb + (1 - a) * m() : m(), pv = N ? 1 / (1 / v0 + N / vr) : v0;
      P.set({ y: [0, 1.15 * Math.max(C.gauss(0, 0, pv), C.gauss(0, 0, v0))] });
      P.draw(p => { p.vline(A0, "ink", { dash: [5, 4], w: 2 }); p.line(xs, xs.map(x => C.gauss(x, m(), v0)), "data", { w: 2.5, name: "prior" }); if (N) p.line(xs, xs.map(x => C.gauss(x, xb, vr / N)), "aqua", { w: 2.5, dash: [7, 4], name: "data alone" });
        const y = xs.map(x => C.gauss(x, pm, pv)); p.area(xs, 0, y, "blue", 0.16); p.line(xs, y, "blue", { w: 2.8, name: "posterior" }); });
      $("ba-n").textContent = N; $("ba-w").textContent = pct(a); $("ba-pm").textContent = pm.toFixed(2); $("ba-ps").textContent = Math.sqrt(pv).toFixed(2);
    }
    const add = k => { for (let i = 0; i < k; i++) z.push(r.n()); draw(); };
    click("ba-1", () => add(1)); click("ba-10", () => add(10)); click("ba-0", () => { z = []; r = fresh(); draw(); });
    $("ba-a").addEventListener("click", e => { A0 = Math.max(-4.5, Math.min(4.5, P.at(e).x)); draw(); }); add(3);
  })();

  /* ------------------------------------------------ g-h filter */
  (function () {
    const T = 120, BURST = 70; let w, sd = 11; const noise = () => { const r = C.rng(sd); w = Array.from({ length: T }, r.n); }; noise();
    const P = new Plot($("gh-a"), { h: 320, x: [0, T], xl: "seconds", yl: "altitude error (m)", pad: [10, 12, 40, 52], hover: true });
    const g = slider("gh-g", draw, v => v.toFixed(2)), h = slider("gh-rate", draw, v => Math.pow(10, v).toPrecision(2)), sig = slider("gh-n", draw, v => v + " m");
    const q = slider("gh-q", () => { const k = C.ghFromNoise(Math.pow(10, q()), sig() ** 2); $("gh-g").value = k[0]; $("gh-rate").value = Math.log10(k[1]);
      ["gh-g", "gh-rate"].forEach(i => $(i).dispatchEvent(new Event("input"))); }, v => +Math.pow(10, v).toPrecision(1));
    function draw() {
      if (!q || !sig) return;
      const burst = $("gh-s").value === "1", alt = []; let a = 1000;
      for (let k = 0; k < T; k++) { alt.push(a); a += burst && k >= BURST ? -15 : 5; }
      const z = alt.map((v, k) => v + sig() * w[k]), f = C.ghFilter(z, z[0], 5, g(), Math.pow(10, h())).x, e = f.map((v, k) => v - alt[k]), ez = z.map((v, k) => v - alt[k]);
      const m = Math.max(60, Math.min(400, 1.15 * Math.max(...e.map(Math.abs)))); P.set({ y: [-m, m] });
      P.draw(p => { if (burst) p.vline(BURST, "ink", { dash: [5, 4] }); p.hline(0, "rule"); p.dots(null, ez, "data", 2.6); p.line(null, e, "blue", { w: 2.4, name: "filter error" }); });
      $("gh-e0").textContent = rms(ez).toFixed(1) + " m"; $("gh-e1").textContent = rms(e.slice(20, burst ? BURST : T)).toFixed(1) + " m";
      $("gh-e2").textContent = burst ? rms(e.slice(BURST, BURST + 20)).toFixed(1) + " m" : "no burst in this flight";
    }
    $("gh-s").addEventListener("change", draw); click("gh-new", () => { sd = (sd * 48271 + 3) % 2147483647; noise(); draw(); }); draw();
  })();

  /* ------------------------------------------------ train (discrete Bayes) */
  (function () {
    const N = 24, TUN = [1, 2, 3, 7, 12, 13, 18, 19, 20, 21], tunnel = Array.from({ length: N }, (_, i) => TUN.includes(i));
    const P = new Plot($("tr-a"), { h: 300, bare: true, x: [-0.6, N - 0.4], y: [-0.16, 1], pad: [8, 6, 8, 6] });
    let r, pos, belief, said, lied, tick, show = false, playing = !matchMedia("(prefers-reduced-motion:reduce)").matches, visible = false, last = 0;
    const acc = slider("tr-p", () => {}, v => v + "%"), slip = slider("tr-k", () => {}, v => v + "%");
    function start() { r = fresh(); pos = Math.floor(N * r.u()); belief = new Array(N).fill(1 / N); said = null; tick = 0; paint(); }
    function step() {
      const p = acc() / 100, s = slip() / 100, kern = [s / 2, 1 - s, s / 2];
      if (tick) { const u = r.u(); pos = (pos + (u < s / 2 ? 0 : u < 1 - s / 2 ? 1 : 2)) % N; belief = C.bayesPredict(belief, 1, kern); }   // move, then sense
      lied = r.u() > p; said = tunnel[pos] !== lied; tick++;
      belief = C.bayesUpdate(belief, tunnel.map(t => (t === said ? p : 1 - p) + 1e-9)); paint();
    }
    function paint() {
      const top = Math.max(0.25, ...belief) * 1.08;
      P.draw(p => { const G = p.g, w = (p.X(1) - p.X(0)) * 0.84;
        for (let i = 0; i < N; i++) { const x = p.X(i) - w / 2, y = p.Y(belief[i] / top * 0.96);
          G.fillStyle = css("blue"); G.fillRect(x, y, w, p.Y(0) - y);
          G.fillStyle = css(tunnel[i] ? "ink" : "grid"); G.fillRect(x, p.Y(-0.04), w, p.Y(-0.1) - p.Y(-0.04)); }
        if (show) { G.fillStyle = css("orange"); const x = p.X(pos), y = p.Y(-0.115); G.beginPath(); G.moveTo(x, y); G.lineTo(x - 7, y + 11); G.lineTo(x + 7, y + 11); G.closePath(); G.fill(); } });
      const near = belief[(pos + N - 1) % N] + belief[pos] + belief[(pos + 1) % N], best = belief.indexOf(Math.max(...belief));
      $("tr-t").textContent = tick; $("tr-s").textContent = said === null ? "nothing yet" : (said ? "tunnel" : "open track") + (show && lied ? " (wrong)" : "");
      $("tr-b").textContent = "section " + best + " (" + pct(belief[best]) + ")"; $("tr-n").textContent = show ? pct(near) : "reveal the train to see";
      $("tr-show").textContent = show ? "Hide the train" : "Reveal the train"; $("tr-play").textContent = playing ? "Pause" : "Run";
    }
    function loop(t) { if (!playing || !visible) return; if (t - last > 650) { last = t; step(); } requestAnimationFrame(loop); }
    click("tr-step", step); click("tr-new", start); click("tr-show", () => { show = !show; paint(); });
    click("tr-play", () => { playing = !playing; paint(); requestAnimationFrame(loop); });
    whenVisible("train", v => { visible = v; if (v) requestAnimationFrame(loop); }); start();
  })();

  /* ------------------------------------------------ kalman */
  (function () {
    const P = new Plot($("ka-a"), { h: 420, bare: true, x: [0, 1000], y: [0, 400], pad: [2, 0, 2, 0] }); let raw = null, path = [], z = [], drawing = false;
    const r = slider("ka-r", draw), q = slider("ka-q", draw, v => +Math.pow(10, v).toPrecision(2)), STEP = 14;
    const H = () => { const w = $("ka-a").parentElement.clientWidth - 28; return 1000 * 420 / Math.max(w, 50); };
    function example() { const h = H(), o = []; for (let i = 0; i <= 300; i++) { const t = i / 300; o.push([70 + 860 * t, h * (0.5 + 0.33 * Math.sin(2 * Math.PI * t * 1.5) * (t < 0.72 ? 1 : 0.4 + 0.6 * Math.cos((t - 0.72) * 14)))]); } return o; }
    function resample(p) { // equal arc length = constant speed
      const o = [p[0]]; let need = STEP; for (let i = 1; i < p.length; i++) { let a = p[i - 1]; const b = p[i]; let d = Math.hypot(b[0] - a[0], b[1] - a[1]);
        while (d >= need) { a = [a[0] + (b[0] - a[0]) * need / d, a[1] + (b[1] - a[1]) * need / d]; o.push(a); d = Math.hypot(b[0] - a[0], b[1] - a[1]); need = STEP; } need -= d; } return o; }
    function use(p) { raw = p; path = resample(p); const g = fresh(); while (z.length < path.length) z.push([g.n(), g.n()]); draw(); }
    function draw() {
      P.set({ y: [0, H()] }); if (drawing || path.length < 3) { P.draw(p => { if (raw && raw.length > 1) p.line(raw.map(a => a[0]), raw.map(a => a[1]), "ink", { w: 2 }); }); return; }
      const R = r(), Q = Math.pow(10, q()), y = path.map((p, i) => [p[0] + R * z[i][0], p[1] + R * z[i][1]]);
      const f = [0, 1].map(k => C.kfAxis(y.map(p => p[k]), 1, Q, R * R)), s = f.map(a => C.rtsAxis(a, 1, Q)), T = path.length;
      P.draw(p => { const G = p.g; p.line(path.map(a => a[0]), path.map(a => a[1]), "ink", { w: 1.6 }); p.dots(y.map(a => a[0]), y.map(a => a[1]), "data", 3);
        G.strokeStyle = css("blue"); G.globalAlpha = 0.4; G.lineWidth = 1; for (let i = 0; i < T; i += 5) { G.beginPath(); G.arc(p.X(f[0][i].x[0]), p.Y(f[1][i].x[0]), (p.X(1) - p.X(0)) * 2 * Math.sqrt(f[0][i].P[0]), 0, 7); G.stroke(); } G.globalAlpha = 1;
        if ($("ka-sm").value === "1") p.line(s[0].map(a => a[0]), s[1].map(a => a[0]), "orange", { w: 2.4 });
        p.line(f[0].map(a => a.x[0]), f[1].map(a => a.x[0]), "blue", { w: 2.4 }); });
      const err = g => Math.sqrt(path.reduce((a, p, i) => i < 3 ? a : a + (g(i)[0] - p[0]) ** 2 + (g(i)[1] - p[1]) ** 2, 0) / (T - 3)), e0 = err(i => y[i]), e1 = err(i => [f[0][i].x[0], f[1][i].x[0]]);
      let nis = 0; for (let i = 2; i < T; i++) nis += f[0][i].nis + f[1][i].nis; nis /= T - 2;
      $("ka-e0").textContent = e0.toFixed(1); $("ka-e1").textContent = e1.toFixed(1); $("ka-nis").textContent = nis.toFixed(2);
      $("ka-v").textContent = nis > 2.6 ? "overconfident: raise the agility" : nis < 1.5 ? "too cautious: lower the agility" : "uncertainty is about right";
    }
    const c = $("ka-a"), pt = e => { const a = P.at(e); return [Math.max(0, Math.min(1000, a.x)), Math.max(0, Math.min(H(), a.y))]; };
    c.addEventListener("pointerdown", e => { drawing = true; raw = [pt(e)]; c.setPointerCapture(e.pointerId); draw(); });
    c.addEventListener("pointermove", e => { if (drawing) { raw.push(pt(e)); draw(); } });
    ["pointerup", "pointercancel"].forEach(k => c.addEventListener(k, () => { if (!drawing) return; drawing = false; const p = raw; use(resample(p).length > 5 ? p : example()); }));
    $("ka-sm").addEventListener("change", draw); click("ka-new", () => { z = []; use(raw); }); click("ka-reset", () => use(example())); use(example());
  })();

  /* ------------------------------------------------ robust */
  (function () {
    const T = 220, QT = 0.01, RR = 9; let w, v; const noise = () => { const r = fresh(); w = Array.from({ length: T }, () => [r.n(), r.n()]); v = Array.from({ length: T }, r.n); }; noise();
    const P = new Plot($("ro-a"), { h: 320, x: [0, T], xl: "time step", yl: "position error", pad: [10, 12, 40, 50], hover: true });
    const mult = u => { const x = Math.pow(10, u); return "×" + (x >= 0.01 ? +x.toPrecision(2) : x.toExponential(0)); };
    const q = slider("ro-q", draw, mult), n = slider("ro-n", draw), t = slider("ro-t", draw, u => Math.round(100 * u) + "% of limit"), k = slider("ro-k", draw, u => u.toFixed(1));
    function draw() {
      let p = 0, s = 0; const x = [], a = Math.sqrt(QT / 3), b = Math.sqrt(3 * QT) / 2, c = Math.sqrt(QT) / 2; // Cholesky factor of Q
      for (let i = 0; i < T; i++) { if (i) { p += s + a * w[i][0]; s += b * w[i][0] + c * w[i][1]; } if (i === 100) s += k(); x.push(p); }
      const y = x.map((u, i) => u + Math.sqrt(RR) * v[i]), Q = QT * Math.pow(10, q()), run = th => C.kfAxis(y, 1, Q, RR, 100, 1, th);
      let lo = 0, hi = 2; for (let i = 0; i < 24; i++) { const m = (lo + hi) / 2; if (run(m)) lo = m; else hi = m; }
      const kf = run(0).map((o, i) => o.x[0] - x[i]), hf = t() >= 1 ? null : run(lo * t()).map((o, i) => o.x[0] - x[i]), uf = C.ufirAxis(y, n()).map((u, i) => u - x[i]);
      const all = kf.concat(uf, hf || []).slice(10), m = Math.max(8, ...all.map(Math.abs)) * 1.08; P.set({ y: [-m, m] });
      P.draw(g => { g.vline(100, "ink", { dash: [4, 4] }); g.line(null, kf, "blue", { w: 2.3, name: "Kalman" }); g.line(null, uf, "orange", { w: 2.3, name: "UFIR" }); if (hf) g.line(null, hf, "aqua", { w: 2.3, name: "H∞" }); });
      const e = u => rms(u.slice(30)).toFixed(2); $("ro-e1").textContent = e(kf); $("ro-e2").textContent = e(uf); $("ro-e3").textContent = hf ? e(hf) : "no solution";
      $("ro-note").textContent = hf ? "" : "At the limit the worst case can no longer be bounded. Lower the caution.";
    }
    click("ro-new", () => { noise(); draw(); }); draw();
  })();

  /* ------------------------------------------------ particles */
  (function () {
    const P = new Plot($("pa-a"), { h: 440, bare: true, x: [0, 1000], y: [0, 400], pad: [2, 0, 2, 0] }), D = 7;
    let W, H, X, Y, w, bot, r, on = [true, false, false, false], est, ess, playing = !matchMedia("(prefers-reduced-motion:reduce)").matches, visible = false, last = 0;
    const M = slider("pa-m", start), R = slider("pa-r", () => {}); const BE = () => [[0.12, 0.2], [0.88, 0.2], [0.88, 0.85], [0.12, 0.85]].map(b => [b[0] * 1000, b[1] * H]);
    function size() { W = $("pa-a").parentElement.clientWidth - 28; H = 1000 * 440 / Math.max(W, 50); P.set({ y: [0, H] }); }
    function start() { size(); r = fresh(); const m = M(); X = new Float64Array(m); Y = new Float64Array(m); w = new Float64Array(m).fill(1 / m); for (let i = 0; i < m; i++) { X[i] = 1000 * r.u(); Y[i] = H * r.u(); } bot = { x: 300, y: H * 0.35, a: 0.3, turn: 0 }; est = null; ess = m; sense(); paint(); }
    function sense() {
      const B = BE().filter((_, i) => on[i]), s = R(), z = B.map(b => Math.hypot(bot.x - b[0], bot.y - b[1]) + s * r.n()), m = X.length; let top = -Infinity; const l = new Float64Array(m);
      for (let i = 0; i < m; i++) { let q = Math.log(w[i]); for (let j = 0; j < B.length; j++) q -= 0.5 * ((z[j] - Math.hypot(X[i] - B[j][0], Y[i] - B[j][1])) / s) ** 2; l[i] = q; if (q > top) top = q; }
      let sum = 0; for (let i = 0; i < m; i++) sum += w[i] = Math.exp(l[i] - top); let a = 0, b = 0, e = 0; for (let i = 0; i < m; i++) { w[i] /= sum; a += w[i] * X[i]; b += w[i] * Y[i]; e += w[i] ** 2; } est = [a, b]; ess = 1 / e;
      if (ess < m / 2) { const k = C.systematic(w, r.u()), x = X.slice(), y = Y.slice(); for (let i = 0; i < m; i++) { X[i] = x[k[i]] + 2 * r.n(); Y[i] = y[k[i]] + 2 * r.n(); } w.fill(1 / m); }
    }
    function step() {
      bot.turn = 0.92 * bot.turn + 0.012 * r.n(); const cx = 500 - bot.x, cy = H / 2 - bot.y; // steer back from the walls
      if (Math.abs(cx) > 330 || Math.abs(cy) > H * 0.32) { let d = Math.atan2(cy, cx) - bot.a; d = Math.atan2(Math.sin(d), Math.cos(d)); bot.turn += 0.02 * Math.sign(d); }
      bot.a += bot.turn; const dx = D * Math.cos(bot.a), dy = D * Math.sin(bot.a); bot.x += dx + 0.5 * r.n(); bot.y += dy + 0.5 * r.n();
      for (let i = 0; i < X.length; i++) if (r.u() < 0.005) { X[i] = 1000 * r.u(); Y[i] = H * r.u(); } else { X[i] += dx + 1.2 * r.n(); Y[i] += dy + 1.2 * r.n(); } sense();
    }
    function paint() {
      P.draw(p => { const G = p.g; G.fillStyle = css("blue"); G.globalAlpha = 0.5; for (let i = 0; i < X.length; i++) G.fillRect(p.X(X[i]) - 1, p.Y(Y[i]) - 1, 2.4, 2.4); G.globalAlpha = 1;
        BE().forEach((b, i) => { const x = p.X(b[0]), y = p.Y(b[1]); G.beginPath(); G.arc(x, y, 10, 0, 7); G.lineWidth = 3; G.strokeStyle = css("aqua"); G.fillStyle = css(on[i] ? "aqua" : "panel"); G.fill(); G.stroke();
          if (on[i]) { G.beginPath(); G.arc(x, y, p.X(Math.hypot(bot.x - b[0], bot.y - b[1])) - p.X(0), 0, 7); G.lineWidth = 1; G.globalAlpha = 0.6; G.stroke(); G.globalAlpha = 1; } });
        if (est) { p.ring(est[0], est[1], "ink", 7); } p.ring(bot.x, bot.y, "orange", 10); G.beginPath(); const x = p.X(bot.x), y = p.Y(bot.y); G.moveTo(x, y); G.lineTo(x + 18 * Math.cos(bot.a), y - 18 * Math.sin(bot.a)); G.strokeStyle = css("orange"); G.lineWidth = 4; G.stroke(); });
      $("pa-e").textContent = est ? Math.hypot(est[0] - bot.x, est[1] - bot.y).toFixed(0) + " (map is 1000 wide)" : ""; $("pa-ess").textContent = Math.round(ess) + " of " + X.length; $("pa-b").textContent = on.filter(Boolean).length;
    }
    function loop(t) { if (!playing || !visible) return; if (t - last > 55) { last = t; step(); paint(); } requestAnimationFrame(loop); }
    const label = () => $("pa-play").textContent = playing ? "Pause" : "Play"; label();
    click("pa-play", () => { playing = !playing; label(); requestAnimationFrame(loop); }); click("pa-new", start);
    click("pa-kid", () => { bot.x = bot.x > 500 ? 200 + 100 * r.u() : 700 + 100 * r.u(); bot.y = H - bot.y; paint(); });
    $("pa-a").addEventListener("click", e => { const q = P.at(e), k = BE().findIndex(b => Math.hypot(b[0] - q.x, b[1] - q.y) < 45); if (k >= 0) { on[k] = !on[k]; paint(); } });
    whenVisible("particles", v => { visible = v; if (v) requestAnimationFrame(loop); });
    let lw = 0; new ResizeObserver(() => { const c = $("pa-a").parentElement.clientWidth; if (Math.abs(c - lw) > 2) { lw = c; start(); } }).observe($("pa-a").parentElement);
  })();
})();
