/* A small canvas chart: axes, lines, areas, points and a hover readout. Colours come from CSS. */
(function () {
  "use strict";
  const css = n => getComputedStyle(document.documentElement).getPropertyValue("--" + n).trim();
  const fmt = v => { const a = Math.abs(v); return a === 0 ? "0" : a >= 1e4 || a < 1e-3 ? v.toExponential(0).replace("e+", "e") : String(+v.toPrecision(4)); };
  function ticks(lo, hi, n) {
    const raw = (hi - lo) / n, m = Math.pow(10, Math.floor(Math.log10(raw))), s = [1, 2, 5, 10].find(k => k * m >= raw) * m, out = [];
    for (let v = Math.ceil(lo / s - 1e-9) * s; v <= hi + 1e-9 * s; v += s) out.push(Math.abs(v) < s * 1e-9 ? 0 : v);
    return out;
  }
  class Plot {
    constructor(canvas, o) {
      this.c = canvas; this.g = canvas.getContext("2d"); this.o = Object.assign({ h: 280, x: [0, 1], y: [0, 1], pad: [10, 12, 40, 52] }, o);
      this.series = []; this.hover = null; canvas.setAttribute("role", "img");
      new ResizeObserver(() => this.render()).observe(canvas.parentElement);
      matchMedia("(prefers-color-scheme:dark)").addEventListener("change", () => this.render());
      if (this.o.hover) {
        canvas.addEventListener("pointermove", e => { this.hover = this.at(e); this.render(); });
        canvas.addEventListener("pointerleave", () => { this.hover = null; this.render(); });
      }
    }
    set(o) { Object.assign(this.o, o); return this; }
    at(e) { const r = this.c.getBoundingClientRect(); return { x: this.ix(e.clientX - r.left), y: this.iy(e.clientY - r.top), px: e.clientX - r.left, py: e.clientY - r.top }; }
    X(v) { const [a, b] = this.o.x, l = this.o.pad[3], w = this.w - l - this.o.pad[1];
      return l + w * (this.o.logx ? Math.log(Math.max(v, 1e-300) / a) / Math.log(b / a) : (v - a) / (b - a)); }
    Y(v) { const [a, b] = this.o.y, h = this.o.h - this.o.pad[0] - this.o.pad[2];
      return this.o.pad[0] + h * (1 - (this.o.logy ? Math.log(Math.max(v, 1e-300) / a) / Math.log(b / a) : (v - a) / (b - a))); }
    ix(p) { const [a, b] = this.o.x, l = this.o.pad[3], t = (p - l) / (this.w - l - this.o.pad[1]); return this.o.logx ? a * Math.pow(b / a, t) : a + t * (b - a); }
    iy(p) { const [a, b] = this.o.y, t = 1 - (p - this.o.pad[0]) / (this.o.h - this.o.pad[0] - this.o.pad[2]); return this.o.logy ? a * Math.pow(b / a, t) : a + t * (b - a); }
    draw(fn) { this.fn = fn; this.render(); }
    render() {
      const w = this.c.parentElement.clientWidth, st = getComputedStyle(this.c.parentElement);
      this.w = w - parseFloat(st.paddingLeft) - parseFloat(st.paddingRight); if (this.w < 20 || !this.fn) return;
      const d = Math.min(devicePixelRatio || 1, 2), h = this.o.h, g = this.g;
      if (this.c.width !== Math.round(this.w * d) || this.c.height !== Math.round(h * d)) { this.c.width = Math.round(this.w * d); this.c.height = Math.round(h * d); this.c.style.height = h + "px"; }
      g.setTransform(d, 0, 0, d, 0, 0); g.clearRect(0, 0, this.w, h); this.series = [];
      if (!this.o.bare) this.axes();
      g.save(); g.beginPath(); const p = this.o.pad; g.rect(p[3], p[0] - 2, this.w - p[1] - p[3], h - p[0] - p[2] + 4); g.clip(); this.fn(this, g); g.restore();
      if (this.hover) this.tip();
    }
    axes() {
      const g = this.g, p = this.o.pad, h = this.o.h, b = h - p[2], r = this.w - p[1];
      g.font = "12px Archivo,sans-serif"; g.lineWidth = 1; g.strokeStyle = css("grid"); g.fillStyle = css("soft");
      const log = (lo, hi) => { const o = []; for (let e = Math.ceil(Math.log10(lo) - 1e-9); e <= Math.log10(hi) + 1e-9; e++) o.push(Math.pow(10, e)); return o; };
      const xt = this.o.logx ? log(...this.o.x) : ticks(...this.o.x, Math.max(3, Math.min(8, this.w / 90)));
      const yt = this.o.logy ? log(...this.o.y) : ticks(...this.o.y, 5);
      const sup = v => { const e = Math.round(Math.log10(v)); return e >= -2 && e <= 2 ? String(+Math.pow(10, e).toPrecision(1)) : "10" + String(e).replace(/./g, c => "⁰¹²³⁴⁵⁶⁷⁸⁹"[c] || "⁻"); };
      g.textAlign = "center"; g.textBaseline = "top";
      xt.forEach(v => { const x = this.X(v); g.beginPath(); g.moveTo(x, p[0]); g.lineTo(x, b); g.stroke(); g.fillText(this.o.logx ? sup(v) : fmt(v), x, b + 6); });
      g.textAlign = "right"; g.textBaseline = "middle";
      yt.forEach(v => { const y = this.Y(v); g.beginPath(); g.moveTo(p[3], y); g.lineTo(r, y); g.stroke(); g.fillText(this.o.logy ? sup(v) : fmt(v), p[3] - 7, y); });
      g.textAlign = "center"; g.textBaseline = "bottom"; if (this.o.xl) g.fillText(this.o.xl, (p[3] + r) / 2, h - 2);
      if (this.o.yl) { g.save(); g.translate(12, (p[0] + b) / 2); g.rotate(-Math.PI / 2); g.textBaseline = "middle"; g.fillText(this.o.yl, 0, 0); g.restore(); }
    }
    line(xs, ys, col, o = {}) {
      const g = this.g; g.beginPath(); let pen = false;
      for (let i = 0; i < ys.length; i++) { if (!Number.isFinite(ys[i])) { pen = false; continue; }
        const x = this.X(xs ? xs[i] : i), y = Math.max(-1e4, Math.min(1e4, this.Y(ys[i]))); pen ? g.lineTo(x, y) : g.moveTo(x, y); pen = true; }
      g.strokeStyle = css(col); g.lineWidth = o.w || 2; g.setLineDash(o.dash || []); g.lineJoin = "round"; g.globalAlpha = o.a || 1; g.stroke(); g.setLineDash([]); g.globalAlpha = 1;
      if (o.name) this.series.push({ xs, ys, col, name: o.name, f: o.f });
    }
    area(xs, lo, hi, col, a = 0.2) {
      const g = this.g; g.beginPath(); xs.forEach((x, i) => g.lineTo(this.X(x), this.Y(hi[i]))); for (let i = xs.length - 1; i >= 0; i--) g.lineTo(this.X(xs[i]), this.Y(typeof lo === "number" ? lo : lo[i]));
      g.closePath(); g.globalAlpha = a; g.fillStyle = css(col); g.fill(); g.globalAlpha = 1;
    }
    dots(xs, ys, col, r = 3, a = 1) { const g = this.g; g.fillStyle = css(col); g.globalAlpha = a; for (let i = 0; i < ys.length; i++) { g.beginPath(); g.arc(this.X(xs ? xs[i] : i), this.Y(ys[i]), r, 0, 7); g.fill(); } g.globalAlpha = 1; }
    ring(x, y, col, r = 7) { const g = this.g; g.beginPath(); g.arc(this.X(x), this.Y(y), r, 0, 7); g.fillStyle = css(col); g.fill(); g.lineWidth = 2; g.strokeStyle = css("panel"); g.stroke(); }
    vline(x, col, o = {}) { const g = this.g, p = this.o.pad; g.beginPath(); g.moveTo(this.X(x), p[0]); g.lineTo(this.X(x), this.o.h - p[2]); g.strokeStyle = css(col); g.lineWidth = o.w || 1.5; g.setLineDash(o.dash || []); g.stroke(); g.setLineDash([]); }
    hline(y, col, o = {}) { const g = this.g, p = this.o.pad; g.beginPath(); g.moveTo(p[3], this.Y(y)); g.lineTo(this.w - p[1], this.Y(y)); g.strokeStyle = css(col); g.lineWidth = o.w || 1.5; g.setLineDash(o.dash || []); g.stroke(); g.setLineDash([]); }
    text(s, x, y, col = "ink", al = "left") { const g = this.g; g.font = "600 13px Archivo,sans-serif"; g.fillStyle = css(col); g.textAlign = al; g.textBaseline = "middle"; g.fillText(s, this.X(x), this.Y(y)); }
    tip() {
      const h = this.hover, g = this.g, p = this.o.pad; if (!this.series.length || h.px < p[3] || h.px > this.w - p[1]) return;
      const rows = [], near = (xs, n) => { let k = 0, b = Infinity; for (let i = 0; i < n; i++) { const d = Math.abs(this.X(xs ? xs[i] : i) - h.px); if (d < b) { b = d; k = i; } } return k; };
      let hx = null; this.series.forEach(s => { const k = near(s.xs, s.ys.length); if (hx === null) hx = s.xs ? s.xs[k] : k; if (Number.isFinite(s.ys[k])) rows.push([s, s.ys[k]]); });
      g.beginPath(); g.moveTo(this.X(hx), p[0]); g.lineTo(this.X(hx), this.o.h - p[2]); g.strokeStyle = css("soft"); g.lineWidth = 1; g.stroke();
      g.font = "12px Archivo,sans-serif"; const f = v => +v.toPrecision(3) + "", T = [(this.o.xn || this.o.xl || "x") + " " + f(hx)].concat(rows.map(r => r[0].name + "  " + f(r[1])));
      const W = Math.max(...T.map(t => g.measureText(t).width)) + 34, H = 18 * T.length + 10; let x = this.X(hx) + 12; if (x + W > this.w) x = this.X(hx) - W - 12;
      g.fillStyle = css("panel"); g.strokeStyle = css("rule"); g.fillRect(x, p[0] + 4, W, H); g.strokeRect(x, p[0] + 4, W, H); g.textAlign = "left"; g.textBaseline = "middle";
      T.forEach((t, i) => { const y = p[0] + 18 + 18 * i; if (i) { g.fillStyle = css(rows[i - 1][0].col); g.fillRect(x + 8, y - 1.5, 12, 3); } g.fillStyle = css("ink"); g.fillText(t, x + (i ? 26 : 8), y); });
    }
  }
  window.Plot = Plot; window.cssVar = css;
})();
