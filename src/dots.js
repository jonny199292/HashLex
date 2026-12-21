// Etapa 2: poza -> dots RGBA cuantizate -> chei logice L1/L2/L3.
// Script clasic (fara import/export) ca sa mearga si din web/dots.html deschis direct de pe disc (file://).
// Expune globalThis.Dots. Hash-ul e propriu (2x FNV-1a 32 biti), echivalent ca rol cu hashKey din core.js.
(function () {
  const fnv = (s, seed) => { let h = seed >>> 0; for (let i = 0; i < s.length; i++) { h ^= s.charCodeAt(i); h = Math.imul(h, 0x01000193); } return h >>> 0; };
  const hash64 = (s) => fnv(s, 0x811c9dc5).toString(16).padStart(8, "0") + fnv(s, 0x9747b28c).toString(16).padStart(8, "0");
  const chain = (prev, payload) => hash64(prev + "|" + payload);

  // Buffer de shader: materie bruta (poz, normala, rgba impachetat). NU intra in cheia logica.
  class ShaderDotBuffer {
    constructor(capacity) {
      this.capacity = capacity; this.count = 0;
      this.pos = new Float32Array(capacity * 3);
      this.normal = new Float32Array(capacity * 3);
      this.rgba = new Uint32Array(capacity);
      this.layer = new Uint8Array(capacity); // 0 flat, 1 mid, 2 strong
      this.ix = new Int32Array(capacity); this.iy = new Int32Array(capacity); // coordonate de grid (doar pentru vecinatate)
    }
    push(x, y, nx, ny, r, g, b, a, layer, ix, iy) {
      if (this.count >= this.capacity) return -1;
      const i = this.count++, p = i * 3;
      this.pos[p] = x; this.pos[p + 1] = y; this.pos[p + 2] = 0;
      this.normal[p] = nx; this.normal[p + 1] = ny; this.normal[p + 2] = 0;
      this.rgba[i] = (((a & 255) << 24) | ((b & 255) << 16) | ((g & 255) << 8) | (r & 255)) >>> 0;
      this.layer[i] = layer; this.ix[i] = ix; this.iy[i] = iy;
      return i;
    }
  }

  const LAYER_NAMES = ["flat", "edge_mid", "edge_strong"];
  const LAYER_ALPHA = [80, 160, 255];
  const luma = (r, g, b) => 0.299 * r + 0.587 * g + 0.114 * b;

  // img = { data: Uint8ClampedArray RGBA, width, height }
  function extractDots(img, { step = 8, levels = 4, minEdge = 18 } = {}) {
    const { data, width: w, height: h } = img;
    const px = (x, y) => { x = Math.max(0, Math.min(w - 1, x)); y = Math.max(0, Math.min(h - 1, y)); const i = (y * w + x) * 4; return [data[i], data[i + 1], data[i + 2]]; };
    const nx_ = Math.floor((w - 1) / step) + 1, ny_ = Math.floor((h - 1) / step) + 1;
    const buf = new ShaderDotBuffer(nx_ * ny_);
    const bstep = 256 / levels;
    const bucket = (v) => Math.min(levels - 1, Math.floor(v / bstep));
    for (let iy = 0; iy < ny_; iy++) for (let ix = 0; ix < nx_; ix++) {
      const x = ix * step, y = iy * step;
      const c = px(x, y), lc = luma(...c);
      const lr = luma(...px(x + step, y)), ld = luma(...px(x, y + step)), ldg = luma(...px(x + step, y + step));
      const gx = lr - lc, gy = ld - lc;
      const edge = Math.max(Math.abs(gx), Math.abs(gy), Math.abs(ldg - lc));
      if (edge < minEdge) continue;
      const layer = edge > 55 ? 2 : edge > 28 ? 1 : 0;
      const m = Math.hypot(gx, gy);
      // gradient neclar (muchie vazuta doar pe diagonala) => fara normala, nu o directie aleatoare din zgomot
      const ok = m >= 0.5 * edge;
      buf.push(x, y, ok ? gx / m : 0, ok ? gy / m : 0, bucket(c[0]) * bstep, bucket(c[1]) * bstep, bucket(c[2]) * bstep, LAYER_ALPHA[layer], layer, ix, iy);
    }
    return { buf, step, levels };
  }

  // 0:+x 1:-x 2:+y 3:-y 4:diagonal (gradient ambiguu => bucket stabil la zgomot mic)
  function normalBucket(nx, ny) {
    const ax = Math.abs(nx), ay = Math.abs(ny), mx = Math.max(ax, ay);
    if (mx < 1e-6) return 4;
    if (Math.abs(ax - ay) < 0.25 * mx) return 4;
    return ax > ay ? (nx >= 0 ? 0 : 1) : (ny >= 0 ? 2 : 3);
  }
  const colorBucket = (rgba, levels) => {
    const bstep = 256 / levels;
    return [rgba & 255, (rgba >>> 8) & 255, (rgba >>> 16) & 255].map((v) => Math.min(levels - 1, Math.floor(v / bstep))).join(",");
  };

  const DIRS = [[1, 0], [-1, 0], [0, 1], [0, -1], [1, 1], [-1, -1], [1, -1], [-1, 1]];
  function patternOf(vs) {
    if (vs.length === 0) return "isolated";
    if (vs.length === 1) return "end";
    if (vs.length >= 3) return "junction";
    const [a, b] = vs;
    if (a[0] + b[0] === 0 && a[1] + b[1] === 0) return a[1] === 0 ? "line_h" : a[0] === 0 ? "line_v" : "line_d";
    return a[0] * b[0] + a[1] * b[1] === 0 ? "corner" : "bend";
  }

  // Chei per dot: l1 (atom), l2 (relatii cu vecinii), l3 (tipar). Pozitia absoluta NU intra in chei.
  function buildKeys(res) {
    const { buf, levels } = res;
    const at = new Map();
    for (let i = 0; i < buf.count; i++) at.set(buf.ix[i] + "," + buf.iy[i], i);
    const l1tok = [];
    for (let i = 0; i < buf.count; i++) {
      const nb = normalBucket(buf.normal[i * 3], buf.normal[i * 3 + 1]);
      l1tok.push(`${LAYER_NAMES[buf.layer[i]]}|n${nb}|c${colorBucket(buf.rgba[i], levels)}`);
    }
    const dots = [];
    for (let i = 0; i < buf.count; i++) {
      const vs = [], rel = [];
      const has = (dx, dy) => at.has((buf.ix[i] + dx) + "," + (buf.iy[i] + dy));
      for (const [dx, dy] of DIRS) {
        // subtiere: o diagonala nu conteaza daca vecinul de pe axa adiacenta exista deja (muchie de 1 dot latime)
        if (dx !== 0 && dy !== 0 && (has(dx, 0) || has(0, dy))) continue;
        const j = at.get((buf.ix[i] + dx) + "," + (buf.iy[i] + dy));
        if (j !== undefined) { vs.push([dx, dy]); rel.push(`${dx},${dy}:${l1tok[j]}`); }
      }
      const pattern = patternOf(vs);
      const l1 = { mask: "1", hash: hash64(l1tok[i]) };
      const l2 = { mask: "11", hash: chain(l1.hash, rel.sort().join(";")) };
      const l3 = { mask: "111", hash: chain(l2.hash, pattern), pattern };
      dots.push({ dotRef: i, l1: l1.hash, l2: l2.hash, l3: l3.hash, pattern });
    }
    return dots;
  }

  const countPatterns = (keys) => keys.reduce((o, k) => (o[k.pattern] = (o[k.pattern] || 0) + 1, o), {});
  const keySet = (keys, lvl) => keys.map((k) => k[lvl]).sort();

  // Recunoastere simpla din numarul de tipare (nu din pozitii)
  function classify(counts) {
    const c = (n) => counts[n] || 0;
    if (c("corner") === 4 && c("end") === 0 && c("junction") === 0 && c("bend") === 0) return "rect";
    if (c("corner") === 0 && c("end") === 0 && c("bend") + c("line_d") >= 8) return "round";
    return "unknown";
  }

  globalThis.Dots = { ShaderDotBuffer, extractDots, buildKeys, countPatterns, keySet, classify, hash64, normalBucket };
})();
