// Interactive 3D Gaussian Splatting + SDF Ray-Marching renderer (HTML5 Canvas 2D, 0 deps).
// Supports 3 live modes:
//   - "splats": real z-sorted EWA splat ellipses from Σ_2d = J·W·Σ·W^T·J^T + radial alpha
//   - "sdf":    analytical SDF ray-marching (primitive + surrounding smooth-min Gaussian blobs)
//   - "hybrid": SDF backdrop + z-sorted 3DGS splats + active links + vec3_math overlays

import {
  buildOrbitCamera,
  cov3d,
  projectGaussian2D,
  sdfBox,
  sdfCapsule,
  sdfCone,
  sdfSphere,
  sdfTorus,
  smin,
  vAdd,
  vDot,
  vNorm,
  vScale,
} from "./math3d.js";

export class SdfSplatRenderer {
  constructor(canvas, onSelect = () => {}) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.onSelect = onSelect;
    this.gaussians = [];
    this.activeIds = new Set();
    this.overlays = [];
    this.letterSplats = [];
    this.resonanceArcs = [];
    this.thoughtPath = [];
    this.rays = [];
    this.showRays = true;
    this.pulsePhase = 0;
    this.alive = false;
    this.sdfShape = "sphere";
    this.mode = "hybrid"; // "splats" | "sdf" | "hybrid"
    this.selectedId = null;

    this.yaw = 0.55;
    this.pitch = 0.30;
    this.dist = 5.4;
    this.autoRotate = true;
    this.dragging = false;
    this.dragMoved = false;
    this.lastX = 0;
    this.lastY = 0;
    this.lastProjected = [];
    this.fps = 0;
    this._frames = 0;
    this._fpsT = performance.now();
    this._running = false;
    this._sdfCanvas = document.createElement("canvas");
    this._sdfW = 140;
    this._sdfH = 96;
    this._sdfCanvas.width = this._sdfW;
    this._sdfCanvas.height = this._sdfH;
    this._sdfCtx = this._sdfCanvas.getContext("2d");
    this._sdfImg = this._sdfCtx.createImageData(this._sdfW, this._sdfH);
    this._sdfDirty = true;
    this._lastCamKey = "";

    this._bindEvents();
  }

  _bindEvents() {
    this.canvas.addEventListener("pointerdown", (e) => {
      this.dragging = true;
      this.dragMoved = false;
      this.autoRotate = false;
      this.lastX = e.clientX;
      this.lastY = e.clientY;
    });
    window.addEventListener("pointermove", (e) => {
      if (!this.dragging) return;
      const dx = e.clientX - this.lastX;
      const dy = e.clientY - this.lastY;
      if (Math.hypot(dx, dy) > 2) this.dragMoved = true;
      this.yaw -= dx * 0.008;
      this.pitch = Math.max(-1.25, Math.min(1.25, this.pitch + dy * 0.008));
      this.lastX = e.clientX;
      this.lastY = e.clientY;
      this._sdfDirty = true;
    });
    window.addEventListener("pointerup", (e) => {
      if (this.dragging && !this.dragMoved) {
        const rect = this.canvas.getBoundingClientRect();
        this._pick(e.clientX - rect.left, e.clientY - rect.top);
      }
      this.dragging = false;
    });
    this.canvas.addEventListener("wheel", (e) => {
      e.preventDefault();
      this.dist = Math.max(2.0, Math.min(12.0, this.dist + e.deltaY * 0.004));
      this._sdfDirty = true;
    }, { passive: false });
  }

  setGaussians(list) {
    this.gaussians = list.map((g) => ({
      ...g,
      cov3: g.cov3 || cov3d(g.scale || [0.3, 0.22, 0.18], g.quat || [1, 0, 0, 0]),
    }));
    this._sdfDirty = true;
  }

  setState({ activeIds = [], overlays = [], shape = null, letters = null, arcs = null, chain = null, rays = null, showRays = null, alive = null }) {
    this.activeIds = new Set(activeIds);
    this.overlays = overlays || [];
    if (letters !== null) {
      this.letterSplats = letters.map((L) => ({
        ...L,
        cov3: L.cov3 || cov3d(L.scale || [0.18, 0.14, 0.14], L.quat || [1, 0, 0, 0]),
      }));
    }
    if (arcs !== null) this.resonanceArcs = arcs;
    if (chain !== null) this.thoughtPath = chain;
    if (rays !== null) this.rays = rays;
    if (showRays !== null) this.showRays = Boolean(showRays);
    if (alive !== null) this.alive = Boolean(alive);
    if (shape) {
      this.sdfShape = shape;
      this._sdfDirty = true;
    }
  }

  setMode(mode) {
    this.mode = mode;
    this._sdfDirty = true;
  }

  _pick(px, py) {
    let best = null;
    let bestD = Infinity;
    // Search front-to-back
    for (let i = this.lastProjected.length - 1; i >= 0; i--) {
      const p = this.lastProjected[i];
      const d = Math.hypot(px - p.sx, py - p.sy);
      const hitR = Math.max(12, Math.min(34, Math.max(p.rx, p.ry) * 0.7));
      if (d <= hitR && d < bestD) {
        bestD = d;
        best = p.g;
      }
    }
    this.selectedId = best ? best.id : null;
    this.onSelect(best);
  }

  _evalSceneSdf(p) {
    let d;
    if (this.sdfShape === "box" || this.sdfShape === "cube") d = sdfBox(p, [0, 0, 0], [0.58, 0.58, 0.58]);
    else if (this.sdfShape === "torus") d = sdfTorus(p, [0, 0, 0], 0.62, 0.22);
    else if (this.sdfShape === "cone") d = sdfCone(p, [0, 0, 0], 0.62, 1.25);
    else if (this.sdfShape === "capsule") d = sdfCapsule(p, [0, -0.45, 0], [0, 0.45, 0], 0.36);
    else d = sdfSphere(p, [0, 0, 0], 0.62);

    // Smooth-min blend with up to 3 active/anchor Gaussians nearby
    let added = 0;
    for (const g of this.gaussians) {
      if (added >= 3) break;
      if (g.category === "project" && g.id !== "ai-gaussian") {
        const r = (g.scale[0] + g.scale[1]) * 0.55;
        d = smin(d, sdfSphere(p, g.mu, r), 0.36);
        added++;
      }
    }
    return d;
  }

  _renderSdfBuffer(cam) {
    const W = this._sdfW, H = this._sdfH;
    const data = this._sdfImg.data;
    const light = vNorm([-0.55, 0.72, 0.45]);
    const aspect = W / H;
    const eps = 0.025;

    for (let y = 0; y < H; y++) {
      const ny = (1 - (y / (H - 1)) * 2) * 0.72;
      for (let x = 0; x < W; x++) {
        const nx = ((x / (W - 1)) * 2 - 1) * 0.72 * aspect;
        const rd = vNorm(vAdd(vAdd(vScale(cam.right, nx), vScale(cam.up, ny)), cam.fwd));
        let t = 0.5;
        let hit = false;
        let p = cam.eye;
        for (let s = 0; s < 26; s++) {
          p = vAdd(cam.eye, vScale(rd, t));
          const d = this._evalSceneSdf(p);
          if (d < 0.02) { hit = true; break; }
          t += d;
          if (t > 12) break;
        }
        const i = (y * W + x) * 4;
        if (!hit) {
          data[i] = 11; data[i + 1] = 15; data[i + 2] = 22; data[i + 3] = 255;
          continue;
        }
        const n = vNorm([
          this._evalSceneSdf([p[0] + eps, p[1], p[2]]) - this._evalSceneSdf([p[0] - eps, p[1], p[2]]),
          this._evalSceneSdf([p[0], p[1] + eps, p[2]]) - this._evalSceneSdf([p[0], p[1] - eps, p[2]]),
          this._evalSceneSdf([p[0], p[1], p[2] + eps]) - this._evalSceneSdf([p[0], p[1], p[2] - eps]),
        ]);
        const diff = Math.max(0.12, vDot(n, light));
        const rim = Math.pow(1 - Math.max(0, vDot(n, vScale(rd, -1))), 2.2) * 0.5;
        const fade = this.mode === "hybrid" ? 0.55 : 1.0;
        data[i]     = Math.min(255, (18 + diff * 55 + rim * 60) * fade + 11 * (1 - fade));
        data[i + 1] = Math.min(255, (42 + diff * 135 + rim * 140) * fade + 15 * (1 - fade));
        data[i + 2] = Math.min(255, (68 + diff * 185 + rim * 195) * fade + 22 * (1 - fade));
        data[i + 3] = 255;
      }
    }
    this._sdfCtx.putImageData(this._sdfImg, 0, 0);
    this._sdfDirty = false;
  }

  start() {
    if (this._running) return;
    this._running = true;
    const loop = () => {
      if (!this._running) return;
      this.renderFrame();
      requestAnimationFrame(loop);
    };
    requestAnimationFrame(loop);
  }

  renderFrame() {
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const cw = this.canvas.clientWidth || 640;
    const ch = this.canvas.clientHeight || 480;
    if (this.canvas.width !== Math.round(cw * dpr) || this.canvas.height !== Math.round(ch * dpr)) {
      this.canvas.width = Math.round(cw * dpr);
      this.canvas.height = Math.round(ch * dpr);
    }
    const ctx = this.ctx;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    if (this.autoRotate) {
      this.yaw += 0.004;
      this._sdfDirty = true;
    }
    this.pulsePhase += 0.045;
    const cam = buildOrbitCamera(this.yaw, this.pitch, this.dist);
    const focal = Math.min(cw, ch) * 0.92;
    const cx = cw * 0.5;
    const cy = ch * 0.5;

    ctx.fillStyle = "#0b0f16";
    ctx.fillRect(0, 0, cw, ch);

    if (this.mode === "sdf" || this.mode === "hybrid") {
      const key = `${this.yaw.toFixed(2)}_${this.pitch.toFixed(2)}_${this.dist.toFixed(1)}_${this.mode}_${this.sdfShape}`;
      if (this._sdfDirty || key !== this._lastCamKey) {
        this._renderSdfBuffer(cam);
        this._lastCamKey = key;
      }
      ctx.imageSmoothingEnabled = true;
      ctx.drawImage(this._sdfCanvas, 0, 0, cw, ch);
    }

    const projected = [];
    const byId = new Map();
    for (const g of this.gaussians) {
      const p = projectGaussian2D(g.mu, g.cov3, cam, focal, cx, cy);
      if (!p) continue;
      const item = { ...p, g };
      projected.push(item);
      byId.set(g.id, item);
    }
    // Back-to-front painter's order for soft semi-transparent Gaussian alpha compositing
    projected.sort((a, b) => b.depth - a.depth);
    this.lastProjected = projected;

    if (this.mode === "splats" || this.mode === "hybrid") {
      // Draw subtle links between visible project/concept Gaussians
      ctx.lineWidth = 1;
      for (const item of projected) {
        if (item.g.category === "vocab") continue;
        for (const ln of item.g.links || []) {
          const t = byId.get(ln.target);
          if (!t) continue;
          const active = this.activeIds.has(item.g.id) && this.activeIds.has(t.g.id);
          ctx.strokeStyle = active ? "rgba(56, 189, 248, 0.72)" : "rgba(100, 116, 139, 0.22)";
          ctx.beginPath();
          ctx.moveTo(item.sx, item.sy);
          ctx.lineTo(t.sx, t.sy);
          ctx.stroke();
        }
      }

      // Draw each 3D Gaussian as a soft rotated radial ellipse (Σ_2d)
      for (let gi = 0; gi < projected.length; gi++) {
        const item = projected[gi];
        const g = item.g;
        const isActive = this.activeIds.has(g.id) || this.selectedId === g.id;
        const [r, gr, b] = g.color || [45, 212, 191];
        const breath = (isActive || this.alive) ? (1.12 + 0.22 * Math.sin(this.pulsePhase + gi * 0.7)) : 1.0;
        const alpha = Math.min(0.95, (g.opacity ?? 0.8) * (isActive ? 1.0 : 0.72));

        ctx.save();
        ctx.translate(item.sx, item.sy);
        ctx.rotate(item.theta);
        ctx.scale(Math.max(2, item.rx * breath), Math.max(2, item.ry * breath));
        const grad = ctx.createRadialGradient(0, 0, 0.02, 0, 0, 1.0);
        grad.addColorStop(0.0, `rgba(${r}, ${gr}, ${b}, ${alpha})`);
        grad.addColorStop(0.45, `rgba(${r}, ${gr}, ${b}, ${alpha * 0.48})`);
        grad.addColorStop(1.0, `rgba(${r}, ${gr}, ${b}, 0)`);
        ctx.fillStyle = grad;
        ctx.beginPath();
        ctx.arc(0, 0, 1, 0, Math.PI * 2);
        ctx.fill();
        ctx.restore();

        if (isActive || g.category === "project") {
          ctx.fillStyle = isActive ? "#f8fafc" : "rgba(226, 232, 240, 0.78)";
          ctx.font = isActive ? "bold 11px ui-monospace, monospace" : "10px ui-monospace, monospace";
          ctx.fillText(g.label, item.sx + 7, item.sy + 3);
        }
      }
    }

    // Draw glowing resonance arcs + animated photons from per-letter splats to brain Gaussians
    const unitCov = cov3d([0.1, 0.1, 0.1], [1, 0, 0, 0]);
    if (this.resonanceArcs.length) {
      for (let i = 0; i < this.resonanceArcs.length; i++) {
        const arc = this.resonanceArcs[i];
        const pFrom = projectGaussian2D(arc.fromMu, unitCov, cam, focal, cx, cy);
        const pTo = projectGaussian2D(arc.toMu, unitCov, cam, focal, cx, cy);
        if (!pFrom || !pTo) continue;
        const [r, gr, b] = arc.color || [232, 121, 249];
        ctx.strokeStyle = `rgba(${r}, ${gr}, ${b}, 0.34)`;
        ctx.lineWidth = 1.25;
        ctx.beginPath();
        ctx.moveTo(pFrom.sx, pFrom.sy);
        ctx.lineTo(pTo.sx, pTo.sy);
        ctx.stroke();

        const t = (this.pulsePhase * 0.28 + i * 0.17) % 1;
        const px = pFrom.sx + (pTo.sx - pFrom.sx) * t;
        const py = pFrom.sy + (pTo.sy - pFrom.sy) * t;
        ctx.fillStyle = `rgba(${r}, ${gr}, ${b}, 0.95)`;
        ctx.beginPath();
        ctx.arc(px, py, 2.6, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    // Draw additive 3D letter rays with energy-decaying bounces & traveling light pulses
    if (this.showRays && this.rays.length) {
      ctx.save();
      ctx.globalCompositeOperation = "lighter";
      for (let i = 0; i < this.rays.length; i++) {
        const seg = this.rays[i];
        const p1 = projectGaussian2D(seg.from, unitCov, cam, focal, cx, cy);
        const p2 = projectGaussian2D(seg.to, unitCov, cam, focal, cx, cy);
        if (!p1 || !p2) continue;
        const [r, gr, b] = seg.color || [56, 189, 248];
        const baseA = Math.min(0.95, seg.energy * (seg.escaped ? 0.35 : 0.68));
        const gStroke = ctx.createLinearGradient(p1.sx, p1.sy, p2.sx, p2.sy);
        gStroke.addColorStop(0.0, `rgba(${r}, ${gr}, ${b}, ${baseA})`);
        gStroke.addColorStop(1.0, `rgba(${r}, ${gr}, ${b}, ${seg.escaped ? 0 : baseA * 0.55})`);
        ctx.strokeStyle = gStroke;
        ctx.lineWidth = 1.0 + seg.energy * 1.6;
        ctx.beginPath();
        ctx.moveTo(p1.sx, p1.sy);
        ctx.lineTo(p2.sx, p2.sy);
        ctx.stroke();

        const t = (this.pulsePhase * 0.36 + i * 0.13) % 1;
        const px = p1.sx + (p2.sx - p1.sx) * t;
        const py = p1.sy + (p2.sy - p1.sy) * t;
        ctx.fillStyle = `rgba(255, 255, 255, ${Math.min(0.95, seg.energy)})`;
        ctx.beginPath();
        ctx.arc(px, py, 2.0, 0, Math.PI * 2);
        ctx.fill();

        if (!seg.escaped) {
          const flareR = 4 + seg.energy * 6;
          const flare = ctx.createRadialGradient(p2.sx, p2.sy, 0.5, p2.sx, p2.sy, flareR);
          flare.addColorStop(0.0, `rgba(255, 251, 235, ${Math.min(0.9, seg.energy)})`);
          flare.addColorStop(0.45, `rgba(${r}, ${gr}, ${b}, ${Math.min(0.65, seg.energy * 0.7)})`);
          flare.addColorStop(1.0, `rgba(${r}, ${gr}, ${b}, 0)`);
          ctx.fillStyle = flare;
          ctx.beginPath();
          ctx.arc(p2.sx, p2.sy, flareR, 0, Math.PI * 2);
          ctx.fill();

          if (seg.hitKind === "word" && seg.energy > 0.35 && seg.hitLabel) {
            ctx.fillStyle = `rgba(${r}, ${gr}, ${b}, 0.65)`;
            ctx.font = "9.5px ui-monospace, monospace";
            ctx.fillText(seg.hitLabel, p2.sx + 5, p2.sy - 3);
          }
        }
      }
      ctx.restore();
    }

    // Draw orbiting per-letter 3D Gaussian splats with glowing character labels
    if (this.letterSplats.length) {
      for (let i = 0; i < this.letterSplats.length; i++) {
        const L = this.letterSplats[i];
        const orbitMu = [
          L.mu[0] + 0.05 * Math.sin(this.pulsePhase + i),
          L.mu[1] + 0.05 * Math.cos(this.pulsePhase * 0.8 + i),
          L.mu[2],
        ];
        const p = projectGaussian2D(orbitMu, L.cov3, cam, focal, cx, cy);
        if (!p) continue;
        const [r, gr, b] = L.color || [56, 189, 248];
        const alpha = Math.min(0.95, (L.alpha ?? 0.8) * (0.85 + 0.15 * Math.sin(this.pulsePhase * 1.4 + i)));

        ctx.save();
        ctx.translate(p.sx, p.sy);
        ctx.rotate(p.theta);
        ctx.scale(Math.max(5, p.rx * 1.15), Math.max(5, p.ry * 1.15));
        const grad = ctx.createRadialGradient(0, 0, 0.05, 0, 0, 1.0);
        grad.addColorStop(0.0, `rgba(${r}, ${gr}, ${b}, ${alpha})`);
        grad.addColorStop(0.5, `rgba(${r}, ${gr}, ${b}, ${alpha * 0.42})`);
        grad.addColorStop(1.0, `rgba(${r}, ${gr}, ${b}, 0)`);
        ctx.fillStyle = grad;
        ctx.beginPath();
        ctx.arc(0, 0, 1, 0, Math.PI * 2);
        ctx.fill();
        ctx.restore();

        ctx.fillStyle = "#ffffff";
        ctx.font = "bold 12px ui-monospace, monospace";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(L.ch, p.sx, p.sy);
      }
      ctx.textAlign = "left";
      ctx.textBaseline = "alphabetic";
    }

    // Draw thought trajectory polyline + traveling head orb across chain nodes
    if (this.thoughtPath.length >= 2) {
      const pts = [];
      for (const node of this.thoughtPath) {
        const p = projectGaussian2D(node.mu, unitCov, cam, focal, cx, cy);
        if (p) pts.push(p);
      }
      if (pts.length >= 2) {
        ctx.save();
        ctx.strokeStyle = "rgba(240, 171, 252, 0.85)";
        ctx.lineWidth = 2.2;
        ctx.setLineDash([6, 4]);
        ctx.beginPath();
        ctx.moveTo(pts[0].sx, pts[0].sy);
        for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i].sx, pts[i].sy);
        ctx.stroke();
        ctx.setLineDash([]);

        const segCount = pts.length - 1;
        const rawT = (this.pulsePhase * 0.22) % segCount;
        const sIdx = Math.floor(rawT);
        const f = rawT - sIdx;
        const a = pts[sIdx];
        const b = pts[Math.min(segCount, sIdx + 1)];
        const hx = a.sx + (b.sx - a.sx) * f;
        const hy = a.sy + (b.sy - a.sy) * f;
        const orb = ctx.createRadialGradient(hx, hy, 1, hx, hy, 14);
        orb.addColorStop(0.0, "rgba(255, 251, 235, 1)");
        orb.addColorStop(0.4, "rgba(240, 171, 252, 0.85)");
        orb.addColorStop(1.0, "rgba(240, 171, 252, 0)");
        ctx.fillStyle = orb;
        ctx.beginPath();
        ctx.arc(hx, hy, 14, 0, Math.PI * 2);
        ctx.fill();
        ctx.restore();
      }
    }

    // Draw math vec3_math vector overlays from origin
    const origin = projectGaussian2D([0, 0, 0], cov3d([0.1, 0.1, 0.1], [1, 0, 0, 0]), cam, focal, cx, cy);
    if (origin && this.overlays.length) {
      for (const ov of this.overlays) {
        if (ov.kind !== "vector") continue;
        const tip = projectGaussian2D(ov.mu, cov3d([0.1, 0.1, 0.1], [1, 0, 0, 0]), cam, focal, cx, cy);
        if (!tip) continue;
        const [r, gr, b] = ov.color || [251, 191, 36];
        ctx.strokeStyle = `rgb(${r}, ${gr}, ${b})`;
        ctx.lineWidth = 2.5;
        ctx.beginPath();
        ctx.moveTo(origin.sx, origin.sy);
        ctx.lineTo(tip.sx, tip.sy);
        ctx.stroke();
        ctx.fillStyle = `rgb(${r}, ${gr}, ${b})`;
        ctx.beginPath();
        ctx.arc(tip.sx, tip.sy, 4, 0, Math.PI * 2);
        ctx.fill();
        ctx.font = "bold 11px ui-monospace, monospace";
        ctx.fillText(ov.label, tip.sx + 6, tip.sy - 4);
      }
    }

    // FPS counter
    this._frames++;
    const now = performance.now();
    if (now - this._fpsT >= 500) {
      this.fps = Math.round((this._frames * 1000) / (now - this._fpsT));
      this._frames = 0;
      this._fpsT = now;
    }
    ctx.fillStyle = "rgba(148, 163, 184, 0.85)";
    ctx.font = "11px ui-monospace, monospace";
    ctx.fillText(`${this.mode.toUpperCase()} | ${this.gaussians.length} gaussians | letters=${this.letterSplats.length} | rays=${this.showRays ? this.rays.length : "OFF"} | sdf=${this.sdfShape}${this.alive ? " | ALIVE" : ""} | ${this.fps} fps`, 10, 18);
  }
}
