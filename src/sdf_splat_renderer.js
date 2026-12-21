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

  setState({ activeIds = [], overlays = [], shape = null }) {
    this.activeIds = new Set(activeIds);
    this.overlays = overlays || [];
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
      for (const item of projected) {
        const g = item.g;
        const isActive = this.activeIds.has(g.id) || this.selectedId === g.id;
        const [r, gr, b] = g.color || [45, 212, 191];
        const alpha = Math.min(0.95, (g.opacity ?? 0.8) * (isActive ? 1.0 : 0.72));

        ctx.save();
        ctx.translate(item.sx, item.sy);
        ctx.rotate(item.theta);
        ctx.scale(Math.max(2, item.rx * (isActive ? 1.25 : 1)), Math.max(2, item.ry * (isActive ? 1.25 : 1)));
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
    ctx.fillText(`${this.mode.toUpperCase()} | ${this.gaussians.length} gaussians | sdf=${this.sdfShape} | ${this.fps} fps`, 10, 18);
  }
}
