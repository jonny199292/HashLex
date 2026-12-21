// GaussianBrain: 3D Gaussian Splatting + SDF reasoning engine (pure ES module JS).
// Combines:
//   - Precomputed Σ = R·S·S^T·R^T and Σ^-1 for every Gaussian node
//   - Tier 0 deterministic mathctx + vec3_math emitting live 3D scene overlays
//   - Mahalanobis-distance & Gaussian-overlap retrieval + controlled max_links=5 graph
//   - 3-vote inner voice (form, opacity/confidence, rules)
//   - Live 3DGS Densification & Opacity Pruning (quarantine -> accept -> prune)

import {
  cov3d,
  inv3x3,
  mahalanobisSq,
  rayHitEllipsoid,
  vAdd,
  vCross,
  vDot,
  vLen,
  vNorm,
  vScale,
  vSub,
} from "./math3d.js";

const MAX_LINKS = 5;
const UNITS = {
  lei: ["money", 1],
  MB: ["data", 1],
  GB: ["data", 1024],
  s: ["time", 1],
  sec: ["time", 1],
  seconds: ["time", 1],
  min: ["time", 60],
  minutes: ["time", 60],
  h: ["time", 3600],
  hours: ["time", 3600],
  m: ["length", 1],
  cm: ["length", 0.01],
  km: ["length", 1000],
  m2: ["area", 1],
  g: ["mass", 1],
  kg: ["mass", 1000],
  l: ["volume", 1],
  liter: ["volume", 1],
  liters: ["volume", 1],
  C: ["temp", 1],
  celsius: ["temp", 1],
};

function fmtNum(x) {
  if (Math.abs(x) < 1e-9) return "0";
  if (Math.abs(x - Math.round(x)) < 1e-9) return String(Math.round(x));
  return Number(x.toFixed(6)).toString();
}

function hash40Hex(str) {
  let h = 14695981039346656037n;
  const prime = 1099511628211n;
  const mask64 = (1n << 64n) - 1n;
  const mask40 = (1n << 40n) - 1n;
  const norm = String(str).trim().toLowerCase();
  for (let i = 0; i < norm.length; i++) {
    h ^= BigInt(norm.charCodeAt(i) & 0xff);
    h = (h * prime) & mask64;
  }
  return (h & mask40).toString(16).padStart(10, "0");
}

function hash40ToVec3(str) {
  const hx = hash40Hex(str);
  const c0 = parseInt(hx.slice(0, 3), 16) / 0xfff;
  const c1 = parseInt(hx.slice(3, 6), 16) / 0xfff;
  const c2 = parseInt(hx.slice(6, 10), 16) / 0xffff;
  const map = (u) => Number(((u * 2 - 1) * 1.4).toFixed(4));
  return [map(c0), map(c1), map(c2)];
}

const STOP_WORDS = new Set([
  "the", "a", "an", "is", "are", "to", "of", "in", "on", "for",
  "and", "or", "with", "what", "how", "why", "who",
]);

function hslToRgb(h, s, l) {
  const hue = ((h % 1) + 1) % 1;
  const q = l < 0.5 ? l * (1 + s) : l + s - l * s;
  const p = 2 * l - q;
  const conv = (t) => {
    let x = t;
    if (x < 0) x += 1;
    if (x > 1) x -= 1;
    if (x < 1 / 6) return p + (q - p) * 6 * x;
    if (x < 1 / 2) return q;
    if (x < 2 / 3) return p + (q - p) * (2 / 3 - x) * 6;
    return p;
  };
  return [
    Math.round(conv(hue + 1 / 3) * 255),
    Math.round(conv(hue) * 255),
    Math.round(conv(hue - 1 / 3) * 255),
  ];
}

function parseVec3List(text) {
  const out = [];
  const re = /\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)/g;
  let m;
  while ((m = re.exec(text)) !== null) {
    out.push([Number(m[1]), Number(m[2]), Number(m[3])]);
  }
  return out;
}

function parseVec2List(text) {
  const out = [];
  const re = /\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)/g;
  let m;
  while ((m = re.exec(text)) !== null) {
    out.push([Number(m[1]), Number(m[2])]);
  }
  return out;
}

function safeVec3Overlay(v, label, color) {
  const l = vLen(v) || 1;
  const n = [v[0] / l, v[1] / l, v[2] / l];
  const r = Math.min(2.0, Math.max(0.4, l));
  return {
    kind: "vector",
    label,
    mu: [n[0] * r, n[1] * r, n[2] * r],
    dir: n,
    len: Number(r.toFixed(3)),
    color,
  };
}

function charBagDice(a, b) {
  const ca = new Map();
  const cb = new Map();
  for (const ch of a) ca.set(ch, (ca.get(ch) || 0) + 1);
  for (const ch of b) cb.set(ch, (cb.get(ch) || 0) + 1);
  let ov = 0;
  for (const [k, v] of ca) if (cb.has(k)) ov += Math.min(v, cb.get(k));
  return (2 * ov) / Math.max(1, a.length + b.length);
}

function ngrams(str, n) {
  const s = str.toLowerCase();
  const set = new Set();
  if (s.length < n) {
    if (s) set.add(s);
    return set;
  }
  for (let i = 0; i <= s.length - n; i++) set.add(s.slice(i, i + n));
  return set;
}

function setDice(a, b) {
  if (!a.size || !b.size) return 0;
  let ov = 0;
  for (const x of a) if (b.has(x)) ov++;
  return (2 * ov) / (a.size + b.size);
}

export class GaussianBrain {
  constructor(weightsObj) {
    this.coordSource = weightsObj?.coord_source || "custom";
    this.gaussians = new Map();
    this.hash40Index = new Map();
    for (const raw of weightsObj?.gaussians || []) {
      this._store(raw);
    }
    this.turn = 0;
  }

  _store(raw) {
    const g = {
      id: raw.id.toLowerCase(),
      label: raw.label || raw.id,
      category: raw.category || "concept",
      text: raw.text || "",
      mu: [...raw.mu],
      scale: [...(raw.scale || [0.3, 0.22, 0.18])],
      quat: [...(raw.quat || [1, 0, 0, 0])],
      color: [...(raw.color || [45, 212, 191])],
      opacity: raw.opacity ?? 0.9,
      trust: raw.trust || "verified",
      hash40: raw.hash40 || hash40Hex(raw.id),
      links: (raw.links || []).slice(0, MAX_LINKS).map((l) => ({ ...l })),
      createdTurn: raw.createdTurn ?? 0,
      hits: raw.hits ?? 0,
    };
    g.cov3 = cov3d(g.scale, g.quat);
    g.invCov3 = inv3x3(g.cov3);
    this.gaussians.set(g.id, g);
    const bucket = this.hash40Index.get(g.hash40) || [];
    if (!bucket.includes(g.id)) bucket.push(g.id);
    this.hash40Index.set(g.hash40, bucket);
    return g;
  }

  serialize() {
    return {
      coord_source: this.coordSource,
      count: this.gaussians.size,
      gaussians: [...this.gaussians.values()].map((g) => ({
        id: g.id,
        label: g.label,
        category: g.category,
        text: g.text,
        mu: g.mu,
        scale: g.scale,
        quat: g.quat,
        color: g.color,
        opacity: Number(g.opacity.toFixed(3)),
        trust: g.trust,
        hash40: g.hash40,
        links: g.links,
        hits: g.hits,
      })),
    };
  }

  // Tier 0: deterministic vec3 / Gaussian / SDF / quadratic solver
  solveVecMath(prompt) {
    const low = prompt.toLowerCase();

    // 1. Lambertian diffuse max(0, dot(n, l))
    if (low.includes("lambert") || (low.includes("max(0") && low.includes("dot"))) {
      const vecs = parseVec3List(prompt);
      if (vecs.length >= 2) {
        const [n, l] = vecs;
        const val = Math.max(0, vDot(n, l));
        return {
          verdict: "LOOKUP",
          path: "gaussian:vec3_math",
          final: `[vec3_math] max(0, dot(n, l)) = ${fmtNum(val)}`,
          shape: "sphere",
          overlays: [safeVec3Overlay(n, "n", [56, 189, 248]), safeVec3Overlay(l, "l", [251, 191, 36])],
        };
      }
    }

    // 2. Dot product
    if (low.includes("dot product")) {
      const vecs = parseVec3List(prompt);
      if (vecs.length >= 2) {
        const [a, b] = vecs;
        const dp = vDot(a, b);
        return {
          verdict: "LOOKUP",
          path: "gaussian:vec3_math",
          final: `[vec3_math] dot(a, b) = ${fmtNum(dp)}`,
          shape: "sphere",
          overlays: [safeVec3Overlay(a, "a", [56, 189, 248]), safeVec3Overlay(b, "b", [74, 222, 128])],
        };
      }
    }

    // 3. Cross product
    if (low.includes("cross product")) {
      const vecs = parseVec3List(prompt);
      if (vecs.length >= 2) {
        const [a, b] = vecs;
        const c = vCross(a, b);
        return {
          verdict: "LOOKUP",
          path: "gaussian:vec3_math",
          final: `[vec3_math] cross(a, b) = (${fmtNum(c[0])}, ${fmtNum(c[1])}, ${fmtNum(c[2])})`,
          shape: "torus",
          overlays: [
            safeVec3Overlay(a, "a", [56, 189, 248]),
            safeVec3Overlay(b, "b", [74, 222, 128]),
            safeVec3Overlay(c, "a×b", [244, 114, 182]),
          ],
        };
      }
    }

    // 4. Euclidean length / magnitude
    if (low.includes("magnitude") || low.includes("euclidean length") || low.includes("vector norm")) {
      const vecs = parseVec3List(prompt);
      if (vecs.length >= 1) {
        const v = vecs[0];
        const mag = vLen(v);
        return {
          verdict: "LOOKUP",
          path: "gaussian:vec3_math",
          final: `[vec3_math] ||v|| = ${fmtNum(mag)}`,
          shape: "sphere",
          overlays: [safeVec3Overlay(v, `||v||=${fmtNum(mag)}`, [129, 140, 248])],
        };
      }
    }

    // 5. 2D rotation
    if (low.includes("rotate") && (low.includes("degree") || low.includes("deg"))) {
      const vecs2 = parseVec2List(prompt);
      const am = low.match(/(-?\d+(?:\.\d+)?)\s*(?:degrees?|deg)\b/);
      if (vecs2.length && am) {
        const [x, y] = vecs2[0];
        let deg = Number(am[1]);
        if (low.includes("clockwise") && !low.includes("counterclockwise") && !low.includes("counter-clockwise")) deg = -deg;
        const rad = (deg * Math.PI) / 180;
        const rx = x * Math.cos(rad) - y * Math.sin(rad);
        const ry = x * Math.sin(rad) + y * Math.cos(rad);
        return {
          verdict: "LOOKUP",
          path: "gaussian:vec3_math",
          final: `[vec3_math] rotated = (${fmtNum(rx)}, ${fmtNum(ry)})`,
          shape: "cone",
          overlays: [
            safeVec3Overlay([x, y, 0], "in", [148, 163, 184]),
            safeVec3Overlay([rx, ry, 0], "rot", [74, 222, 128]),
          ],
        };
      }
    }

    // 6. Cube volume & surface area
    if (low.includes("cube") && (low.includes("volume") || low.includes("surface area"))) {
      const sm = low.match(/side(?:\s+length)?\s*(?:=|is|of)?\s*(\d+(?:\.\d+)?)/);
      if (sm) {
        const s = Number(sm[1]);
        return {
          verdict: "LOOKUP",
          path: "gaussian:vec3_math",
          final: `[vec3_math] Volume = ${fmtNum(s ** 3)}, Surface Area = ${fmtNum(6 * s * s)}`,
          shape: "box",
          overlays: [{ kind: "primitive", label: `cube s=${fmtNum(s)}`, mu: [0, 0, 0], color: [56, 189, 248] }],
        };
      }
    }

    // 7. Quadratic equation ax^2 + bx + c = 0
    const qm = low.match(/([+-]?\s*\d*(?:\.\d+)?)\s*\*?\s*x\s*\^\s*2\s*([+-]\s*\d*(?:\.\d+)?)\s*\*?\s*x\s*([+-]\s*\d+(?:\.\d+)?)\s*=\s*0/);
    if (qm) {
      const coef = (raw) => {
        const t = raw.replace(/\s+/g, "");
        if (t === "" || t === "+") return 1;
        if (t === "-") return -1;
        return Number(t);
      };
      const a = coef(qm[1]), b = coef(qm[2]), c = coef(qm[3]);
      if (Math.abs(a) > 1e-12) {
        const d = b * b - 4 * a * c;
        let final;
        if (d < 0) final = "[vec3_math] no real roots";
        else if (Math.abs(d) < 1e-12) final = `[vec3_math] root: x = ${fmtNum(-b / (2 * a))}`;
        else {
          const sd = Math.sqrt(d);
          const roots = [(-b - sd) / (2 * a), (-b + sd) / (2 * a)].sort((p, q) => p - q);
          final = `[vec3_math] roots: x1 = ${fmtNum(roots[0])}, x2 = ${fmtNum(roots[1])}`;
        }
        return { verdict: "LOOKUP", path: "gaussian:vec3_math", final, shape: "sphere", overlays: [] };
      }
    }

    // 8. 3D Gaussian density evaluation G(x) = alpha * exp(-0.5 * (x - mu)^T * Sigma^-1 * (x - mu))
    const hasGaussKw = low.includes("gaussian") || (low.includes("g(x)") && low.includes("exp"));
    const allVecs = parseVec3List(prompt);
    const hasNamedParam = /\b(?:alpha|opacity|mu|mean|center|x|p|point|sigma|scale|std)\s*[:=]/i.test(prompt);
    if (hasGaussKw && (hasNamedParam || allVecs.length >= 2)) {
      const vec3Param = (names) => {
        const re = new RegExp(`\\b(?:${names})\\s*[:=]\\s*\\(\\s*(-?\\d+(?:\\.\\d+)?)\\s*,\\s*(-?\\d+(?:\\.\\d+)?)\\s*,\\s*(-?\\d+(?:\\.\\d+)?)\\s*\\)`, "i");
        const m = prompt.match(re);
        return m ? [Number(m[1]), Number(m[2]), Number(m[3])] : null;
      };
      const vec4Param = (names) => {
        const re = new RegExp(`\\b(?:${names})\\s*[:=]\\s*\\(\\s*(-?\\d+(?:\\.\\d+)?)\\s*,\\s*(-?\\d+(?:\\.\\d+)?)\\s*,\\s*(-?\\d+(?:\\.\\d+)?)\\s*,\\s*(-?\\d+(?:\\.\\d+)?)\\s*\\)`, "i");
        const m = prompt.match(re);
        return m ? [Number(m[1]), Number(m[2]), Number(m[3]), Number(m[4])] : null;
      };
      const scalarParam = (names) => {
        const re = new RegExp(`\\b(?:${names})\\s*[:=]\\s*(-?\\d+(?:\\.\\d+)?)\\b`, "i");
        const m = prompt.match(re);
        return m ? Number(m[1]) : null;
      };

      const alpha = scalarParam("alpha|opacity") ?? 1.0;
      const mu = vec3Param("mu|mean|center") || [0, 0, 0];
      let x = vec3Param("x|p|point");
      if (!x) x = allVecs.length >= 2 ? allVecs[1] : (allVecs[0] || [0, 0, 0]);
      let scale = vec3Param("sigma|scale|std");
      if (!scale) {
        const ss = scalarParam("sigma|scale|std");
        scale = ss !== null ? [ss, ss, ss] : [1, 1, 1];
      }
      const quat = vec4Param("quat|q") || [1, 0, 0, 0];

      if (scale.some((s) => !(s > 0))) {
        return {
          verdict: "REJECT",
          path: "gaussian:eval_3dgs",
          final: `[3dgs_eval] REJECT: invalid_sigma (${scale.map(fmtNum).join(", ")}) — all components must be > 0`,
          shape: "torus",
          overlays: [],
        };
      }
      const cov = cov3d(scale, quat);
      const inv = inv3x3(cov);
      if (!inv) {
        return {
          verdict: "REJECT",
          path: "gaussian:eval_3dgs",
          final: "[3dgs_eval] REJECT: singular_covariance",
          shape: "torus",
          overlays: [],
        };
      }
      const d2 = mahalanobisSq(x, mu, inv);
      const gx = alpha * Math.exp(-0.5 * d2);
      return {
        verdict: "LOOKUP",
        path: "gaussian:eval_3dgs",
        final: `[3dgs_eval] G(x) = ${fmtNum(gx)} | d_M^2 = ${fmtNum(d2)} | alpha=${fmtNum(alpha)}, mu=(${mu.map(fmtNum).join(", ")}), x=(${x.map(fmtNum).join(", ")}), sigma=(${scale.map(fmtNum).join(", ")})`,
        shape: "sphere",
        overlays: [
          { kind: "vector", label: "mu", mu, dir: [0, 1, 0], len: 0.35, color: [56, 189, 248] },
          safeVec3Overlay(x, "x", [251, 191, 36]),
        ],
      };
    }

    return null;
  }

  // Tier 0: safe recursive-descent unit-aware mathctx (NO eval())
  solveMathUnits(prompt) {
    if (/\^|\bsolve\s+for\b|=\s*0\b/i.test(prompt)) return null;
    // Normalize word ops & °C
    let s = prompt
      .replace(/[\u200b\ufeff]/g, "")
      .replace(/[–—−]/g, "-")
      .replace(/×/g, "*")
      .replace(/÷/g, "/")
      .replace(/\bdegrees?\s+celsius\b/gi, " C")
      .replace(/°\s*C\b/gi, " C")
      .replace(/\b(?:divided\s+by|impartit\s+la)\b/gi, " / ")
      .replace(/\bplus\b/gi, " + ")
      .replace(/\bminus\b/gi, " - ")
      .replace(/\b(?:times|ori)\b/gi, " * ")
      .replace(/^\s*(?:compute:|what is|calculate|cat face)\s+/i, "")
      .replace(/[\s?=.!]+$/g, "")
      .trim();

    if (!/[+*/]|-\s/.test(s)) return null;
    const unitAlt = Object.keys(UNITS).sort((a, b) => b.length - a.length).join("|");
    // Try stripping leading prose before the first math quantity
    const inlineRe = new RegExp(`((?:\\(\\s*)*-?\\d+(?:\\.\\d+)?(?:\\s*(?:${unitAlt})(?!\\w))?(?:\\s*[+\\-*/]\\s*(?:\\(\\s*)*-?\\d+(?:\\.\\d+)?(?:\\s*(?:${unitAlt})(?!\\w))?(?:\\s*\\))*)+)`);
    const im = s.match(inlineRe);
    if (!im) return null;
    const expr = im[1].trim();
    if (/^\d{4}-\d{2,4}$/.test(expr)) return null;

    // Tokenize
    const tokRe = new RegExp(`\\s*(?:(\\d+(?:\\.\\d+)?)(?:\\s*(${unitAlt})(?!\\w))?|([+\\-*/()]))`, "y");
    const tokens = [];
    let pos = 0;
    while (pos < expr.length) {
      while (pos < expr.length && /\s/.test(expr[pos])) pos++;
      if (pos >= expr.length) break;
      tokRe.lastIndex = pos;
      const m = tokRe.exec(expr);
      if (!m) return null;
      if (m[1] !== undefined) tokens.push({ type: "QTY", val: Number(m[1]), unit: m[2] || null });
      else tokens.push({ type: "OP", op: m[3] });
      pos = tokRe.lastIndex;
    }
    if (!tokens.some((t) => t.type === "OP" && "+-*/".includes(t.op))) return null;

    let idx = 0;
    const peek = () => tokens[idx] || null;
    const consume = () => tokens[idx++];

    const apply = (op, l, r) => {
      if (l.err) return l;
      if (r.err) return r;
      if (!l.unit && !r.unit) {
        if (op === "/" && r.val === 0) return { err: "REJECT", reason: "division_by_zero", detail: `${l.val} / 0` };
        const val = op === "+" ? l.val + r.val : op === "-" ? l.val - r.val : op === "*" ? l.val * r.val : l.val / r.val;
        return { val, unit: null };
      }
      if (l.unit && r.unit) {
        const [ld, lf] = UNITS[l.unit];
        const [rd, rf] = UNITS[r.unit];
        if (op === "+" || op === "-") {
          if (ld !== rd) return { err: "REJECT", reason: "unit_mismatch", detail: `${l.unit} ${op} ${r.unit}` };
          const factor = rf / lf;
          return { val: op === "+" ? l.val + r.val * factor : l.val - r.val * factor, unit: l.unit };
        }
        if (op === "/") {
          if (ld !== rd) return { err: "REJECT", reason: "unit_mismatch", detail: `${l.unit} / ${r.unit}` };
          if (r.val === 0) return { err: "REJECT", reason: "division_by_zero", detail: `${l.val} / 0` };
          return { val: l.val / (r.val * (rf / lf)), unit: null };
        }
        if (op === "*" && ld === "length" && rd === "length") {
          return { val: l.val * lf * (r.val * rf), unit: "m2" };
        }
        return { err: "REJECT", reason: "unsupported_unit_op", detail: `${l.unit} ${op} ${r.unit}` };
      }
      if (op === "*") return { val: l.val * r.val, unit: l.unit || r.unit };
      if (op === "/" && !r.unit) {
        if (r.val === 0) return { err: "REJECT", reason: "division_by_zero", detail: `${l.val} / 0` };
        return { val: l.val / r.val, unit: l.unit };
      }
      return { err: "REJECT", reason: "unit_mismatch", detail: `${l.unit || "num"} ${op} ${r.unit || "num"}` };
    };

    const parseExpr = () => {
      let left = parseTerm();
      while (peek() && peek().type === "OP" && (peek().op === "+" || peek().op === "-")) {
        const op = consume().op;
        left = apply(op, left, parseTerm());
      }
      return left;
    };
    const parseTerm = () => {
      let left = parseFactor();
      while (peek() && peek().type === "OP" && (peek().op === "*" || peek().op === "/")) {
        const op = consume().op;
        left = apply(op, left, parseFactor());
      }
      return left;
    };
    const parseFactor = () => {
      const t = peek();
      if (!t) return { err: "PARSE" };
      if (t.type === "OP" && t.op === "-") {
        consume();
        const inner = parseFactor();
        return inner.err ? inner : { val: -inner.val, unit: inner.unit };
      }
      if (t.type === "OP" && t.op === "(") {
        consume();
        const inner = parseExpr();
        if (!peek() || peek().op !== ")") return { err: "PARSE" };
        consume();
        return inner;
      }
      if (t.type === "QTY") {
        consume();
        return { val: t.val, unit: t.unit };
      }
      return { err: "PARSE" };
    };

    const res = parseExpr();
    if (res.err === "PARSE" || idx !== tokens.length) return null;
    if (res.err === "REJECT") {
      return {
        verdict: "REJECT",
        path: "gaussian:mathctx",
        final: `[mathctx] REJECT: ${res.reason} (${res.detail})`,
        shape: "torus",
        overlays: [],
      };
    }
    const unitStr = res.unit ? ` ${res.unit}` : "";
    return {
      verdict: "LOOKUP",
      path: "gaussian:mathctx",
      final: `[mathctx] OK: ${fmtNum(res.val)}${unitStr}`,
      shape: "sphere",
      overlays: [],
    };
  }

  // Mahalanobis nearest neighbors in 3D Gaussian space
  nearestByMahalanobis(point, k = 3, excludeId = null) {
    const scored = [];
    for (const g of this.gaussians.values()) {
      if (g.id === excludeId || !g.invCov3) continue;
      const d2 = mahalanobisSq(point, g.mu, g.invCov3);
      const overlap = g.opacity * Math.exp(-0.5 * d2);
      scored.push({ id: g.id, label: g.label, category: g.category, d2: Number(d2.toFixed(3)), overlap: Number(overlap.toFixed(4)) });
    }
    scored.sort((a, b) => a.d2 - b.d2);
    return scored.slice(0, k);
  }

  // Encoder: project any normal word or phrase into a 3D Gaussian using SVD vocab nodes + hash40 fallback
  encodeTextToGaussian(text) {
    const rawTokens = String(text || "").toLowerCase().match(/[a-z0-9][a-z0-9\-]*/g) || [];
    const filtered = rawTokens.filter((t) => !STOP_WORDS.has(t));
    const tokens = filtered.length > 0 ? filtered : rawTokens;
    const matched = [];
    const unmapped = [];
    const pts = [];
    let wSum = 0;
    const acc = [0, 0, 0];

    for (const tok of tokens) {
      const g = this.gaussians.get(tok);
      if (g) {
        matched.push(tok);
        pts.push({ p: g.mu, w: 1.0 });
        acc[0] += g.mu[0]; acc[1] += g.mu[1]; acc[2] += g.mu[2];
        wSum += 1.0;
      } else {
        const p = hash40ToVec3(tok);
        unmapped.push(tok);
        pts.push({ p, w: 0.45 });
        acc[0] += p[0] * 0.45; acc[1] += p[1] * 0.45; acc[2] += p[2] * 0.45;
        wSum += 0.45;
      }
    }

    const mu = wSum > 0
      ? [
          Number((acc[0] / wSum).toFixed(4)),
          Number((acc[1] / wSum).toFixed(4)),
          Number((acc[2] / wSum).toFixed(4)),
        ]
      : [0, 0, 0];

    let scale = [0.24, 0.22, 0.22];
    if (pts.length >= 2 && wSum > 0) {
      const varAxis = (ax) => {
        let s = 0;
        for (const item of pts) {
          const d = item.p[ax] - mu[ax];
          s += item.w * d * d;
        }
        return Math.min(0.75, Math.max(0.18, Math.sqrt(s / wSum) + 0.16));
      };
      scale = [
        Number(varAxis(0).toFixed(4)),
        Number(varAxis(1).toFixed(4)),
        Number(varAxis(2).toFixed(4)),
      ];
    }

    const opacity = Number((0.28 + 0.62 * (matched.length / Math.max(1, tokens.length))).toFixed(3));
    const neighbors = this.nearestByMahalanobis(mu, 3);
    return { mu, scale, opacity, hash40: hash40Hex(text), matched, unmapped, neighbors };
  }

  // Exact + Byte-ngram typo match over Gaussian concept nodes
  _findConcept(prompt) {
    const low = prompt.toLowerCase().trim();
    // 1. Explicit project IDs anywhere
    for (const id of ["ai-gaussian", "gaussian-splatting", "lfm3-1.7b-hashlex", "hashlex", "sdf"]) {
      if (low.includes(id)) return { g: this.gaussians.get(id), via: "exact_hash40" };
    }
    // 2. Subject-position exact match (prevents "what is a duck on water?" hijacking to "water")
    for (const g of this.gaussians.values()) {
      if (!g.text || g.category === "vocab") continue;
      const esc = g.id.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
      const re = new RegExp(`\\b(?:what is|what are|whut is|define|explain|tell me about|ce este)\\s+(?:a\\s+|an\\s+|the\\s+|un\\s+|o\\s+)?(?<![-\\w])${esc}(?:\\?|\\b\\s*(?:$|[.,!?]))`, "i");
      if (re.test(low)) return { g, via: "exact_hash40" };
    }
    // 3. Conservative typo match strictly on short definition queries
    const dm = low.match(/^\s*(?:what is|what's|whut is|define|explain|ce este)\s+(?:a\s+|an\s+|the\s+|un\s+|o\s+)?(.+?)[?!.\s]*$/i);
    if (!dm) return null;
    const target = dm[1].trim();
    if (!target || target.length > 24 || target.includes("-")) return null;
    const words = target.split(/\s+/);
    if (words.length > 2 || words.some((w) => ["on", "in", "of", "with", "for", "pe", "din"].includes(w))) return null;

    let best = null, bestScore = 0;
    for (const g of this.gaussians.values()) {
      if (!g.text || g.category === "vocab") continue;
      const g3 = ngrams(g.id, 3), g2 = ngrams(g.id, 2);
      for (const w of words) {
        if (w.length < 3) continue;
        const sc = 0.45 * setDice(ngrams(w, 3), g3) + 0.35 * setDice(ngrams(w, 2), g2) + 0.20 * charBagDice(w, g.id);
        if (sc > bestScore) { bestScore = sc; best = g; }
      }
    }
    return best && bestScore >= 0.48 ? { g: best, via: "bytepatch_typo", score: Number(bestScore.toFixed(3)) } : null;
  }

  // Live 3DGS Densification: add a new concept Gaussian in quarantine (low opacity)
  densify(label, text, nearId = "ai-gaussian") {
    const id = label.toLowerCase().replace(/[^a-z0-9\-]/g, "-").replace(/-+/g, "-").replace(/^-|-$/g, "");
    if (!id) return null;
    const anchor = this.gaussians.get(nearId) || this.gaussians.get("ai-gaussian");
    const baseMu = anchor ? anchor.mu : [0, 0, 0];
    const angle = (this.gaussians.size * 2.39996) % (Math.PI * 2);
    const mu = [
      Number((baseMu[0] + Math.cos(angle) * 0.65).toFixed(4)),
      Number((baseMu[1] + Math.sin(angle * 0.7) * 0.55).toFixed(4)),
      Number((baseMu[2] + Math.sin(angle) * 0.65).toFixed(4)),
    ];
    const g = this._store({
      id,
      label,
      category: "concept",
      text: text || "",
      mu,
      scale: [0.32, 0.26, 0.26],
      quat: [1, 0, 0, 0],
      color: [251, 191, 36], // amber quarantine
      opacity: 0.28,
      trust: "quarantine",
      links: anchor ? [{ target: anchor.id, rel: "densified_from", weight: 0.65 }] : [],
      createdTurn: this.turn,
    });
    return g;
  }

  acceptGaussian(id) {
    const g = this.gaussians.get(id.toLowerCase());
    if (!g) return null;
    g.opacity = 0.96;
    g.trust = "verified";
    g.color = [56, 189, 248]; // cyan verified
    g.scale = g.scale.map((s) => Number(Math.max(0.14, s * 0.85).toFixed(4))); // tighten ellipsoid
    g.cov3 = cov3d(g.scale, g.quat);
    g.invCov3 = inv3x3(g.cov3);
    return g;
  }

  rejectGaussian(id) {
    const g = this.gaussians.get(id.toLowerCase());
    if (!g) return null;
    g.opacity = Number((g.opacity * 0.25).toFixed(3));
    g.trust = "rejected";
    g.color = [248, 113, 113]; // red
    return g;
  }

  // 3DGS opacity pruning: remove Gaussians with opacity < threshold
  prune(threshold = 0.1) {
    const removed = [];
    for (const [id, g] of this.gaussians) {
      if (g.id === "ai-gaussian") continue;
      if (g.opacity < threshold) {
        this.gaussians.delete(id);
        removed.push(id);
      }
    }
    return removed;
  }

  // Per-letter 3D Gaussian encoder: maps a single character to a full anisotropic ellipsoid + formula
  charToGaussian(ch, idx = 0, total = 1) {
    const code = ch.charCodeAt(0);
    const theta = code * 0.41 + idx * 0.68;
    const phi = (((code % 17) / 17) - 0.5) * 2.1;
    const r = 0.85 + 0.65 * Math.sin(idx * 0.9 + code * 0.13);
    const mu = [
      Number((r * Math.cos(phi) * Math.cos(theta)).toFixed(4)),
      Number((r * Math.sin(phi)).toFixed(4)),
      Number((r * Math.cos(phi) * Math.sin(theta)).toFixed(4)),
    ];
    const scale = [
      Number((0.16 + (code % 7) * 0.025).toFixed(4)),
      Number((0.12 + (code % 5) * 0.02).toFixed(4)),
      Number((0.14 + (idx % 4) * 0.02).toFixed(4)),
    ];
    const qw = Math.cos(theta * 0.5);
    const qx = Math.sin(theta * 0.5) * 0.58;
    const qy = Math.sin(phi * 0.5) * 0.58;
    const qz = Math.cos(phi * 0.5) * 0.58;
    const qn = Math.hypot(qw, qx, qy, qz) || 1;
    const quat = [
      Number((qw / qn).toFixed(4)),
      Number((qx / qn).toFixed(4)),
      Number((qy / qn).toFixed(4)),
      Number((qz / qn).toFixed(4)),
    ];
    let alpha = 0.74;
    if (/[AEIOUaeiouA-Z]/.test(ch)) alpha = 0.86;
    else if (!/[a-z]/.test(ch)) alpha = 0.55;
    const color = hslToRgb(((code * 19 + idx * 29) % 360) / 360, 0.82, 0.62);
    const safeCh = ch.replace(/'/g, "\\'");
    const formula = `G_${idx}('${safeCh}') = ${alpha} * exp(-0.5 * (x - (${mu.map(fmtNum).join(",")}))^T * diag(${scale.map(fmtNum).join(",")})^-2 * (x - mu))`;
    return { ch, idx, total, code, mu, scale, quat, alpha, color, formula };
  }

  // 3D word & letter raycasting: words and letters radiate rays that bounce off each other, forming chains & coined words
  raycastLetters(letters, opts = {}) {
    const bounce = opts.bounce !== false;
    if (!bounce) {
      return {
        rays: [],
        rayWords: [],
        bounceChains: [],
        bounceSequence: [],
        coinedWords: [],
        bounceSentence: "",
        letterHits: 0,
        wordHits: 0,
        totalBounces: 0,
      };
    }

    const srcLetters = (letters || []).slice(0, 18);
    const seedWords = (opts.seedWords || []).slice(0, 6);

    const letterTargets = srcLetters.map((L) => ({
      kind: "letter",
      id: `L_${L.idx}`,
      label: L.ch,
      mu: L.mu,
      invCov3: inv3x3(cov3d(L.scale, L.quat)),
      opacity: L.alpha ?? 0.75,
      links: [],
    })).filter((t) => Boolean(t.invCov3));

    const wordTargets = [];
    for (const g of this.gaussians.values()) {
      if (!g.invCov3) continue;
      wordTargets.push({
        kind: "word",
        id: g.id,
        label: g.label,
        mu: g.mu,
        invCov3: g.invCov3,
        opacity: g.opacity ?? 0.8,
        links: g.links || [],
      });
    }
    const targets = [...letterTargets, ...wordTargets];

    // Build emitters from both words and letters
    const emitters = [];
    for (let wi = 0; wi < seedWords.length; wi++) {
      const w = seedWords[wi];
      const g = this.gaussians.get(w);
      const hx = hash40Hex(w);
      const mu = g ? [...g.mu] : hash40ToVec3(w);
      const seedCode = parseInt(hx.slice(0, 4), 16);
      const dir0 = vNorm([
        Math.cos(seedCode * 0.13 + wi),
        Math.sin(seedCode * 0.07 - wi * 0.4),
        Math.sin(seedCode * 0.19 + wi * 0.6),
      ]);
      const dir1 = vNorm([-dir0[2], dir0[0] * 0.6 + 0.3, dir0[1]]);
      emitters.push({
        id: g ? g.id : `W_${w}`,
        label: g ? g.label : w,
        isWord: true,
        mu,
        alpha: g ? Math.max(0.75, g.opacity ?? 0.85) : 0.9,
        color: hslToRgb(((hx.charCodeAt(0) * 37 + wi * 43) % 360) / 360, 0.85, 0.68),
        dirs: [dir0, dir1],
      });
    }
    for (const L of srcLetters) {
      const dir0 = vNorm([
        Math.cos(L.code * 0.7 + L.idx),
        Math.sin(L.code * 0.3 - L.idx * 0.5),
        Math.sin(L.code * 0.9 + L.idx * 0.4),
      ]);
      const dir1 = vNorm([-dir0[2], dir0[0] * 0.6 + 0.3, dir0[1]]);
      emitters.push({
        id: `L_${L.idx}`,
        label: L.ch,
        isWord: false,
        mu: L.mu,
        alpha: L.alpha ?? 0.75,
        color: L.color,
        dirs: [dir0, dir1],
      });
    }

    const rays = [];
    const rayWordsSet = new Set();
    const bounceSequence = [];
    const seqSeen = new Set();
    const coinedSet = new Set();
    const rawChains = [];
    let letterHits = 0;
    let wordHits = 0;
    let totalBounces = 0;

    for (const em of emitters) {
      for (const initDir of em.dirs) {
        let ro = [...em.mu];
        let rd = initDir;
        let energy = em.alpha;
        const visited = new Set([em.id]);
        let guard = 0;
        const pathLabels = [em.label];
        let letterRun = em.isWord ? [] : [em.label];

        while (energy > 0.14 && guard < 18) {
          guard++;
          let best = null;
          let bestTgt = null;
          let bestT = 6.5;

          for (const tgt of targets) {
            if (visited.has(tgt.id)) continue;
            const rSq = tgt.kind === "letter" ? 3.2 : 2.2;
            const hit = rayHitEllipsoid(ro, rd, tgt.mu, tgt.invCov3, rSq);
            if (hit && hit.t < bestT) {
              bestT = hit.t;
              best = hit;
              bestTgt = tgt;
            }
          }

          if (best && bestTgt) {
            visited.add(bestTgt.id);
            rays.push({
              from: ro,
              to: best.hit,
              energy: Number(energy.toFixed(3)),
              color: em.color,
              hitLabel: bestTgt.label,
              hitKind: bestTgt.kind,
              escaped: false,
            });
            pathLabels.push(bestTgt.label);
            totalBounces++;
            if (bestTgt.kind === "letter") {
              letterHits++;
              letterRun.push(bestTgt.label);
              if (letterRun.length >= 3) {
                const candidate = letterRun.join("").toLowerCase();
                if (/^[a-z0-9]{3,}$/.test(candidate)) coinedSet.add(candidate);
              }
            } else {
              wordHits++;
              letterRun = [];
              rayWordsSet.add(bestTgt.label);
              if (!seqSeen.has(bestTgt.label)) {
                seqSeen.add(bestTgt.label);
                bounceSequence.push(bestTgt.label);
              }
            }
            ro = vAdd(best.hit, vScale(best.normal, 0.025));

            // Weight-guided refraction: blend physical reflection (~60%) with strongest unvisited link (~40%)
            let nextDir = best.refl;
            let bestLink = null;
            let bestLinkScore = -1;
            for (const ln of bestTgt.links || []) {
              if (visited.has(ln.target)) continue;
              const targetNode = this.gaussians.get(ln.target);
              if (!targetNode) continue;
              const score = (ln.weight ?? 0.5) * (targetNode.opacity ?? 0.8);
              if (score > bestLinkScore) {
                bestLinkScore = score;
                bestLink = { ln, node: targetNode };
              }
            }
            if (bestLink) {
              const linkDir = vNorm(vSub(bestLink.node.mu, best.hit));
              const w = Math.min(0.55, 0.35 + 0.2 * bestLinkScore);
              nextDir = vNorm(vAdd(vScale(best.refl, 1 - w), vScale(linkDir, w)));
            }
            rd = nextDir;
            energy *= 0.48 + 0.34 * (1 - Math.min(1, bestTgt.opacity) * 0.5);
          } else {
            rays.push({
              from: ro,
              to: vAdd(ro, vScale(rd, 0.9 + energy * 1.4)),
              energy: Number((energy * 0.65).toFixed(3)),
              color: em.color,
              hitLabel: "",
              hitKind: "space",
              escaped: true,
            });
            break;
          }
        }

        if (pathLabels.length >= 2) {
          rawChains.push({ len: pathLabels.length, str: pathLabels.join(" ⤿ ") });
        }
      }
    }

    rawChains.sort((a, b) => b.len - a.len);
    const bounceChains = [];
    const seenChain = new Set();
    for (const c of rawChains) {
      if (seenChain.has(c.str)) continue;
      seenChain.add(c.str);
      bounceChains.push(c.str);
      if (bounceChains.length >= 5) break;
    }

    const coinedWords = [...coinedSet].slice(0, 6);
    const seqWords = bounceSequence.slice(0, 8);
    let bounceSentence = seqWords.join(" -> ");
    if (coinedWords.length) {
      bounceSentence += `${bounceSentence ? " " : ""}[letter-born: ${coinedWords.slice(0, 4).join(", ")}]`;
    }

    return {
      rays,
      rayWords: [...rayWordsSet],
      bounceChains,
      bounceSequence,
      coinedWords,
      bounceSentence,
      letterHits,
      wordHits,
      totalBounces,
    };
  }

  // Living per-letter Gaussian resonance + 1-step activation spreading + controlled hallucination dream chain
  resonate(prompt = "", opts = {}) {
    this.turn++;
    const t0 = performance.now();
    const temperature = Math.max(0.1, Math.min(2.0, Number(opts.temperature ?? 0.95)));
    const steps = Math.max(2, Math.min(6, Number(opts.steps ?? 4)));
    const spontaneous = Boolean(opts.spontaneous);

    const allNodes = [...this.gaussians.values()];
    let seedText = String(prompt || "").trim();
    if (spontaneous || !seedText) {
      const pool = allNodes.filter((g) => g.opacity > 0.15);
      const pick = pool[Math.floor(Math.random() * pool.length)] || allNodes[0];
      seedText = pick ? pick.label : "ai-gaussian";
    }

    const chars = [...seedText].filter((c) => !/\s/.test(c)).slice(0, 32);
    const letters = chars.map((ch, idx) => this.charToGaussian(ch, idx, chars.length));

    // Direct Mahalanobis interference energy from every letter ellipsoid onto every brain Gaussian
    const energyMap = new Map();
    const arcs = [];
    const spreadDenom = 1 + 0.65 * temperature;
    for (const g of allNodes) energyMap.set(g.id, 0);

    for (const L of letters) {
      let bestG = null;
      let bestE = -1;
      for (const g of allNodes) {
        if (!g.invCov3) continue;
        const d2 = mahalanobisSq(L.mu, g.mu, g.invCov3);
        const e = L.alpha * (g.opacity ?? 0.8) * Math.exp((-0.5 * d2) / spreadDenom);
        energyMap.set(g.id, (energyMap.get(g.id) || 0) + e);
        if (e > bestE) {
          bestE = e;
          bestG = g;
        }
      }
      if (bestG) {
        arcs.push({
          fromMu: L.mu,
          toId: bestG.id,
          toMu: bestG.mu,
          ch: L.ch,
          energy: Number(bestE.toFixed(4)),
          color: L.color,
        });
      }
    }

    // Lexical resonance boost for exact word matches in the seed text
    const lowWords = new Set(seedText.toLowerCase().match(/[a-z0-9][a-z0-9\-]*/g) || []);
    for (const g of allNodes) {
      if (lowWords.has(g.id)) {
        energyMap.set(g.id, (energyMap.get(g.id) || 0) + 1.2);
      }
    }

    // 1-step activation spreading along controlled graph links (max_links=5)
    const delta = new Map();
    for (const g of allNodes) {
      const srcE = energyMap.get(g.id) || 0;
      if (srcE <= 0) continue;
      for (const ln of (g.links || []).slice(0, MAX_LINKS)) {
        if (!energyMap.has(ln.target)) continue;
        const add = 0.38 * (ln.weight ?? 0.5) * srcE;
        delta.set(ln.target, (delta.get(ln.target) || 0) + add);
      }
    }
    for (const [id, add] of delta) {
      energyMap.set(id, (energyMap.get(id) || 0) + add);
    }

    const ranked = allNodes
      .map((g) => ({ g, e: energyMap.get(g.id) || 0 }))
      .sort((a, b) => b.e - a.e);
    const totalEnergy = ranked.reduce((acc, r) => acc + r.e, 0);

    // Temperature-scaled softmax sampling over top 24 resonating Gaussians without immediate repeats
    const topK = ranked.slice(0, Math.min(24, ranked.length));
    const chain = [];
    const usedIds = new Set();
    for (let s = 0; s < steps; s++) {
      const avail = topK.filter((item) => !usedIds.has(item.g.id));
      const pool = avail.length ? avail : topK;
      if (!pool.length) break;
      const maxE = Math.max(...pool.map((x) => x.e));
      const weights = pool.map((x) => Math.exp((x.e - maxE) / Math.max(0.08, temperature * 0.85)));
      const wSum = weights.reduce((a, b) => a + b, 0) || 1;
      let roll = Math.random() * wSum;
      let chosen = pool[0];
      for (let i = 0; i < pool.length; i++) {
        roll -= weights[i];
        if (roll <= 0) {
          chosen = pool[i];
          break;
        }
      }
      usedIds.add(chosen.g.id);
      chain.push({
        id: chosen.g.id,
        label: chosen.g.label,
        category: chosen.g.category,
        mu: [...chosen.g.mu],
        energy: Number(chosen.e.toFixed(3)),
        text: chosen.g.text || "",
      });
    }

    // Geometric drift statistics across the chain
    const centroid = chain.length
      ? [
          Number((chain.reduce((a, c) => a + c.mu[0], 0) / chain.length).toFixed(3)),
          Number((chain.reduce((a, c) => a + c.mu[1], 0) / chain.length).toFixed(3)),
          Number((chain.reduce((a, c) => a + c.mu[2], 0) / chain.length).toFixed(3)),
        ]
      : [0, 0, 0];
    const spread = chain.length
      ? Number(
          Math.sqrt(
            chain.reduce(
              (a, c) => a + (c.mu[0] - centroid[0]) ** 2 + (c.mu[1] - centroid[1]) ** 2 + (c.mu[2] - centroid[2]) ** 2,
              0
            ) / chain.length
          ).toFixed(3)
        )
      : 0;

    // Synthesize a clearly-labeled controlled hallucination stream from the chain
    const snippet = (node) => {
      if (!node.text) return `echoes of "${node.label}"`;
      const cleaned = node.text.replace(/^(?:is|are|refers to)\s+/i, "").replace(/\.$/, "");
      let clause = cleaned.split(/[;,]/)[0].trim();
      if (clause.length > 68) {
        const cut = clause.slice(0, 68);
        const lastSpace = cut.lastIndexOf(" ");
        clause = (lastSpace > 24 ? cut.slice(0, lastSpace) : cut).trim();
      }
      const opens = (clause.match(/\(/g) || []).length;
      const closes = (clause.match(/\)/g) || []).length;
      if (opens > closes) {
        const pIdx = clause.lastIndexOf("(");
        if (pIdx > 12) clause = clause.slice(0, pIdx).trim();
      }
      return clause;
    };
    const bridgeVerbs = ["drifts into", "bends toward", "crystallizes as", "interferes with", "sparks"];
    const dreamParts = [];
    for (let i = 0; i < chain.length; i++) {
      if (i === 0) dreamParts.push(`${chain[i].label} (${snippet(chain[i])})`);
      else dreamParts.push(`${bridgeVerbs[(i + Math.floor(totalEnergy * 3)) % bridgeVerbs.length]} ${chain[i].label} (${snippet(chain[i])})`);
    }
    const dreamLine = dreamParts.join(" ");

    const formulaPreview = letters
      .slice(0, 6)
      .map((l) => `  ${l.formula}`)
      .join("\n") + (letters.length > 6 ? `\n  ... (+${letters.length - 6} more letter Gaussians)` : "");
    const chainStr = chain.map((c) => `${c.label}(${c.energy})`).join(" ↝ ");
    const shapes = ["sphere", "torus", "cone", "capsule", "box"];
    const shape = shapes[Math.floor(totalEnergy * 7) % shapes.length];

    const bounce = opts.bounce !== false;
    const seedWords = (seedText.toLowerCase().match(/[a-z0-9][a-z0-9\-]*/g) || []).slice(0, 6);
    const rayData = this.raycastLetters(letters, { bounce, seedWords, temperature });
    const bounceLines = bounce
      ? [
          `[bounce logic: ON]: ${rayData.totalBounces} bounces (${rayData.letterHits} letter×letter, ${rayData.wordHits} word hits)`,
          `[bounce chains]: ${rayData.bounceChains.slice(0, 3).join(" | ") || "(none)"}`,
          `[bounce words formed]: ${rayData.bounceSentence || "(open space)"}`,
        ]
      : [
          `[bounce logic: OFF]: direct resonance only (0 bounces, no bounce-formed words)`,
        ];

    const bouncedIds = bounce
      ? rayData.rayWords.map((w) => w.toLowerCase()).filter((id) => this.gaussians.has(id)).slice(0, 4)
      : [];
    const activeIds = [...new Set([...chain.map((c) => c.id), ...bouncedIds])];

    const final = [
      `[DREAM / CONTROLLED HALLUCINATION T=${temperature.toFixed(2)}] seed="${seedText}" (${letters.length} letter ${letters.length === 1 ? "Gaussian" : "Gaussians"})`,
      `[per-letter formulas]:`,
      formulaPreview,
      `[resonance chain]: ${chainStr}`,
      ...bounceLines,
      `[thought stream]: ${dreamLine}`,
      `[drift]: total_energy=${totalEnergy.toFixed(3)}, centroid=(${centroid.join(", ")}), spread=${spread}, sdf=${shape}`,
    ].join("\n");

    return {
      verdict: "DREAM",
      path: spontaneous ? "gaussian:alive_pulse" : "gaussian:resonate",
      final,
      bounce,
      letters,
      chain,
      arcs,
      rays: rayData.rays,
      rayWords: rayData.rayWords,
      bounceChains: rayData.bounceChains,
      bounceSentence: rayData.bounceSentence,
      coinedWords: rayData.coinedWords,
      activeIds,
      neighbors: chain.slice(0, 3).map((c) => ({ id: c.id, label: c.label, d2: 0, overlap: Number(c.energy.toFixed(3)) })),
      overlays: [],
      shape,
      energy: Number(totalEnergy.toFixed(3)),
      temperature,
      ms: Number((performance.now() - t0).toFixed(3)),
      votes: "form+ conf~ dream* (resonance)",
    };
  }

  answer(prompt) {
    this.turn++;
    const t0 = performance.now();
    const raw = String(prompt || "").trim();
    if (!raw) {
      return { final: "[EMPTY]", verdict: "REJECT", path: "gate", activeIds: [], neighbors: [], overlays: [], shape: "torus", ms: 0, votes: "form- conf- rules-" };
    }

    // 1. Explicit SDF shape command
    const low = raw.toLowerCase();

    // 0. Friendly greeting -> instant 3DGS projection
    if (/^(?:hey|hi|hello|salut|buna|yo|sup)[!.\s]*$/i.test(raw)) {
      const enc = this.encodeTextToGaussian(raw);
      const nbText = enc.neighbors.length
        ? `\n[3DGS Mahalanobis nearest]: ${enc.neighbors.map((n) => `${n.label} (d2=${n.d2}, overlap=${n.overlap})`).join(", ")}`
        : "";
      return {
        final: `Hello! Ask a vec3/3DGS formula (e.g. G(x) or dot product), a concept, or send any phrase to project it into 3D Gaussian space.\n[3DGS projection]: mu=(${enc.mu.join(", ")}), scale=(${enc.scale.join(", ")}), alpha=${enc.opacity}, hash40=${enc.hash40}${nbText}`,
        verdict: "ACCEPT",
        path: "gaussian:greeting",
        activeIds: enc.neighbors.map((n) => n.id),
        neighbors: enc.neighbors,
        overlays: [{ kind: "vector", label: raw, mu: enc.mu, dir: vNorm(enc.mu), len: Number(Math.max(0.4, vLen(enc.mu)).toFixed(3)), color: [74, 222, 128] }],
        shape: "sphere",
        ms: Number((performance.now() - t0).toFixed(3)),
        votes: "form+ conf+ rules+ (3+/0-)",
      };
    }

    // 0b. Explicit text -> 3D Gaussian command
    const encCmd = raw.match(/^(?:to\s+gaussian|encode|project|embed)\s*[:\-]?\s*(.+)$/i);
    if (encCmd) {
      const payload = encCmd[1].trim();
      const enc = this.encodeTextToGaussian(payload);
      const nbText = enc.neighbors.length
        ? `\n[3DGS Mahalanobis nearest]: ${enc.neighbors.map((n) => `${n.label} (d2=${n.d2}, overlap=${n.overlap})`).join(", ")}`
        : "";
      return {
        final: `[text_to_3dgs] "${payload}" -> mu=(${enc.mu.join(", ")}), scale=(${enc.scale.join(", ")}), alpha=${enc.opacity}, hash40=${enc.hash40}\n[svd_matched]: ${enc.matched.join(", ") || "(none)"} | [hash40_projected]: ${enc.unmapped.join(", ") || "(none)"}${nbText}`,
        verdict: "LOOKUP",
        path: "gaussian:text_to_3dgs",
        activeIds: enc.neighbors.map((n) => n.id),
        neighbors: enc.neighbors,
        overlays: [{ kind: "vector", label: payload.slice(0, 18), mu: enc.mu, dir: vNorm(enc.mu), len: Number(Math.max(0.4, vLen(enc.mu)).toFixed(3)), color: [56, 189, 248] }],
        shape: "sphere",
        ms: Number((performance.now() - t0).toFixed(3)),
        votes: "form+ conf+ rules+ (3+/0-)",
      };
    }
    for (const sh of ["sphere", "box", "cube", "torus", "cone", "capsule"]) {
      if (new RegExp(`\\b(?:show|draw|render)\\s+(?:a\\s+|the\\s+)?${sh}\\b`, "i").test(low)) {
        const sdfShape = sh === "cube" ? "box" : sh;
        return {
          final: `[sdf] Rendering analytical ${sdfShape} primitive with smooth-min blending.`,
          verdict: "LOOKUP",
          path: "gaussian:sdf",
          activeIds: ["sdf"],
          neighbors: this.nearestByMahalanobis([0.85, 0.45, -0.25], 3, "sdf"),
          overlays: [{ kind: "primitive", label: sdfShape, mu: [0, 0, 0], color: [56, 189, 248] }],
          shape: sdfShape,
          ms: Number((performance.now() - t0).toFixed(3)),
          votes: "form+ conf+ rules+ (3+/0-)",
        };
      }
    }

    // 2. Tier 0 3D vector & geometry math
    const vm = this.solveVecMath(raw);
    if (vm) {
      return {
        ...vm,
        activeIds: ["sdf", "ai-gaussian"],
        neighbors: this.nearestByMahalanobis([0, 0, 0], 3),
        ms: Number((performance.now() - t0).toFixed(3)),
        votes: "form+ conf+ rules+ (3+/0-)",
      };
    }

    // 3. Tier 0 unit-aware mathctx
    const mm = this.solveMathUnits(raw);
    if (mm) {
      return {
        ...mm,
        activeIds: ["hashlex"],
        neighbors: [],
        overlays: [],
        ms: Number((performance.now() - t0).toFixed(3)),
        votes: mm.verdict === "REJECT" ? "form+ conf+ rules- (2+/1-)" : "form+ conf+ rules+ (3+/0-)",
      };
    }

    // 4. Semantic Gaussian concept retrieval + Mahalanobis neighborhood + max_links=5
    const hit = this._findConcept(raw);
    if (hit && hit.g) {
      const g = hit.g;
      g.hits++;
      const neighbors = this.nearestByMahalanobis(g.mu, 3, g.id);
      const linkNames = g.links.slice(0, MAX_LINKS).map((l) => `${l.target}(${l.rel})`);
      const nbText = neighbors.length
        ? `\n[3DGS Mahalanobis nearest]: ${neighbors.map((n) => `${n.label} (d2=${n.d2}, overlap=${n.overlap})`).join(", ")}`
        : "";
      const lnText = linkNames.length ? `\n[links ${linkNames.length}/5]: ${linkNames.join(", ")}` : "";
      const verdict = g.opacity >= 0.5 ? "ACCEPT" : "REVISE";
      return {
        final: `${g.label} ${g.text}${nbText}${lnText}`,
        verdict,
        path: `gaussian:${hit.via}`,
        activeIds: [g.id, ...neighbors.map((n) => n.id)],
        neighbors,
        overlays: [],
        shape: "sphere",
        ms: Number((performance.now() - t0).toFixed(3)),
        votes: verdict === "ACCEPT" ? "form+ conf+ rules+ (3+/0-)" : "form+ conf~ rules~ (1+/0-)",
      };
    }

    // 5. Project query into 3D Gaussian space; non-question text returns text_to_3dgs, unanchored questions stay honest ABSTAIN
    const enc = this.encodeTextToGaussian(raw);
    const isFactualQuestion = raw.includes("?") || /^(?:what|who|why|when|where|how|is|are|can|do|does|did|will|should|explain|define|prove|ce|cine|cand|unde|cum)\b/i.test(low);
    const overlay = { kind: "vector", label: raw.slice(0, 18), mu: enc.mu, dir: vNorm(enc.mu), len: Number(Math.max(0.4, vLen(enc.mu)).toFixed(3)), color: isFactualQuestion ? [251, 191, 36] : [56, 189, 248] };
    const nbText = enc.neighbors.length
      ? `\n[3DGS Mahalanobis nearest]: ${enc.neighbors.map((n) => `${n.label} (d2=${n.d2}, overlap=${n.overlap})`).join(", ")}`
      : "";

    if (!isFactualQuestion) {
      const hasSvd = enc.matched.length > 0;
      return {
        final: `[text_to_3dgs] "${raw}" -> mu=(${enc.mu.join(", ")}), scale=(${enc.scale.join(", ")}), alpha=${enc.opacity}, hash40=${enc.hash40}\n[svd_matched]: ${enc.matched.join(", ") || "(none)"} | [hash40_projected]: ${enc.unmapped.join(", ") || "(none)"}${nbText}`,
        verdict: hasSvd ? "ACCEPT" : "REVISE",
        path: "gaussian:text_to_3dgs",
        activeIds: enc.neighbors.map((n) => n.id),
        neighbors: enc.neighbors,
        overlays: [overlay],
        shape: "sphere",
        ms: Number((performance.now() - t0).toFixed(3)),
        votes: hasSvd ? "form+ conf+ rules+ (3+/0-)" : "form+ conf~ rules~ (1+/0-)",
      };
    }

    const qNear = enc.neighbors.map((n) => `${n.label} (d2=${n.d2})`).join(", ") || "(none)";
    return {
      final: `[NO_GAUSSIAN / ABSTAIN] No high-opacity Gaussian covers this query. Use 'Learn / Densify' to add a concept in quarantine.\n[3DGS query projection]: mu=(${enc.mu.join(", ")}), scale=(${enc.scale.join(", ")}), nearest=${qNear}`,
      verdict: "ABSTAIN",
      path: "gaussian:abstain",
      activeIds: enc.neighbors.map((n) => n.id),
      neighbors: enc.neighbors,
      overlays: [overlay],
      shape: "torus",
      ms: Number((performance.now() - t0).toFixed(3)),
      votes: "form+ conf- rules~ (1+/1-)",
    };
  }
}
