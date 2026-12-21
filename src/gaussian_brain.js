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
  vCross,
  vDot,
  vLen,
  vNorm,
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
