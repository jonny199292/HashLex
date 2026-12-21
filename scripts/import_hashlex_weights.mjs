// Builds G:\ai-gaussian\weights\gaussians.json from real LFM3 3D SVD coordinates
// plus HashLex definitions (defs_en.json) and project concepts.

import fs from "node:fs";
import path from "node:path";

const CORPUS_DIR = "G:\\ai-model-test\\corpus";
const COORDS_PATH = "G:\\ai-gaussian\\weights\\lfm3_3d_coords.json";
const OUT_PATH = "G:\\ai-gaussian\\weights\\gaussians.json";

const MAX_LINKS = 5;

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

function hashFloat(str, salt = 0) {
  const hex = hash40Hex(`${str}#${salt}`);
  const val = parseInt(hex.slice(0, 8), 16) / 0xffffffff;
  return val;
}

function fallbackMu(word) {
  return [
    Number(((hashFloat(word, 1) * 2 - 1) * 2.0).toFixed(3)),
    Number(((hashFloat(word, 2) * 2 - 1) * 2.0).toFixed(3)),
    Number(((hashFloat(word, 3) * 2 - 1) * 2.0).toFixed(3)),
  ];
}

function randomQuat(word) {
  const a = hashFloat(word, 11) * Math.PI * 2;
  const b = (hashFloat(word, 12) * 2 - 1) * 0.6;
  const qw = Math.cos(a * 0.5) * Math.cos(b * 0.5);
  const qx = Math.sin(b * 0.5);
  const qy = Math.sin(a * 0.5) * Math.cos(b * 0.5);
  const qz = 0.1 * Math.sin(a);
  const n = Math.hypot(qw, qx, qy, qz) || 1;
  return [qw / n, qx / n, qy / n, qz / n].map((v) => Number(v.toFixed(4)));
}

const CAT_COLORS = {
  project: [56, 189, 248],     // cyan
  tech: [74, 222, 128],        // green
  science: [129, 140, 248],    // indigo
  concept: [45, 212, 191],     // teal
  vocab: [148, 163, 184],      // slate
};

function pickCategory(word) {
  if (["ai-gaussian", "lfm3-1.7b-hashlex", "gaussian-splatting", "sdf", "hashlex"].includes(word)) return "project";
  if (["cpu", "ram", "gpu", "ssd", "hdd", "bios", "cache", "rom", "os", "bus", "psu", "lan", "computer", "internet", "code"].includes(word)) return "tech";
  if (["water", "air", "fire", "sun", "moon", "earth", "vector", "matrix", "shader", "ray"].includes(word)) return "science";
  return "concept";
}

function main() {
  let coordsMap = {};
  let coordSource = "hash_fallback";
  if (fs.existsSync(COORDS_PATH)) {
    const raw = JSON.parse(fs.readFileSync(COORDS_PATH, "utf-8"));
    coordsMap = raw.coords || {};
    coordSource = raw.source || "lfm3_svd";
  }

  const defs = JSON.parse(fs.readFileSync(path.join(CORPUS_DIR, "defs_en.json"), "utf-8"));
  const baseWords = JSON.parse(fs.readFileSync(path.join(CORPUS_DIR, "base_en.json"), "utf-8"));

  const byId = new Map();

  function addGaussian({ id, label, category, text, mu, scale, opacity, trust, links = [] }) {
    const key = id.toLowerCase();
    const pos = mu || coordsMap[key] || fallbackMu(key);
    const cat = category || pickCategory(key);
    byId.set(key, {
      id: key,
      label: label || key,
      category: cat,
      text: text || "",
      mu: pos.map((v) => Number(v.toFixed(4))),
      scale: (scale || [0.34, 0.24, 0.20]).map((v) => Number(v.toFixed(4))),
      quat: randomQuat(key),
      color: CAT_COLORS[cat] || CAT_COLORS.concept,
      opacity: opacity ?? 0.92,
      trust: trust || "verified",
      hash40: hash40Hex(key),
      links: links.slice(0, MAX_LINKS),
    });
  }

  // 1. Project anchor Gaussians
  addGaussian({
    id: "ai-gaussian",
    label: "AI-Gaussian",
    category: "project",
    text: "is a standalone JavaScript 3D Gaussian Splatting and SDF AI engine using Mahalanobis retrieval, vec3_math, and live densification/pruning.",
    mu: [0.0, 0.0, 0.0],
    scale: [0.46, 0.34, 0.28],
    opacity: 0.98,
    links: [
      { target: "gaussian-splatting", rel: "uses", weight: 0.98 },
      { target: "sdf", rel: "uses", weight: 0.96 },
      { target: "lfm3-1.7b-hashlex", rel: "seeded_from", weight: 0.95 },
      { target: "hashlex", rel: "uses", weight: 0.94 },
    ],
  });
  addGaussian({
    id: "gaussian-splatting",
    label: "3D Gaussian Splatting",
    category: "project",
    text: "represents a 3D scene as semi-transparent ellipsoids parameterized by position mu, scale, rotation quaternion, color, and opacity alpha (Kerbl et al., 2023).",
    mu: [-0.85, 0.55, 0.25],
    scale: [0.44, 0.24, 0.20],
    opacity: 0.96,
    links: [
      { target: "ai-gaussian", rel: "part_of", weight: 0.97 },
      { target: "sdf", rel: "related", weight: 0.92 },
      { target: "gpu", rel: "runs_on", weight: 0.90 },
    ],
  });
  addGaussian({
    id: "sdf",
    label: "SDF",
    category: "project",
    text: "is a Signed Distance Field that returns the exact distance to a 3D surface (negative inside, zero on surface, positive outside) and composes smoothly with smin.",
    mu: [0.85, 0.45, -0.25],
    scale: [0.40, 0.30, 0.24],
    opacity: 0.96,
    links: [
      { target: "ai-gaussian", rel: "part_of", weight: 0.96 },
      { target: "gaussian-splatting", rel: "related", weight: 0.92 },
    ],
  });
  addGaussian({
    id: "lfm3-1.7b-hashlex",
    label: "LFM3-1.7B-HashLex",
    category: "project",
    text: "is the 22-layer adapted copy of LiquidAI/LFM3-1.7B (pruned original layers 18 and 20) running on an AMD Radeon RX 9070 XT GPU.",
    mu: [0.15, -0.85, 0.65],
    scale: [0.42, 0.28, 0.22],
    opacity: 0.97,
    links: [
      { target: "hashlex", rel: "uses", weight: 0.97 },
      { target: "gpu", rel: "runs_on", weight: 0.98 },
      { target: "ai-gaussian", rel: "seeds", weight: 0.95 },
    ],
  });

  // 2. HashLex definitions (all real LFM3 3D coords where available)
  for (const entry of defs) {
    const ctx = entry.ctx || "";
    if (!ctx.startsWith("definition:")) continue;
    const subj = ctx.slice("definition:".length).trim().toLowerCase();
    if (!subj || byId.has(subj)) continue;
    const txt = String(entry.text || "").replace(" .", ".").trim();
    const label = subj === "hashlex" ? "HashLex" : subj.length <= 3 ? subj.toUpperCase() : subj[0].toUpperCase() + subj.slice(1);
    const cat = pickCategory(subj);
    const defLinks = [];
    for (const other of ["cpu", "ram", "gpu", "ssd", "computer", "internet", "code", "water", "earth", "sun", "moon", "hashlex"]) {
      if (other !== subj && new RegExp(`\\b${other}\\b`, "i").test(txt)) {
        defLinks.push({ target: other, rel: "mentions", weight: 0.85 });
      }
      if (defLinks.length >= MAX_LINKS) break;
    }
    addGaussian({
      id: subj,
      label,
      category: cat,
      text: txt,
      scale: cat === "tech" ? [0.34, 0.22, 0.18] : [0.30, 0.22, 0.18],
      opacity: 0.90,
      links: defLinks,
    });
  }

  // 3. Ambient vocabulary Gaussians from base_en.json (real LFM3 embedding neighborhood)
  let vocabAdded = 0;
  for (const w of baseWords) {
    const wl = String(w).trim().toLowerCase();
    if (!wl || byId.has(wl) || !coordsMap[wl]) continue;
    addGaussian({
      id: wl,
      label: wl,
      category: "vocab",
      text: "",
      scale: [0.16, 0.12, 0.11],
      opacity: 0.42,
      trust: "verified",
    });
    vocabAdded++;
    if (vocabAdded >= 95) break;
  }

  const out = {
    version: "0.1.0",
    coord_source: coordSource,
    max_links: MAX_LINKS,
    count: byId.size,
    gaussians: [...byId.values()],
  };
  fs.mkdirSync(path.dirname(OUT_PATH), { recursive: true });
  fs.writeFileSync(OUT_PATH, JSON.stringify(out, null, 2) + "\n", "utf-8");
  console.log(`Built ${OUT_PATH}: ${out.count} Gaussians (coords from ${coordSource})`);
}

main();
