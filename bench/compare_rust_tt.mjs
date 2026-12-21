// JS vs Rust pentru tabular.js si thinking.js. Rulare: node bench/compare_rust_tt.mjs
import { execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import path from "node:path";
import { TabularLM, DEMO_CORPUS } from "../src/tabular.js";
import { think } from "../src/thinking.js";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
execFileSync("cargo", ["build", "--release", "-q"], { cwd: path.join(root, "rust"), stdio: "ignore" });
const rust = execFileSync(path.join(root, "rust", "target", "release", "aimodel.exe"), ["tt"], { encoding: "utf8" }).trim().split(/\r?\n/);

const js = []; const L = (...a) => js.push(a.join("\t"));
const d = new TabularLM().train(DEMO_CORPUS);
for (const p of ["he", "hell", "hello w", "wor"]) {
  const g = d.generate(p); L(`gen ${p}`, g.text, g.stop);
  for (const s of g.steps) L(`gen ${p}`, s.symbol, s.score.toFixed(9), s.pos, s.variant);
}
const ids = [...("he")].map((c) => d._enc(c));
for (const T of [0.05, 0.15, 1.2]) L(`probs T=${T}`, d.probs(ids, 2, T).slice(0, 5).map((p) => `${p.symbol}:${p.prob.toFixed(9)}`).join(","));
for (const [T, seed] of [[0.5, 7], [0.01, 3], [1.2, 1], [1.2, 2], [1.2, 3], [1.2, 4], [1.2, 5]]) L(`sample T=${T} seed=${seed}`, d.sample("he", { T, seed }).text);

const lm = (l) => new TabularLM().train(l), rep = (s, n) => Array(n).fill(s);
const expr = [...rep("12 lei + 30 MB", 5), "12 lei + 30 lei", "12 lei + 30 lei", "5 h + 30 min"];
const NC = [{ type: "no_cycle", maxRepeat: 2, maxPeriod: 4 }], MATH = { type: "math_expr" };
const cases = [
  ["ciclu", lm(["ha ha ha ha ha ha"]), "ha", NC, {}],
  ["backtrack", lm([...rep("xyz", 3), "xw"]), "x", [{ type: "forbid", chars: "z" }], { T: 0.5 }],
  ["retry T", lm([...rep("xyz", 9), "xw"]), "x", [{ type: "forbid", chars: "z" }], {}],
  ["imposibil", lm(["ha ha ha ha ha ha"]), "ha", [{ type: "forbid", chars: " " }, { type: "min_len", n: 5 }], {}],
  ["buget", lm(["ha ha ha ha ha ha"]), "ha", [{ type: "max_run", n: 5 }], { maxExpansions: 3 }],
  ["min_len", lm(["ab", "abcd"]), "a", [{ type: "min_len", n: 4 }], {}],
  ["math unitati", lm(expr), "12 lei + 30 ", [MATH, { type: "no_cycle", maxRepeat: 1, maxPeriod: 10 }], {}],
  ["math /0", lm([...rep("5 / 0", 9), "5 / 2"]), "5 / ", [MATH], {}],
  ["math partial", lm(expr), "5 h + 30 ", [MATH], {}],
  ["math fail", lm(rep("2 lei + 3 MB", 3)), "2 lei + 3 ", [MATH], {}],
  ["max_word_len", lm(["abcdefgh"]), "a", [{ type: "max_word_len", n: 4 }], {}],
];
for (const [name, m, prefix, rules, opts] of cases) {
  const r = think(m, prefix, { rules, ...opts });
  L(`think ${name}`, r.status, r.text, (r.T ?? 0).toFixed(4), r.expansions, r.trace.length);
  for (const e of r.trace) {
    const f = e.action === "propose" ? `propose|${e.depth}|${e.T.toFixed(4)}|${e.tried.map((c) => `${c.symbol}:${c.prob.toFixed(4)}:${c.verdict}:${c.rule ?? ""}`).join(",")}`
      : e.action === "retry" ? `retry||${e.T.toFixed(4)}` : e.action === "backtrack" ? `backtrack|${e.depth}|${e.from}` : `${e.action}|${e.depth}|`;
    L(`think ${name}`, f);
  }
}
let diff = 0;
for (let i = 0; i < Math.max(js.length, rust.length); i++) if (js[i] !== rust[i]) { if (diff++ < 4) console.log(`DIFF #${i}\n  js  : ${js[i]}\n  rust: ${rust[i]}`); }
console.log(`${js.length} linii, ${diff} diferente JS vs Rust`);
process.exit(diff ? 1 : 0);
