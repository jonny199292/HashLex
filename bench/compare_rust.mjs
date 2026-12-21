// Compara ieșirile JS vs Rust pe tests/cases/math.json. Rulare: node bench/compare_rust.mjs
import { readFileSync } from "node:fs";
import { execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import path from "node:path";
import { evaluate } from "../src/mathctx.js";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const cases = path.join(root, "tests", "cases", "math.json");
execFileSync("cargo", ["build", "--release", "-q"], { cwd: path.join(root, "rust"), stdio: "inherit" });
const exe = path.join(root, "rust", "target", "release", "aimodel.exe");
const rust = execFileSync(exe, ["dump", cases], { encoding: "utf8" }).trim().split(/\r?\n/);
const d = (x) => (x === undefined || x === null ? "-" : String(x));
const js = JSON.parse(readFileSync(cases, "utf8")).map((c) => {
  const r = evaluate(c.expr, c.ctx);
  return [c.expr, r.status, r.status === "OK" ? d(r.value) : "-", d(r.unit), d(r.label), r.status === "OK" ? "-" : d(r.reason)].join("\t");
});
let diff = 0;
js.forEach((l, i) => { if (l !== rust[i]) { diff++; console.log("DIFF\n  js  : " + l + "\n  rust: " + rust[i]); } });
if (rust.length !== js.length) { diff++; console.log(`numar linii: js ${js.length}, rust ${rust.length}`); }
console.log(`${js.length} cazuri, ${diff} diferente JS vs Rust`);

// viteza JS, aceleasi operatii ca in `aimodel bench`
const { buildTable } = await import("../src/mathctx.js");
const t = buildTable(); const key = ["NUM", "+", "NUM"];
let t0 = performance.now(); const n = 1_000_000; for (let i = 0; i < n; i++) t.lookup(key, "generic");
console.log(`js lookup NUM + NUM: ${((performance.now() - t0) * 1e6 / n).toFixed(0)} ns/op (${n} ops)`);
t0 = performance.now(); const m = 200_000; for (let i = 0; i < m; i++) evaluate("2 + 3 * 4");
console.log(`js evaluate "2 + 3 * 4": ${((performance.now() - t0) * 1e6 / m).toFixed(0)} ns/op (${m} ops)`);
console.log(execFileSync(exe, ["bench"], { encoding: "utf8" }).trim());
process.exit(diff ? 1 : 0);
