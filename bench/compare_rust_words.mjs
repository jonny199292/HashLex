// JS vs Rust pe modelul pe cuvinte (cu si fara atentie moale). Rulare: node bench/compare_rust_words.mjs
import { readFileSync, writeFileSync, mkdtempSync } from "node:fs";
import { execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import { tmpdir } from "node:os";
import path from "node:path";
import { WordLM } from "../src/word_tabular.js";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
execFileSync("cargo", ["build", "--release", "-q"], { cwd: path.join(root, "rust"), stdio: "ignore" });
const exe = path.join(root, "rust", "target", "release", "aimodel.exe");
const defs = path.join(root, "corpus", "defs.json");
const dead = path.join(mkdtempSync(path.join(tmpdir(), "wm-")), "dead.json");
writeFileSync(dead, JSON.stringify([{ ctx: "c:a", text: "x x ." }, { ctx: "c:b", text: "x y ." }]));

let diff = 0;
for (const [name, file, prefix, mode] of [["defs/off", defs, "este", "off"], ["defs/0.1", defs, "este", "0.1"], ["dead/off", dead, "x", "off"], ["dead/0.1", dead, "x", "0.1"], ["dead/0 (dur)", dead, "x", "0"]]) {
  const items = JSON.parse(readFileSync(file, "utf8")), m = new WordLM({ soft: mode === "off" ? null : Number(mode) }).train(items);
  const js = [];
  for (const c of [...new Set(items.map((x) => x.ctx))]) {
    const g = m.generate(prefix, c); js.push(`${c}\t${g.text}\t${g.stop}`);
    for (const s of g.steps) js.push(`${c}\t${s.word}\t${s.score.toFixed(9)}\t${s.a}\t${s.ordersMatched}\t${s.maxLevel}`);
  }
  const rs = execFileSync(exe, ["words", file, prefix, mode], { encoding: "utf8" }).trim().split(/\r?\n/);
  let d = 0; for (let i = 0; i < Math.max(js.length, rs.length); i++) if (js[i] !== rs[i]) { if (d++ < 3) console.log(`DIFF ${name} #${i}\n  js  : ${js[i]}\n  rust: ${rs[i]}`); }
  console.log(`${name}: ${js.length} linii, ${d} diferente`); diff += d;
}
process.exit(diff ? 1 : 0);
