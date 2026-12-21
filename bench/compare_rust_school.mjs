// JS vs Rust for morphology.js and curriculum.js. Run: node bench/compare_rust_school.mjs
import { execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import path from "node:path";
import { validateMorphology, scoreCandidate, voteCandidate, votesText } from "../src/morphology.js";
import { Curriculum, syllabify, STAGES } from "../src/curriculum.js";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
execFileSync("cargo", ["build", "--release", "-q"], { cwd: path.join(root, "rust"), stdio: "inherit" });
const rust = execFileSync(path.join(root, "rust", "target", "release", "aimodel.exe"), ["school"], { encoding: "utf8" }).trim().split(/\r?\n/);

const js = []; const L = (...a) => js.push(a.join("\t"));
const VALS = ["farmer", "strong", "xqzvj", "bcdfg", "kqzt", "aaab", "workable", "unworkable", "planter", "gardner", "strengths", "screech", "thrill", "a", "rhythm", "boooat", "queue", "ab1", "unrelated", "readings", "replay", "overdone"];
const SYLS = ["farmer", "planter", "window", "strong", "gardner", "winters", "instruction", "unhappiness", "a", "xqzvj", "rhythm", "beautiful", "extra", "monster", "athlete"];
const TOKS = ["farmer", "xqzvj", "gardner", "winters", "planter", "unworkable", "aa", "a", "strengthening", "thing", "zzzz", "boooat"];
const LEX = ["farmer", "planter", "window", "winter", "garden", "market", "mother", "number"], SENT = ["farmer window", "the winter garden", "market number mother"];
const res = (w) => ([...w].reduce((a, c) => a + c.charCodeAt(0), 0) % 10) / 10;
const ctxs = [{}, { words: new Set(["farm", "winter"]) }, { recent: ["farmer"] }, { quarantineShare: 0.3 }, { quarantineShare: 0.05, words: new Set(["gardener"]) }];
for (const t of VALS) { const m = validateMorphology(t); L("val", t, m.ok, m.score.toFixed(9), m.reason, m.shape, m.parts ? `${m.parts.prefix}|${m.parts.root}|${m.parts.suffix}` : "-"); }
for (const w of SYLS) L("syl", w, syllabify(w).join("-"));
for (const t of TOKS) for (let ci = 0; ci < ctxs.length; ci++) for (const trials of [0, 2]) {
  const r = scoreCandidate(t, ctxs[ci], { resonance: res }, { trials });
  L("sc", t, ci, trials, r.score.toFixed(3), r.decision, r.why, r.form_ok.toFixed(2), r.resonance.toFixed(3), r.ctx_fit, r.penalties.repeat, r.penalties.drift.toFixed(9), r.penalties.length);
}
const known = new Set(["farm", "winter", "garden", "window"]);
const vctx = [{ words: new Set(), known }, { words: new Set(["farmer", "farm"]), known }, { words: new Set(["xqzvj", "bcdfg"]), known }, { words: new Set(["zebra", "window", "apple"]), known }];
for (const t of TOKS) for (let ci = 0; ci < vctx.length; ci++) for (const trials of [0, 2]) {
  const r = voteCandidate(t, vctx[ci], { resonance: res }, { trials });
  L("vote", t, ci, trials, r.decision, r.why, r.yes, r.resonance.toFixed(3), r.neighbors === undefined ? "-" : r.neighbors, votesText(r.votes));
}
const counts = (c) => L("st", `${c.count("letters")}/${c.count("syllables")}/${c.count("words")}/${c.count("sentences")}`, STAGES.map((s) => c.open(s)).join(","), c.stage());
const teach = (c, st, it) => { const r = c.teach(st, it); L("t", st, it, r.ok, !!r.again, r.reason, (r.missing ?? []).join(",")); };
let c = new Curriculum({ letters: 26, syllables: 4, words: 2 });
for (const [s, i] of [["syllables", "far"], ["letters", "ab"], ["letters", "A"], ["letters", " b "], ["words", "farmer"], ["bogus", "x"]]) teach(c, s, i);
for (let i = 0; i < 40; i++) { const r = c.lesson(LEX, SENT, { letters: 5, syllables: 8, words: 8, sentences: 2 }); L("lesson", r.stage ?? "-", r.items.join(" ")); counts(c); if (!r.stage) break; }
for (const [s, i] of [["sentences", "farmer gardner xyz"], ["words", "xqzvj"], ["syllables", "str"], ["syllables", "strong"], ["words", "strong"], ["sentences", "just"], ["sentences", "farmer window"], ["sentences", "farmer window"]]) teach(c, s, i);
for (const s of STAGES) L("k", s, [...c.k[s]].join("|"));
const d = new Curriculum(); d.skip(LEX, SENT); counts(d);
const e = new Curriculum(); for (let i = 0; i < 30; i++) { const r = e.lesson(LEX, SENT, { letters: 5, syllables: 8, words: 8, sentences: 2 }); L("lesson2", r.stage ?? "-", r.items.join(" ")); if (!r.stage) break; }
counts(e);

let diff = 0;
for (let i = 0; i < Math.max(js.length, rust.length); i++) if (js[i] !== rust[i]) { if (diff++ < 6) console.log(`DIFF #${i}\n  js  : ${js[i]}\n  rust: ${rust[i]}`); }
console.log(`${js.length} lines, ${diff} differences JS vs Rust`);
process.exit(diff ? 1 : 0);
