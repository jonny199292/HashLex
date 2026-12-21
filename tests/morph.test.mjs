import { readFileSync } from "node:fs";
import { test, assert } from "./harness.mjs";
import { MorphLM } from "../src/morph.js";

const SUF = ["abil", "ator", "are"];
const TRAIN = ["lucr", "manc", "cant", "plimb", "dorm"], NEW = ["cumb", "corm", "cit", "ofer"];
// PROFESORUL (in afara modelului): "abil" nu merge la radacini care se termina in b sau m; restul sufixelor merg peste tot.
const valid = (root, suf) => !(suf === "abil" && "bm".includes(root.at(-1)));
const mass = (m, roots) => roots.reduce((a, r) => a + m.probs(r).reduce((s, p, i) => s + (valid(r, m.suffixes[i]) ? p : 0), 0), 0) / roots.length;
const prng = (seed) => { let s = seed >>> 0; return () => { s = (s + 0x6d2b79f5) >>> 0; let t = s; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; };

function session(seed = 5, steps = 20) {
  const m = new MorphLM({ suffixes: SUF }), rnd = prng(seed), curve = [{ step: 0, train: mass(m, TRAIN), neu: mass(m, NEW) }];
  for (let i = 0; i < steps; i++) {
    const root = TRAIN[i % TRAIN.length], p = m.propose(root, rnd);
    if (valid(root, p.suffix)) m.feedback(root, p.suffix, "accept");
    else { m.feedback(root, p.suffix, "reject"); if (i % 4 === 3) m.feedback(root, p.suffix, "fix", SUF.find((s) => valid(root, s))); }
    curve.push({ step: i + 1, train: mass(m, TRAIN), neu: mass(m, NEW) });
  }
  return { m, curve };
}

test("morfologie: fara antrenament toate sufixele sunt la fel de probabile", () => {
  const m = new MorphLM({ suffixes: SUF });
  assert.deepEqual(m.probs("lucr").map((p) => +p.toFixed(6)), [0.333333, 0.333333, 0.333333]);
});

test("morfologie: retentie - masa valida pe radacinile invatate nu scade intre pasul 3 si 20", () => {
  const { curve } = session();
  assert.ok(curve[20].train >= curve[3].train - 1e-9, `${curve[3].train} -> ${curve[20].train}`);
  assert.ok(curve[20].train > curve[0].train + 0.02);
  for (let i = 1; i <= 20; i++) assert.ok(curve[i].train >= curve[i - 1].train - 0.01, `pasul ${i} uita: ${curve[i - 1].train} -> ${curve[i].train}`);
});

test("morfologie: transfer - la radacini noi masa valida creste fata de inceput", () => {
  const { curve } = session();
  assert.ok(curve[20].neu > curve[0].neu + 0.02, `${curve[0].neu} -> ${curve[20].neu}`);
});

test("morfologie: reject loveste doar ramura vinovata (alta litera finala ramane neatinsa)", () => {
  const m = new MorphLM({ suffixes: SUF });
  const before = m.probs("lucr"), pb = m.probs("plimb")[0];
  m.feedback("plimb", "abil", "reject");
  assert.ok(m.probs("plimb")[0] < pb);
  assert.deepEqual(m.probs("lucr"), before);
  assert.ok(m.probs("cumb")[0] < pb, "radacina noua cu aceeasi litera finala mosteneste penalizarea");
});

test("morfologie: fix creste sufixul corect; accept il intareste; trace cu actualizari", () => {
  const m = new MorphLM({ suffixes: SUF });
  const a = m.probs("dorm")[2]; m.feedback("dorm", "abil", "fix", "are");
  assert.ok(m.probs("dorm")[2] > a);
  const b = m.probs("dorm")[1]; m.feedback("dorm", "ator", "accept");
  assert.ok(m.probs("dorm")[1] > b);
  assert.ok(m.log.at(-1).updates.every((u) => ["feat", "root"].includes(u.table) && typeof u.delta === "number"));
});

test("morfologie: determinist cu seed; modelul nu contine radacinile sau regula profesorului", () => {
  assert.deepEqual(session(5).curve, session(5).curve);
  const src = readFileSync(new URL("../src/morph.js", import.meta.url), "utf8");
  assert.ok(!/lucr|plimb|dorm|manc|cant|"abil"/.test(src));
  assert.throws(() => new MorphLM({ suffixes: SUF }).feedback("lucr", "xyz", "accept"), /sufix necunoscut/);
});

test("morfologie: export/import de stare pastreaza probabilitatile (localStorage in demo)", () => {
  const { m } = session(); const m2 = new MorphLM({ suffixes: SUF }); m2.importState(JSON.parse(JSON.stringify(m.exportState())));
  for (const r of [...TRAIN, ...NEW]) assert.deepEqual(m2.probs(r), m.probs(r));
  assert.throws(() => new MorphLM({ suffixes: ["a"] }).importState(m.exportState()), /sufixe diferite/);
});
