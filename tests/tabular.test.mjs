import { readFileSync } from "node:fs";
import { test, assert } from "./harness.mjs";
import { TabularLM, DEMO_CORPUS, EOS } from "../src/tabular.js";

const lm = new TabularLM().train(DEMO_CORPUS);

test("tabular: ACCEPTARE - 'he', 'hell', 'wor' -> 'hello world' doar din tabele", () => {
  for (const p of ["he", "hell", "hello w", "wor"]) {
    const full = p === "wor" ? "world" : "hello world";
    assert.equal(lm.generate(p).text, full, p);
  }
  assert.equal(lm.generate("he").text, "hello world");
});

test("tabular: trace - fiecare pas are tabela, varianta, scorul; suma partilor = scorul", () => {
  const r = lm.generate("he");
  assert.equal(r.stop, "eos");
  for (const st of r.steps) {
    assert.ok(st.parts.length > 0 && st.variant >= 0 && st.variant < 5);
    assert.ok(Math.abs(st.parts.reduce((a, p) => a + p.contrib, 0) - st.score) < 1e-12);
    for (const p of st.parts) { assert.ok([1, 2, 3].includes(p.order)); assert.equal(typeof p.key, "number"); }
  }
});

test("tabular: nu exista hardcoding - sursa nu contine frazele", () => {
  const src = readFileSync(new URL("../src/tabular.js", import.meta.url), "utf8").replace(/DEMO_CORPUS = \[[\s\S]*?\];/, "");
  assert.ok(!/hello|world/i.test(src), "sursa modelului contine cuvinte din test");
});

test("tabular: aceeasi logica, alt corpus -> alt rezultat (nu exista raspuns fix)", () => {
  const b = new TabularLM().train([...Array(3).fill("hexagon"), "help"]);
  assert.equal(b.generate("he").text, "hexagon");
  assert.notEqual(b.generate("he").text, lm.generate("he").text);
});

test("tabular: model gol -> nu inventeaza nimic", () => {
  const e = new TabularLM(); e.sym2id.set("h", 2); e.id2sym.push("h"); e.B = 3;
  const r = e.generate("h");
  assert.equal(r.text, "h"); assert.equal(r.stop, "no_context");
});

test("tabular: simbol necunoscut = eroare, nu ghicire", () => {
  assert.throws(() => lm.generate("zz"), /simbol necunoscut/);
});

test("tabular: structura - ferestre <= 3, chei intregi, 5 variante per simbol", () => {
  assert.deepEqual(lm.orders, [1, 2, 3]);
  lm.tables.forEach((tb) => { for (const [key, row] of tb) { assert.ok(Number.isInteger(key)); assert.equal(row.tot.length, 5);
    for (const a of row.syms.values()) assert.equal(a.length, 5); } });
  assert.ok(lm.tables.every((tb, t) => [...tb.keys()].every((k) => k < lm.B ** lm.orders[t])));
});

test("tabular: variantele conteaza - cuvintele mapeaza pe sloturi diferite dupa pozitie", () => {
  const used = new Set();
  for (const row of lm.tables[0].values()) row.tot.forEach((x, v) => x && used.add(v));
  assert.equal(used.size, 5);
});

test("tabular: ablatie - doar ordinul 1 nu produce 'hello world'", () => {
  const o1 = new TabularLM({ orders: [1] }).train(DEMO_CORPUS);
  assert.notEqual(o1.generate("he").text, "hello world");
});

test("tabular: tie-break determinist (id mai mic) si determinism", () => {
  const t = new TabularLM().train(["xa", "xb"]);
  assert.equal(t.generate("x").text, "xa");
  assert.deepEqual(lm.generate("he"), lm.generate("he"));
  const rev = new TabularLM().train([...DEMO_CORPUS].reverse());
  assert.equal(rev.generate("he").text, "hello world"); // independent de ordinea corpusului
});

const enc = (m, t) => [...t].map((c) => m._enc(c));
test("tabular: procente - suma = 1, ordonate, argmax = alegerea greedy", () => {
  const ids = enc(lm, "he");
  for (const T of [0.05, 0.15, 0.5, 1.2]) {
    const ps = lm.probs(ids, 2, T);
    assert.ok(Math.abs(ps.reduce((a, p) => a + p.prob, 0) - 1) < 1e-12);
    assert.equal(ps[0].symbol, "l");
    for (let i = 1; i < ps.length; i++) assert.ok(ps[i - 1].prob >= ps[i].prob);
  }
});

test("tabular: temperatura - T mic = favoritul domina, T mare = mai multe alternative", () => {
  const ids = enc(lm, "he");
  const lo = lm.probs(ids, 2, 0.05)[0].prob, mid = lm.probs(ids, 2, 0.15)[0].prob, hi = lm.probs(ids, 2, 1.2)[0].prob;
  assert.ok(lo > mid && mid > hi, `${lo} ${mid} ${hi}`);
  assert.ok(hi < 0.9);
});

test("tabular: esantionare reproductibila cu seed; T mic = greedy; T mare produce variatie", () => {
  assert.deepEqual(lm.sample("he", { T: 0.5, seed: 7 }), lm.sample("he", { T: 0.5, seed: 7 }));
  assert.equal(lm.sample("he", { T: 0.01, seed: 3 }).text, "hello world");
  const outs = new Set(); for (let s = 1; s <= 40; s++) outs.add(lm.sample("he", { T: 1.2, seed: s }).text);
  assert.ok(outs.size > 1, "T mare ar trebui sa varieze");
});
