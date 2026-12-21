import { test, assert } from "./harness.mjs";
import { LogicalTable, STATUS, runChain, hashKey } from "../src/core.js";

function mk(opts) {
  const t = new LogicalTable(opts);
  t.train(["NUM", "+", "NUM"], () => "add", { name: "add" });
  t.train(["NUM", "*", "NUM"], () => "mul", { name: "mul" });
  return t;
}

test("core: determinism 1000x (cheie, nivel, regula)", () => {
  const t = mk();
  const first = JSON.stringify(t.lookup(["NUM", "+", "NUM"]).trace);
  for (let i = 0; i < 1000; i++) {
    const r = t.lookup(["NUM", "+", "NUM"]);
    assert.equal(JSON.stringify(r.trace), first);
    assert.equal(r.level, 3);
    assert.equal(r.mask, "111");
  }
  assert.equal(hashKey("abc"), hashKey("abc"));
});

test("core: fallback 111 -> 11 -> 1 (regula pe nivel scurt)", () => {
  const t = new LogicalTable();
  t.train(["NUM", "+"], () => "partial", { name: "p" });
  const r = t.lookup(["NUM", "+", "NUM"]);
  assert.equal(r.status, STATUS.OK);
  assert.equal(r.level, 2);
  assert.equal(r.fellBack, true);
});

test("core: fara regula -> NO_RULE, nu ghicire", () => {
  const t = mk();
  assert.equal(t.lookup(["FOO", "BAR"]).status, STATUS.NO_RULE);
});

test("core: conflict -> prioritate decide, egal = AMBIGUOUS", () => {
  const t = new LogicalTable();
  t.train(["A", "B"], () => 1, { name: "r1", priority: 1 });
  t.train(["A", "B"], () => 2, { name: "r2", priority: 5 });
  assert.equal(t.lookup(["A", "B"]).rule.name, "r2");
  t.train(["A", "B"], () => 3, { name: "r3", priority: 5 });
  const r = t.lookup(["A", "B"]);
  assert.equal(r.status, STATUS.AMBIGUOUS);
  assert.deepEqual(r.candidates.sort(), ["r2", "r3"]);
});

test("core: coliziune fortata (hash 4 biti) e detectata si nu amesteca regulile", () => {
  const t = new LogicalTable({ hashBits: 4 });
  for (let i = 0; i < 200; i++) t.train(["tok" + i], () => i, { name: "r" + i });
  assert.ok(t.stats.collisions > 0, "trebuia sa apara coliziuni");
  for (let i = 0; i < 200; i++) {
    const r = t.lookup(["tok" + i]);
    assert.equal(r.rule.name, "r" + i); // interning exact: fara amestec
  }
  assert.equal(t.lookup(["tokX"]).status, STATUS.NO_RULE);
});

test("core: flux rezidual - tabela necunoscuta e no-op", () => {
  const stages = [
    { name: "grosier", apply: (s) => ({ delta: 10, confidence: 0.9 }) },
    { name: "necunoscut", apply: () => null },
    { name: "exceptii", apply: (s) => ({ delta: -2, confidence: 0.9 }) },
  ];
  const r = runChain(0, stages);
  assert.equal(r.status, "OK");
  assert.equal(r.state.value, 8);
  assert.equal(r.log[1].matched, false);
  assert.ok(Math.abs(r.state.confidence - 0.81) < 1e-9);
});

test("core: buget de eroare - increderea scade sub prag -> LOW_CONFIDENCE", () => {
  const st = (n) => ({ name: n, apply: () => ({ delta: 1, confidence: 0.5 }) });
  const r = runChain(0, [st("a"), st("b"), st("c")], { minConfidence: 0.2 });
  assert.equal(r.status, "LOW_CONFIDENCE");
  assert.equal(r.log.length, 3);
});
