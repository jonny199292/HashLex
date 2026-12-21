import { test, assert } from "./harness.mjs";
import { TabularLM } from "../src/tabular.js";
import { think, verify, compileRules } from "../src/thinking.js";

const loopLM = new TabularLM().train(["ha ha ha ha ha ha"]);
const NO_CYCLE = [{ type: "no_cycle", maxRepeat: 2, maxPeriod: 4 }];

test("gandire: fara reguli modelul intra in bucla (greedy se opreste doar la max_len)", () => {
  const g = loopLM.generate("ha");
  assert.equal(g.stop, "max_len");
});

test("gandire: cu regula no_cycle ramura care repeta e taiata, iese un text finit valid", () => {
  const r = think(loopLM, "ha", { rules: NO_CYCLE });
  assert.equal(r.status, "OK");
  assert.ok(r.text.length < 30 && r.text.startsWith("ha ha"), r.text);
  assert.ok(verify(compileRules(NO_CYCLE), r.text, 2).ok);
  assert.ok(r.trace.some((e) => e.tried && e.tried.some((c) => c.verdict === "rejected" && c.rule === "no_cycle")));
});

test("gandire: backtrack - ramura bune acum dar fara iesire e abandonata", () => {
  const lm = new TabularLM().train([...Array(3).fill("xyz"), "xw"]);
  assert.equal(lm.generate("x").text, "xyz");
  const r = think(lm, "x", { rules: [{ type: "forbid", chars: "z" }], T: 0.5 });
  assert.equal(r.status, "OK"); assert.equal(r.text, "xw");
  assert.ok(r.trace.some((e) => e.action === "backtrack" && e.from === "y"));
});

test("gandire: retry cu T mai mare cand alternativa e sub pragul de probabilitate", () => {
  const lm = new TabularLM().train([...Array(9).fill("xyz"), "xw"]);
  const r = think(lm, "x", { rules: [{ type: "forbid", chars: "z" }], T: 0.15 });
  assert.equal(r.status, "OK"); assert.equal(r.text, "xw");
  assert.ok(r.trace.some((e) => e.action === "retry") && r.T > 0.15);
});

test("gandire: reguli imposibile -> FAILED, nu text inventat; buget respectat", () => {
  const r = think(loopLM, "ha", { rules: [{ type: "forbid", chars: " " }, { type: "min_len", n: 5 }] });
  assert.equal(r.status, "FAILED"); assert.equal(r.text, "ha");
  const b = think(loopLM, "ha", { rules: [{ type: "max_run", n: 5 }], maxExpansions: 3 });
  assert.equal(b.status, "BUDGET");
});

test("gandire: min_len respinge EOS prea devreme; regula necunoscuta = eroare", () => {
  const lm = new TabularLM().train(["ab", "abcd"]);
  const r = think(lm, "a", { rules: [{ type: "min_len", n: 4 }] });
  assert.equal(r.text, "abcd");
  assert.throws(() => think(lm, "a", { rules: [{ type: "nu_exista" }] }), /regula necunoscuta/);
});

test("gandire: determinist", () => {
  assert.deepEqual(think(loopLM, "ha", { rules: NO_CYCLE }), think(loopLM, "ha", { rules: NO_CYCLE }));
});

import { evaluate } from "../src/mathctx.js";
const MATH = [{ type: "math_expr" }];
const exprLM = new TabularLM().train([...Array(5).fill("12 lei + 30 MB"), "12 lei + 30 lei", "12 lei + 30 lei", "5 h + 30 min"]);

test("math+gandire: modelul singur completeaza o expresie respinsa de mathctx", () => {
  const g = exprLM.generate("12 lei + 30 ");
  assert.equal(g.text, "12 lei + 30 MB");
  assert.equal(evaluate(g.text).reason, "unit_mismatch");
});

test("math+gandire: bucla taie ramura cu unitati incompatibile si gaseste expresia valida", () => {
  const r = think(exprLM, "12 lei + 30 ", { rules: [...MATH, { type: "no_cycle", maxRepeat: 1, maxPeriod: 10 }] }); // mathctx taie expresiile gresite, no_cycle taie bucla fara sfarsit
  assert.equal(r.status, "OK"); assert.equal(r.text, "12 lei + 30 lei");
  const e = evaluate(r.text); assert.equal(e.status, "OK"); assert.equal(e.value, 42); // fara no_cycle modelul scoate "12 lei + 30 lei + 30 lei + ..." (valid matematic, dar fara sfarsit) assert.equal(e.unit, "lei");
  assert.ok(r.trace.some((x) => x.tried && x.tried.some((c) => c.verdict === "rejected" && c.rule === "math_expr")));
});

test("math+gandire: impartire la zero respinsa, ramura 5 / 2 acceptata (necesita retry cu T)", () => {
  const lm = new TabularLM().train([...Array(9).fill("5 / 0"), "5 / 2"]);
  assert.equal(evaluate(lm.generate("5 / ").text).reason, "division_by_zero");
  const r = think(lm, "5 / ", { rules: MATH });
  assert.equal(r.text, "5 / 2"); assert.equal(evaluate(r.text).value, 2.5);
});

test("math+gandire: prefixe partiale de unitate (MB, min) nu sunt taiate gresit", () => {
  const r = think(exprLM, "5 h + 30 ", { rules: MATH });
  assert.equal(r.text, "5 h + 30 min"); assert.equal(evaluate(r.text).value, 5.5);
});

test("math+gandire: nicio expresie valida posibila -> FAILED, nu text inventat", () => {
  const lm = new TabularLM().train([...Array(3).fill("2 lei + 3 MB")]);
  const r = think(lm, "2 lei + 3 ", { rules: MATH });
  assert.equal(r.status, "FAILED"); assert.equal(r.text, "2 lei + 3 ");
});
