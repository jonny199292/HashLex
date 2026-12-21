import { readFileSync } from "node:fs";
import { test, assert } from "./harness.mjs";
import { evaluate } from "../src/mathctx.js";

const cases = JSON.parse(readFileSync(new URL("./cases/math.json", import.meta.url)));
for (const c of cases) {
  test(`math: ${c.expr}${c.ctx ? " [" + c.ctx + "]" : ""} -> ${c.expect.status}`, () => {
    const r = evaluate(c.expr, c.ctx);
    for (const [k, v] of Object.entries(c.expect)) assert.equal(r[k], v, `${k}: ${JSON.stringify(r)}`);
  });
}

test("math: determinism - aceeasi expresie, acelasi rezultat si trace", () => {
  const a = JSON.stringify(evaluate("2 + 3 * 4")), b = JSON.stringify(evaluate("2 + 3 * 4"));
  assert.equal(a, b);
});
test("math: trace arata ordinea reducerii (3*4 inainte de +)", () => {
  const r = evaluate("2 + 3 * 4");
  assert.deepEqual(r.trace.map((x) => x.key), ["NUM * NUM", "NUM + NUM"]);
});
