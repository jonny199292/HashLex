import { test, assert } from "./harness.mjs";
import "../src/dots.js";
const D = globalThis.Dots;

function image(w, h, fn) {
  const data = new Uint8ClampedArray(w * h * 4);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const [r, g, b] = fn(x, y); const i = (y * w + x) * 4;
    data[i] = r; data[i + 1] = g; data[i + 2] = b; data[i + 3] = 255;
  }
  return { data, width: w, height: h };
}
const BG = [30, 30, 40], FG = [200, 60, 60];
const rect = (x0, y0, x1, y1, bg = BG, fg = FG) => (x, y) => (x >= x0 && x < x1 && y >= y0 && y < y1 ? fg : bg);
const circle = (cx, cy, r) => (x, y) => ((x - cx) ** 2 + (y - cy) ** 2 < r * r ? FG : BG);
const run = (img, o) => { const res = D.extractDots(img, o); return { res, keys: D.buildKeys(res) }; };
const scale = (f, k) => (x, y) => f(x, y).map((v) => Math.min(255, Math.round(v * k)));
let seed = 12345; const rnd = () => ((seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 2 ** 32);
const noisy = (f, a) => (x, y) => f(x, y).map((v) => Math.max(0, Math.min(255, v + Math.round((rnd() * 2 - 1) * a))));

test("dots: imagine plata -> zero dots", () => {
  assert.equal(run(image(160, 160, () => BG)).res.buf.count, 0);
});

test("dots: patrat -> exact 4 corner, restul linii, clasificat rect", () => {
  const { keys } = run(image(200, 200, rect(44, 44, 124, 124)));
  const c = D.countPatterns(keys);
  assert.equal(c.corner, 4, JSON.stringify(c));
  assert.ok(c.line_h > 0 && c.line_v > 0);
  assert.equal(c.end || 0, 0); assert.equal(c.junction || 0, 0); assert.equal(c.bend || 0, 0);
  assert.equal(D.classify(c), "rect");
});

test("dots: canalul A = importanta (muchie puternica = 255)", () => {
  const { res } = run(image(200, 200, rect(44, 44, 124, 124)));
  for (let i = 0; i < res.buf.count; i++) assert.equal(res.buf.rgba[i] >>> 24, 255);
});

test("dots: pozitiile in buffer sunt multipli de step, nu in cheie", () => {
  const { res } = run(image(200, 200, rect(44, 44, 124, 124)));
  for (let i = 0; i < res.buf.count; i++) assert.equal(res.buf.pos[i * 3] % 8, 0);
});

test("dots: aceeasi forma mutata cu multiplu de step -> aceleasi chei L1/L2/L3", () => {
  const a = run(image(200, 200, rect(44, 44, 124, 124))).keys;
  const b = run(image(200, 200, rect(60, 52, 140, 132))).keys;
  for (const l of ["l1", "l2", "l3"]) assert.deepEqual(D.keySet(a, l), D.keySet(b, l), l);
});

test("dots: luminozitate +5% -> aceleasi chei", () => {
  const f = rect(44, 44, 124, 124);
  const a = run(image(200, 200, f)).keys, b = run(image(200, 200, scale(f, 1.05))).keys;
  for (const l of ["l1", "l2", "l3"]) assert.deepEqual(D.keySet(a, l), D.keySet(b, l), l);
});

test("dots: zgomot +-2 nu schimba cheile", () => {
  const f = rect(44, 44, 124, 124);
  const a = run(image(200, 200, f)).keys, b = run(image(200, 200, noisy(f, 2))).keys;
  for (const l of ["l1", "l2", "l3"]) assert.deepEqual(D.keySet(a, l), D.keySet(b, l), l);
});

test("dots: cerc nu e clasificat rect si are chei diferite de patrat", () => {
  const sq = run(image(200, 200, rect(44, 44, 124, 124))).keys;
  const ci = run(image(200, 200, circle(100, 100, 40))).keys;
  assert.notEqual(D.classify(D.countPatterns(ci)), "rect");
  assert.notDeepEqual(D.keySet(sq, "l3"), D.keySet(ci, "l3"));
});

test("dots: determinism", () => {
  const img = image(200, 200, circle(100, 100, 40));
  assert.deepEqual(run(img).keys, run(img).keys);
});
