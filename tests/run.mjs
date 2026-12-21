import assert from "node:assert/strict";
import fs from "node:fs";
import {
  buildOrbitCamera,
  cov3d,
  evalGaussianDensity,
  inv3x3,
  mahalanobisSq,
  mat3Mul,
  projectGaussian2D,
  rayHitEllipsoid,
  sdfBox,
  sdfSphere,
  smin,
} from "../src/math3d.js";
import { GaussianBrain } from "../src/gaussian_brain.js";

let passed = 0;
function test(name, fn) {
  fn();
  passed++;
  console.log(`[PASS] ${name}`);
}

test("cov3d is symmetric and positive-definite", () => {
  const s = [0.4, 0.25, 0.15];
  const q = [0.9239, 0.2209, 0.2209, 0.2209];
  const c = cov3d(s, q);
  assert.ok(Math.abs(c[1] - c[3]) < 1e-6);
  assert.ok(Math.abs(c[2] - c[6]) < 1e-6);
  assert.ok(Math.abs(c[5] - c[7]) < 1e-6);
  assert.ok(c[0] > 0 && c[4] > 0 && c[8] > 0);
});

test("inv3x3 multiplies with cov3d to identity", () => {
  const c = cov3d([0.5, 0.3, 0.2], [0.9, 0.2, -0.3, 0.1]);
  const inv = inv3x3(c);
  const id = mat3Mul(c, inv);
  assert.ok(Math.abs(id[0] - 1) < 1e-5);
  assert.ok(Math.abs(id[4] - 1) < 1e-5);
  assert.ok(Math.abs(id[8] - 1) < 1e-5);
  assert.ok(Math.abs(id[1]) < 1e-5 && Math.abs(id[2]) < 1e-5);
});

test("projectGaussian2D returns valid ellipse in front of camera", () => {
  const cam = buildOrbitCamera(0.4, 0.3, 5.0);
  const c = cov3d([0.4, 0.2, 0.2], [1, 0, 0, 0]);
  const p = projectGaussian2D([0, 0, 0], c, cam, 500, 320, 240);
  assert.ok(p && p.depth > 1 && p.rx > 1 && p.ry > 1 && Number.isFinite(p.theta));
});

test("SDF primitives & smooth-min smin", () => {
  assert.ok(sdfSphere([0, 0, 0], [0, 0, 0], 1) === -1);
  assert.ok(Math.abs(sdfSphere([1, 0, 0], [0, 0, 0], 1)) < 1e-9);
  assert.ok(sdfBox([0, 0, 0], [0, 0, 0], [1, 1, 1]) === -1);
  assert.ok(smin(0.2, 0.25, 0.3) < Math.min(0.2, 0.25));
});

test("mahalanobisSq & evalGaussianDensity", () => {
  const c = cov3d([0.5, 0.5, 0.5], [1, 0, 0, 0]);
  const inv = inv3x3(c);
  assert.equal(mahalanobisSq([1, 2, 3], [1, 2, 3], inv), 0);
  assert.ok(Math.abs(mahalanobisSq([1.5, 2, 3], [1, 2, 3], inv) - 1.0) < 1e-6);
  const d0 = evalGaussianDensity([0, 0, 0], { mu: [0, 0, 0], invCov3: inv, opacity: 0.8 });
  assert.ok(Math.abs(d0 - 0.8) < 1e-6);
});

const weights = JSON.parse(fs.readFileSync(new URL("../weights/gaussians.json", import.meta.url), "utf-8"));
const brain = new GaussianBrain(weights);

test("weights loaded with <= 5 links per Gaussian", () => {
  assert.ok(brain.gaussians.size >= 40);
  for (const g of brain.gaussians.values()) {
    assert.ok(g.links.length <= 5, `${g.id} exceeded max_links`);
  }
});

test("vec3_math: dot, cross, norm, rot2d, cube, quadratic, lambert", () => {
  assert.ok(brain.answer("dot product of a=(3, -2, 6) and b=(4, 3, -1)").final.includes("= 0"));
  assert.ok(brain.answer("cross product of (1, 0, 0) and (0, 1, 0)").final.includes("(0, 0, 1)"));
  assert.ok(brain.answer("Euclidean length of v=(3, 4, 12)").final.includes("= 13"));
  assert.ok(brain.answer("Rotate (1, 0) counterclockwise by 90 degrees").final.includes("(0, 1)"));
  assert.ok(brain.answer("cube with side length 4 volume and surface area").final.includes("64") && brain.answer("cube with side length 4 volume and surface area").final.includes("96"));
  assert.ok(brain.answer("Solve for x: x^2 - 7x + 12 = 0").final.includes("x1 = 3, x2 = 4"));
  assert.ok(brain.answer("Lambertian diffuse n=(0, 1, 0) l=(0, 0.5, 0.866) max(0, dot(n, l))").final.includes("= 0.5"));
});

test("mathctx: precedence, units, unit_mismatch trap", () => {
  assert.ok(brain.answer("Compute: (18 + 7) * 12 - 40 / 5 =").final.includes("292"));
  assert.ok(brain.answer("what is 3 GB + 512 MB + 512 MB?").final.includes("4 GB"));
  const trap = brain.answer("what is 12 kg + 45 degrees Celsius?");
  assert.equal(trap.verdict, "REJECT");
  assert.ok(trap.final.includes("unit_mismatch"));
});

test("semantic Gaussian retrieval, typo match, and adversarial ABSTAIN", () => {
  const g1 = brain.answer("What is ai-gaussian?");
  assert.equal(g1.verdict, "ACCEPT");
  assert.ok(g1.neighbors.length === 3);

  const g2 = brain.answer("whut is hashlx?");
  assert.equal(g2.verdict, "ACCEPT");
  assert.ok(g2.final.toLowerCase().includes("hashlex"));

  const adv = brain.answer("what is a duck on water?");
  assert.equal(adv.verdict, "ABSTAIN");
});

test("densify -> accept / reject -> opacity prune", () => {
  const d = brain.densify("QuantumBlob", "is a test Gaussian blob.", "ai-gaussian");
  assert.equal(d.trust, "quarantine");
  assert.ok(d.opacity < 0.4);
  brain.acceptGaussian("quantumblob");
  assert.equal(brain.gaussians.get("quantumblob").trust, "verified");
  assert.ok(brain.gaussians.get("quantumblob").opacity > 0.9);

  brain.densify("BadBlob", "is noise.", "ai-gaussian");
  brain.rejectGaussian("badblob");
  const removed = brain.prune(0.1);
  assert.ok(removed.includes("badblob"));
  assert.ok(!brain.gaussians.has("badblob"));
  brain.gaussians.delete("quantumblob");
});

test("3DGS formula evaluation G(x)", () => {
  const res = brain.answer("eval gaussian G(x) = alpha * exp(-0.5 * (x - mu)^T * Sigma^-1 * (x - mu)) for alpha=0.8, mu=(0,0,0), x=(1,0,0), sigma=(1,1,1)");
  assert.equal(res.verdict, "LOOKUP");
  assert.ok(res.final.includes("0.485225"), `unexpected: ${res.final}`);
  assert.ok(res.final.includes("d_M^2 = 1"), `unexpected: ${res.final}`);
  assert.equal(res.overlays.length, 2);
});

test("normal words to 3D Gaussian & greetings", () => {
  const hi = brain.answer("hey");
  assert.equal(hi.verdict, "ACCEPT");
  assert.equal(hi.path, "gaussian:greeting");
  assert.equal(hi.neighbors.length, 3);
  assert.equal(hi.overlays.length, 1);

  const enc = brain.answer("to gaussian: fast gpu memory");
  assert.equal(enc.verdict, "LOOKUP");
  assert.equal(enc.path, "gaussian:text_to_3dgs");
  assert.ok(enc.final.includes("mu=("));
  assert.equal(enc.neighbors.length, 3);

  const word = brain.answer("water");
  assert.equal(word.verdict, "ACCEPT");
  assert.equal(word.path, "gaussian:text_to_3dgs");
  assert.equal(word.neighbors.length, 3);

  const adv = brain.answer("what is a duck on water?");
  assert.equal(adv.verdict, "ABSTAIN");
  assert.equal(adv.neighbors.length, 3);
  assert.equal(adv.overlays.length, 1);
});

test("per-letter 3D Gaussian resonance & controlled hallucination", () => {
  const ch = brain.charToGaussian("A", 0, 5);
  assert.equal(ch.mu.length, 3);
  assert.equal(ch.scale.length, 3);
  assert.ok(ch.formula.includes("G_0('A')"));

  const r = brain.resonate("hello cosmos", { temperature: 1.1, steps: 4 });
  assert.equal(r.verdict, "DREAM");
  assert.equal(r.letters.length, 11);
  assert.equal(r.chain.length, 4);
  assert.equal(r.arcs.length, 11);
  assert.ok(r.final.includes("G_0('h')"));
  assert.ok(r.final.includes("CONTROLLED HALLUCINATION"));

  const pulse = brain.resonate("", { spontaneous: true, temperature: 1.2 });
  assert.equal(pulse.verdict, "DREAM");
  assert.equal(pulse.path, "gaussian:alive_pulse");
  assert.ok(pulse.chain.length >= 2);
  assert.ok(pulse.letters.length > 0);
});

test("3D letter raycasting & rayHitEllipsoid", () => {
  const invUnit = inv3x3(cov3d([1, 1, 1], [1, 0, 0, 0]));
  const hit = rayHitEllipsoid([-3, 0, 0], [1, 0, 0], [0, 0, 0], invUnit, 1.0);
  assert.ok(hit);
  assert.ok(Math.abs(hit.t - 2) < 1e-6);
  assert.ok(Math.abs(hit.hit[0] - (-1)) < 1e-6);
  assert.ok(Math.abs(hit.refl[0] - (-1)) < 1e-6);

  const r = brain.resonate("hello light cosmos", { temperature: 1.0 });
  assert.ok(Array.isArray(r.rays));
  assert.ok(r.rays.length > 0);
  assert.ok(Array.isArray(r.rayWords));
  assert.ok(r.final.includes("[bounce logic: ON]"));
});

test("Bounce ON vs OFF logic (word & letter bouncing forms words)", () => {
  const rOn = brain.resonate("hello light cosmos", { temperature: 1.0, bounce: true });
  assert.equal(rOn.bounce, true);
  assert.ok(rOn.bounceChains.length > 0);
  assert.ok(rOn.bounceSentence.length > 0);
  assert.ok(rOn.rays.length > 0);
  assert.ok(rOn.final.includes("[bounce logic: ON]"));
  assert.ok(rOn.final.includes("[bounce words formed]"));

  const rOff = brain.resonate("hello light cosmos", { temperature: 1.0, bounce: false });
  assert.equal(rOff.bounce, false);
  assert.equal(rOff.bounceChains.length, 0);
  assert.equal(rOff.bounceSentence, "");
  assert.equal(rOff.rays.length, 0);
  assert.ok(rOff.final.includes("[bounce logic: OFF]"));
});

test("Bounce calibration: anti-ping-pong visited set, clean snippets, singular/plural", () => {
  const r = brain.resonate("as at among", { temperature: 1.0, bounce: true });
  assert.ok(r.bounceChains.length > 0);
  for (const ch of r.bounceChains) {
    const parts = ch.split(" ⤿ ");
    assert.equal(new Set(parts).size, parts.length, `ping-pong detected in chain: ${ch}`);
  }

  const r1 = brain.resonate("a", { temperature: 1.0, bounce: true });
  assert.ok(r1.final.includes("(1 letter Gaussian)"), `unexpected singular text: ${r1.final}`);

  const r2 = brain.resonate("AI-Gaussian SDF", { temperature: 0.5, bounce: true });
  assert.ok(!r2.final.includes("engine usin)"), "mid-word cut detected");
  assert.ok(!r2.final.includes("3D surf)"), "mid-word cut detected");
});

console.log(`\nALL ${passed} TESTS PASSED`);
