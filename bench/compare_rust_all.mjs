// Compara JS vs Rust pentru dots si module 3D (cheile si hash-urile sunt identice 1:1). Rulare: node bench/compare_rust_all.mjs
import { execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import path from "node:path";
import { Assembly } from "../src/modules3d.js";
import "../src/dots.js";
const D = globalThis.Dots;

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
execFileSync("cargo", ["build", "--release", "-q"], { cwd: path.join(root, "rust"), stdio: "ignore" });
const exe = path.join(root, "rust", "target", "release", "aimodel.exe");
const rust = (cmd) => execFileSync(exe, [cmd], { encoding: "utf8" }).trim().split(/\r?\n/);

// ---- dots: aceleasi imagini sintetice ca in rust/src/dots.rs::synth ----
const BG = [30, 30, 40], FG = [200, 60, 60];
const imgOf = (kind) => {
  const w = 200, h = 200, data = new Uint8ClampedArray(w * h * 4);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const inside = kind === "circle" ? (x - 100) ** 2 + (y - 100) ** 2 < 1600
      : kind === "shifted" ? x >= 60 && x < 140 && y >= 52 && y < 132 : x >= 44 && x < 124 && y >= 44 && y < 124;
    let c = inside ? FG : BG;
    if (kind === "bright") c = c.map((v) => Math.min(255, Math.round(v * 1.05)));
    const i = (y * w + x) * 4; data[i] = c[0]; data[i + 1] = c[1]; data[i + 2] = c[2]; data[i + 3] = 255;
  }
  return { data, width: w, height: h };
};
const jsDots = [];
for (const kind of ["rect", "shifted", "bright", "circle"]) {
  const res = D.extractDots(imgOf(kind), { step: 8, levels: 4, minEdge: 18 }), keys = D.buildKeys(res);
  const counts = D.countPatterns(keys);
  jsDots.push(`${kind}\tdots=${res.buf.count}\tclass=${D.classify(counts)}\tpatterns=${Object.keys(counts).sort().map((k) => `${k}:${counts[k]}`).join(",")}`);
  keys.forEach((k, i) => jsDots.push(`${kind}\t${i}\t${k.l1}\t${k.l2}\t${k.l3}\t${k.pattern}`));
}

// ---- module 3D: aceeasi scenariu ca in rust/src/scenario.rs ----
const port = (id, role, axis, accepts, clearance = 0.02) => ({ id, role, axis, accepts, clearance, occupied_by: null });
const corner = () => ({ id: "corner1", type: "wall_corner", anchor: true,
  ports: [port("p_north", "female", "z+", ["wall_straight", "door_frame"]), port("p_west", "male", "x-", ["wall_straight"])],
  out_rules: [], addons: { bounds: { enabled: true }, sdf_shell: { enabled: true }, rgba_dots: { enabled: false } } });
const wall = (id) => ({ id, type: "wall_straight",
  ports: [port("p_a", "male", "z-", ["wall_corner", "door_frame"]), port("p_b", "female", "z+", ["door_frame"])],
  out_rules: [{ when: "unconnected_ticks > 3", action: "prune" }, { when: "lod_distance > 45", action: "drop_addons", keep: ["bounds"] }],
  addons: { bounds: { enabled: true }, sdf_shell: { enabled: true } } });
const door = (id) => ({ id, type: "door_frame", ports: [port("d_a", "male", "z-", ["wall_straight"])],
  out_rules: [{ when: "unconnected_ticks > 3", action: "prune" }, { when: "overlap_clearance == false", action: "reject_snap" }],
  addons: { bounds: { enabled: true } } });
const fmt = (r) => [r.status, r.reason ?? "", Array.isArray(r.detail) ? r.detail.join(",") : (r.detail ?? r.lookupKey ?? ""), (r.removed ?? []).join(",")].join("|");
const build = () => { const a = new Assembly(); [corner(), wall("wall1"), door("door1")].forEach((m) => a.addModule(m));
  a.snap("corner1", "p_north", "wall1", "p_a"); a.snap("wall1", "p_b", "door1", "d_a"); return a; };
const js3d = []; const p = (l, v) => js3d.push(`${l}\t${v}`);
let a = new Assembly();
for (const m of [corner(), wall("wall1"), door("door1")]) p(`add ${m.id}`, fmt(a.addModule(m)));
p("snap1", fmt(a.snap("corner1", "p_north", "wall1", "p_a"))); p("snap2", fmt(a.snap("wall1", "p_b", "door1", "d_a")));
p("hash A", a.stateHash());
p("add wall2", fmt(a.addModule(wall("wall2"))));
p("occupied", fmt(a.snap("corner1", "p_north", "wall2", "p_a"))); p("axis", fmt(a.snap("corner1", "p_west", "wall2", "p_b")));
p("loop", fmt(a.snap("door1", "d_a", "corner1", "p_west"))); p("self-loop", fmt(a.snap("door1", "d_a", "door1", "d_a")));
p("second anchor", fmt(a.addModule({ ...corner(), id: "corner2" }))); p("duplicate", fmt(a.addModule(wall("wall1"))));
const f = new Assembly(); f.addModule(corner()); f.addModule(wall("wall1"));
p("clearance .05", fmt(f.snap("corner1", "p_north", "wall1", "p_a", { gap: 0.05 }))); p("clearance .02", fmt(f.snap("corner1", "p_north", "wall1", "p_a", { gap: 0.02 })));
const g = new Assembly(); [corner(), wall("wall1"), door("door1")].forEach((m) => g.addModule(m)); g.snap("corner1", "p_north", "wall1", "p_a");
p("out_rule", fmt(g.snap("wall1", "p_b", "door1", "d_a", { ctx: { overlap_clearance: false } })));
const b = build();
p("prune anchor", fmt(b.prune("corner1"))); p("prune orphan", fmt(b.prune("wall1"))); p("prune leaf", fmt(b.prune("door1")));
p("hash after leaf", b.stateHash()); p("prune cascade", fmt(build().prune("wall1", { cascade: true })));
const t = build();
for (const r of t.tick((id) => (id === "wall1" ? { lod_distance: 60, unconnected_ticks: 9 } : id === "door1" ? { unconnected_ticks: 9 } : {}))) {
  p("tick", r.action === "drop_addons" ? `${r.id}|drop_addons` : `${r.id}|prune|${fmt(r)}`);
}
p("hash after tick", t.stateHash());
const h = new Assembly(); [door("door1"), wall("wall1"), corner()].forEach((m) => h.addModule(m));
h.snap("corner1", "p_north", "wall1", "p_a"); h.snap("wall1", "p_b", "door1", "d_a");
p("hash other order", h.stateHash());

let diff = 0;
for (const [name, js, rs] of [["dots", jsDots, rust("dots")], ["modules3d", js3d, rust("scenario")]]) {
  let d = 0;
  for (let i = 0; i < Math.max(js.length, rs.length); i++) if (js[i] !== rs[i]) { if (d++ < 5) console.log(`DIFF ${name} #${i}\n  js  : ${js[i]}\n  rust: ${rs[i]}`); }
  console.log(`${name}: ${js.length} linii, ${d} diferente JS vs Rust`); diff += d;
}
process.exit(diff ? 1 : 0);
