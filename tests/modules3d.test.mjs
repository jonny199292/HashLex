import { test, assert } from "./harness.mjs";
import { Assembly, parseRule, testRule } from "../src/modules3d.js";

const port = (id, role, axis, accepts, clearance = 0.02) => ({ id, role, axis, accepts, clearance, occupied_by: null });
const corner = () => ({ id: "corner1", type: "wall_corner", anchor: true,
  ports: [port("p_north", "female", "z+", ["wall_straight", "door_frame"]), port("p_west", "male", "x-", ["wall_straight"])],
  out_rules: [], addons: { bounds: { enabled: true }, sdf_shell: { enabled: true }, rgba_dots: { enabled: false } } });
const wall = (id = "wall1") => ({ id, type: "wall_straight",
  ports: [port("p_a", "male", "z-", ["wall_corner", "door_frame"]), port("p_b", "female", "z+", ["door_frame"])],
  out_rules: [{ when: "unconnected_ticks > 3", action: "prune" }, { when: "lod_distance > 45", action: "drop_addons", keep: ["bounds"] }],
  addons: { bounds: { enabled: true }, sdf_shell: { enabled: true } } });
const door = (id = "door1") => ({ id, type: "door_frame",
  ports: [port("d_a", "male", "z-", ["wall_straight"])],
  out_rules: [{ when: "unconnected_ticks > 3", action: "prune" }, { when: "overlap_clearance == false", action: "reject_snap" }],
  addons: { bounds: { enabled: true } } });

function build() {
  const a = new Assembly();
  for (const m of [corner(), wall(), door()]) a.addModule(m);
  assert.equal(a.snap("corner1", "p_north", "wall1", "p_a").status, "SNAPPED");
  assert.equal(a.snap("wall1", "p_b", "door1", "d_a").status, "SNAPPED");
  return a;
}

test("3d: parseRule/testRule - operatori, bool, camp lipsa, sintaxa gresita", () => {
  assert.ok(testRule(parseRule("lod_distance > 45"), { lod_distance: 50 }));
  assert.ok(!testRule(parseRule("lod_distance > 45"), { lod_distance: 45 }));
  assert.ok(testRule(parseRule("overlap_clearance == false"), { overlap_clearance: false }));
  assert.ok(testRule(parseRule("kind != wall"), { kind: "door" }));
  assert.ok(!testRule(parseRule("x > 1"), {})); // camp necunoscut = nu se declanseaza
  assert.throws(() => parseRule("rau formata"));
});

test("3d: ansamblu colt+perete+usa se prinde, porturile ocupate", () => {
  const a = build();
  assert.equal(a.attached.size, 2);
  assert.equal(a.modules.get("corner1").ports[0].occupied_by, "wall1");
  assert.equal(a.modules.get("wall1").ports[1].occupied_by, "door1");
});

test("3d: respingeri de snap cu motiv", () => {
  const a = build();
  a.addModule(wall("wall2"));
  assert.equal(a.snap("corner1", "p_north", "wall2", "p_a").reason, "port_occupied");
  const f = new Assembly(); f.addModule(corner()); f.addModule(wall());
  assert.equal(f.snap("corner1", "p_north", "wall1", "p_a", { gap: 0.05 }).reason, "clearance_exceeded");
  assert.equal(f.snap("corner1", "p_north", "wall1", "p_a", { gap: 0.02 }).status, "SNAPPED"); // limita inclusiva
  assert.equal(a.snap("corner1", "p_west", "wall2", "p_a").reason, "role_not_opposite");
  assert.equal(a.snap("corner1", "p_west", "wall2", "p_b").reason, "axis_not_opposite");
  a.addModule({ ...door("door2"), ports: [port("d_a", "female", "z-", ["wall_straight"])] });
  assert.equal(a.snap("wall1", "p_b", "door2", "d_a").reason, "port_occupied");
  a.addModule({ ...door("door3"), ports: [port("d_a", "male", "z-", ["wall_straight"])] });
  a.addModule({ ...wall("wall3"), ports: [port("p_a", "male", "z-", ["wall_corner"]), port("p_b", "male", "z+", ["door_frame"])] });
  assert.equal(a.snap("wall3", "p_b", "door3", "d_a").reason, "parent_not_attached");
  assert.equal(a.snap("corner1", "nu_exista", "wall2", "p_a").reason, "unknown_port");
});

test("3d: out_rule reject_snap (overlap_clearance == false) respinge", () => {
  const a = new Assembly();
  a.addModule(corner()); a.addModule(wall());
  a.addModule(door());
  a.snap("corner1", "p_north", "wall1", "p_a");
  const r = a.snap("wall1", "p_b", "door1", "d_a", { ctx: { overlap_clearance: false } });
  assert.equal(r.reason, "out_rule");
});

test("3d: bucla A->B->A respinsa; inchiderea de inel = already_attached", () => {
  const a = build();
  assert.equal(a.snap("door1", "d_a", "corner1", "p_west").reason, "loop_detected"); // copil = stramos
  assert.equal(a.snap("door1", "d_a", "door1", "d_a").reason, "loop_detected");
  a.addModule({ ...wall("wall2"), ports: [port("p_a", "male", "x+", ["wall_corner"])] });
  a.snap("corner1", "p_west", "wall2", "p_a");
  a.addModule({ ...door("door9") });
  assert.equal(a.snap("wall2", "p_a", "door1", "d_a").reason, "already_attached");
});

test("3d: o singura ancora; fara ancora nu se prinde nimic", () => {
  const a = new Assembly();
  a.addModule(wall()); a.addModule(door());
  assert.equal(a.snap("wall1", "p_b", "door1", "d_a").reason, "no_anchor");
  a.addModule(corner());
  assert.equal(a.addModule({ ...corner(), id: "corner2" }).reason, "second_anchor");
  assert.equal(a.addModule(corner()).reason, "duplicate_id");
});

test("3d: prune - ancora protejata, orfanizare refuzata, cascade ok, frunza ok", () => {
  const a = build();
  assert.equal(a.prune("corner1").reason, "anchor_protected");
  const r = a.prune("wall1");
  assert.equal(r.reason, "orphan_risk"); assert.deepEqual(r.detail, ["door1"]);
  assert.equal(a.modules.has("wall1"), true);
  assert.equal(a.prune("door1").status, "PRUNED");
  assert.equal(a.modules.get("wall1").ports[1].occupied_by, null); // portul s-a eliberat
  const b = build();
  assert.deepEqual(b.prune("wall1", { cascade: true }).removed.sort(), ["door1", "wall1"]);
  assert.equal(b.modules.get("corner1").ports[0].occupied_by, null);
});

test("3d: tick - LOD taie addons (pastreaza bounds), prune pe frunza, refuza pe nod cu copii", () => {
  const a = build();
  const rep = a.tick((id) => (id === "wall1" ? { lod_distance: 60, unconnected_ticks: 9 } : id === "door1" ? { unconnected_ticks: 9 } : {}));
  const w = a.modules.get("wall1");
  assert.equal(w.addons.bounds.enabled, true); assert.equal(w.addons.sdf_shell.enabled, false);
  const pw = rep.find((r) => r.id === "wall1" && r.action === "prune");
  // ordinea Map: wall1 inaintea door1 => wall1 refuzat (ar orfana usa), apoi door1 taiat
  assert.equal(pw.reason, "orphan_risk");
  assert.equal(rep.find((r) => r.id === "door1" && r.action === "prune").status, "PRUNED");
});

test("3d: stateHash independent de ordinea inserarii, sensibil la schimbari", () => {
  const h1 = build().stateHash();
  const b = new Assembly();
  for (const m of [door(), wall(), corner()]) b.addModule(m); // alta ordine
  b.snap("corner1", "p_north", "wall1", "p_a"); b.snap("wall1", "p_b", "door1", "d_a");
  assert.equal(b.stateHash(), h1);
  const c = build(); c.modules.get("wall1").addons.sdf_shell.enabled = false;
  assert.notEqual(c.stateHash(), h1);
  const d = build(); d.prune("door1");
  assert.notEqual(d.stateHash(), h1);
  assert.equal(build().stateHash(), h1); // determinism
});
