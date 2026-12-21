//! Scenarii deterministe pentru comparatia JS vs Rust (mirror al bench/scenario.mjs).
use crate::dots;
use crate::modules3d::*;

fn corner() -> Module { Module { id: "corner1".into(), ty: "wall_corner".into(), anchor: true,
    ports: vec![port("p_north", "female", "z+", &["wall_straight", "door_frame"], 0.02), port("p_west", "male", "x-", &["wall_straight"], 0.02)],
    out_rules: vec![], addons: [("bounds", true), ("sdf_shell", true), ("rgba_dots", false)].iter().map(|(k, v)| (k.to_string(), *v)).collect(), hash: String::new() } }
fn wall(id: &str) -> Module { Module { id: id.into(), ty: "wall_straight".into(), anchor: false,
    ports: vec![port("p_a", "male", "z-", &["wall_corner", "door_frame"], 0.02), port("p_b", "female", "z+", &["door_frame"], 0.02)],
    out_rules: vec![rule("unconnected_ticks > 3", "prune", &[]), rule("lod_distance > 45", "drop_addons", &["bounds"])],
    addons: [("bounds", true), ("sdf_shell", true)].iter().map(|(k, v)| (k.to_string(), *v)).collect(), hash: String::new() } }
fn door(id: &str) -> Module { Module { id: id.into(), ty: "door_frame".into(), anchor: false,
    ports: vec![port("d_a", "male", "z-", &["wall_straight"], 0.02)],
    out_rules: vec![rule("unconnected_ticks > 3", "prune", &[]), rule("overlap_clearance == false", "reject_snap", &[])],
    addons: [("bounds", true)].iter().map(|(k, v)| (k.to_string(), *v)).collect(), hash: String::new() } }

fn build() -> Assembly {
    let mut a = Assembly::new();
    for m in [corner(), wall("wall1"), door("door1")] { a.add_module(&m); }
    let e = Ctx::new();
    a.snap("corner1", "p_north", "wall1", "p_a", 0.0, &e);
    a.snap("wall1", "p_b", "door1", "d_a", 0.0, &e);
    a
}

pub fn scenario() -> Vec<String> {
    let mut o = vec![]; let e = Ctx::new();
    let mut p = |l: &str, v: String| o.push(format!("{l}\t{v}"));
    let mut a = Assembly::new();
    for m in [corner(), wall("wall1"), door("door1")] { p(&format!("add {}", m.id), a.add_module(&m).fmt()); }
    p("snap1", a.snap("corner1", "p_north", "wall1", "p_a", 0.0, &e).fmt());
    p("snap2", a.snap("wall1", "p_b", "door1", "d_a", 0.0, &e).fmt());
    p("hash A", a.state_hash());
    p("add wall2", a.add_module(&wall("wall2")).fmt());
    p("occupied", a.snap("corner1", "p_north", "wall2", "p_a", 0.0, &e).fmt());
    p("axis", a.snap("corner1", "p_west", "wall2", "p_b", 0.0, &e).fmt());
    p("loop", a.snap("door1", "d_a", "corner1", "p_west", 0.0, &e).fmt());
    p("self-loop", a.snap("door1", "d_a", "door1", "d_a", 0.0, &e).fmt());
    p("second anchor", a.add_module(&Module { id: "corner2".into(), ..corner() }).fmt());
    p("duplicate", a.add_module(&wall("wall1")).fmt());
    let mut f = Assembly::new(); f.add_module(&corner()); f.add_module(&wall("wall1"));
    p("clearance .05", f.snap("corner1", "p_north", "wall1", "p_a", 0.05, &e).fmt());
    p("clearance .02", f.snap("corner1", "p_north", "wall1", "p_a", 0.02, &e).fmt());
    let mut g = Assembly::new(); for m in [corner(), wall("wall1"), door("door1")] { g.add_module(&m); }
    g.snap("corner1", "p_north", "wall1", "p_a", 0.0, &e);
    let mut c = Ctx::new(); c.insert("overlap_clearance".into(), Val::Bool(false));
    p("out_rule", g.snap("wall1", "p_b", "door1", "d_a", 0.0, &c).fmt());
    let mut b = build();
    p("prune anchor", b.prune("corner1", false).fmt());
    p("prune orphan", b.prune("wall1", false).fmt());
    p("prune leaf", b.prune("door1", false).fmt());
    p("hash after leaf", b.state_hash());
    p("prune cascade", build().prune("wall1", true).fmt());
    let mut t = build();
    let ctx_of = |id: &str| -> Ctx { let mut c = Ctx::new();
        if id == "wall1" { c.insert("lod_distance".into(), Val::Num(60.0)); c.insert("unconnected_ticks".into(), Val::Num(9.0)); }
        if id == "door1" { c.insert("unconnected_ticks".into(), Val::Num(9.0)); } c };
    for r in t.tick(&ctx_of) { p("tick", r); }
    p("hash after tick", t.state_hash());
    let mut h = Assembly::new(); for m in [door("door1"), wall("wall1"), corner()] { h.add_module(&m); }
    h.snap("corner1", "p_north", "wall1", "p_a", 0.0, &e); h.snap("wall1", "p_b", "door1", "d_a", 0.0, &e);
    p("hash other order", h.state_hash());
    o
}

pub fn dots_dump() -> Vec<String> {
    let mut o = vec![];
    for kind in ["rect", "shifted", "bright", "circle"] {
        let res = dots::extract(&dots::synth(kind), 8, 4, 18.0);
        let keys = dots::build_keys(&res);
        let counts = dots::count_patterns(&keys);
        o.push(format!("{kind}\tdots={}\tclass={}\tpatterns={}", res.dots.len(), dots::classify(&counts),
            counts.iter().map(|(k, v)| format!("{k}:{v}")).collect::<Vec<_>>().join(",")));
        for (i, k) in keys.iter().enumerate() { o.push(format!("{kind}\t{i}\t{}\t{}\t{}\t{}", k.l1, k.l2, k.l3, k.pattern)); }
    }
    o
}
