//! Port Rust al modules3d.js. Hash-urile (modul, stare) sunt identice cu cele din JS (FNV-1a 64 pe text).
use std::collections::{BTreeMap, HashMap};

pub fn hash_key(s: &str) -> String {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in s.bytes() { h ^= b as u64; h = h.wrapping_mul(0x100000001b3); }
    format!("{h:x}")
}

#[derive(Clone, Debug, PartialEq)]
pub enum Val { Num(f64), Bool(bool), Str(String) }
pub type Ctx = HashMap<String, Val>;

pub struct Parsed { pub field: String, pub op: String, pub value: Val }
pub fn parse_rule(when: &str) -> Result<Parsed, String> {
    let w = when.trim();
    let bad = || format!("out_rule invalida: \"{when}\"");
    let fe = w.find(|c: char| !(c.is_ascii_alphanumeric() || c == '_')).ok_or_else(bad)?;
    if fe == 0 || w.as_bytes()[0].is_ascii_digit() { return Err(bad()); }
    let rest = w[fe..].trim_start();
    let op = [">=", "<=", "==", "!=", ">", "<"].iter().find(|o| rest.starts_with(**o)).ok_or_else(bad)?;
    let v = rest[op.len()..].trim();
    if v.is_empty() { return Err(bad()); }
    let value = match v { "true" => Val::Bool(true), "false" => Val::Bool(false),
        _ => match v.parse::<f64>() { Ok(n) => Val::Num(n), Err(_) => Val::Str(v.trim_matches(|c| c == '"' || c == '\'').to_string()) } };
    Ok(Parsed { field: w[..fe].to_string(), op: op.to_string(), value })
}
pub fn test_rule(p: &Parsed, ctx: &Ctx) -> bool {
    let Some(a) = ctx.get(&p.field) else { return false };
    match (a, &p.value) {
        (Val::Num(x), Val::Num(y)) => match p.op.as_str() { ">" => x > y, "<" => x < y, ">=" => x >= y, "<=" => x <= y, "==" => x == y, _ => x != y },
        _ => match p.op.as_str() { "==" => a == &p.value, "!=" => a != &p.value, _ => false },
    }
}

#[derive(Clone)] pub struct Port { pub id: String, pub role: String, pub axis: String, pub accepts: Vec<String>, pub clearance: f64, pub occupied_by: Option<String> }
#[derive(Clone)] pub struct OutRule { pub when: String, pub action: String, pub keep: Vec<String> }
#[derive(Clone)] pub struct Module { pub id: String, pub ty: String, pub anchor: bool, pub ports: Vec<Port>, pub out_rules: Vec<OutRule>, pub addons: BTreeMap<String, bool>, pub hash: String }

pub fn port(id: &str, role: &str, axis: &str, accepts: &[&str], clearance: f64) -> Port {
    Port { id: id.into(), role: role.into(), axis: axis.into(), accepts: accepts.iter().map(|s| s.to_string()).collect(), clearance, occupied_by: None }
}
pub fn rule(when: &str, action: &str, keep: &[&str]) -> OutRule { OutRule { when: when.into(), action: action.into(), keep: keep.iter().map(|s| s.to_string()).collect() } }

fn module_hash(m: &Module) -> String {
    let mut ports: Vec<String> = m.ports.iter().map(|p| {
        let mut a = p.accepts.clone(); a.sort();
        format!("{}{}[{}]{}", p.role, p.axis, a.join(","), p.clearance)
    }).collect();
    ports.sort();
    hash_key(&format!("{}|{}", m.ty, ports.join(";")))
}

#[derive(Default, Debug, Clone)]
pub struct Res { pub status: String, pub reason: String, pub detail: String, pub removed: Vec<String> }
impl Res {
    fn new(s: &str) -> Self { Res { status: s.into(), ..Default::default() } }
    fn rej(s: &str, r: &str) -> Self { Res { status: s.into(), reason: r.into(), ..Default::default() } }
    fn det(mut self, d: &str) -> Self { self.detail = d.into(); self }
    pub fn fmt(&self) -> String { format!("{}|{}|{}|{}", self.status, self.reason, self.detail, self.removed.join(",")) }
}

#[derive(Clone)] struct Attach { parent: String, parent_port: String, child_port: String }

#[derive(Default)]
pub struct Assembly { pub mods: Vec<Module>, attached: Vec<(String, Attach)>, pub anchor: Option<String> }

fn axis_opposite(a: &str, b: &str) -> bool {
    let (a, b): (Vec<char>, Vec<char>) = (a.chars().collect(), b.chars().collect());
    a.len() >= 2 && b.len() >= 2 && a[0] == b[0] && a[1] != b[1] && "+-".contains(a[1]) && "+-".contains(b[1])
}

impl Assembly {
    pub fn new() -> Self { Self::default() }
    fn idx(&self, id: &str) -> Option<usize> { self.mods.iter().position(|m| m.id == id) }
    fn att(&self, id: &str) -> Option<&Attach> { self.attached.iter().find(|(c, _)| c == id).map(|(_, a)| a) }

    pub fn add_module(&mut self, m: &Module) -> Res {
        if self.idx(&m.id).is_some() { return Res::rej("REJECT", "duplicate_id"); }
        if m.anchor { if let Some(a) = &self.anchor { return Res::rej("REJECT", "second_anchor").det(a); } }
        let mut m = m.clone();
        m.hash = module_hash(&m);
        for p in m.ports.iter_mut() { p.occupied_by = None; }
        let d = format!("111:{}", m.hash);
        if m.anchor { self.anchor = Some(m.id.clone()); }
        self.mods.push(m);
        Res::new("OK").det(&d)
    }
    fn is_attached(&self, id: &str) -> bool { self.anchor.as_deref() == Some(id) || self.att(id).is_some() }
    fn ancestors(&self, id: &str) -> Vec<String> {
        let (mut out, mut c) = (vec![], id.to_string());
        while let Some(a) = self.att(&c) { c = a.parent.clone(); out.push(c.clone()); }
        out
    }
    fn children(&self, id: &str) -> Vec<String> { self.attached.iter().filter(|(_, a)| a.parent == id).map(|(c, _)| c.clone()).collect() }
    fn subtree(&self, id: &str) -> Vec<String> {
        let (mut out, mut st) = (vec![], vec![id.to_string()]);
        while let Some(c) = st.pop() { out.push(c.clone()); st.extend(self.children(&c)); }
        out
    }
    fn triggered(m: &Module, ctx: &Ctx) -> Vec<OutRule> {
        m.out_rules.iter().filter(|r| test_rule(&parse_rule(&r.when).expect("regula"), ctx)).cloned().collect()
    }

    pub fn snap(&mut self, parent: &str, pport: &str, child: &str, cport: &str, gap: f64, ctx: &Ctx) -> Res {
        let (Some(pi), Some(ci)) = (self.idx(parent), self.idx(child)) else { return Res::rej("REJECT_SNAP", "unknown_module") };
        if self.anchor.is_none() { return Res::rej("REJECT_SNAP", "no_anchor"); }
        if self.is_attached(child) {
            if child == parent || self.ancestors(parent).iter().any(|a| a == child) { return Res::rej("REJECT_SNAP", "loop_detected").det(&format!("{parent} -> {child}")); }
            return Res::rej("REJECT_SNAP", "already_attached").det(child);
        }
        if !self.is_attached(parent) { return Res::rej("REJECT_SNAP", "parent_not_attached").det(parent); }
        let (pm, cm) = (&self.mods[pi], &self.mods[ci]);
        let (Some(pp), Some(cp)) = (pm.ports.iter().find(|p| p.id == pport), cm.ports.iter().find(|p| p.id == cport)) else { return Res::rej("REJECT_SNAP", "unknown_port") };
        if pp.occupied_by.is_some() || cp.occupied_by.is_some() { return Res::rej("REJECT_SNAP", "port_occupied"); }
        if pp.role == cp.role { return Res::rej("REJECT_SNAP", "role_not_opposite"); }
        if !axis_opposite(&pp.axis, &cp.axis) { return Res::rej("REJECT_SNAP", "axis_not_opposite"); }
        if !pp.accepts.contains(&cm.ty) || !cp.accepts.contains(&pm.ty) { return Res::rej("REJECT_SNAP", "type_not_accepted"); }
        if gap > pp.clearance.min(cp.clearance) { return Res::rej("REJECT_SNAP", "clearance_exceeded"); }
        let mut tr = Self::triggered(pm, ctx); tr.extend(Self::triggered(cm, ctx));
        if let Some(r) = tr.iter().find(|r| r.action == "reject_snap") { return Res::rej("REJECT_SNAP", "out_rule").det(&r.when); }
        self.mods[pi].ports.iter_mut().find(|p| p.id == pport).unwrap().occupied_by = Some(child.into());
        self.mods[ci].ports.iter_mut().find(|p| p.id == cport).unwrap().occupied_by = Some(parent.into());
        self.attached.push((child.into(), Attach { parent: parent.into(), parent_port: pport.into(), child_port: cport.into() }));
        Res::new("SNAPPED")
    }

    pub fn prune(&mut self, id: &str, cascade: bool) -> Res {
        if self.idx(id).is_none() { return Res::rej("REFUSED", "unknown_module"); }
        if self.anchor.as_deref() == Some(id) { return Res::rej("REFUSED", "anchor_protected"); }
        let sub = self.subtree(id);
        if sub.len() > 1 && !cascade { return Res { removed: vec![], ..Res::rej("REFUSED", "orphan_risk").det(&sub[1..].join(",")) }; }
        for s in &sub {
            if let Some(a) = self.att(s).cloned() {
                if let Some(pi) = self.idx(&a.parent) {
                    if let Some(p) = self.mods[pi].ports.iter_mut().find(|p| p.id == a.parent_port) { p.occupied_by = None; }
                }
                self.attached.retain(|(c, _)| c != s);
            }
            if let Some(i) = self.idx(s) { self.mods.remove(i); }
        }
        Res { removed: sub, ..Res::new("PRUNED") }
    }

    pub fn tick(&mut self, ctx_of: &dyn Fn(&str) -> Ctx) -> Vec<String> {
        let mut report = vec![];
        let ids: Vec<String> = self.mods.iter().map(|m| m.id.clone()).collect();
        for id in ids {
            let Some(i) = self.idx(&id) else { continue };
            let ctx = ctx_of(&id);
            for r in Self::triggered(&self.mods[i], &ctx) {
                if r.action == "drop_addons" {
                    if let Some(i) = self.idx(&id) { for (k, v) in self.mods[i].addons.iter_mut() { if !r.keep.contains(k) { *v = false; } } }
                    report.push(format!("{id}|drop_addons"));
                } else if r.action == "prune" { let p = self.prune(&id, false); report.push(format!("{id}|prune|{}", p.fmt())); }
            }
        }
        report
    }

    pub fn state_hash(&self) -> String {
        let mut ids: Vec<&String> = self.mods.iter().map(|m| &m.id).filter(|i| self.is_attached(i)).collect();
        ids.sort();
        let mods: Vec<String> = ids.iter().map(|id| {
            let m = &self.mods[self.idx(id).unwrap()];
            let ad: Vec<&String> = m.addons.iter().filter(|(_, e)| **e).map(|(k, _)| k).collect(); // BTreeMap = deja sortat
            format!("{}:{}:{}:{}", id, m.hash, if m.anchor { 1 } else { 0 }, ad.iter().map(|s| s.as_str()).collect::<Vec<_>>().join(","))
        }).collect();
        let mut links: Vec<String> = self.attached.iter().filter(|(c, _)| ids.contains(&c)).map(|(c, a)| format!("{}.{}>{}.{}", a.parent, a.parent_port, c, a.child_port)).collect();
        links.sort();
        hash_key(&format!("{}\n--\n{}", mods.join("\n"), links.join("\n")))
    }
}
