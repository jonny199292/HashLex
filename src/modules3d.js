// Etapa 3: module 3D snap + addons + out_rules. Nucleu minim (id, porturi, out), restul addons.
// Niveluri: 1 = porturi (snap), 11 = out_rules, 111 = addons.
import { hashKey } from "./core.js";

export const R = (status, extra = {}) => ({ status, ...extra });

// ---- out_rules ca reguli parsate: "camp op valoare" ----
const RULE_RE = /^\s*([A-Za-z_][A-Za-z0-9_]*)\s*(>=|<=|==|!=|>|<)\s*(.+?)\s*$/;
export function parseRule(when) {
  const m = RULE_RE.exec(when);
  if (!m) throw new Error(`out_rule invalida: "${when}"`);
  let v = m[3];
  if (v === "true") v = true; else if (v === "false") v = false;
  else if (v !== "" && !Number.isNaN(Number(v))) v = Number(v);
  else v = v.replace(/^["']|["']$/g, "");
  return { field: m[1], op: m[2], value: v };
}
export function testRule(p, ctx) {
  if (!(p.field in ctx)) return false; // camp necunoscut in context: regula nu se declanseaza
  const a = ctx[p.field], b = p.value;
  switch (p.op) {
    case ">": return a > b; case "<": return a < b; case ">=": return a >= b;
    case "<=": return a <= b; case "==": return a === b; case "!=": return a !== b;
  }
}
export function triggered(mod, ctx) {
  return (mod.out_rules || []).filter((r) => testRule(parseRule(r.when), ctx));
}

// ---- porturi ----
const axisOpposite = (a, b) => a[0] === b[0] && a[1] !== b[1] && "+-".includes(a[1]) && "+-".includes(b[1]);
const roleOpposite = (a, b) => a !== b;

export function moduleHash(m) {
  const ports = (m.ports || []).map((p) => `${p.role}${p.axis}[${[...p.accepts].sort()}]${p.clearance}`).sort();
  return hashKey(`${m.type}|${ports.join(";")}`);
}

export class Assembly {
  constructor() {
    this.modules = new Map(); // id -> modul (copie)
    this.attached = new Map(); // childId -> {parent, parentPort, childPort}
    this.anchorId = null;
  }

  addModule(mod) {
    if (this.modules.has(mod.id)) return R("REJECT", { reason: "duplicate_id" });
    if (mod.anchor && this.anchorId) return R("REJECT", { reason: "second_anchor", detail: this.anchorId });
    const m = structuredClone(mod);
    m.hash = moduleHash(m); m.mask = "111";
    for (const p of m.ports || []) p.occupied_by = null;
    this.modules.set(m.id, m);
    if (m.anchor) this.anchorId = m.id;
    return R("OK", { id: m.id, lookupKey: `${m.mask}:${m.hash}` });
  }

  isAttached(id) { return id === this.anchorId || this.attached.has(id); }
  ancestors(id) { const out = []; let c = id; while (this.attached.has(c)) { c = this.attached.get(c).parent; out.push(c); } return out; }
  children(id) { return [...this.attached].filter(([, v]) => v.parent === id).map(([k]) => k); }
  subtree(id) { const out = []; const st = [id]; while (st.length) { const c = st.pop(); out.push(c); st.push(...this.children(c)); } return out; }

  // parent (deja atasat) <- child. Ordinea verificarilor: structura, porturi (nivel 1), out_rules (nivel 11).
  snap(parentId, parentPortId, childId, childPortId, { gap = 0, ctx = {} } = {}) {
    const P = this.modules.get(parentId), C = this.modules.get(childId);
    if (!P || !C) return R("REJECT_SNAP", { reason: "unknown_module" });
    if (!this.anchorId) return R("REJECT_SNAP", { reason: "no_anchor" });
    // bucle / ordine
    if (this.isAttached(childId)) {
      if (childId === parentId || this.ancestors(parentId).includes(childId))
        return R("REJECT_SNAP", { reason: "loop_detected", detail: `${parentId} -> ${childId}` });
      return R("REJECT_SNAP", { reason: "already_attached", detail: childId });
    }
    if (!this.isAttached(parentId)) return R("REJECT_SNAP", { reason: "parent_not_attached", detail: parentId });
    const pp = P.ports.find((p) => p.id === parentPortId), cp = C.ports.find((p) => p.id === childPortId);
    if (!pp || !cp) return R("REJECT_SNAP", { reason: "unknown_port" });
    if (pp.occupied_by !== null || cp.occupied_by !== null) return R("REJECT_SNAP", { reason: "port_occupied" });
    if (!roleOpposite(pp.role, cp.role)) return R("REJECT_SNAP", { reason: "role_not_opposite" });
    if (!axisOpposite(pp.axis, cp.axis)) return R("REJECT_SNAP", { reason: "axis_not_opposite" });
    if (!pp.accepts.includes(C.type) || !cp.accepts.includes(P.type)) return R("REJECT_SNAP", { reason: "type_not_accepted" });
    if (gap > Math.min(pp.clearance, cp.clearance)) return R("REJECT_SNAP", { reason: "clearance_exceeded" });
    const rej = [...triggered(P, ctx), ...triggered(C, ctx)].find((r) => r.action === "reject_snap");
    if (rej) return R("REJECT_SNAP", { reason: "out_rule", detail: rej.when });
    pp.occupied_by = childId; cp.occupied_by = parentId;
    this.attached.set(childId, { parent: parentId, parentPort: parentPortId, childPort: childPortId });
    return R("SNAPPED", { parentPort: parentPortId, childPort: childPortId });
  }

  // Elimina un modul. Ancora nu se taie; un modul cu descendenti nu se taie fara cascade (ar orfana).
  prune(id, { cascade = false } = {}) {
    if (!this.modules.has(id)) return R("REFUSED", { reason: "unknown_module" });
    if (id === this.anchorId) return R("REFUSED", { reason: "anchor_protected" });
    const sub = this.subtree(id);
    if (sub.length > 1 && !cascade) return R("REFUSED", { reason: "orphan_risk", detail: sub.slice(1) });
    for (const s of sub) {
      const at = this.attached.get(s);
      if (at) {
        const par = this.modules.get(at.parent); // poate fi deja sters (cascade)
        const pp = par && par.ports.find((p) => p.id === at.parentPort); if (pp) pp.occupied_by = null;
        this.attached.delete(s);
      }
      this.modules.delete(s);
    }
    return R("PRUNED", { removed: sub });
  }

  // Aplica out_rules pe baza unui context per modul: LOD taie addons, prune doar frunze (sau refuza).
  tick(ctxOf) {
    const report = [];
    for (const [id, m] of [...this.modules]) {
      if (!this.modules.has(id)) continue;
      const ctx = ctxOf(id) || {};
      for (const r of triggered(m, ctx)) {
        if (r.action === "drop_addons") {
          const keep = r.keep || [];
          for (const k of Object.keys(m.addons || {})) if (!keep.includes(k)) m.addons[k].enabled = false;
          report.push({ id, action: "drop_addons" });
        } else if (r.action === "prune") report.push({ id, action: "prune", ...this.prune(id) });
      }
    }
    return report;
  }

  // Hash de stare: determinist, independent de ordinea in care s-au adaugat modulele/snap-urile.
  stateHash() {
    const ids = [...this.modules.keys()].filter((i) => this.isAttached(i)).sort();
    const mods = ids.map((id) => {
      const m = this.modules.get(id);
      const ad = Object.entries(m.addons || {}).filter(([, v]) => v.enabled).map(([k]) => k).sort();
      return `${id}:${m.hash}:${m.anchor ? 1 : 0}:${ad}`;
    });
    const links = [...this.attached].filter(([c]) => ids.includes(c))
      .map(([c, v]) => `${v.parent}.${v.parentPort}>${c}.${v.childPort}`).sort();
    return hashKey(mods.join("\n") + "\n--\n" + links.join("\n"));
  }
}
