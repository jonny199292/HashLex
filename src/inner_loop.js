// "Voce interioara": propose -> parse -> score -> critique -> promote / quarantine / prune, cu ponderi provizorii.
// Intrarile noi (din input sau auto-generate) NU intra in modelul principal; doar omul (accept) le duce la "verified".
export const TRUST = { quarantine: 0.2, provisional: 0.5, verified: 1.0, auto: 0.15 };
export const CFG = { decay: 0.98, promoteAt: 0.7, trialsToPromote: 2, maxFails: 3, maxTicks: 3, ttl: 12, budget: 0.15 };

export const fitness = ({ parse_ok, resonance, novelty, loop }) => 0.45 * parse_ok + 0.30 * resonance + 0.25 * novelty - 0.60 * loop;

export class NeuronStore {
  constructor() { this.nodes = new Map(); this.now = 0; this.edges = new Map(); this.journal = []; this.blocked = []; }
  wEff(n) { return n.wBase * n.factor * CFG.decay ** (this.now - n.last); }
  _node(word, trust, parent) {
    if (this.nodes.has(word)) return null;
    const n = { key: word, trust, factor: TRUST[trust], wBase: 1, trials: 0, fails: 0, created: this.now, last: this.now, parent: parent ?? null, auto: trust === "auto" };
    n.trust = trust === "auto" ? "quarantine" : trust; this.nodes.set(word, n); return n;
  }
  // cuvinte din textul utilizatorului care nu sunt in lexiconul verificat -> carantina (0.20)
  // pondere dialectala = suma w_eff a nodurilor neconfirmate / (marime baza + aceeasi suma)
  dialectShare(baseCount) { let d = 0; for (const n of this.nodes.values()) if (n.trust !== "verified") d += this.wEff(n); return d / (baseCount + d || 1); }
  // TTL: nodurile neverificate mai vechi de CFG.ttl ture dispar; cele verificate raman
  expire() { let k = 0; for (const [w, n] of this.nodes) if (n.trust !== "verified" && this.now - n.created > CFG.ttl) { this.nodes.delete(w); k++; } return k; }
  ingest(text, known) {
    this.now++; this.expire(); const added = []; this.blocked = [];
    for (const w of text.toLowerCase().match(/[a-z]+/g) ?? []) if (!known.has(w) && !this.nodes.has(w)) {
      if (this.dialectShare(known.size) >= CFG.budget) { this.blocked.push(w); continue; } // bugetul de carantina e plin
      if (this._node(w, "quarantine", null)) added.push(w);
    }
    return added;
  }
  touch(a, b) { const k = `${a}>${b}`; this.edges.set(k, { n: (this.edges.get(k)?.n ?? 0) + 1, at: this.now }); }
  accept(word) { const n = this.nodes.get(word); if (n) { n.trust = "verified"; n.factor = TRUST.verified; n.fails = 0; n.last = this.now; } return !!n; }
  reject(word) { const n = this.nodes.get(word); if (n) { n.fails++; n.factor *= 0.5; if (n.fails >= CFG.maxFails) this.nodes.delete(word); } }
  prune() { for (const [k, n] of this.nodes) if (n.trust !== "verified" && (n.fails >= CFG.maxFails || this.wEff(n) < 0.01)) this.nodes.delete(k); }
  // graful pentru desen: doar cele mai active N noduri
  graph(N = 150) {
    const nodes = [...this.nodes.values()].sort((a, b) => this.wEff(b) - this.wEff(a)).slice(0, N);
    const keys = new Set(nodes.map((n) => n.key));
    return { nodes: nodes.map((n) => ({ key: n.key, trust: n.trust, w: +this.wEff(n).toFixed(4), trials: n.trials })), edges: [...this.edges].filter(([k]) => k.split(">").every((x) => keys.has(x))).map(([k, e]) => ({ k, ...e })) };
  }
  exportState() { return { now: this.now, nodes: [...this.nodes], edges: [...this.edges] }; }
  importState(s) { this.now = s.now; this.nodes = new Map(s.nodes); this.edges = new Map(s.edges); }
}

// rezonanta in [0,1]: 1 - |log-probabilitate medie pe litera (fwd+bwd)| / |log(prob. minima)|; ~0.9 pentru cuvinte plauzibile, ~0 pentru litere fara legatura cu tabelele
export const resonanceOf = (ti, w) => { const s = ti.wordScore(w); return Math.max(0, 1 - Math.abs(s.total / (2 * (w.length + 1))) / Math.abs(Math.log(1e-6))); };

// o runda de max maxTicks verificari pe nodurile neconfirmate; fiecare verifica un nod si propune o varianta auto (carantina 0.15)
export function innerLoop(store, ti, { maxTicks = CFG.maxTicks } = {}) {
  const pending = [...store.nodes.values()].filter((n) => n.trust !== "verified").sort((a, b) => a.trials - b.trials || a.created - b.created).slice(0, maxTicks);
  const out = [];
  for (const n of pending) {
    const parse_ok = /^[a-z]{2,12}$/.test(n.key) ? 1 : 0, resonance = parse_ok ? resonanceOf(ti, n.key) : 0, novelty = 1 / (1 + n.trials);
    const f = fitness({ parse_ok, resonance, novelty, loop: 0 }); n.trials++; n.last = store.now;
    let action = "keep";
    if (f >= CFG.promoteAt) { if (n.trials >= CFG.trialsToPromote && n.trust === "quarantine") { n.trust = "provisional"; n.factor = TRUST.provisional; action = "promote"; } }
    else { n.fails++; action = n.fails >= CFG.maxFails ? "prune" : "fail"; }
    // varianta auto: completeaza sablonul (primele 2 litere + %) si o testeaza ca propunere separata
    let variant = null;
    if (parse_ok && resonance >= 0.3 && n.key.length >= 4) { // doar parintii care rezoneaza produc variante: fara asta gunoiul isi inmulteste singur "dialectul"
      const r = ti.complete(n.key.slice(0, 2) + "%".repeat(n.key.length - 2), { K: 3 }).results.find((x) => x.word !== n.key && x.novel);
      if (r) { const loop = store.nodes.has(r.word) ? 1 : 0; variant = { word: r.word, loop, fitness: fitness({ parse_ok: 1, resonance: resonanceOf(ti, r.word), novelty: 1, loop }) }; if (!loop) store._node(r.word, "auto", n.key); }
    }
    store.touch(n.parent ?? "input", n.key);
    const res = { key: n.key, trial: n.trials, parse_ok, resonance: +resonance.toFixed(3), novelty: +novelty.toFixed(3), fitness: +f.toFixed(3), action, w_eff: +store.wEff(n).toFixed(3), variant };
    store.journal.push(res); out.push(res);
    if (action === "prune") store.nodes.delete(n.key);
  }
  return out;
}
