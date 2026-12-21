// "Voce interioara": propose -> parse -> score -> critique -> promote / quarantine / prune, cu ponderi provizorii.
// Intrarile noi (din input sau auto-generate) NU intra in modelul principal; doar omul (accept) le duce la "verified".
import { validateMorphology, castVotes, tally, votesText } from "./morphology.js";

export const TRUST = { quarantine: 0.2, provisional: 0.5, verified: 1.0, auto: 0.15 };
export const CFG = { decay: 0.98, promoteAt: 0.7, keepAt: 0.55, minForm: 0.5, minFormKeep: 0.6, minVariantRes: 0.45, trialsToPromote: 2, maxFails: 3, maxTicks: 3, ttl: 12, budget: 0.15, voting: true }; // voting: three voters (form, tables, context), majority decides

export const fitness = ({ parse_ok, resonance, novelty, loop }) => 0.45 * parse_ok + 0.30 * resonance + 0.25 * novelty - 0.60 * loop;

export class NeuronStore {
  constructor() { this.nodes = new Map(); this.now = 0; this.edges = new Map(); this.journal = []; this.blocked = []; }
  wEff(n) { return n.wBase * n.factor * CFG.decay ** (this.now - n.last); }
  _node(word, trust, parent) {
    if (this.nodes.has(word)) return null;
    const n = { key: word, trust, factor: TRUST[trust], wBase: 1, trials: 0, fails: 0, settled: false, spawned: false, created: this.now, last: this.now, parent: parent ?? null, auto: trust === "auto" };
    n.trust = trust === "auto" ? "quarantine" : trust; this.nodes.set(word, n); return n;
  }
  // cuvinte din textul utilizatorului care nu sunt in lexiconul verificat -> carantina (0.20)
  // pondere dialectala = suma w_eff a nodurilor neconfirmate / (marime baza + aceeasi suma)
  dialectShare(baseCount) { let d = 0; for (const n of this.nodes.values()) if (n.trust !== "verified") d += this.wEff(n); return d / (baseCount + d || 1); }
  // TTL: nodurile neverificate mai vechi de CFG.ttl ture dispar; cele verificate raman
  expire() { let k = 0; for (const [w, n] of this.nodes) if (n.trust !== "verified" && this.now - n.created > CFG.ttl) { this.nodes.delete(w); k++; } return k; }
  ingest(text, known) {
    this.now++; this.expire(); const added = []; this.blocked = [];
    const all = text.toLowerCase().match(/[a-z]+/g) ?? [], nb = all.filter((x) => known.has(x)).length; // known words in the same text = context for the context voter
    for (const w of all) if (!known.has(w) && !this.nodes.has(w)) {
      if (this.dialectShare(known.size) >= CFG.budget) { this.blocked.push(w); continue; } // bugetul de carantina e plin
      const nd = this._node(w, "quarantine", null); if (nd) { if (all.length > 1) nd.nb = nb; added.push(w); } // a one-word message has no context: the context voter abstains (counts yes)
    }
    return added;
  }
  touch(a, b) { const k = `${a}>${b}`; this.edges.set(k, { n: (this.edges.get(k)?.n ?? 0) + 1, at: this.now }); }
  accept(word) { const n = this.nodes.get(word); if (n) { n.trust = "verified"; n.factor = TRUST.verified; n.fails = 0; n.last = this.now; } return !!n; }
  reject(word) { const n = this.nodes.get(word); if (n) { n.fails++; n.settled = false; n.factor *= 0.5; if (n.fails >= CFG.maxFails) this.nodes.delete(word); } }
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

// o runda de max maxTicks verificari pe nodurile neconfirmate si ne-rezolvate; fiecare verifica un nod si propune max o varianta auto
export function innerLoop(store, ti, { maxTicks = CFG.maxTicks } = {}) {
  const pending = [...store.nodes.values()].filter((n) => n.trust !== "verified" && !n.settled)
    .sort((a, b) => (a.trust === "provisional") - (b.trust === "provisional") || a.trials - b.trials || a.created - b.created).slice(0, maxTicks);
  const out = [];
  for (const n of pending) {
    const morph = /^[a-z]{2,12}$/.test(n.key) ? validateMorphology(n.key) : { ok: false, score: 0, reason: "bad_length" };
    const parse_ok = morph.ok ? morph.score : 0;
    const resonance = morph.ok ? resonanceOf(ti, n.key) : 0;
    // cap novelty at trial 2 (0.5) so repeated idle ticks do not decay and delete valid words
    const novelty = 1 / (1 + Math.min(n.trials, 1));
    const f = fitness({ parse_ok, resonance, novelty, loop: 0 }); n.trials++; n.last = store.now;
    let action = "keep";
    const votes = castVotes({ ok: morph.ok, formScore: parse_ok, resonance, neighbors: n.auto && n.parent ? 1 : n.nb }), tl = tally(votes); // nb undefined = lone word: the context voter abstains
    if (CFG.voting !== false && tl.majority !== "tie") { // no majority (a voter abstained): the weighted fitness below breaks the tie
      if (tl.majority === "accept") { n.fails = 0; if (n.trials >= CFG.trialsToPromote) { if (n.trust === "quarantine") { n.trust = "provisional"; n.factor = TRUST.provisional; action = "promote"; } n.settled = true; } }
      else { n.fails++; n.settled = false; action = n.fails >= CFG.maxFails ? "prune" : "fail"; }
    } else if (!morph.ok || parse_ok < CFG.minForm || f < CFG.keepAt) { n.fails++; n.settled = false; action = n.fails >= CFG.maxFails ? "prune" : "fail"; }
    else if (f >= CFG.promoteAt) { n.fails = 0; if (n.trials >= CFG.trialsToPromote) { if (n.trust === "quarantine") { n.trust = "provisional"; n.factor = TRUST.provisional; action = "promote"; } n.settled = true; } }
    else if (parse_ok < CFG.minFormKeep) { n.fails++; n.settled = false; action = n.fails >= CFG.maxFails ? "prune" : "fail"; }
    else if (n.trials >= CFG.trialsToPromote) { n.settled = true; }
    // varianta auto: doar din cuvinte introduse de om (fara nepoti/lanturi), max o incercare per parinte, varianta trebuie sa fie valida morfologic
    let variant = null;
    if (!n.auto && !n.spawned && morph.ok && parse_ok >= CFG.minFormKeep && resonance >= CFG.minVariantRes && n.key.length >= 4) {
      n.spawned = true;
      const r = ti.complete(n.key.slice(0, 2) + "%".repeat(n.key.length - 2), { K: 3 }).results.find((x) => x.word !== n.key && x.novel && validateMorphology(x.word).score >= CFG.minFormKeep);
      if (r) { const loop = store.nodes.has(r.word) ? 1 : 0; variant = { word: r.word, loop, fitness: fitness({ parse_ok: 1, resonance: resonanceOf(ti, r.word), novelty: 1, loop }) }; if (!loop) store._node(r.word, "auto", n.key); }
    }
    store.touch(n.parent ?? "input", n.key);
    const res = { key: n.key, trial: n.trials, parse_ok: +parse_ok.toFixed(2), resonance: +resonance.toFixed(3), novelty: +novelty.toFixed(3), fitness: +f.toFixed(3), votes: votesText(votes), action, w_eff: +store.wEff(n).toFixed(3), variant };
    store.journal.push(res); out.push(res);
    if (action === "prune") store.nodes.delete(n.key);
  }
  return out;
}
