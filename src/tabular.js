// LLM tabelar (experimental): tabele de context ordin 1/2/3 x 5 variante, scor agregat, trace complet.
// Fara dictionar de fraze: modelul stie doar numaratori (fereastra de max 3 simboluri -> urmatorul simbol, per varianta).
export const PAD = 0, EOS = 1;

export class TabularLM {
  // orders: ferestrele; variants: sloturi per (fereastra, simbol) = pozitia simbolului in cuvant (0..V-1, ultima = "V-1 sau mai mult")
  constructor({ orders = [1, 2, 3], variants = 5, priors = null, c0 = 1 } = {}) {
    this.orders = orders; this.V = variants; this.c0 = c0;
    this.priors = priors ?? orders.map((k) => 2 ** (k - 1)); // prioritate: fereastra mai lunga cantareste mai mult
    this.tables = orders.map(() => new Map()); // cheie INTREAGA (fereastra impachetata) -> rand
    this.sym2id = new Map(); this.id2sym = ["<pad>", "<eos>"]; this.B = 2; this.spaceId = -1;
  }

  _enc(ch) { const id = this.sym2id.get(ch); if (id === undefined) throw new Error(`simbol necunoscut: ${JSON.stringify(ch)}`); return id; }
  _key(ids, end, k) { let key = 0; for (let j = 0; j < k; j++) { const i = end - k + j; key = key * this.B + (i >= 0 ? ids[i] : PAD); } return key; }
  _adv(pos, id) { return id === this.spaceId ? 0 : pos + 1; }

  train(lines) {
    const chars = [...new Set(lines.join(""))].sort(); // ids deterministe, independente de ordinea corpusului
    chars.forEach((c) => { this.sym2id.set(c, this.id2sym.length); this.id2sym.push(c); });
    this.B = this.id2sym.length; this.spaceId = this.sym2id.get(" ") ?? -1;
    for (const line of lines) {
      const ids = [...line].map((c) => this._enc(c)); ids.push(EOS);
      let pos = 0;
      for (let i = 0; i < ids.length; i++) {
        const s = ids[i], v = Math.min(pos, this.V - 1);
        this.orders.forEach((k, t) => {
          const key = this._key(ids, i, k), tb = this.tables[t];
          let row = tb.get(key); if (!row) tb.set(key, (row = { tot: new Float64Array(this.V), syms: new Map() }));
          row.tot[v]++;
          let a = row.syms.get(s); if (!a) row.syms.set(s, (a = new Float64Array(this.V)));
          a[v]++;
        });
        pos = this._adv(pos, s);
      }
    }
    return this;
  }

  // Scor per candidat = suma peste tabele: prior_k * lambda_k * P_k(s | fereastra, varianta); lambda = increderea in context.
  score(ids, pos) {
    const v = Math.min(pos, this.V - 1), cand = new Map();
    this.orders.forEach((k, t) => {
      const key = this._key(ids, ids.length, k), row = this.tables[t].get(key);
      if (!row || row.tot[v] === 0) return; // context necunoscut: aceasta tabela adauga 0 (reziduu), cad pe ordinele mai mici
      const lambda = row.tot[v] / (row.tot[v] + this.c0);
      for (const [s, a] of row.syms) {
        if (a[v] === 0) continue;
        const p = a[v] / row.tot[v], contrib = this.priors[t] * lambda * p;
        let c = cand.get(s); if (!c) cand.set(s, (c = { sym: s, score: 0, parts: [] }));
        c.score += contrib; c.parts.push({ order: k, key, variant: v, p, lambda, prior: this.priors[t], contrib });
      }
    });
    return [...cand.values()].sort((a, b) => b.score - a.score || a.sym - b.sym); // tie-break: id mai mic
  }

  // Procente: scor normalizat la [0,1] (impartit la suma prioritatilor), apoi softmax cu temperatura T.
  // Fara normalizare scorurile (pana la ~sum(prior)) fac softmax-ul aproape 100% pe primul loc, indiferent de T.
  probs(ids, pos, T = 0.15) {
    const cands = this.score(ids, pos), norm = this.priors.reduce((x, y) => x + y, 0);
    if (!cands.length) return [];
    const mx = Math.max(...cands.map((c) => c.score / norm)); // stabilitate numerica
    const w = cands.map((c) => Math.exp((c.score / norm - mx) / T)), z = w.reduce((x, y) => x + y, 0);
    return cands.map((c, i) => ({ sym: c.sym, symbol: this.id2sym[c.sym], score: c.score, prob: w[i] / z }));
  }

  // Esantionare cu temperatura si PRNG cu seed (reproductibil). T mic ~ greedy.
  sample(prefix, { T = 0.15, seed = 1, maxLen = 60 } = {}) {
    let st = seed >>> 0; const rnd = () => { st = (st + 0x6d2b79f5) >>> 0; let t = st; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
    const ids = [...prefix].map((c) => this._enc(c)); let pos = 0; for (const id of ids) pos = this._adv(pos, id);
    const steps = [];
    for (let n = 0; n < maxLen; n++) {
      const ps = this.probs(ids, pos, T); if (!ps.length) break;
      let r = rnd(), pick = ps[ps.length - 1]; for (const p of ps) { if ((r -= p.prob) < 0) { pick = p; break; } }
      steps.push({ chosen: pick.symbol, prob: pick.prob, top: ps.slice(0, 3).map((p) => ({ symbol: p.symbol, prob: p.prob })) });
      if (pick.sym === EOS) break;
      ids.push(pick.sym); pos = this._adv(pos, pick.sym);
    }
    return { text: ids.map((i) => this.id2sym[i]).join(""), steps };
  }

  generate(prefix, { maxLen = 60 } = {}) {
    const ids = [...prefix].map((c) => this._enc(c)); let pos = 0;
    for (const id of ids) pos = this._adv(pos, id);
    const steps = []; let stop = "max_len";
    for (let n = 0; n < maxLen; n++) {
      const cands = this.score(ids, pos);
      if (!cands.length) { stop = "no_context"; break; }
      const best = cands[0];
      steps.push({ pos, variant: Math.min(pos, this.V - 1), symbol: this.id2sym[best.sym], score: best.score,
        runnerUp: cands[1] ? { symbol: this.id2sym[cands[1].sym], score: cands[1].score } : null, parts: best.parts });
      if (best.sym === EOS) { stop = "eos"; break; }
      ids.push(best.sym); pos = this._adv(pos, best.sym);
    }
    return { text: ids.map((i) => this.id2sym[i]).join(""), steps, stop };
  }

  stats() {
    return this.orders.map((k, t) => {
      let cells = 0; for (const r of this.tables[t].values()) for (const a of r.syms.values()) for (const x of a) if (x) cells++;
      return { order: k, rows: this.tables[t].size, cells, denseCells: this.B ** k * this.B * this.V };
    });
  }
}

export const DEMO_CORPUS = [
  ...Array(6).fill("hello world"), "hello there", "help me", "held up", "hold on", "he is here",
  "word", "work now", "wall", "low", "world", "world peace",
];
