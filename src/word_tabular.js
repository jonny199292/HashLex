// Nivelul 2: LLM tabelar pe CUVINTE (ferestre de 1-3 cuvinte) + tabela de context (subiect, cuvantul anterior).
// Aceeasi formula de scor ca in tabular.js: suma prior * lambda * P(cuvant | cheie, varianta).
import { PAD, EOS } from "./tabular.js";

export class WordLM {
  constructor({ orders = [1, 2, 3], variants = 5, c0 = 1, ctxPrior = 3, soft = null } = {}) {
    this.soft = soft; this.freq = new Map(); // soft: factor de atentie pentru candidati nevazuti in contextul curent (null = oprit, 0 = taiere dura)
    this.orders = orders; this.V = variants; this.c0 = c0;
    this.specs = [...orders.map((k) => ({ name: `w${k}`, k, level: k, prior: 2 ** (k - 1) })), { name: "ctx", k: 1, level: Math.max(...orders), prior: ctxPrior, ctx: true }];
    this.tables = this.specs.map(() => new Map());
    this.w2id = new Map(); this.id2w = ["<pad>", "<eos>"]; this.c2id = new Map(); this.B = 2;
  }
  _w(w) { const i = this.w2id.get(w); if (i === undefined) throw new Error(`cuvant necunoscut: ${w}`); return i; }
  _key(ids, end, sp, cid) {
    if (sp.ctx) return cid * this.B + (end - 1 >= 0 ? ids[end - 1] : PAD);
    let key = 0; for (let j = 0; j < sp.k; j++) { const i = end - sp.k + j; key = key * this.B + (i >= 0 ? ids[i] : PAD); } return key;
  }
  train(items) {
    [...new Set(items.flatMap((x) => x.text.split(/\s+/)))].sort().forEach((w) => { this.w2id.set(w, this.id2w.length); this.id2w.push(w); });
    [...new Set(items.map((x) => x.ctx))].sort().forEach((c, i) => this.c2id.set(c, i));
    this.B = this.id2w.length;
    for (const { ctx, text } of items) {
      const ids = text.split(/\s+/).map((w) => this._w(w)); ids.push(EOS); const cid = this.c2id.get(ctx);
      for (let i = 0; i < ids.length; i++) {
        this.freq.set(ids[i], (this.freq.get(ids[i]) || 0) + 1);
        const v = Math.min(i, this.V - 1);
        this.specs.forEach((sp, t) => {
          const key = this._key(ids, i, sp, cid), tb = this.tables[t];
          let row = tb.get(key); if (!row) tb.set(key, (row = { tot: new Float64Array(this.V), syms: new Map() }));
          row.tot[v]++; let a = row.syms.get(ids[i]); if (!a) row.syms.set(ids[i], (a = new Float64Array(this.V))); a[v]++;
        });
      }
    }
    return this;
  }
  score(ids, cid) {
    const v = Math.min(ids.length, this.V - 1), cand = new Map(); let ctxRow = null;
    this.specs.forEach((sp, t) => {
      const row = this.tables[t].get(this._key(ids, ids.length, sp, cid));
      if (sp.ctx) ctxRow = row || null;
      if (!row || row.tot[v] === 0) return;
      const lambda = row.tot[v] / (row.tot[v] + this.c0);
      for (const [s, a] of row.syms) if (a[v]) {
        let c = cand.get(s); if (!c) cand.set(s, (c = { sym: s, score: 0, parts: [] }));
        const contrib = sp.prior * lambda * (a[v] / row.tot[v]); c.score += contrib; c.parts.push({ table: sp.name, level: sp.level, variant: v, contrib });
      }
    });
    // atentie moale: daca tabela de context are rand si candidatul nu apare in el, scorul se inmulteste cu soft (0 = taiere dura)
    const out = [...cand.values()].map((c) => {
      const a = this.soft !== null && ctxRow && !ctxRow.syms.has(c.sym) ? this.soft : 1;
      return { ...c, a, final: a * c.score, ordersMatched: c.parts.length, maxLevel: Math.max(...c.parts.map((p) => p.level)), freq: this.freq.get(c.sym) || 0 };
    }).filter((c) => c.final > 0);
    // clasament in trepte: scor final, rezonanta (cate tabele sustin), specificitate (cel mai lung context), frecventa globala, id
    return out.sort((x, y) => (Math.abs(y.final - x.final) > 1e-9 ? y.final - x.final : 0) || y.ordersMatched - x.ordersMatched || y.maxLevel - x.maxLevel || y.freq - x.freq || x.sym - y.sym);
  }
  // guard (bucla de gandire minima): fara cuvant repetat, EOS doar dupa ".", lungime maxima
  generate(prefix, ctx, { maxLen = 20, guard = true } = {}) {
    const cid = this.c2id.get(ctx); if (cid === undefined) throw new Error(`context necunoscut: ${ctx}`);
    const ids = prefix.split(/\s+/).filter(Boolean).map((w) => this._w(w)), steps = []; let stop = "max_len";
    while (ids.length < maxLen) {
      const last = this.id2w[ids[ids.length - 1]];
      const ok = (c) => !guard || (c.sym === EOS ? last === "." || last === "?" || last === "!" : c.sym !== ids[ids.length - 1]);
      const cands = this.score(ids, cid).filter(ok);
      if (!cands.length) { stop = "no_context"; break; }
      steps.push({ word: this.id2w[cands[0].sym], score: cands[0].final, a: cands[0].a, ordersMatched: cands[0].ordersMatched, maxLevel: cands[0].maxLevel, parts: cands[0].parts });
      if (cands[0].sym === EOS) { stop = "eos"; break; }
      ids.push(cands[0].sym);
    }
    return { text: ids.map((i) => this.id2w[i]).join(" "), steps, stop };
  }
}
