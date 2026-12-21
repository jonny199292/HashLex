// Indexare pe sabloane cu masca (far%%%%%, Fr%%%%): filtrare pe schelet + completare constransa cu modelul pe litere
// (inainte + inapoi). Poate forma cuvinte noi, invata si forme gresite, are tabel de corectii.
import { TabularLM } from "./tabular.js";

const EPS = 1e-6, T = 0.15;
const bitmask = (s) => { let m = 0; for (const c of s) if (c >= "a" && c <= "z") m |= 1 << (c.charCodeAt(0) - 97); return m; };
export const skeleton = (w, k = 2, m = 2) => `${w.length}|${w.slice(0, k)}|${w.slice(-m)}|${bitmask(w).toString(2)}`;

export class TemplateIndex {
  constructor(words = []) {
    this.lex = new Map(); // cuvant -> {count, status: seed|learned|ok|wrong}
    this.corrections = new Map(); // gresit -> corect
    for (const w of words) this._add(w, "seed", 1);
    this._train();
  }
  static _check(w) { if (!/^[a-z]+$/.test(w)) throw new Error(`cuvant invalid: ${w}`); }
  _add(w, status, count) { w = w.toLowerCase(); TemplateIndex._check(w); const e = this.lex.get(w); if (e) { e.count += count; if (status !== "seed") e.status = status; } else this.lex.set(w, { count, status }); }
  _train() {
    const lines = []; for (const [w, e] of [...this.lex].sort((a, b) => (a[0] < b[0] ? -1 : 1))) if (e.status !== "wrong") for (let i = 0; i < Math.min(e.count, 5); i++) lines.push(w);
    this.fwd = new TabularLM().train(lines); this.bwd = new TabularLM().train(lines.map((w) => [...w].reverse().join("")));
    this.letters = this.fwd.id2sym.slice(2).filter((c) => /^[a-z]$/.test(c));
  }
  // invata si forme gresite: intra in lexicon si in modele exact ca orice cuvant
  learn(word, { count = 1, status = "learned" } = {}) { this._add(word, status, count); this._train(); }
  // tabel de corectii: gresit -> corect; forma gresita nu mai antreneaza modelul, cea corecta e intarita
  correct(wrong, right) {
    wrong = wrong.toLowerCase(); right = right.toLowerCase(); TemplateIndex._check(wrong); TemplateIndex._check(right);
    this._add(wrong, "wrong", 0); this.lex.get(wrong).status = "wrong"; this._add(right, "ok", 2);
    this.corrections.set(wrong, right); this._train();
  }
  _fix(w) { return this.corrections.get(w) ?? w; }

  static _fits(w, pat) { return w.length === pat.length && [...pat].every((c, i) => c === "%" || c === w[i]); }
  // filtrare: sablon + litere obligatorii (has) + litere interzise (forbid), pe masca de biti
  match(pattern, { has = "", forbid = "" } = {}) {
    const pat = pattern.toLowerCase(), h = bitmask(has), f = bitmask(forbid), out = [];
    for (const [w, e] of this.lex) {
      if (e.status === "wrong" || !TemplateIndex._fits(w, pat)) continue;
      const m = bitmask(w); if ((m & h) !== h || (m & f) !== 0) continue;
      out.push(w);
    }
    return out.sort();
  }
  _logp(model, w) {
    let s = 0; const ids = [];
    for (let i = 0; i < w.length; i++) {
      const id = model.sym2id.get(w[i]); if (id === undefined) { s += Math.log(EPS); continue; }
      const p = model.probs(ids, i, T).find((x) => x.sym === id); s += Math.log(Math.max(p ? p.prob : 0, EPS)); ids.push(id);
    }
    const e = model.probs(ids, w.length, T).find((x) => x.sym === 1); return s + Math.log(Math.max(e ? e.prob : 0, EPS));
  }
  wordScore(w) { const fwd = this._logp(this.fwd, w), bwd = this._logp(this.bwd, [...w].reverse().join("")); return { fwd, bwd, total: fwd + bwd }; }

  // beam search constrans de sablon: litera fixa = forțata, % = alfabetul; atentie moale (EPS) => niciodata fundatura
  _generate(pat, { has, forbid, beam }) {
    const f = bitmask(forbid); let beams = [{ w: "", s: 0, ids: [] }];
    for (let i = 0; i < pat.length; i++) {
      const next = [];
      for (const b of beams) {
        const ps = this.fwd.probs(b.ids, i, T), pr = (c) => { const id = this.fwd.sym2id.get(c); const p = ps.find((x) => x.sym === id); return Math.max(p ? p.prob : 0, EPS); };
        const letters = pat[i] === "%" ? this.letters.filter((c) => !(f & (1 << (c.charCodeAt(0) - 97)))) : [pat[i]];
        for (const c of letters) { const id = this.fwd.sym2id.get(c); next.push({ w: b.w + c, s: b.s + Math.log(pr(c)), ids: id === undefined ? b.ids : [...b.ids, id] }); }
      }
      beams = next.sort((a, b) => b.s - a.s || (a.w < b.w ? -1 : 1)).slice(0, beam);
    }
    const h = bitmask(has);
    return beams.filter((b) => (bitmask(b.w) & h) === h);
  }

  complete(pattern, { has = "", forbid = "", K = 5, beam = 24 } = {}) {
    const pat = pattern.toLowerCase(), known = this.match(pat, { has, forbid }), res = new Map();
    const push = (w, source, from = null) => {
      const fixed = this._fix(w); if (!TemplateIndex._fits(fixed, pat) || res.has(fixed)) return;
      const sc = this.wordScore(fixed), e = this.lex.get(fixed);
      res.set(fixed, { word: fixed, source, novel: !e || e.status === "wrong", corrected_from: from, count: e ? e.count : 0, ...sc });
    };
    for (const w of known) push(w, "lexicon", this.corrections.has(w) ? w : null);
    for (const b of this._generate(pat, { has, forbid, beam })) push(b.w, "generated", this.corrections.has(b.w) ? b.w : null);
    const results = [...res.values()].sort((a, b) => (b.source === "lexicon") - (a.source === "lexicon") || b.count - a.count || b.total - a.total || (a.word < b.word ? -1 : 1)).slice(0, K);
    return { pattern: pat, before_mask: this.match(pat).length, after_mask: known.length, results };
  }

  exportState() { return { words: [...this.lex], corrections: [...this.corrections] }; }
  importState(s) { this.lex = new Map(s.words); this.corrections = new Map(s.corrections); this._train(); }
}
