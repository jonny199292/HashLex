// School for the model: letters -> syllables -> words -> sentences. A stage unlocks only when the previous one
// has enough learned items, and an item is accepted only if its parts were learned in the stage below.
import { validateMorphology, classOf } from "./morphology.js";
export const STAGES = ["letters", "syllables", "words", "sentences"], THRESH = { letters: 26, syllables: 20, words: 15 };
const ON2 = new Set("bl br ch cl cr dr fl fr gl gr ph pl pr sc sh sk sl sm sn sp st sw th tr tw wh wr".split(" "));
const ON3 = new Set("str spr spl scr thr shr chr squ".split(" "));
export const ALPHABET = [..."abcdefghijklmnopqrstuvwxyz"];

// split a word at vowel groups: one consonant goes to the next syllable, a valid onset cluster goes whole, the rest stays as coda
export function syllabify(word) {
  const w = word.toLowerCase(), cls = classOf(w), groups = [...cls.matchAll(/V+/g)].map((m) => [m.index, m.index + m[0].length]);
  if (!groups.length) return [w];
  const cuts = [];
  for (let g = 0; g + 1 < groups.length; g++) {
    const a = groups[g][1], b = groups[g + 1][0], run = w.slice(a, b); let on = Math.min(run.length, 1);
    if (run.length >= 3 && ON3.has(run.slice(-3))) on = 3; else if (run.length >= 2 && ON2.has(run.slice(-2))) on = 2;
    cuts.push(b - on);
  }
  const out = []; let s = 0; for (const c of cuts) { out.push(w.slice(s, c)); s = c; } out.push(w.slice(s)); return out;
}

export class Curriculum {
  constructor(th = THRESH) { this.th = th; this.k = Object.fromEntries(STAGES.map((s) => [s, new Set()])); }
  count(s) { return this.k[s].size; }
  need(s) { return this.th[s] ?? Infinity; }
  open(s) { const i = STAGES.indexOf(s); return i === 0 || (this.count(STAGES[i - 1]) >= this.need(STAGES[i - 1]) && this.open(STAGES[i - 1])); }
  current() { return STAGES.find((s) => !this.open(STAGES[STAGES.indexOf(s) + 1] ?? "none") ) ?? "sentences"; }
  // the stage the model is "in": the last open one
  stage() { let cur = "letters"; for (const s of STAGES) if (this.open(s)) cur = s; return cur; }
  teach(stage, raw) {
    const item = raw.toLowerCase().trim(), fail = (reason, missing) => ({ ok: false, stage, item, reason, missing });
    if (!STAGES.includes(stage)) return fail("unknown stage");
    if (!this.open(stage)) { const p = STAGES[STAGES.indexOf(stage) - 1]; return fail(`stage "${stage}" is locked: learn ${this.need(p)} ${p} first (${this.count(p)}/${this.need(p)})`); }
    if (this.k[stage].has(item)) return { ok: true, stage, item, reason: "already known", again: true };
    let parts;
    if (stage === "letters") { if (!/^[a-z]$/.test(item)) return fail("a letter is a single a-z character"); }
    else if (stage === "syllables") {
      if (!/^[a-z]{1,4}$/.test(item)) return fail("a syllable has 1-4 letters");
      const m = validateMorphology(item); if (!m.ok) return fail("bad shape: " + m.reason);
      if ((classOf(item).match(/V+/g) ?? []).length !== 1) return fail("a syllable has exactly one vowel group");
      parts = [...item].filter((c, i, a) => a.indexOf(c) === i).filter((c) => !this.k.letters.has(c)); if (parts.length) return fail("unknown letters: " + parts.join(" "), parts);
    } else if (stage === "words") {
      if (!/^[a-z]{2,}$/.test(item)) return fail("a word has letters only, 2 or more");
      const m = validateMorphology(item); if (!m.ok) return fail("bad shape: " + m.reason);
      parts = syllabify(item).filter((s) => !this.k.syllables.has(s)); if (parts.length) return fail("unknown syllables: " + parts.join("-"), parts);
    } else {
      const toks = item.match(/[a-z]+/g) ?? []; if (toks.length < 2) return fail("a sentence has 2 or more words");
      parts = toks.filter((w) => !this.k.words.has(w)); if (parts.length) return fail("unknown words: " + [...new Set(parts)].join(", "), [...new Set(parts)]);
    }
    this.k[stage].add(item); return { ok: true, stage, item, reason: "learned" };
  }
  // teacher: next batch from pools; falls back to a lower stage when nothing in the target stage is eligible yet
  lesson(lex = [], sentences = [], n = { letters: 5, syllables: 8, words: 8, sentences: 2 }) {
    const target = STAGES.findIndex((s) => this.open(s) && (s === "sentences" || this.count(s) < this.need(s)));
    for (let si = Math.max(0, target); si >= 0; si--) {
      const s = STAGES[si]; let pool = [];
      if (s === "letters") pool = ALPHABET;
      else if (s === "syllables") { const c = new Map(); for (const w of lex) for (const y of syllabify(w)) c.set(y, (c.get(y) ?? 0) + 1); pool = [...c].sort((a, b) => b[1] - a[1] || a[0].length - b[0].length).map((x) => x[0]); }
      else if (s === "words") pool = [...lex].sort((a, b) => a.length - b.length);
      else pool = sentences;
      const got = []; for (const it of pool) { if (got.length >= n[s]) break; if (this.k[s].has(it)) continue; const r = this.teach(s, it); if (r.ok) got.push(it); }
      if (got.length) return { stage: s, items: got };
    }
    return { stage: null, items: [] };
  }
  skip(lex, sentences) { for (const c of ALPHABET) this.k.letters.add(c); for (const w of lex) { for (const y of syllabify(w)) this.k.syllables.add(y); this.k.words.add(w); } for (const s of sentences) this.k.sentences.add(s); }
  exportState() { return Object.fromEntries(STAGES.map((s) => [s, [...this.k[s]]])); }
  importState(o) { for (const s of STAGES) this.k[s] = new Set(o?.[s] ?? []); }
}
