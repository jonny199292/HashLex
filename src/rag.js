// Small RAG for the table model: inverted index (stem -> postings, TF-IDF + adjacent-pair bonus) for retrieval,
// then the word-level table model is trained ONLY on the retrieved sentences to write the answer. No fact comes from anywhere else.
import { WordLM } from "./word_tabular.js";

export const STOP = new Set("a an the of to in on at by for with from and or but not no is are was were be been am do does did can could will would should it its this that these those i you he she we they me my your our their what who whom whose which when where why how there here as if than then so about into over under up down out off also very just explain tell show give mean means describe define please know".split(" "));
export const tokens = (s) => String(s).toLowerCase().match(/[a-z0-9]+/g) ?? [];
export const stem = (w) => (w.length > 5 && w.endsWith("ies") ? w.slice(0, -3) + "y" : w.length > 5 && w.endsWith("ing") ? w.slice(0, -3) : w.length > 3 && w.endsWith("s") && !w.endsWith("ss") ? w.slice(0, -1) : w);
export const contentStems = (s) => [...new Set(tokens(s).filter((w) => !STOP.has(w)).map(stem))];
const sentences = (text) => (String(text).match(/[^.?!]+[.?!]?/g) ?? []).map((x) => x.trim()).filter(Boolean);
const lmTokens = (s) => s.toLowerCase().replace(/([.,?!;:])/g, " $1 ").split(/\s+/).filter(Boolean);
const detok = (s) => s.replace(/ ([,.?!;:])/g, "$1");

export class DocIndex {
  constructor(docs = []) { this.docs = []; this.post = new Map(); docs.forEach((d) => this.add(d)); }
  add({ id, title = "", text, url = "", origin = "local" }) {
    const di = this.docs.length, seq = tokens(title + " " + text).filter((w) => !STOP.has(w)).map(stem), tf = new Map();
    for (const s of seq) tf.set(s, (tf.get(s) ?? 0) + 1);
    this.docs.push({ id, title, text, url, origin, seq, len: seq.length, sents: sentences(text) });
    for (const [s, n] of tf) { if (!this.post.has(s)) this.post.set(s, new Map()); this.post.get(s).set(di, n); }
    return this;
  }
  idf(s) { const df = this.post.get(s)?.size ?? 0; return Math.log(1 + this.docs.length / Math.max(df, 0.5)); } // unseen words get the largest idf: they lower coverage
  search(query, { k = 3, minCoverage = 0.5 } = {}) {
    const qs = contentStems(query); if (!qs.length) return { hits: [], reason: "no content words", query: qs };
    const total = qs.reduce((a, s) => a + this.idf(s), 0), scores = new Map(), matched = new Map();
    for (const s of qs) for (const [di, n] of this.post.get(s) ?? []) { scores.set(di, (scores.get(di) ?? 0) + this.idf(s) * (1 + Math.log(n))); (matched.get(di) ?? matched.set(di, []).get(di)).push(s); }
    const qseq = tokens(query).filter((w) => !STOP.has(w)).map(stem);
    const hits = [...scores].map(([di, sc]) => {
      const d = this.docs[di]; let bonus = 0;
      for (let i = 0; i + 1 < qseq.length; i++) for (let j = 0; j + 1 < d.seq.length; j++) if (d.seq[j] === qseq[i] && d.seq[j + 1] === qseq[i + 1]) { bonus += 0.5 * Math.min(this.idf(qseq[i]), this.idf(qseq[i + 1])); break; }
      const cov = matched.get(di).reduce((a, s) => a + this.idf(s), 0) / total;
      return { id: d.id, title: d.title, text: d.text, url: d.url, origin: d.origin, score: +((sc + bonus) / (1 + 0.1 * Math.log(d.len))).toFixed(4), coverage: +cov.toFixed(3), matched: matched.get(di), di };
    }).filter((h) => h.coverage >= minCoverage).sort((a, b) => b.score - a.score || (a.id < b.id ? -1 : 1)).slice(0, k);
    return { hits, reason: hits.length ? "ok" : "no passage covers enough of the question", query: qs };
  }
  // the best sentence plus the one after it (at most two), so "what does X do" gets the sentence that says what it does
  bestSentence(di, qs) { const set = new Set(qs), ss = this.docs[di].sents; let bi = 0, bs = -1; ss.forEach((s, i) => { const v = tokens(s).map(stem).filter((w) => set.has(w)).reduce((a, w) => a + this.idf(w), 0); if (v > bs) { bs = v; bi = i; } }); return ss.slice(bi, bi + 2).join(" "); }
}

// answer = retrieve, then let the word table model write from the retrieved sentences only; a 3-word window check guards the grounding
export function answer(index, query, { k = 3, minCoverage = 0.5, maxLen = 60 } = {}) {
  const r = index.search(query, { k, minCoverage });
  if (!r.hits.length) return { status: "no_answer", reason: r.reason, text: "", sources: [], cited: [], trace: { query: r.query } };
  const sources = r.hits.map((h, i) => ({ n: i + 1, id: h.id, title: h.title, url: h.url, origin: h.origin, score: h.score, coverage: h.coverage, sentence: index.bestSentence(h.di, r.query) }));
  const toks = sources.map((s) => lmTokens(s.sentence)), lm = new WordLM({ soft: 0.1 }).train(toks.map((t) => ({ ctx: "retrieved", text: t.join(" ") })));
  const g = lm.generate(toks[0].slice(0, 2).join(" "), "retrieved", { maxLen });
  const out = g.text.split(" "), wins = (a) => a.length < 3 ? [a.join(" ")] : a.slice(0, a.length - 2).map((_, i) => a.slice(i, i + 3).join(" "));
  const pool = toks.map((t) => new Set(wins(t))), grounded = wins(out).every((w) => pool.some((p) => p.has(w))) && /[.?!]$/.test(out.at(-1));
  const text = grounded ? g.text : toks[0].join(" "), used = lmTokens(text), cited = sources.filter((_, i) => wins(used).some((w) => pool[i].has(w))).map((s) => s.n);
  return { status: "ok", mode: grounded ? "generated" : "extractive_fallback", text: detok(text), sources, cited, trace: { query: r.query, stop: g.stop, steps: g.steps.length } };
}

// ---- web results as a temporary RAG source (never merged into the local index) ----
// keep only complete sentences: drop a first sentence that starts mid-sentence (lowercase) and a last one that was cut off
export function cleanSnippet(s) {
  const t = String(s ?? "").replace(/\[[^\]]*\]/g, " ").replace(/[()"\u201c\u201d]/g, " ").replace(/\s+/g, " ").replace(/ ([,.;:!?])/g, "$1").trim();
  const parts = (t.match(/[^.!?]+[.!?]+(?=\s|$)/g) ?? []).map((x) => x.trim());
  return parts.filter((x, i) => !(i === 0 && /^[a-z]/.test(x))).join(" ");
}
export const webDocs = (results, source = "web") => (results ?? []).map((r, i) => { const text = cleanSnippet(r.snippet); return text ? { id: "web" + (i + 1), title: String(r.title ?? ""), text, url: String(r.url ?? ""), origin: source } : null; }).filter(Boolean);
export function answerFromWeb(query, results, { source = "web", ...opts } = {}) {
  const docs = webDocs(results, source);
  if (!docs.length) return { status: "no_answer", reason: "the results contain no complete sentence", text: "", sources: [], cited: [], origin: "web", trace: {} };
  return { ...answer(new DocIndex(docs), query, opts), origin: "web" };
}
