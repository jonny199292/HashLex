// Inner-voice judge: "is this word good or not?" from word shape (CV skeleton + allowed clusters),
// affixes, table resonance and context. Pure JS, no dependencies. Returns a trace-like object.
export const VOWELS = new Set("aeiou"), THRESH = { promote: 0.6, reject: 0.3, trialsToPromote: 2 };
export const WEIGHTS = { form: 0.35, res: 0.35, ctx: 0.15, pen: 1 };
export const PREFIXES = ["un", "re", "pre", "dis", "over", "out", "mis"], SUFFIXES = ["able", "ness", "ment", "ing", "er", "ed", "ly", "s", "ion", "ful"];
const CL2 = new Set("bl br ch cl cr dr fl fr gl gr ph pl pr sc sh sk sl sm sn sp st sw th tr tw wh wr ck ct ft ld lf lk lm lp lt mp nd ng nk nt pt rb rd rf rk rm rn rp rs rt sk sp st ss tt ll ff nn rr mm dd gg pp bb zz cc kn lc ls nc ts xt".split(" "));
const CL3 = new Set("str spr spl scr thr shr chr squ nds nts ngs nks rst rts lds lts mps sts tch dge ght ngth rch rds rns lph mpl ngl nsw ppl rpl sch ttl xpl".split(" "));

// class of each letter: V vowel, C consonant (y is a vowel when not word-initial), S other
export const classOf = (w) => [...w].map((c, i) => (VOWELS.has(c) || (c === "y" && i > 0) ? "V" : /[a-z]/.test(c) ? "C" : "S")).join("");

export function validateMorphology(token) {
  const w = token.toLowerCase(), shape = classOf(w), reasons = []; let score = 1;
  if (!/^[a-z]+$/.test(w)) return { ok: false, score: 0, reason: "not_letters", shape, parts: null };
  if (!shape.includes("V")) return { ok: false, score: 0, reason: "no_vowel", shape, parts: null };
  if (/(.)\1\1/.test(w)) { score -= 0.6; reasons.push("triple_letter"); }
  let i = 0;
  for (const run of shape.match(/C+|V+/g)) {
    const s = w.slice(i, i + run.length); i += run.length;
    if (run[0] === "C") {
      if (run.length >= 4 && !s.split("").every((_, k, a) => k < 3 || CL3.has(s.slice(k - 2, k + 1)))) { score -= 0.9; reasons.push("C_run_" + s); }
      else if (run.length === 3 && !CL3.has(s)) { score -= 0.4; reasons.push("cluster3_" + s); }
      else if (run.length === 2 && !CL2.has(s)) { score -= 0.2; reasons.push("cluster2_" + s); }
    } else if (run.length >= 4) { score -= 0.3; reasons.push("V_run_" + s); }
  }
  // affix decomposition: prefix + root + suffix, root needs >= 3 letters and a vowel
  let pre = "", suf = "", root = w;
  for (const p of PREFIXES) if (root.startsWith(p) && root.length - p.length >= 3) { pre = p; root = root.slice(p.length); break; }
  for (const s of SUFFIXES.slice().sort((a, b) => b.length - a.length)) if (root.endsWith(s) && root.length - s.length >= 3 && [...root.slice(0, -s.length)].some((c) => VOWELS.has(c))) { suf = s; root = root.slice(0, -s.length); break; }
  if (pre || suf) { score += 0.1; reasons.push("affixes"); }
  score = Math.max(0, Math.min(1, score));
  return { ok: score > 0, score, reason: reasons.join(",") || "ok", shape, parts: { prefix: pre, root, suffix: suf } };
}

// context fit: 1 = shares a stem (>=4 letters) with an active context word, 0.5 = shares 3 letters or no context, 0 = unrelated
function ctxFit(w, ctx) {
  const words = ctx?.words ? [...ctx.words] : []; if (!words.length) return 0.5;
  let best = 0; for (const c of words) { if (c === w) continue; let k = 0; while (k < Math.min(c.length, w.length) && c[k] === w[k]) k++; best = Math.max(best, k >= 4 ? 1 : k === 3 ? 0.5 : 0); }
  return best;
}

// score(w) = w_form*form_ok + w_res*resonance + w_ctx*ctx_fit - w_pen*penalties ; never promotes by itself beyond "provisional"
export function scoreCandidate(token, ctx = {}, tables = {}, { trials = 0, budget = 0.15 } = {}) {
  const w = token.toLowerCase(), m = validateMorphology(w);
  const form = m.score, res = m.ok ? Math.max(0, Math.min(1, tables.resonance?.(w) ?? 0)) : 0, cf = ctxFit(w, ctx);
  const pen = {
    repeat: (ctx.recent ?? []).slice(-1)[0] === w || /(.)\1\1/.test(w) ? 0.5 : 0,
    drift: (ctx.quarantineShare ?? 0) > budget * 0.5 ? Math.min(1, (ctx.quarantineShare ?? 0) / budget) * 0.3 : 0,
    length: w.length < 2 ? 0.5 : w.length > 14 ? 0.3 : 0,
  };
  const penalties = pen.repeat + pen.drift + pen.length;
  const score = Math.max(0, WEIGHTS.form * form + WEIGHTS.res * res + WEIGHTS.ctx * cf - WEIGHTS.pen * penalties);
  let decision = "stay", why = "between thresholds: stays in quarantine with a small budget";
  if (!m.ok || score < THRESH.reject) { decision = "reject"; why = m.ok ? "score below reject threshold" : "form_ok = 0 (" + m.reason + ")"; }
  else if (score >= THRESH.promote && trials >= THRESH.trialsToPromote) { decision = "promote"; why = "score >= promote threshold after " + trials + " trials -> provisional (only a human Accept makes it verified)"; }
  else if (score >= THRESH.promote) { why = "good score but only " + trials + " trial(s): needs " + THRESH.trialsToPromote; }
  return { token: w, score: +score.toFixed(3), decision, why, form_ok: +form.toFixed(2), resonance: +res.toFixed(3), ctx_fit: cf, penalties: pen, morph: m };
}

// ---- three votes: the inner voice decides by majority of three independent voters ----
export const VOTE = { form: 0.6, res: 0.45, promoteYes: 2 };
// form voter (alphabet/morphology), tables voter (resonance of the letter tables), context voter (seen next to known words)
export function castVotes({ ok, formScore, resonance, neighbors }) {
  return [
    { voter: "form", yes: !!ok && formScore >= VOTE.form, why: ok ? `shape score ${formScore.toFixed(2)} (needs ${VOTE.form})` : "no valid word shape" },
    { voter: "tables", yes: resonance >= VOTE.res, why: `resonance ${resonance.toFixed(2)} (needs ${VOTE.res})` },
    { voter: "context", yes: neighbors === undefined ? null : neighbors >= 1, why: neighbors === undefined ? "abstains: a lone word has no context" : `${neighbors} known word(s) next to it` }, // yes: true / false / null (abstain)
  ];
}
export const tally = (votes) => { const yes = votes.filter((v) => v.yes === true).length, no = votes.filter((v) => v.yes === false).length; return { yes, no, abstain: votes.length - yes - no, majority: yes >= VOTE.promoteYes ? "accept" : no >= VOTE.promoteYes ? "reject" : "tie" }; };
export const votesText = (votes) => votes.map((v) => v.voter + (v.yes === null ? "~" : v.yes ? "+" : "-")).join(" ");

// ingest-time judge for a new word: 2+ "no" -> reject; 2+ "yes" -> stay until enough trials, then promote to provisional; otherwise (a voter abstained) no majority -> stay. Only a human Accept makes it verified.
export function voteCandidate(token, ctx = {}, tables = {}, { trials = 0 } = {}) {
  const w = token.toLowerCase(), m = validateMorphology(w), res = m.ok ? Math.max(0, Math.min(1, tables.resonance?.(w) ?? 0)) : 0;
  const neighbors = ctx.words && ctx.words.size > 1 ? [...ctx.words].filter((x) => x !== w && ctx.known?.has(x)).length : undefined;
  const votes = castVotes({ ok: m.ok, formScore: m.score, resonance: res, neighbors }), t = tally(votes);
  let decision = "stay", why = t.majority === "tie" ? `no majority (${t.yes} yes, ${t.no} no, ${t.abstain} abstain): stays in quarantine` : `${t.yes}/3 yes: needs ${TRIALS_NEEDED} trials before promotion`;
  if (t.majority === "reject") { decision = "reject"; why = `${t.no}/3 voters say no (${votes.filter((v) => v.yes === false).map((v) => v.voter).join(", ")})`; }
  else if (t.majority === "accept" && trials >= TRIALS_NEEDED) { decision = "promote"; why = `${t.yes}/3 yes after ${trials} trials -> provisional (only a human Accept makes it verified)`; }
  return { token: w, decision, why, yes: t.yes, votes, morph: m, resonance: res, neighbors };
}
const TRIALS_NEEDED = THRESH.trialsToPromote;
