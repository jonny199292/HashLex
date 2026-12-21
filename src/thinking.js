// Bucla de gandire in jurul TabularLM: propune K continuari, le verifica pe reguli (date, nu if-uri in model),
// taie ramurile care pica, face backtrack, apoi reia cu T mai mare (mai multe alternative). Trace complet.
import { EOS } from "./tabular.js";
import { evaluate, UNITS } from "./mathctx.js";

// Viabilitate de prefix pentru mathctx: OK sau SYNTAX doar "incomplet"; orice alt verdict (unit_mismatch, division_by_zero, no_rule) taie ramura.
const viable = (s, ctx) => { const r = evaluate(s, ctx); return r.status === "OK" || (r.status === "SYNTAX" && ["expresie_incompleta", "paranteza_neinchisa"].includes(r.reason)); };

// Tipuri de reguli. Fiecare intoarce o functie check(textInainte, caracterSauNull) -> true daca ramura e ACCEPTATA.
// ch === null inseamna candidatul EOS (sfarsit de text).
export const RULE_TYPES = {
  max_run: ({ n }) => (text, ch) => ch === null || ![...(text + ch).slice(-(n + 1))].every((c) => c === ch) || (text + ch).length <= n,
  no_cycle: ({ maxRepeat = 2, maxPeriod = 4 }) => (text, ch) => {
    if (ch === null) return true;
    const t = text + ch;
    for (let p = 1; p <= maxPeriod; p++) {
      const need = p * (maxRepeat + 1);
      if (t.length < need) continue;
      const tail = t.slice(-need), blk = tail.slice(0, p);
      if (blk.repeat(maxRepeat + 1) === tail) return false;
    }
    return true;
  },
  // Leaga bucla de verificatorul mathctx: prefixul trebuie sa ramana o expresie viabila, iar la EOS sa evalueze OK.
  math_expr: ({ ctx = "generic" }) => (text, ch) => {
    if (ch === null) return evaluate(text, ctx).status === "OK";
    const t = text + ch, names = Object.keys(UNITS), ok = (x) => viable(x, ctx);
    const m = /([A-Za-z]+)$/.exec(t);
    if (m) { const cut = t.slice(0, -m[1].length); return names.some((u) => u.startsWith(m[1]) && ok(cut + u)); } // litera dintr-o unitate: trebuie sa existe o unitate care o completeaza valid
    if (/\d\s*$/.test(t)) return ok(t) || names.some((u) => ok(t.trimEnd() + " " + u)); // numar care mai poate primi o unitate
    return ok(t);
  },
  forbid: ({ chars }) => (text, ch) => ch === null || !chars.includes(ch),
  max_word_len: ({ n }) => (text, ch) => ch === null || ch === " " || (text + ch).split(" ").pop().length <= n,
  min_len: ({ n }) => (text, ch) => ch !== null || text.length >= n,
};

export function compileRules(specs) {
  return specs.map((s) => {
    if (!RULE_TYPES[s.type]) throw new Error(`regula necunoscuta: ${s.type}`);
    return { id: s.id ?? s.type, check: RULE_TYPES[s.type](s) };
  });
}

// Verificare independenta pe un text final (folosita si in teste): fiecare simbol dupa prefix trece toate regulile.
export function verify(rules, text, prefixLen = 0) {
  for (let i = prefixLen; i < text.length; i++) for (const r of rules) if (!r.check(text.slice(0, i), text[i])) return { ok: false, rule: r.id, at: i };
  for (const r of rules) if (!r.check(text, null)) return { ok: false, rule: r.id, at: text.length };
  return { ok: true };
}

export function think(lm, prefix, { rules: specs = [], T = 0.15, K = 3, minProb = 0.05, maxLen = 60, maxExpansions = 3000, retryT = [1, 2, 4] } = {}) {
  const rules = compileRules(specs), trace = []; let expansions = 0, budgetHit = false;
  const decode = (ids) => ids.map((i) => lm.id2sym[i]).join("");
  const ids0 = [...prefix].map((c) => lm._enc(c)); let pos0 = 0; for (const id of ids0) pos0 = lm._adv(pos0, id);

  function dfs(ids, pos, temp) {
    if (++expansions > maxExpansions) { budgetHit = true; return false; }
    if (ids.length - ids0.length >= maxLen) { trace.push({ depth: ids.length, action: "max_len" }); return false; }
    const ps = lm.probs(ids, pos, temp).filter((p, i) => i === 0 || p.prob >= minProb).slice(0, K);
    const text = decode(ids);
    const tried = ps.map((p) => {
      const ch = p.sym === EOS ? null : p.symbol, bad = rules.find((r) => !r.check(text, ch));
      return { sym: p.sym, symbol: ch === null ? "<eos>" : ch, prob: +p.prob.toFixed(4), verdict: bad ? "rejected" : "ok", rule: bad ? bad.id : null };
    });
    trace.push({ depth: ids.length, T: temp, action: "propose", tried: tried.map(({ sym, ...r }) => r) });
    for (const c of tried) {
      if (c.verdict !== "ok") continue;
      if (c.sym === EOS) { trace.push({ depth: ids.length, action: "accept_eos" }); return true; }
      ids.push(c.sym);
      if (dfs(ids, lm._adv(pos, c.sym), temp)) return true;
      ids.pop(); trace.push({ depth: ids.length, action: "backtrack", from: c.symbol });
      if (budgetHit) return false;
    }
    return false;
  }

  for (const mult of [1, ...retryT.filter((m) => m !== 1)]) {
    const temp = T * mult, ids = [...ids0];
    if (mult !== 1) trace.push({ action: "retry", T: temp });
    if (dfs(ids, pos0, temp)) return { status: "OK", text: decode(ids), T: temp, expansions, trace };
    if (budgetHit) return { status: "BUDGET", text: prefix, expansions, trace };
  }
  return { status: "FAILED", text: prefix, expansions, trace };
}
