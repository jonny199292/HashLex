// Nucleu comun: hash determinist, LogicalTable (1 -> 11 -> 111), conflicte, flux rezidual.

export function fnv1a32(str) {
  let h = 0x811c9dc5;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 0x01000193);
  }
  return h >>> 0;
}

const M64 = (1n << 64n) - 1n;
export function fnv1a64(str) {
  let h = 0xcbf29ce484222325n;
  for (let i = 0; i < str.length; i++) {
    h ^= BigInt(str.charCodeAt(i));
    h = (h * 0x100000001b3n) & M64;
  }
  return h;
}

// Hash cu latime configurabila (bits <= 64). bits mic = coliziuni usor de provocat in teste.
export function hashKey(str, bits = 64) {
  const h = fnv1a64(str);
  const m = bits >= 64 ? M64 : (1n << BigInt(bits)) - 1n;
  return (h & m).toString(16);
}

export function maskStr(level) { return "1".repeat(level); }

export const STATUS = Object.freeze({
  OK: "OK", NO_RULE: "NO_RULE", AMBIGUOUS: "AMBIGUOUS",
});

export class LogicalTable {
  constructor({ hashBits = 64, sep = " " } = {}) {
    this.hashBits = hashBits;
    this.sep = sep;
    this.nodes = new Map(); // "level|hash" -> bucket [{raw, rules[]}]
    this.stats = { collisions: 0, lookups: 0 };
  }

  _key(level, raw) { return `${level}|${hashKey(raw, this.hashBits)}`; }

  _entry(level, raw, create) {
    const key = this._key(level, raw);
    let bucket = this.nodes.get(key);
    if (!bucket) {
      if (!create) return null;
      bucket = [];
      this.nodes.set(key, bucket);
    }
    let e = bucket.find((x) => x.raw === raw);
    if (!e && create) {
      if (bucket.length > 0) this.stats.collisions++; // alt raw pe aceeasi cheie
      e = { raw, rules: [] };
      bucket.push(e);
    }
    return e || null;
  }

  // Adauga regula pe lantul de tokeni; fiecare prefix devine nod (nivel 1..n).
  train(tokens, action, { priority = 0, ctx = null, name = null } = {}) {
    let raw = "";
    for (let i = 0; i < tokens.length; i++) {
      raw = i === 0 ? tokens[0] : raw + this.sep + tokens[i];
      const e = this._entry(i + 1, raw, true);
      if (i === tokens.length - 1) e.rules.push({ action, priority, ctx, name, level: tokens.length });
    }
  }

  // Cel mai lung match cu regula; fallback explicit la nivel mai mic. Conflict: prioritate, apoi AMBIGUOUS.
  lookup(tokens, ctx = null) {
    this.stats.lookups++;
    const trace = [];
    let raw = "";
    let best = null;
    for (let i = 0; i < tokens.length; i++) {
      raw = i === 0 ? tokens[0] : raw + this.sep + tokens[i];
      const e = this._entry(i + 1, raw, false);
      trace.push({ level: i + 1, mask: maskStr(i + 1), key: this._key(i + 1, raw), hit: !!e });
      if (!e) break;
      const rules = e.rules.filter((r) => !r.ctx || !ctx || r.ctx === ctx);
      if (rules.length) best = { level: i + 1, rules };
    }
    if (!best) return { status: STATUS.NO_RULE, level: 0, trace };
    const top = Math.max(...best.rules.map((r) => r.priority));
    const winners = best.rules.filter((r) => r.priority === top);
    if (winners.length > 1) {
      return { status: STATUS.AMBIGUOUS, level: best.level, candidates: winners.map((r) => r.name), trace };
    }
    return { status: STATUS.OK, level: best.level, mask: maskStr(best.level), rule: winners[0], trace,
             fellBack: best.level < tokens.length };
  }
}

// Flux rezidual: stare_noua = stare + delta; tabela fara match adauga 0 si nu strica.
export function runChain(initial, stages, { minConfidence = 0.2 } = {}) {
  let state = { value: initial, confidence: 1 };
  const log = [];
  for (const st of stages) {
    const r = st.apply(state);
    if (!r) { log.push({ stage: st.name, delta: 0, confidence: state.confidence, matched: false }); continue; }
    state = { value: state.value + r.delta, confidence: state.confidence * (r.confidence ?? 1) };
    log.push({ stage: st.name, delta: r.delta, confidence: state.confidence, matched: true });
    if (state.confidence < minConfidence) return { status: "LOW_CONFIDENCE", state, log };
  }
  return { status: STATUS.OK, state, log };
}
