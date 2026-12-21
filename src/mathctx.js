// Etapa 1: expresii cu context (unitati, precedenta, intentie) peste LogicalTable. Fara eval().
import { LogicalTable, STATUS } from "./core.js";

// f = factor spre unitatea de baza a dimensiunii; null = fara conversie definita (luna are lungime variabila)
export const UNITS = {
  lei: { dim: "money", f: 1 },
  MB: { dim: "data", f: 1 }, GB: { dim: "data", f: 1024 },
  s: { dim: "time", f: 1 }, min: { dim: "time", f: 60 }, h: { dim: "time", f: 3600 },
  zile: { dim: "time", f: 86400 }, luni: { dim: "time", f: null },
  m: { dim: "length", f: 1 }, cm: { dim: "length", f: 0.01 },
  m2: { dim: "area", f: 1 },
};
const DIMS = ["money", "data", "time", "length", "area"];
const round = (v) => Math.round(v * 1e9) / 1e9;

export function buildTable() {
  const t = new LogicalTable();
  // precedenta ca regula in tabela
  for (const [op, p] of [["+", 1], ["-", 1], ["*", 2], ["/", 2]]) t.train(["PREC", op], () => p, { name: "prec" + op });
  // conversii intre unitati ale aceleiasi dimensiuni (doar unde f e definit)
  for (const a of Object.keys(UNITS)) for (const b of Object.keys(UNITS)) {
    const ua = UNITS[a], ub = UNITS[b];
    if (a !== b && ua.dim === ub.dim && ua.f != null && ub.f != null)
      t.train(["CONV", a, b], () => ua.f / ub.f, { name: `conv ${a}->${b}` });
  }
  const conv = (from, to) => {
    if (from === to) return 1;
    const r = t.lookup(["CONV", from, to]);
    return r.status === STATUS.OK && r.level === 3 ? r.rule.action() : null;
  };
  const qty = (v, unit) => ({ t: "QTY", v, unit, dim: UNITS[unit].dim });
  const num = (v) => ({ t: "NUM", v });
  const NUM = "NUM";

  t.train([NUM, "+", NUM], (a, b) => num(a.v + b.v), { name: "num+num" });
  t.train([NUM, "-", NUM], (a, b) => num(a.v - b.v), { name: "num-num" });
  t.train([NUM, "*", NUM], (a, b) => num(a.v * b.v), { name: "num*num" });
  t.train([NUM, "/", NUM], (a, b) => (b.v === 0 ? { err: "division_by_zero" } : num(a.v / b.v)), { name: "num/num" });

  for (const d of DIMS) {
    const Q = "QTY:" + d;
    for (const [op, sign] of [["+", 1], ["-", -1]]) {
      t.train([Q, op, Q], (a, b) => {
        const c = conv(b.unit, a.unit);
        return c == null ? { err: "NEEDS_CONVERSION", detail: `${b.unit}->${a.unit}` } : qty(a.v + sign * b.v * c, a.unit);
      }, { name: `${d}${op}${d}` });
    }
    t.train([Q, "*", NUM], (a, b) => qty(a.v * b.v, a.unit), { name: `${d}*num` });
    t.train([NUM, "*", Q], (a, b) => qty(a.v * b.v, b.unit), { name: `num*${d}` });
    t.train([Q, "/", NUM], (a, b) => (b.v === 0 ? { err: "division_by_zero" } : qty(a.v / b.v, a.unit)), { name: `${d}/num` });
    t.train([Q, "/", Q], (a, b) => {
      const c = conv(b.unit, a.unit);
      if (c == null) return { err: "NEEDS_CONVERSION", detail: `${b.unit}->${a.unit}` };
      return b.v === 0 ? { err: "division_by_zero" } : num(a.v / (b.v * c));
    }, { name: `${d}/${d}` });
  }
  // intentie: acelasi "a * b", alt sens dupa context
  t.train(["NUM", "*", "QTY:money"], (a, b) => ({ ...qty(a.v * b.v, b.unit), label: "cost" }),
    { name: "cantitate*pret", ctx: "budget", priority: 1 });
  t.train(["QTY:money", "*", "NUM"], (a, b) => ({ ...qty(a.v * b.v, a.unit), label: "cost" }),
    { name: "pret*cantitate", ctx: "budget", priority: 1 });
  t.train(["QTY:length", "*", "QTY:length"], (a, b) => ({
    ...qty(a.v * UNITS[a.unit].f * b.v * UNITS[b.unit].f, "m2"), label: "arie" }), { name: "arie", ctx: "geometry" });
  return t;
}

function tokenize(src) {
  const re = /\s*(\d+(?:\.\d+)?|[A-Za-z][A-Za-z0-9]*|[-+*/()]|\S)/y;
  const out = []; let m;
  while (re.lastIndex < src.length && (m = re.exec(src))) {
    const s = m[1];
    if (/^\d/.test(s)) out.push({ k: "num", v: Number(s) });
    else if (/^[A-Za-z]/.test(s)) out.push({ k: "word", s });
    else if ("+-*/".includes(s)) out.push({ k: "op", s });
    else if (s === "(" || s === ")") out.push({ k: "paren", s });
    else out.push({ k: "bad", s });
  }
  return out;
}

const tk = (x) => (x.t === "NUM" ? "NUM" : "QTY:" + x.dim);
const fail = (status, extra = {}) => { throw { status, ...extra }; };

export function evaluate(expr, ctx = "generic", table = defaultTable) {
  try {
    const raw = tokenize(expr);
    const items = [];
    for (let i = 0; i < raw.length; i++) {
      const r = raw[i];
      if (r.k === "bad") fail(STATUS.NO_RULE, { reason: "unknown_token", detail: r.s });
      if (r.k === "word") fail(STATUS.NO_RULE, { reason: "unknown_token", detail: r.s });
      if (r.k === "num") {
        const n = raw[i + 1];
        if (n && n.k === "word") {
          if (!UNITS[n.s]) fail(STATUS.NO_RULE, { reason: "unknown_unit", detail: n.s });
          items.push({ operand: { t: "QTY", v: r.v, unit: n.s, dim: UNITS[n.s].dim } }); i++;
        } else items.push({ operand: { t: "NUM", v: r.v } });
      } else items.push(r);
    }
    const operands = [], ops = [], trace = [];
    let expectOperand = true, neg = false, last = null;
    const prec = (op) => table.lookup(["PREC", op]).rule.action();
    const reduce = () => {
      const b = operands.pop(), a = operands.pop(), op = ops.pop();
      const key = [tk(a), op, tk(b)];
      const r = table.lookup(key, ctx);
      trace.push({ key: key.join(" "), status: r.status, level: r.level });
      if (r.status === STATUS.AMBIGUOUS) fail(STATUS.AMBIGUOUS, { reason: "ambiguous", detail: key.join(" "), candidates: r.candidates });
      if (r.status !== STATUS.OK || r.level !== 3) {
        if ((op === "+" || op === "-") && a.t === "QTY" && b.t === "QTY" && a.dim !== b.dim)
          fail("REJECT", { reason: "unit_mismatch", detail: `${a.unit} ${op} ${b.unit}` });
        fail(STATUS.NO_RULE, { reason: "no_rule", detail: key.join(" ") });
      }
      const res = r.rule.action(a, b);
      if (res.err === "NEEDS_CONVERSION") fail("NEEDS_CONVERSION", { reason: res.detail });
      if (res.err) fail("REJECT", { reason: res.err });
      last = res; operands.push(res);
    };
    for (const it of items) {
      if (it.operand) {
        if (!expectOperand) fail("SYNTAX", { reason: "operand_dupa_operand" });
        operands.push(neg ? { ...it.operand, v: -it.operand.v } : it.operand);
        neg = false; expectOperand = false;
      } else if (it.k === "paren" && it.s === "(") {
        if (!expectOperand || neg) fail("SYNTAX", { reason: "paranteza" });
        ops.push("(");
      } else if (it.k === "paren") {
        if (expectOperand) fail("SYNTAX", { reason: "paranteza_goala" });
        while (ops.length && ops[ops.length - 1] !== "(") reduce();
        if (!ops.length) fail("SYNTAX", { reason: "paranteza_neinchisa" });
        ops.pop();
      } else {
        if (expectOperand) { if (it.s === "-" && !neg) { neg = true; continue; } fail("SYNTAX", { reason: "operator_fara_operand" }); }
        while (ops.length && ops[ops.length - 1] !== "(" && prec(ops[ops.length - 1]) >= prec(it.s)) reduce();
        ops.push(it.s); expectOperand = true;
      }
    }
    if (expectOperand || neg) fail("SYNTAX", { reason: "expresie_incompleta" });
    while (ops.length) { if (ops[ops.length - 1] === "(") fail("SYNTAX", { reason: "paranteza_neinchisa" }); reduce(); }
    const out = operands[0];
    return { status: STATUS.OK, value: round(out.v), unit: out.unit ?? null, label: operands.length === 1 && last === out ? out.label ?? null : null, trace };
  } catch (e) {
    if (e && e.status) return e;
    throw e;
  }
}
const defaultTable = buildTable();
