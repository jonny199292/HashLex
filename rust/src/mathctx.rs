//! Port Rust al mathctx.js: aceleasi reguli in LogicalTable, tokeni u32, fara string-uri in cheie.
use crate::core::{LogicalTable, Status};

pub const G: u8 = 1; // generic
pub const BUDGET: u8 = 2;
pub const GEOMETRY: u8 = 3;
pub fn ctx_id(s: &str) -> u8 { match s { "budget" => BUDGET, "geometry" => GEOMETRY, _ => G } }

// (nume, dim, factor spre baza; None = fara conversie)
pub const UNITS: [(&str, usize, Option<f64>); 11] = [
    ("lei", 0, Some(1.0)), ("MB", 1, Some(1.0)), ("GB", 1, Some(1024.0)),
    ("s", 2, Some(1.0)), ("min", 2, Some(60.0)), ("h", 2, Some(3600.0)), ("zile", 2, Some(86400.0)), ("luni", 2, None),
    ("m", 3, Some(1.0)), ("cm", 3, Some(0.01)), ("m2", 4, Some(1.0)),
];
const T_NUM: u32 = 1;
const T_QTY: u32 = 10; // + dim
const T_OP: u32 = 100; // + char
const T_CONV: u32 = 200;
const T_PREC: u32 = 201;
const T_UNIT: u32 = 300; // + idx

#[derive(Clone, Copy)]
pub enum Act { Prec(u8), Conv(f64), NumAdd, NumSub, NumMul, NumDiv, QAdd, QSub, QMulNum, NumMulQ, QDivNum, QDivQ, CostNumQ, CostQNum, Area }

#[derive(Clone, Copy)]
struct Opd { qty: bool, v: f64, unit: usize, label: Option<&'static str> }
impl Opd {
    fn num(v: f64) -> Self { Opd { qty: false, v, unit: 0, label: None } }
    fn qty(v: f64, unit: usize) -> Self { Opd { qty: true, v, unit, label: None } }
    fn tk(&self) -> u32 { if self.qty { T_QTY + UNITS[self.unit].1 as u32 } else { T_NUM } }
}

pub struct Fail { pub status: &'static str, pub reason: String }
pub struct Ok_ { pub value: f64, pub unit: Option<&'static str>, pub label: Option<&'static str> }

pub fn build_table() -> LogicalTable<Act> {
    let mut t = LogicalTable::new(64);
    for (op, p) in [('+', 1u8), ('-', 1), ('*', 2), ('/', 2)] {
        t.train(&[T_PREC, T_OP + op as u32], Act::Prec(p), 0, 0, "prec");
    }
    for (a, ua) in UNITS.iter().enumerate() {
        for (b, ub) in UNITS.iter().enumerate() {
            if a != b && ua.1 == ub.1 {
                if let (Some(fa), Some(fb)) = (ua.2, ub.2) {
                    t.train(&[T_CONV, T_UNIT + a as u32, T_UNIT + b as u32], Act::Conv(fa / fb), 0, 0, "conv");
                }
            }
        }
    }
    let op = |c: char| T_OP + c as u32;
    t.train(&[T_NUM, op('+'), T_NUM], Act::NumAdd, 0, 0, "num+num");
    t.train(&[T_NUM, op('-'), T_NUM], Act::NumSub, 0, 0, "num-num");
    t.train(&[T_NUM, op('*'), T_NUM], Act::NumMul, 0, 0, "num*num");
    t.train(&[T_NUM, op('/'), T_NUM], Act::NumDiv, 0, 0, "num/num");
    for d in 0..5u32 {
        let q = T_QTY + d;
        t.train(&[q, op('+'), q], Act::QAdd, 0, 0, "q+q");
        t.train(&[q, op('-'), q], Act::QSub, 0, 0, "q-q");
        t.train(&[q, op('*'), T_NUM], Act::QMulNum, 0, 0, "q*n");
        t.train(&[T_NUM, op('*'), q], Act::NumMulQ, 0, 0, "n*q");
        t.train(&[q, op('/'), T_NUM], Act::QDivNum, 0, 0, "q/n");
        t.train(&[q, op('/'), q], Act::QDivQ, 0, 0, "q/q");
    }
    t.train(&[T_NUM, op('*'), T_QTY], Act::CostNumQ, 1, BUDGET, "cantitate*pret"); // T_QTY + 0 = money
    t.train(&[T_QTY, op('*'), T_NUM], Act::CostQNum, 1, BUDGET, "pret*cantitate");
    t.train(&[T_QTY + 3, op('*'), T_QTY + 3], Act::Area, 0, GEOMETRY, "arie");
    t
}

fn conv(t: &LogicalTable<Act>, from: usize, to: usize) -> Option<f64> {
    if from == to { return Some(1.0); }
    let r = t.lookup(&[T_CONV, T_UNIT + from as u32, T_UNIT + to as u32], 0);
    match (r.status, r.level, r.rule) { (Status::Ok, 3, Some(rule)) => if let Act::Conv(f) = rule.action { Some(f) } else { None }, _ => None }
}

fn fail<T>(status: &'static str, reason: &str) -> Result<T, Fail> { Err(Fail { status, reason: reason.to_string() }) }

fn apply(t: &LogicalTable<Act>, act: Act, a: Opd, b: Opd) -> Result<Opd, Fail> {
    let nc = || -> Result<Opd, Fail> { fail("NEEDS_CONVERSION", &format!("{}->{}", UNITS[b.unit].0, UNITS[a.unit].0)) };
    Ok(match act {
        Act::NumAdd => Opd::num(a.v + b.v),
        Act::NumSub => Opd::num(a.v - b.v),
        Act::NumMul => Opd::num(a.v * b.v),
        Act::NumDiv => if b.v == 0.0 { return fail("REJECT", "division_by_zero") } else { Opd::num(a.v / b.v) },
        Act::QAdd | Act::QSub => {
            let s = if matches!(act, Act::QAdd) { 1.0 } else { -1.0 };
            match conv(t, b.unit, a.unit) { Some(c) => Opd::qty(a.v + s * b.v * c, a.unit), None => return nc() }
        }
        Act::QMulNum => Opd::qty(a.v * b.v, a.unit),
        Act::NumMulQ => Opd::qty(a.v * b.v, b.unit),
        Act::QDivNum => if b.v == 0.0 { return fail("REJECT", "division_by_zero") } else { Opd::qty(a.v / b.v, a.unit) },
        Act::QDivQ => match conv(t, b.unit, a.unit) {
            None => return nc(),
            Some(c) => if b.v == 0.0 { return fail("REJECT", "division_by_zero") } else { Opd::num(a.v / (b.v * c)) },
        },
        Act::CostNumQ => Opd { label: Some("cost"), ..Opd::qty(a.v * b.v, b.unit) },
        Act::CostQNum => Opd { label: Some("cost"), ..Opd::qty(a.v * b.v, a.unit) },
        Act::Area => Opd { label: Some("arie"), ..Opd::qty(a.v * UNITS[a.unit].2.unwrap() * b.v * UNITS[b.unit].2.unwrap(), 10) },
        Act::Prec(_) | Act::Conv(_) => return fail("NO_RULE", "no_rule"),
    })
}

enum Raw { Num(f64), Word(String), Op(char), LP, RP, Bad(char) }
enum Item { Operand(Opd), LP, RP, Op(char) }

fn tokenize(src: &str) -> Vec<Raw> {
    let c: Vec<char> = src.chars().collect();
    let (mut i, mut out) = (0, vec![]);
    while i < c.len() {
        let ch = c[i];
        if ch.is_whitespace() { i += 1; continue; }
        if ch.is_ascii_digit() {
            let st = i;
            while i < c.len() && c[i].is_ascii_digit() { i += 1; }
            if i + 1 < c.len() && c[i] == '.' && c[i + 1].is_ascii_digit() { i += 1; while i < c.len() && c[i].is_ascii_digit() { i += 1; } }
            out.push(Raw::Num(c[st..i].iter().collect::<String>().parse().unwrap()));
        } else if ch.is_ascii_alphabetic() {
            let st = i;
            while i < c.len() && c[i].is_ascii_alphanumeric() { i += 1; }
            out.push(Raw::Word(c[st..i].iter().collect()));
        } else {
            out.push(match ch { '+' | '-' | '*' | '/' => Raw::Op(ch), '(' => Raw::LP, ')' => Raw::RP, _ => Raw::Bad(ch) });
            i += 1;
        }
    }
    out
}

pub fn evaluate(expr: &str, ctx: u8, t: &LogicalTable<Act>) -> Result<Ok_, Fail> {
    let raw = tokenize(expr);
    let mut items = vec![];
    let mut i = 0;
    while i < raw.len() {
        match &raw[i] {
            Raw::Bad(_) | Raw::Word(_) => return fail("NO_RULE", "unknown_token"),
            Raw::Num(v) => {
                if let Some(Raw::Word(w)) = raw.get(i + 1) {
                    let Some(u) = UNITS.iter().position(|x| x.0 == w) else { return fail("NO_RULE", "unknown_unit") };
                    items.push(Item::Operand(Opd::qty(*v, u)));
                    i += 1;
                } else { items.push(Item::Operand(Opd::num(*v))); }
            }
            Raw::Op(c) => items.push(Item::Op(*c)),
            Raw::LP => items.push(Item::LP),
            Raw::RP => items.push(Item::RP),
        }
        i += 1;
    }
    let mut operands: Vec<Opd> = vec![];
    let mut ops: Vec<char> = vec![]; // '(' = paranteza
    let (mut expect, mut neg, mut reduced) = (true, false, false);
    let prec = |op: char| -> u8 { match t.lookup(&[T_PREC, T_OP + op as u32], 0).rule.map(|r| r.action) { Some(Act::Prec(p)) => p, _ => 0 } };
    let reduce = |operands: &mut Vec<Opd>, ops: &mut Vec<char>| -> Result<(), Fail> {
        let b = operands.pop().unwrap(); let a = operands.pop().unwrap(); let op = ops.pop().unwrap();
        let r = t.lookup(&[a.tk(), T_OP + op as u32, b.tk()], ctx);
        if r.status == Status::Ambiguous { return fail("AMBIGUOUS", "ambiguous"); }
        if r.status != Status::Ok || r.level != 3 {
            if (op == '+' || op == '-') && a.qty && b.qty && UNITS[a.unit].1 != UNITS[b.unit].1 { return fail("REJECT", "unit_mismatch"); }
            return fail("NO_RULE", "no_rule");
        }
        operands.push(apply(t, r.rule.unwrap().action, a, b)?);
        Ok(())
    };
    for it in items {
        match it {
            Item::Operand(mut o) => {
                if !expect { return fail("SYNTAX", "operand_dupa_operand"); }
                if neg { o.v = -o.v; }
                operands.push(o); neg = false; expect = false;
            }
            Item::LP => { if !expect || neg { return fail("SYNTAX", "paranteza"); } ops.push('('); }
            Item::RP => {
                if expect { return fail("SYNTAX", "paranteza_goala"); }
                while ops.last().map_or(false, |&c| c != '(') { reduce(&mut operands, &mut ops)?; reduced = true; }
                if ops.is_empty() { return fail("SYNTAX", "paranteza_neinchisa"); }
                ops.pop();
            }
            Item::Op(c) => {
                if expect { if c == '-' && !neg { neg = true; continue; } return fail("SYNTAX", "operator_fara_operand"); }
                while ops.last().map_or(false, |&o| o != '(' && prec(o) >= prec(c)) { reduce(&mut operands, &mut ops)?; reduced = true; }
                ops.push(c); expect = true;
            }
        }
    }
    if expect || neg { return fail("SYNTAX", "expresie_incompleta"); }
    while let Some(&top) = ops.last() {
        if top == '(' { return fail("SYNTAX", "paranteza_neinchisa"); }
        reduce(&mut operands, &mut ops)?; reduced = true;
    }
    let out = operands[0];
    Ok(Ok_ {
        value: (out.v * 1e9).round() / 1e9,
        unit: if out.qty { Some(UNITS[out.unit].0) } else { None },
        label: if reduced { out.label } else { None },
    })
}
