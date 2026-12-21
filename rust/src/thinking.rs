//! Port Rust al thinking.js: DFS cu verificare pe reguli, backtrack, retry cu T mai mare, regula math_expr (mathctx).
use crate::core::LogicalTable;
use crate::mathctx::{evaluate, Act, G, UNITS};
use crate::tabular::{TabularLM, EOS};

pub enum Rule { MaxRun(usize), NoCycle { max_repeat: usize, max_period: usize }, Forbid(String), MaxWordLen(usize), MinLen(usize), MathExpr }
impl Rule {
    pub fn id(&self) -> &'static str { match self { Rule::MaxRun(_) => "max_run", Rule::NoCycle { .. } => "no_cycle", Rule::Forbid(_) => "forbid", Rule::MaxWordLen(_) => "max_word_len", Rule::MinLen(_) => "min_len", Rule::MathExpr => "math_expr" } }
    pub fn check(&self, text: &str, ch: Option<char>, mt: &LogicalTable<Act>) -> bool {
        let tc: Vec<char> = text.chars().collect();
        match self {
            Rule::MaxRun(n) => match ch { None => true, Some(c) => { let mut t = tc.clone(); t.push(c); let tail = &t[t.len().saturating_sub(n + 1)..]; !tail.iter().all(|&x| x == c) || t.len() <= *n } },
            Rule::NoCycle { max_repeat, max_period } => {
                let Some(c) = ch else { return true };
                let mut t = tc.clone(); t.push(c);
                for p in 1..=*max_period {
                    let need = p * (max_repeat + 1);
                    if t.len() < need { continue; }
                    let tail = &t[t.len() - need..];
                    if (0..need).all(|i| tail[i] == tail[i % p]) { return false; }
                }
                true
            }
            Rule::Forbid(chars) => ch.map_or(true, |c| !chars.contains(c)),
            Rule::MaxWordLen(n) => match ch { None => true, Some(' ') => true, Some(c) => { let mut t = tc.clone(); t.push(c); t.iter().rev().take_while(|&&x| x != ' ').count() <= *n } },
            Rule::MinLen(n) => ch.is_some() || tc.len() >= *n,
            Rule::MathExpr => math_check(text, ch, mt),
        }
    }
}

fn viable(s: &str, mt: &LogicalTable<Act>) -> bool {
    match evaluate(s, G, mt) { Ok(_) => true, Err(f) => f.status == "SYNTAX" && (f.reason == "expresie_incompleta" || f.reason == "paranteza_neinchisa") }
}
fn math_check(text: &str, ch: Option<char>, mt: &LogicalTable<Act>) -> bool {
    let Some(c) = ch else { return evaluate(text, G, mt).is_ok() };
    let mut t = String::from(text); t.push(c);
    let letters: String = t.chars().rev().take_while(|x| x.is_ascii_alphabetic()).collect::<Vec<_>>().into_iter().rev().collect();
    if !letters.is_empty() {
        let cut = &t[..t.len() - letters.len()];
        return UNITS.iter().any(|u| u.0.starts_with(&letters) && viable(&format!("{cut}{}", u.0), mt));
    }
    if t.trim_end().chars().last().map_or(false, |x| x.is_ascii_digit()) {
        return viable(&t, mt) || UNITS.iter().any(|u| viable(&format!("{} {}", t.trim_end(), u.0), mt));
    }
    viable(&t, mt)
}

pub struct Opts { pub t: f64, pub k: usize, pub min_prob: f64, pub max_len: usize, pub max_expansions: usize, pub retry_t: Vec<f64> }
impl Default for Opts { fn default() -> Self { Opts { t: 0.15, k: 3, min_prob: 0.05, max_len: 60, max_expansions: 3000, retry_t: vec![1.0, 2.0, 4.0] } } }
pub struct Out { pub status: &'static str, pub text: String, pub t: f64, pub expansions: usize, pub trace: Vec<String> }

struct Ctx<'a> { lm: &'a TabularLM, rules: &'a [Rule], mt: &'a LogicalTable<Act>, o: &'a Opts, n0: usize, expansions: usize, budget_hit: bool, trace: Vec<String> }

fn decode(lm: &TabularLM, ids: &[u64]) -> String { ids.iter().map(|&i| lm.id2sym[i as usize].as_str()).collect() }

fn dfs(c: &mut Ctx, ids: &mut Vec<u64>, pos: usize, temp: f64) -> bool {
    c.expansions += 1;
    if c.expansions > c.o.max_expansions { c.budget_hit = true; return false; }
    if ids.len() - c.n0 >= c.o.max_len { c.trace.push(format!("max_len|{}|", ids.len())); return false; }
    let ps: Vec<_> = c.lm.probs(ids, pos, temp).into_iter().enumerate().filter(|(i, p)| *i == 0 || p.prob >= c.o.min_prob).map(|(_, p)| p).take(c.o.k).collect();
    let text = decode(c.lm, ids);
    let mut tried = vec![];
    for p in &ps {
        let ch = if p.sym == EOS { None } else { text_char(c.lm, p.sym) };
        let bad = c.rules.iter().find(|r| !r.check(&text, ch, c.mt));
        let sym = if ch.is_none() { "<eos>".to_string() } else { c.lm.id2sym[p.sym as usize].clone() };
        tried.push((p.sym, sym, p.prob, bad.map(|r| r.id())));
    }
    c.trace.push(format!("propose|{}|{:.4}|{}", ids.len(), temp, tried.iter().map(|(_, s, pr, b)| format!("{s}:{:.4}:{}:{}", pr, if b.is_some() { "rejected" } else { "ok" }, b.unwrap_or(""))).collect::<Vec<_>>().join(",")));
    for (sym, name, _, bad) in tried {
        if bad.is_some() { continue; }
        if sym == EOS { c.trace.push(format!("accept_eos|{}|", ids.len())); return true; }
        ids.push(sym);
        let np = c.lm.adv(pos, sym);
        if dfs(c, ids, np, temp) { return true; }
        ids.pop(); c.trace.push(format!("backtrack|{}|{}", ids.len(), name));
        if c.budget_hit { return false; }
    }
    false
}
fn text_char(lm: &TabularLM, sym: u64) -> Option<char> { lm.id2sym[sym as usize].chars().next() }

pub fn think(lm: &TabularLM, prefix: &str, rules: &[Rule], mt: &LogicalTable<Act>, o: &Opts) -> Result<Out, String> {
    let ids0: Vec<u64> = prefix.chars().map(|c| lm.enc(c)).collect::<Result<_, _>>()?;
    let mut pos0 = 0; for &i in &ids0 { pos0 = lm.adv(pos0, i); }
    let mut c = Ctx { lm, rules, mt, o, n0: ids0.len(), expansions: 0, budget_hit: false, trace: vec![] };
    let mults: Vec<f64> = std::iter::once(1.0).chain(o.retry_t.iter().copied().filter(|&m| m != 1.0)).collect();
    for m in mults {
        let temp = o.t * m; let mut ids = ids0.clone();
        if m != 1.0 { c.trace.push(format!("retry||{:.4}", temp)); }
        if dfs(&mut c, &mut ids, pos0, temp) { return Ok(Out { status: "OK", text: decode(lm, &ids), t: temp, expansions: c.expansions, trace: c.trace }); }
        if c.budget_hit { return Ok(Out { status: "BUDGET", text: prefix.into(), t: 0.0, expansions: c.expansions, trace: c.trace }); }
    }
    Ok(Out { status: "FAILED", text: prefix.into(), t: 0.0, expansions: c.expansions, trace: c.trace })
}
