// Port of src/morphology.js: CV skeleton judge + scoreCandidate. Same arithmetic order as the JS.
pub const PROMOTE: f64 = 0.6;
pub const REJECT: f64 = 0.3;
pub const TRIALS_TO_PROMOTE: u32 = 2;
const W_FORM: f64 = 0.35;
const W_RES: f64 = 0.35;
const W_CTX: f64 = 0.15;
const W_PEN: f64 = 1.0;
const PREFIXES: [&str; 7] = ["un", "re", "pre", "dis", "over", "out", "mis"];
const SUFFIXES: [&str; 10] = ["able", "ness", "ment", "ing", "er", "ed", "ly", "s", "ion", "ful"];
const CL2: &str = "bl br ch cl cr dr fl fr gl gr ph pl pr sc sh sk sl sm sn sp st sw th tr tw wh wr ck ct ft ld lf lk lm lp lt mp nd ng nk nt pt rb rd rf rk rm rn rp rs rt sk sp st ss tt ll ff nn rr mm dd gg pp bb zz cc kn lc ls nc ts xt";
const CL3: &str = "str spr spl scr thr shr chr squ nds nts ngs nks rst rts lds lts mps sts tch dge ght ngth rch rds rns lph mpl ngl nsw ppl rpl sch ttl xpl";

fn in_set(set: &str, s: &str) -> bool { set.split(' ').any(|x| x == s) }
fn is_vowel(c: char) -> bool { matches!(c, 'a' | 'e' | 'i' | 'o' | 'u') }

pub fn class_of(w: &str) -> String {
    w.chars().enumerate().map(|(i, c)| if is_vowel(c) || (c == 'y' && i > 0) { 'V' } else if c.is_ascii_lowercase() { 'C' } else { 'S' }).collect()
}
fn triple(w: &[char]) -> bool { w.windows(3).any(|x| x[0] == x[1] && x[1] == x[2]) }

pub struct Morph { pub ok: bool, pub score: f64, pub reason: String, pub shape: String, pub parts: Option<(String, String, String)> }

pub fn validate_morphology(token: &str) -> Morph {
    let w = token.to_lowercase(); let shape = class_of(&w); let wc: Vec<char> = w.chars().collect();
    if wc.is_empty() || !wc.iter().all(|c| c.is_ascii_lowercase()) { return Morph { ok: false, score: 0.0, reason: "not_letters".into(), shape, parts: None }; }
    if !shape.contains('V') { return Morph { ok: false, score: 0.0, reason: "no_vowel".into(), shape, parts: None }; }
    let mut score = 1.0f64; let mut reasons: Vec<String> = vec![];
    if triple(&wc) { score -= 0.6; reasons.push("triple_letter".into()); }
    let sh: Vec<char> = shape.chars().collect(); let mut i = 0;
    while i < sh.len() {
        let mut j = i; while j < sh.len() && sh[j] == sh[i] { j += 1; }
        let s: String = wc[i..j].iter().collect(); let len = j - i;
        if sh[i] == 'C' {
            if len >= 4 && !(3..len).all(|k| in_set(CL3, &wc[i + k - 2..=i + k].iter().collect::<String>())) { score -= 0.9; reasons.push(format!("C_run_{s}")); }
            else if len == 3 && !in_set(CL3, &s) { score -= 0.4; reasons.push(format!("cluster3_{s}")); }
            else if len == 2 && !in_set(CL2, &s) { score -= 0.2; reasons.push(format!("cluster2_{s}")); }
        } else if len >= 4 { score -= 0.3; reasons.push(format!("V_run_{s}")); }
        i = j;
    }
    let (mut pre, mut suf, mut root) = (String::new(), String::new(), w.clone());
    for p in PREFIXES { if root.starts_with(p) && root.chars().count() - p.len() >= 3 { pre = p.to_string(); root = root[p.len()..].to_string(); break; } }
    let mut sx: Vec<&str> = SUFFIXES.to_vec(); sx.sort_by(|a, b| b.len().cmp(&a.len())); // stable, like JS
    for s in sx {
        if root.ends_with(s) && root.chars().count() - s.len() >= 3 && root[..root.len() - s.len()].chars().any(is_vowel) { suf = s.to_string(); root = root[..root.len() - s.len()].to_string(); break; }
    }
    if !pre.is_empty() || !suf.is_empty() { score += 0.1; reasons.push("affixes".into()); }
    score = score.min(1.0).max(0.0);
    Morph { ok: score > 0.0, score, reason: if reasons.is_empty() { "ok".into() } else { reasons.join(",") }, shape, parts: Some((pre, root, suf)) }
}

#[derive(Default)]
pub struct Ctx { pub words: Option<Vec<String>>, pub recent: Vec<String>, pub quarantine_share: f64 }

fn ctx_fit(w: &str, ctx: &Ctx) -> f64 {
    let words = match &ctx.words { Some(v) if !v.is_empty() => v, _ => return 0.5 };
    let wc: Vec<char> = w.chars().collect(); let mut best = 0.0f64;
    for c in words {
        if c == w { continue; }
        let cc: Vec<char> = c.chars().collect(); let mut k = 0; while k < cc.len().min(wc.len()) && cc[k] == wc[k] { k += 1; }
        best = best.max(if k >= 4 { 1.0 } else if k == 3 { 0.5 } else { 0.0 });
    }
    best
}

#[allow(dead_code)]
pub struct Cand { pub token: String, pub score: f64, pub decision: &'static str, pub why: String, pub form_ok: f64, pub resonance: f64, pub ctx_fit: f64, pub repeat: f64, pub drift: f64, pub length: f64, pub morph: Morph }

pub fn score_candidate(token: &str, ctx: &Ctx, resonance: Option<&dyn Fn(&str) -> f64>, trials: u32, budget: f64) -> Cand {
    let w = token.to_lowercase(); let m = validate_morphology(&w); let form = m.score;
    let res = if m.ok { resonance.map_or(0.0, |f| f(&w)).min(1.0).max(0.0) } else { 0.0 };
    let cf = ctx_fit(&w, ctx); let wc: Vec<char> = w.chars().collect();
    let repeat = if ctx.recent.last().map_or(false, |x| *x == w) || triple(&wc) { 0.5 } else { 0.0 };
    let drift = if ctx.quarantine_share > budget * 0.5 { (ctx.quarantine_share / budget).min(1.0) * 0.3 } else { 0.0 };
    let length = if wc.len() < 2 { 0.5 } else if wc.len() > 14 { 0.3 } else { 0.0 };
    let penalties = repeat + drift + length;
    let score = (W_FORM * form + W_RES * res + W_CTX * cf - W_PEN * penalties).max(0.0);
    let (mut decision, mut why) = ("stay", "between thresholds: stays in quarantine with a small budget".to_string());
    if !m.ok || score < REJECT { decision = "reject"; why = if m.ok { "score below reject threshold".into() } else { format!("form_ok = 0 ({})", m.reason) }; }
    else if score >= PROMOTE && trials >= TRIALS_TO_PROMOTE { decision = "promote"; why = format!("score >= promote threshold after {trials} trials -> provisional (only a human Accept makes it verified)"); }
    else if score >= PROMOTE { why = format!("good score but only {trials} trial(s): needs {TRIALS_TO_PROMOTE}"); }
    Cand { token: w, score, decision, why, form_ok: form, resonance: res, ctx_fit: cf, repeat, drift, length, morph: m }
}

// ---- three votes (port of castVotes / tally / votesText / voteCandidate) ----
pub const VOTE_FORM: f64 = 0.6;
pub const VOTE_RES: f64 = 0.45;
pub const VOTE_YES: usize = 2;
pub struct Vote { pub voter: &'static str, pub yes: Option<bool>, pub why: String } // None = abstain

pub fn cast_votes(ok: bool, form_score: f64, resonance: f64, neighbors: Option<usize>) -> Vec<Vote> {
    vec![
        Vote { voter: "form", yes: Some(ok && form_score >= VOTE_FORM), why: if ok { format!("shape score {:.2} (needs {})", form_score, VOTE_FORM) } else { "no valid word shape".into() } },
        Vote { voter: "tables", yes: Some(resonance >= VOTE_RES), why: format!("resonance {:.2} (needs {})", resonance, VOTE_RES) },
        Vote { voter: "context", yes: neighbors.map(|n| n >= 1), why: match neighbors { None => "abstains: a lone word has no context".into(), Some(n) => format!("{n} known word(s) next to it") } },
    ]
}
pub struct Tally { pub yes: usize, pub no: usize, pub abstain: usize, pub majority: &'static str }
pub fn tally(v: &[Vote]) -> Tally {
    let yes = v.iter().filter(|x| x.yes == Some(true)).count(); let no = v.iter().filter(|x| x.yes == Some(false)).count();
    Tally { yes, no, abstain: v.len() - yes - no, majority: if yes >= VOTE_YES { "accept" } else if no >= VOTE_YES { "reject" } else { "tie" } }
}
pub fn votes_text(v: &[Vote]) -> String {
    v.iter().map(|x| format!("{}{}", x.voter, match x.yes { None => "~", Some(true) => "+", Some(false) => "-" })).collect::<Vec<_>>().join(" ")
}

pub struct VoteCtx { pub words: Vec<String>, pub known: Vec<String> } // words: unique words of the message
pub struct VoteResult { pub token: String, pub decision: &'static str, pub why: String, pub yes: usize, pub votes: Vec<Vote>, pub resonance: f64, pub neighbors: Option<usize> }

pub fn vote_candidate(token: &str, ctx: &VoteCtx, resonance: Option<&dyn Fn(&str) -> f64>, trials: u32) -> VoteResult {
    let w = token.to_lowercase(); let m = validate_morphology(&w);
    let res = if m.ok { resonance.map_or(0.0, |f| f(&w)).min(1.0).max(0.0) } else { 0.0 };
    let neighbors = if ctx.words.len() > 1 { Some(ctx.words.iter().filter(|x| **x != w && ctx.known.contains(x)).count()) } else { None };
    let votes = cast_votes(m.ok, m.score, res, neighbors); let t = tally(&votes);
    let mut decision = "stay";
    let mut why = if t.majority == "tie" { format!("no majority ({} yes, {} no, {} abstain): stays in quarantine", t.yes, t.no, t.abstain) } else { format!("{}/3 yes: needs {} trials before promotion", t.yes, TRIALS_TO_PROMOTE) };
    if t.majority == "reject" { decision = "reject"; why = format!("{}/3 voters say no ({})", t.no, votes.iter().filter(|v| v.yes == Some(false)).map(|v| v.voter).collect::<Vec<_>>().join(", ")); }
    else if t.majority == "accept" && trials >= TRIALS_TO_PROMOTE { decision = "promote"; why = format!("{}/3 yes after {} trials -> provisional (only a human Accept makes it verified)", t.yes, trials); }
    VoteResult { token: w, decision, why, yes: t.yes, votes, resonance: res, neighbors }
}
