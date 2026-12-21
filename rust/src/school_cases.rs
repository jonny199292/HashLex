// Scenario for morphology + curriculum; the JS twin is bench/compare_rust_school.mjs (output must match line by line).
use crate::curriculum::{syllabify, Curriculum, STAGES};
use crate::morphology::{score_candidate, validate_morphology, vote_candidate, votes_text, Ctx, VoteCtx};

pub const VALS: [&str; 22] = ["farmer", "strong", "xqzvj", "bcdfg", "kqzt", "aaab", "workable", "unworkable", "planter", "gardner", "strengths", "screech", "thrill", "a", "rhythm", "boooat", "queue", "ab1", "unrelated", "readings", "replay", "overdone"];
pub const SYLS: [&str; 15] = ["farmer", "planter", "window", "strong", "gardner", "winters", "instruction", "unhappiness", "a", "xqzvj", "rhythm", "beautiful", "extra", "monster", "athlete"];
pub const TOKS: [&str; 12] = ["farmer", "xqzvj", "gardner", "winters", "planter", "unworkable", "aa", "a", "strengthening", "thing", "zzzz", "boooat"];
pub const LEX: [&str; 8] = ["farmer", "planter", "window", "winter", "garden", "market", "mother", "number"];
pub const SENT: [&str; 3] = ["farmer window", "the winter garden", "market number mother"];

fn res(w: &str) -> f64 { (w.chars().map(|c| c as u32).sum::<u32>() % 10) as f64 / 10.0 }
fn ctxs() -> Vec<Ctx> {
    vec![Ctx::default(), Ctx { words: Some(vec!["farm".into(), "winter".into()]), ..Default::default() }, Ctx { recent: vec!["farmer".into()], ..Default::default() },
         Ctx { quarantine_share: 0.3, ..Default::default() }, Ctx { quarantine_share: 0.05, words: Some(vec!["gardener".into()]), ..Default::default() }]
}
fn counts(c: &Curriculum) -> String {
    let o: Vec<String> = STAGES.iter().map(|s| c.open(s).to_string()).collect();
    format!("st\t{}/{}/{}/{}\t{}\t{}", c.count("letters"), c.count("syllables"), c.count("words"), c.count("sentences"), o.join(","), c.stage())
}
fn teach(c: &mut Curriculum, out: &mut Vec<String>, st: &str, it: &str) { let r = c.teach(st, it); out.push(format!("t\t{st}\t{it}\t{}\t{}\t{}\t{}", r.ok, r.again, r.reason, r.missing.join(","))); }

pub fn run() -> Vec<String> {
    let mut o: Vec<String> = vec![];
    for t in VALS { let m = validate_morphology(t); let p = m.parts.as_ref().map_or("-".to_string(), |p| format!("{}|{}|{}", p.0, p.1, p.2)); o.push(format!("val\t{t}\t{}\t{:.9}\t{}\t{}\t{p}", m.ok, m.score, m.reason, m.shape)); }
    for w in SYLS { o.push(format!("syl\t{w}\t{}", syllabify(w).join("-"))); }
    let cs = ctxs(); let f: &dyn Fn(&str) -> f64 = &res;
    for t in TOKS { for (ci, c) in cs.iter().enumerate() { for trials in [0u32, 2] {
        let r = score_candidate(t, c, Some(f), trials, 0.15);
        o.push(format!("sc\t{t}\t{ci}\t{trials}\t{:.3}\t{}\t{}\t{:.2}\t{:.3}\t{}\t{}\t{:.9}\t{}", r.score, r.decision, r.why, r.form_ok, r.resonance, r.ctx_fit, r.repeat, r.drift, r.length));
    } } }
    let known: Vec<String> = ["farm", "winter", "garden", "window"].iter().map(|x| x.to_string()).collect();
    let vctx = [VoteCtx { words: vec![], known: known.clone() }, VoteCtx { words: vec!["farmer".into(), "farm".into()], known: known.clone() }, VoteCtx { words: vec!["xqzvj".into(), "bcdfg".into()], known: known.clone() }, VoteCtx { words: vec!["zebra".into(), "window".into(), "apple".into()], known: known.clone() }];
    for t in TOKS { for (ci, c) in vctx.iter().enumerate() { for trials in [0u32, 2] {
        let r = vote_candidate(t, c, Some(f), trials);
        o.push(format!("vote\t{t}\t{ci}\t{trials}\t{}\t{}\t{}\t{:.3}\t{}\t{}", r.decision, r.why, r.yes, r.resonance, r.neighbors.map_or("-".to_string(), |n| n.to_string()), votes_text(&r.votes)));
    } } }
    let mut c = Curriculum::new([26, 4, 2]);
    for (s, i) in [("syllables", "far"), ("letters", "ab"), ("letters", "A"), ("letters", " b "), ("words", "farmer"), ("bogus", "x")] { teach(&mut c, &mut o, s, i); }
    for _ in 0..40 {
        let (s, items) = c.lesson(&LEX, &SENT, [5, 8, 8, 2]); o.push(format!("lesson\t{}\t{}", s.unwrap_or("-"), items.join(" ")));
        o.push(counts(&c)); if s.is_none() { break; }
    }
    for (s, i) in [("sentences", "farmer gardner xyz"), ("words", "xqzvj"), ("syllables", "str"), ("syllables", "strong"), ("words", "strong"), ("sentences", "just"), ("sentences", "farmer window"), ("sentences", "farmer window")] { teach(&mut c, &mut o, s, i); }
    for s in STAGES { let i = STAGES.iter().position(|x| *x == s).unwrap(); o.push(format!("k\t{s}\t{}", c.k[i].join("|"))); }
    let mut d = Curriculum::new([26, 20, 15]); d.skip(&LEX, &SENT); o.push(counts(&d));
    let mut e = Curriculum::new([26, 20, 15]); for _ in 0..30 { let (s, it) = e.lesson(&LEX, &SENT, [5, 8, 8, 2]); o.push(format!("lesson2\t{}\t{}", s.unwrap_or("-"), it.join(" "))); if s.is_none() { break; } }
    o.push(counts(&e)); o
}
