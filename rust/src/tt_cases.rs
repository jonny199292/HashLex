//! Scenarii pentru comparatia JS vs Rust a lui tabular.js si thinking.js (oglinda bench/compare_rust_tt.mjs).
use crate::mathctx::build_table;
use crate::tabular::TabularLM;
use crate::thinking::{think, Opts, Rule};

fn lm(lines: &[&str]) -> TabularLM { let mut m = TabularLM::new(&[1, 2, 3]); m.train(&lines.iter().map(|s| s.to_string()).collect::<Vec<_>>()); m }
fn rep(s: &str, n: usize) -> Vec<&str> { vec![s; n] }

pub fn run() -> Vec<String> {
    let mut o = vec![];
    let mut demo = rep("hello world", 6);
    demo.extend(["hello there", "help me", "held up", "hold on", "he is here", "word", "work now", "wall", "low", "world", "world peace"]);
    let d = lm(&demo);
    for p in ["he", "hell", "hello w", "wor"] {
        let g = d.generate(p, 60).unwrap();
        o.push(format!("gen {p}\t{}\t{}", g.text, g.stop));
        for s in g.steps { o.push(format!("gen {p}\t{}\t{:.9}\t{}\t{}", s.symbol, s.score, s.pos, s.variant)); }
    }
    let ids: Vec<u64> = "he".chars().map(|c| d.enc(c).unwrap()).collect();
    for t in [0.05, 0.15, 1.2] {
        let ps = d.probs(&ids, 2, t);
        o.push(format!("probs T={t}\t{}", ps.iter().take(5).map(|p| format!("{}:{:.9}", d.id2sym[p.sym as usize], p.prob)).collect::<Vec<_>>().join(",")));
    }
    for (t, seed) in [(0.5, 7u32), (0.01, 3), (1.2, 1), (1.2, 2), (1.2, 3), (1.2, 4), (1.2, 5)] {
        o.push(format!("sample T={t} seed={seed}\t{}", d.sample("he", t, seed, 60).unwrap()));
    }
    let mt = build_table();
    let nc = || vec![Rule::NoCycle { max_repeat: 2, max_period: 4 }];
    let mut expr = rep("12 lei + 30 MB", 5); expr.extend(["12 lei + 30 lei", "12 lei + 30 lei", "5 h + 30 min"]);
    let mut xyz3 = rep("xyz", 3); xyz3.push("xw");
    let mut xyz9 = rep("xyz", 9); xyz9.push("xw");
    let mut div = rep("5 / 0", 9); div.push("5 / 2");
    let cases: Vec<(&str, TabularLM, &str, Vec<Rule>, Opts)> = vec![
        ("ciclu", lm(&["ha ha ha ha ha ha"]), "ha", nc(), Opts::default()),
        ("backtrack", lm(&xyz3), "x", vec![Rule::Forbid("z".into())], Opts { t: 0.5, ..Opts::default() }),
        ("retry T", lm(&xyz9), "x", vec![Rule::Forbid("z".into())], Opts::default()),
        ("imposibil", lm(&["ha ha ha ha ha ha"]), "ha", vec![Rule::Forbid(" ".into()), Rule::MinLen(5)], Opts::default()),
        ("buget", lm(&["ha ha ha ha ha ha"]), "ha", vec![Rule::MaxRun(5)], Opts { max_expansions: 3, ..Opts::default() }),
        ("min_len", lm(&["ab", "abcd"]), "a", vec![Rule::MinLen(4)], Opts::default()),
        ("math unitati", lm(&expr), "12 lei + 30 ", vec![Rule::MathExpr, Rule::NoCycle { max_repeat: 1, max_period: 10 }], Opts::default()),
        ("math /0", lm(&div), "5 / ", vec![Rule::MathExpr], Opts::default()),
        ("math partial", lm(&expr), "5 h + 30 ", vec![Rule::MathExpr], Opts::default()),
        ("math fail", lm(&rep("2 lei + 3 MB", 3)), "2 lei + 3 ", vec![Rule::MathExpr], Opts::default()),
        ("max_word_len", lm(&["abcdefgh"]), "a", vec![Rule::MaxWordLen(4)], Opts::default()),
    ];
    for (name, m, prefix, rules, opts) in cases {
        let r = think(&m, prefix, &rules, &mt, &opts).unwrap();
        o.push(format!("think {name}\t{}\t{}\t{:.4}\t{}\t{}", r.status, r.text, r.t, r.expansions, r.trace.len()));
        for l in r.trace { o.push(format!("think {name}\t{l}")); }
    }
    o
}
