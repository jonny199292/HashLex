mod core;
mod curriculum;
mod morphology;
mod school_cases;
mod dots;
mod modules3d;
mod scenario;
mod tabular;
mod thinking;
mod tt_cases;
mod word_tabular;
mod json;
mod mathctx;
use std::time::Instant;
use mathctx::{build_table, ctx_id, evaluate};

fn line(expr: &str, ctx: u8, t: &core::LogicalTable<mathctx::Act>) -> String {
    let d = |o: Option<&str>| o.unwrap_or("-").to_string();
    match evaluate(expr, ctx, t) {
        Ok(r) => format!("{}\tOK\t{}\t{}\t{}\t-", expr, r.value, d(r.unit), d(r.label)),
        Err(f) => format!("{}\t{}\t-\t-\t-\t{}", expr, f.status, f.reason),
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let t = build_table();
    match args.get(1).map(|s| s.as_str()) {
        Some("dump") => {
            let src = std::fs::read_to_string(&args[2]).expect("cazuri");
            let cases = json::parse(&src).expect("json");
            if let json::J::Arr(v) = cases {
                for c in v {
                    let expr = c.get("expr").and_then(|x| x.as_str()).unwrap();
                    let ctx = c.get("ctx").and_then(|x| x.as_str()).map_or(mathctx::G, ctx_id);
                    println!("{}", line(expr, ctx, &t));
                }
            }
        }
        Some("dots") => for l in scenario::dots_dump() { println!("{l}"); },
        Some("scenario") => for l in scenario::scenario() { println!("{l}"); },
        Some("words") => {
            // aimodel words <corpus.json> <prefix> <off|numar>
            let items = word_tabular::items_from(&json::parse(&std::fs::read_to_string(&args[2]).unwrap()).unwrap());
            let soft = if args[4] == "off" { None } else { Some(args[4].parse::<f64>().unwrap()) };
            let mut m = word_tabular::WordLM::new(soft); m.train(&items);
            let mut seen: Vec<&String> = vec![];
            for (c, _) in &items { if !seen.contains(&c) { seen.push(c); } }
            for c in seen {
                match m.generate(&args[3], c, 20) {
                    Ok(g) => { println!("{c}\t{}\t{}", g.text, g.stop);
                        for s in g.steps { println!("{c}\t{}\t{:.9}\t{}\t{}\t{}", s.word, s.score, s.a, s.matched, s.level); } }
                    Err(e) => println!("{c}\tERR {e}"),
                }
            }
        }
        Some("school") => for l in school_cases::run() { println!("{l}"); },
        Some("tt") => for l in tt_cases::run() { println!("{l}"); },
        Some("bench") => {
            let n = 5_000_000u64;
            let key = [1u32, 100 + '+' as u32, 1];
            let t0 = Instant::now();
            let mut acc = 0usize;
            for _ in 0..n { acc += t.lookup(std::hint::black_box(&key), mathctx::G).level; }
            let e = t0.elapsed();
            println!("rust lookup NUM + NUM: {} ns/op ({} ops, acc {})", e.as_nanos() as f64 / n as f64, n, acc);
            let m = 200_000u64;
            let t1 = Instant::now();
            let mut s = 0.0;
            for _ in 0..m { s += evaluate(std::hint::black_box("2 + 3 * 4"), mathctx::G, &t).ok().unwrap().value; }
            let e = t1.elapsed();
            println!("rust evaluate \"2 + 3 * 4\": {} ns/op ({} ops, sum {})", e.as_nanos() as f64 / m as f64, m, s);
        }
        _ => eprintln!("folosire: aimodel dump <cases.json> | aimodel bench"),
    }
}
