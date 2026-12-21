//! Port Rust al word_tabular.js: acelasi scor, atentie moale si clasament in 5 trepte.
use crate::json::J;
use std::collections::{BTreeMap, HashMap};

const PAD: u64 = 0;
const EOS: u64 = 1;
const V: usize = 5;

struct Row { tot: [f64; V], syms: HashMap<u64, [f64; V]> }
struct Spec { name: &'static str, k: usize, level: usize, prior: f64, ctx: bool }
pub struct Step { pub word: String, pub score: f64, pub a: f64, pub matched: usize, pub level: usize }
pub struct Gen { pub text: String, pub stop: &'static str, pub steps: Vec<Step> }

pub struct WordLM {
    specs: Vec<Spec>, tables: Vec<HashMap<u64, Row>>, w2id: HashMap<String, u64>, id2w: Vec<String>,
    c2id: HashMap<String, u64>, b: u64, freq: HashMap<u64, u64>, soft: Option<f64>, c0: f64,
}

struct Cand { sym: u64, score: f64, matched: usize, level: usize, a: f64, fin: f64, freq: u64 }

impl WordLM {
    pub fn new(soft: Option<f64>) -> Self {
        let specs = vec![
            Spec { name: "w1", k: 1, level: 1, prior: 1.0, ctx: false }, Spec { name: "w2", k: 2, level: 2, prior: 2.0, ctx: false },
            Spec { name: "w3", k: 3, level: 3, prior: 4.0, ctx: false }, Spec { name: "ctx", k: 1, level: 3, prior: 3.0, ctx: true },
        ];
        let n = specs.len();
        WordLM { specs, tables: (0..n).map(|_| HashMap::new()).collect(), w2id: HashMap::new(), id2w: vec!["<pad>".into(), "<eos>".into()],
                 c2id: HashMap::new(), b: 2, freq: HashMap::new(), soft, c0: 1.0 }
    }
    fn key(&self, ids: &[u64], end: usize, sp: &Spec, cid: u64) -> u64 {
        if sp.ctx { return cid * self.b + if end >= 1 { ids[end - 1] } else { PAD }; }
        let mut key = 0u64;
        for j in 0..sp.k { let i = end as i64 - sp.k as i64 + j as i64; key = key * self.b + if i >= 0 { ids[i as usize] } else { PAD }; }
        key
    }
    pub fn train(&mut self, items: &[(String, String)]) {
        let mut words: Vec<&str> = items.iter().flat_map(|(_, t)| t.split_whitespace()).collect();
        words.sort_unstable(); words.dedup();
        for w in words { self.w2id.insert(w.into(), self.id2w.len() as u64); self.id2w.push(w.into()); }
        let mut cs: Vec<&String> = items.iter().map(|(c, _)| c).collect(); cs.sort(); cs.dedup();
        for (i, c) in cs.iter().enumerate() { self.c2id.insert((*c).clone(), i as u64); }
        self.b = self.id2w.len() as u64;
        for (ctx, text) in items {
            let mut ids: Vec<u64> = text.split_whitespace().map(|w| self.w2id[w]).collect(); ids.push(EOS);
            let cid = self.c2id[ctx];
            for i in 0..ids.len() {
                *self.freq.entry(ids[i]).or_insert(0) += 1;
                let v = i.min(V - 1);
                for t in 0..self.specs.len() {
                    let key = self.key(&ids, i, &self.specs[t], cid);
                    let row = self.tables[t].entry(key).or_insert_with(|| Row { tot: [0.0; V], syms: HashMap::new() });
                    row.tot[v] += 1.0;
                    row.syms.entry(ids[i]).or_insert([0.0; V])[v] += 1.0;
                }
            }
        }
    }
    fn score(&self, ids: &[u64], cid: u64) -> Vec<Cand> {
        let v = ids.len().min(V - 1);
        let mut cand: BTreeMap<u64, (f64, usize, usize)> = BTreeMap::new();
        let mut ctx_row: Option<&Row> = None;
        for (t, sp) in self.specs.iter().enumerate() {
            let row = self.tables[t].get(&self.key(ids, ids.len(), sp, cid));
            if sp.ctx { ctx_row = row; }
            let Some(row) = row else { continue };
            if row.tot[v] == 0.0 { continue; }
            let lambda = row.tot[v] / (row.tot[v] + self.c0);
            for (&s, a) in &row.syms {
                if a[v] == 0.0 { continue; }
                let contrib = sp.prior * lambda * (a[v] / row.tot[v]);
                let e = cand.entry(s).or_insert((0.0, 0, 0));
                e.0 += contrib; e.1 += 1; e.2 = e.2.max(sp.level);
            }
        }
        let mut out: Vec<Cand> = cand.into_iter().map(|(sym, (score, matched, level))| {
            let a = match (self.soft, ctx_row) { (Some(s), Some(r)) if !r.syms.contains_key(&sym) => s, _ => 1.0 };
            Cand { sym, score, matched, level, a, fin: a * score, freq: *self.freq.get(&sym).unwrap_or(&0) }
        }).filter(|c| c.fin > 0.0).collect();
        out.sort_by(|x, y| {
            let d = if (y.fin - x.fin).abs() > 1e-9 { y.fin.partial_cmp(&x.fin).unwrap() } else { std::cmp::Ordering::Equal };
            d.then(y.matched.cmp(&x.matched)).then(y.level.cmp(&x.level)).then(y.freq.cmp(&x.freq)).then(x.sym.cmp(&y.sym))
        });
        out
    }
    pub fn generate(&self, prefix: &str, ctx: &str, max_len: usize) -> Result<Gen, String> {
        let cid = *self.c2id.get(ctx).ok_or(format!("context necunoscut: {ctx}"))?;
        let mut ids: Vec<u64> = vec![];
        for w in prefix.split_whitespace() { ids.push(*self.w2id.get(w).ok_or(format!("cuvant necunoscut: {w}"))?); }
        let (mut steps, mut stop) = (vec![], "max_len");
        while ids.len() < max_len {
            let last = ids.last().copied();
            let ok = |c: &Cand| if c.sym == EOS { last.map_or(false, |l| matches!(self.id2w[l as usize].as_str(), "." | "?" | "!")) } else { Some(c.sym) != last };
            let cands: Vec<Cand> = self.score(&ids, cid).into_iter().filter(|c| ok(c)).collect();
            let Some(top) = cands.first() else { stop = "no_context"; break };
            steps.push(Step { word: self.id2w[top.sym as usize].clone(), score: top.fin, a: top.a, matched: top.matched, level: top.level });
            if top.sym == EOS { stop = "eos"; break; }
            ids.push(top.sym);
        }
        Ok(Gen { text: ids.iter().map(|&i| self.id2w[i as usize].as_str()).collect::<Vec<_>>().join(" "), stop, steps })
    }
}

pub fn items_from(j: &J) -> Vec<(String, String)> {
    if let J::Arr(v) = j { v.iter().map(|o| (o.get("ctx").unwrap().as_str().unwrap().to_string(), o.get("text").unwrap().as_str().unwrap().to_string())).collect() } else { vec![] }
}
