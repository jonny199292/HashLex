//! Port Rust al tabular.js (model pe litere: ordin 1/2/3, 5 variante, scor agregat, probs, sample).
use std::collections::{BTreeMap, HashMap};

pub const PAD: u64 = 0;
pub const EOS: u64 = 1;
const V: usize = 5;

struct Row { tot: [f64; V], syms: HashMap<u64, [f64; V]> }
#[derive(Clone)]
pub struct Cand { pub sym: u64, pub score: f64 }
pub struct Prob { pub sym: u64, pub prob: f64 }
pub struct Step { pub pos: usize, pub variant: usize, pub symbol: String, pub score: f64 }
pub struct Gen { pub text: String, pub stop: &'static str, pub steps: Vec<Step> }

pub struct TabularLM { orders: Vec<usize>, priors: Vec<f64>, tables: Vec<HashMap<u64, Row>>, sym2id: HashMap<char, u64>, pub id2sym: Vec<String>, b: u64, space: Option<u64>, c0: f64 }

impl TabularLM {
    pub fn new(orders: &[usize]) -> Self {
        TabularLM { orders: orders.to_vec(), priors: orders.iter().map(|&k| (1u64 << (k - 1)) as f64).collect(), tables: orders.iter().map(|_| HashMap::new()).collect(),
                    sym2id: HashMap::new(), id2sym: vec!["<pad>".into(), "<eos>".into()], b: 2, space: None, c0: 1.0 }
    }
    pub fn enc(&self, c: char) -> Result<u64, String> { self.sym2id.get(&c).copied().ok_or(format!("simbol necunoscut: {c:?}")) }
    fn key(&self, ids: &[u64], end: usize, k: usize) -> u64 {
        let mut key = 0u64;
        for j in 0..k { let i = end as i64 - k as i64 + j as i64; key = key * self.b + if i >= 0 { ids[i as usize] } else { PAD }; }
        key
    }
    pub fn adv(&self, pos: usize, id: u64) -> usize { if Some(id) == self.space { 0 } else { pos + 1 } }
    pub fn train(&mut self, lines: &[String]) {
        let mut chars: Vec<char> = lines.iter().flat_map(|l| l.chars()).collect(); chars.sort_unstable(); chars.dedup();
        for c in chars { self.sym2id.insert(c, self.id2sym.len() as u64); self.id2sym.push(c.to_string()); }
        self.b = self.id2sym.len() as u64; self.space = self.sym2id.get(&' ').copied();
        for line in lines {
            let mut ids: Vec<u64> = line.chars().map(|c| self.sym2id[&c]).collect(); ids.push(EOS);
            let mut pos = 0usize;
            for i in 0..ids.len() {
                let (s, v) = (ids[i], pos.min(V - 1));
                for t in 0..self.orders.len() {
                    let key = self.key(&ids, i, self.orders[t]);
                    let row = self.tables[t].entry(key).or_insert_with(|| Row { tot: [0.0; V], syms: HashMap::new() });
                    row.tot[v] += 1.0; row.syms.entry(s).or_insert([0.0; V])[v] += 1.0;
                }
                pos = self.adv(pos, s);
            }
        }
    }
    pub fn score(&self, ids: &[u64], pos: usize) -> Vec<Cand> {
        let v = pos.min(V - 1);
        let mut cand: BTreeMap<u64, f64> = BTreeMap::new();
        for (t, &k) in self.orders.iter().enumerate() {
            let Some(row) = self.tables[t].get(&self.key(ids, ids.len(), k)) else { continue };
            if row.tot[v] == 0.0 { continue; }
            let lambda = row.tot[v] / (row.tot[v] + self.c0);
            for (&s, a) in &row.syms { if a[v] == 0.0 { continue; } *cand.entry(s).or_insert(0.0) += self.priors[t] * lambda * (a[v] / row.tot[v]); }
        }
        let mut out: Vec<Cand> = cand.into_iter().map(|(sym, score)| Cand { sym, score }).collect();
        out.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap().then(a.sym.cmp(&b.sym)));
        out
    }
    pub fn probs(&self, ids: &[u64], pos: usize, t: f64) -> Vec<Prob> {
        let c = self.score(ids, pos); let norm: f64 = self.priors.iter().sum();
        if c.is_empty() { return vec![]; }
        let mx = c.iter().map(|x| x.score / norm).fold(f64::NEG_INFINITY, f64::max);
        let w: Vec<f64> = c.iter().map(|x| ((x.score / norm - mx) / t).exp()).collect();
        let z: f64 = w.iter().sum();
        c.iter().zip(w).map(|(x, w)| Prob { sym: x.sym, prob: w / z }).collect()
    }
    pub fn sample(&self, prefix: &str, t: f64, seed: u32, max_len: usize) -> Result<String, String> {
        let mut st = seed;
        let mut rnd = move || { st = st.wrapping_add(0x6d2b79f5); let mut x = st; x = (x ^ (x >> 15)).wrapping_mul(x | 1); x ^= x.wrapping_add((x ^ (x >> 7)).wrapping_mul(x | 61)); (x ^ (x >> 14)) as f64 / 4294967296.0 };
        let mut ids: Vec<u64> = prefix.chars().map(|c| self.enc(c)).collect::<Result<_, _>>()?;
        let mut pos = 0; for &i in &ids { pos = self.adv(pos, i); }
        for _ in 0..max_len {
            let ps = self.probs(&ids, pos, t); if ps.is_empty() { break; }
            let mut r = rnd(); let mut pick = ps.last().unwrap().sym;
            for p in &ps { r -= p.prob; if r < 0.0 { pick = p.sym; break; } }
            if pick == EOS { break; }
            ids.push(pick); pos = self.adv(pos, pick);
        }
        Ok(ids.iter().map(|&i| self.id2sym[i as usize].as_str()).collect())
    }
    pub fn generate(&self, prefix: &str, max_len: usize) -> Result<Gen, String> {
        let mut ids: Vec<u64> = prefix.chars().map(|c| self.enc(c)).collect::<Result<_, _>>()?;
        let mut pos = 0; for &i in &ids { pos = self.adv(pos, i); }
        let (mut steps, mut stop) = (vec![], "max_len");
        for _ in 0..max_len {
            let c = self.score(&ids, pos);
            let Some(best) = c.first() else { stop = "no_context"; break };
            steps.push(Step { pos, variant: pos.min(V - 1), symbol: self.id2sym[best.sym as usize].clone(), score: best.score });
            if best.sym == EOS { stop = "eos"; break; }
            ids.push(best.sym); pos = self.adv(pos, best.sym);
        }
        Ok(Gen { text: ids.iter().map(|&i| self.id2sym[i as usize].as_str()).collect(), stop, steps })
    }
}
