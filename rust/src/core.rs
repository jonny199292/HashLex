//! Nucleu: cheie = (mask u64, hash u64), fara string-uri. Tokenii sunt u32.
//! Interning exact: fiecare nod pastreaza calea de tokeni, deci o coliziune se numara si nu amesteca regulile.
use std::collections::HashMap;

const OFFSET: u64 = 0xcbf29ce484222325;
const PRIME: u64 = 0x100000001b3;

#[inline]
pub fn fnv_step(mut h: u64, tok: u32) -> u64 {
    for b in tok.to_le_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(PRIME);
    }
    h
}

#[derive(Clone, Copy)]
pub struct Rule<A: Copy> {
    pub action: A,
    pub priority: i32,
    pub ctx: u8, // 0 = fara context
    pub name: &'static str,
}

struct Node<A: Copy> {
    path: Vec<u32>,
    rules: Vec<Rule<A>>,
}

#[derive(Debug, PartialEq, Clone, Copy)]
pub enum Status {
    Ok,
    NoRule,
    Ambiguous,
}

pub struct Lookup<A: Copy> {
    pub status: Status,
    pub level: usize,
    pub rule: Option<Rule<A>>,
    pub candidates: Vec<&'static str>,
}

pub struct LogicalTable<A: Copy> {
    nodes: HashMap<(u64, u64), Vec<Node<A>>>,
    hash_mask: u64,
    pub collisions: u64,
}

impl<A: Copy> LogicalTable<A> {
    pub fn new(hash_bits: u32) -> Self {
        let hash_mask = if hash_bits >= 64 { u64::MAX } else { (1u64 << hash_bits) - 1 };
        Self { nodes: HashMap::new(), hash_mask, collisions: 0 }
    }

    #[inline]
    fn key(&self, level: usize, h: u64) -> (u64, u64) {
        ((1u64 << level) - 1, h & self.hash_mask) // mask unar: 1, 11, 111
    }

    pub fn train(&mut self, tokens: &[u32], action: A, priority: i32, ctx: u8, name: &'static str) {
        let mut h = OFFSET;
        for (i, &t) in tokens.iter().enumerate() {
            h = fnv_step(h, t);
            let key = self.key(i + 1, h);
            let bucket = self.nodes.entry(key).or_default();
            let path = &tokens[..=i];
            let pos = match bucket.iter().position(|n| n.path == path) {
                Some(p) => p,
                None => {
                    if !bucket.is_empty() {
                        self.collisions += 1;
                    }
                    bucket.push(Node { path: path.to_vec(), rules: Vec::new() });
                    bucket.len() - 1
                }
            };
            if i == tokens.len() - 1 {
                bucket[pos].rules.push(Rule { action, priority, ctx, name });
            }
        }
    }

    /// Cel mai lung match cu regula; fallback la nivel mai mic; conflict: prioritate, apoi Ambiguous.
    pub fn lookup(&self, tokens: &[u32], ctx: u8) -> Lookup<A> {
        let mut h = OFFSET;
        let mut best: Option<(usize, Vec<Rule<A>>)> = None;
        for i in 0..tokens.len() {
            h = fnv_step(h, tokens[i]);
            let Some(bucket) = self.nodes.get(&self.key(i + 1, h)) else { break };
            let Some(node) = bucket.iter().find(|n| n.path == tokens[..=i]) else { break };
            let rules: Vec<Rule<A>> = node.rules.iter().filter(|r| r.ctx == 0 || ctx == 0 || r.ctx == ctx).copied().collect();
            if !rules.is_empty() {
                best = Some((i + 1, rules));
            }
        }
        let Some((level, rules)) = best else {
            return Lookup { status: Status::NoRule, level: 0, rule: None, candidates: vec![] };
        };
        let top = rules.iter().map(|r| r.priority).max().unwrap();
        let winners: Vec<&Rule<A>> = rules.iter().filter(|r| r.priority == top).collect();
        if winners.len() > 1 {
            return Lookup { status: Status::Ambiguous, level, rule: None, candidates: winners.iter().map(|r| r.name).collect() };
        }
        Lookup { status: Status::Ok, level, rule: Some(*winners[0]), candidates: vec![] }
    }
}
