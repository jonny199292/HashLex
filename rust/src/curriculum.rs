// Port of src/curriculum.js: letters -> syllables -> words -> sentences with gating.
use crate::morphology::{class_of, validate_morphology};
pub const STAGES: [&str; 4] = ["letters", "syllables", "words", "sentences"];
const ON2: &str = "bl br ch cl cr dr fl fr gl gr ph pl pr sc sh sk sl sm sn sp st sw th tr tw wh wr";
const ON3: &str = "str spr spl scr thr shr chr squ";
fn in_set(set: &str, s: &str) -> bool { set.split(' ').any(|x| x == s) }

pub fn syllabify(word: &str) -> Vec<String> {
    let w: Vec<char> = word.to_lowercase().chars().collect(); let cls: Vec<char> = class_of(&word.to_lowercase()).chars().collect();
    let mut groups: Vec<(usize, usize)> = vec![]; let mut i = 0;
    while i < cls.len() { if cls[i] == 'V' { let mut j = i; while j < cls.len() && cls[j] == 'V' { j += 1; } groups.push((i, j)); i = j; } else { i += 1; } }
    if groups.is_empty() { return vec![w.iter().collect()]; }
    let mut cuts = vec![];
    for g in 0..groups.len() - 1 {
        let (a, b) = (groups[g].1, groups[g + 1].0); let run: String = w[a..b].iter().collect(); let n = b - a;
        let mut on = n.min(1);
        if n >= 3 && in_set(ON3, &run[n - 3..]) { on = 3; } else if n >= 2 && in_set(ON2, &run[n - 2..]) { on = 2; }
        cuts.push(b - on);
    }
    let mut out = vec![]; let mut s = 0; for c in cuts { out.push(w[s..c].iter().collect()); s = c; } out.push(w[s..].iter().collect()); out
}

pub struct Teach { pub ok: bool, pub again: bool, pub reason: String, pub missing: Vec<String> }
pub struct Curriculum { pub th: [usize; 3], pub k: [Vec<String>; 4] }

fn only_lower(s: &str, min: usize, max: usize) -> bool { let n = s.chars().count(); n >= min && n <= max && s.chars().all(|c| c.is_ascii_lowercase()) }
fn tokens(s: &str) -> Vec<String> { // match(/[a-z]+/g)
    let mut out = vec![]; let mut cur = String::new();
    for c in s.chars() { if c.is_ascii_lowercase() { cur.push(c); } else if !cur.is_empty() { out.push(std::mem::take(&mut cur)); } }
    if !cur.is_empty() { out.push(cur); } out
}

impl Curriculum {
    pub fn new(th: [usize; 3]) -> Self { Curriculum { th, k: [vec![], vec![], vec![], vec![]] } }
    fn si(s: &str) -> usize { STAGES.iter().position(|x| *x == s).unwrap() }
    pub fn count(&self, s: &str) -> usize { self.k[Self::si(s)].len() }
    pub fn need(&self, s: &str) -> Option<usize> { let i = Self::si(s); if i < 3 { Some(self.th[i]) } else { None } }
    pub fn open(&self, s: &str) -> bool { let i = Self::si(s); i == 0 || (self.count(STAGES[i - 1]) >= self.need(STAGES[i - 1]).unwrap() && self.open(STAGES[i - 1])) }
    pub fn stage(&self) -> &'static str { let mut cur = "letters"; for s in STAGES { if self.open(s) { cur = s; } } cur }
    fn has(&self, s: &str, item: &str) -> bool { self.k[Self::si(s)].iter().any(|x| x == item) }
    pub fn teach(&mut self, stage: &str, raw: &str) -> Teach {
        let item = raw.to_lowercase().trim().to_string();
        let fail = |reason: String, missing: Vec<String>| Teach { ok: false, again: false, reason, missing };
        if !STAGES.contains(&stage) { return fail("unknown stage".into(), vec![]); }
        if !self.open(stage) { let p = STAGES[Self::si(stage) - 1]; return fail(format!("stage \"{stage}\" is locked: learn {} {p} first ({}/{})", self.need(p).unwrap(), self.count(p), self.need(p).unwrap()), vec![]); }
        if self.has(stage, &item) { return Teach { ok: true, again: true, reason: "already known".into(), missing: vec![] }; }
        match stage {
            "letters" => { if !only_lower(&item, 1, 1) { return fail("a letter is a single a-z character".into(), vec![]); } }
            "syllables" => {
                if !only_lower(&item, 1, 4) { return fail("a syllable has 1-4 letters".into(), vec![]); }
                let m = validate_morphology(&item); if !m.ok { return fail(format!("bad shape: {}", m.reason), vec![]); }
                let cls = class_of(&item); let mut groups = 0; let mut prev = ' '; for c in cls.chars() { if c == 'V' && prev != 'V' { groups += 1; } prev = c; }
                if groups != 1 { return fail("a syllable has exactly one vowel group".into(), vec![]); }
                let mut uniq: Vec<char> = vec![]; for c in item.chars() { if !uniq.contains(&c) { uniq.push(c); } }
                let miss: Vec<String> = uniq.into_iter().map(|c| c.to_string()).filter(|c| !self.has("letters", c)).collect();
                if !miss.is_empty() { return fail(format!("unknown letters: {}", miss.join(" ")), miss); }
            }
            "words" => {
                if !only_lower(&item, 2, usize::MAX) { return fail("a word has letters only, 2 or more".into(), vec![]); }
                let m = validate_morphology(&item); if !m.ok { return fail(format!("bad shape: {}", m.reason), vec![]); }
                let miss: Vec<String> = syllabify(&item).into_iter().filter(|s| !self.has("syllables", s)).collect();
                if !miss.is_empty() { return fail(format!("unknown syllables: {}", miss.join("-")), miss); }
            }
            _ => {
                let toks = tokens(&item); if toks.len() < 2 { return fail("a sentence has 2 or more words".into(), vec![]); }
                let mut miss: Vec<String> = vec![]; for w in toks { if !self.has("words", &w) && !miss.contains(&w) { miss.push(w); } }
                if !miss.is_empty() { return fail(format!("unknown words: {}", miss.join(", ")), miss); }
            }
        }
        self.k[Self::si(stage)].push(item); Teach { ok: true, again: false, reason: "learned".into(), missing: vec![] }
    }
    pub fn lesson(&mut self, lex: &[&str], sentences: &[&str], n: [usize; 4]) -> (Option<&'static str>, Vec<String>) {
        let target = STAGES.iter().position(|s| self.open(s) && (*s == "sentences" || self.count(s) < self.need(s).unwrap())).map_or(0, |i| i);
        for si in (0..=target).rev() {
            let s = STAGES[si];
            let pool: Vec<String> = match s {
                "letters" => "abcdefghijklmnopqrstuvwxyz".chars().map(|c| c.to_string()).collect(),
                "syllables" => { let mut c: Vec<(String, usize)> = vec![]; for w in lex { for y in syllabify(w) { if let Some(e) = c.iter_mut().find(|e| e.0 == y) { e.1 += 1; } else { c.push((y, 1)); } } }
                    c.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.chars().count().cmp(&b.0.chars().count()))); c.into_iter().map(|x| x.0).collect() }
                "words" => { let mut v: Vec<String> = lex.iter().map(|x| x.to_string()).collect(); v.sort_by(|a, b| a.chars().count().cmp(&b.chars().count())); v }
                _ => sentences.iter().map(|x| x.to_string()).collect(),
            };
            let mut got = vec![];
            for it in pool { if got.len() >= n[si] { break; } if self.has(s, &it) { continue; } if self.teach(s, &it).ok { got.push(it); } }
            if !got.is_empty() { return (Some(s), got); }
        }
        (None, vec![])
    }
    pub fn skip(&mut self, lex: &[&str], sentences: &[&str]) {
        let add = |me: &mut Self, s: &str, it: String| { if !me.has(s, &it) { me.k[Self::si(s)].push(it); } };
        for c in "abcdefghijklmnopqrstuvwxyz".chars() { add(self, "letters", c.to_string()); }
        for w in lex { for y in syllabify(w) { add(self, "syllables", y); } add(self, "words", w.to_string()); }
        for s in sentences { add(self, "sentences", s.to_string()); }
    }
}
