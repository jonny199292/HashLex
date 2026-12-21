//! Port Rust al dots.js. Hash-ul e identic cu cel din JS (2x FNV-1a 32 pe text), deci cheile se compara 1:1.
use std::collections::HashMap;

fn fnv(s: &str, seed: u32) -> u32 {
    let mut h = seed;
    for b in s.bytes() { h ^= b as u32; h = h.wrapping_mul(0x01000193); }
    h
}
pub fn hash64(s: &str) -> String { format!("{:08x}{:08x}", fnv(s, 0x811c9dc5), fnv(s, 0x9747b28c)) }
fn chain(prev: &str, payload: &str) -> String { hash64(&format!("{prev}|{payload}")) }

pub struct Img { pub w: usize, pub h: usize, pub data: Vec<u8> } // RGBA

pub struct Dot { pub ix: i32, pub iy: i32, pub nx: f64, pub ny: f64, pub rgb: [u32; 3], pub layer: usize }
pub struct Res { pub dots: Vec<Dot>, pub levels: u32 }
pub struct Key { pub l1: String, pub l2: String, pub l3: String, pub pattern: &'static str }

const LAYER_NAMES: [&str; 3] = ["flat", "edge_mid", "edge_strong"];
fn luma(c: [u8; 3]) -> f64 { 0.299 * c[0] as f64 + 0.587 * c[1] as f64 + 0.114 * c[2] as f64 }

pub fn extract(img: &Img, step: usize, levels: u32, min_edge: f64) -> Res {
    let px = |x: usize, y: usize| -> [u8; 3] {
        let (x, y) = (x.min(img.w - 1), y.min(img.h - 1));
        let i = (y * img.w + x) * 4;
        [img.data[i], img.data[i + 1], img.data[i + 2]]
    };
    let (nx_, ny_) = ((img.w - 1) / step + 1, (img.h - 1) / step + 1);
    let bstep = 256.0 / levels as f64;
    let bucket = |v: u8| -> u32 { ((v as f64 / bstep).floor() as u32).min(levels - 1) };
    let mut dots = vec![];
    for iy in 0..ny_ { for ix in 0..nx_ {
        let (x, y) = (ix * step, iy * step);
        let c = px(x, y); let lc = luma(c);
        let (lr, ld, ldg) = (luma(px(x + step, y)), luma(px(x, y + step)), luma(px(x + step, y + step)));
        let (gx, gy) = (lr - lc, ld - lc);
        let edge = gx.abs().max(gy.abs()).max((ldg - lc).abs());
        if edge < min_edge { continue; }
        let layer = if edge > 55.0 { 2 } else if edge > 28.0 { 1 } else { 0 };
        let m = gx.hypot(gy);
        let ok = m >= 0.5 * edge;
        // buffer-ul JS tine nx,ny in Float32Array: aceeasi rotunjire la f32
        let (nx, ny) = if ok { ((gx / m) as f32 as f64, (gy / m) as f32 as f64) } else { (0.0, 0.0) };
        dots.push(Dot { ix: ix as i32, iy: iy as i32, nx, ny, rgb: [bucket(c[0]), bucket(c[1]), bucket(c[2])], layer });
    } }
    Res { dots, levels }
}

fn normal_bucket(nx: f64, ny: f64) -> u32 {
    let (ax, ay) = (nx.abs(), ny.abs());
    let mx = ax.max(ay);
    if mx < 1e-6 { return 4; }
    if (ax - ay).abs() < 0.25 * mx { return 4; }
    if ax > ay { if nx >= 0.0 { 0 } else { 1 } } else if ny >= 0.0 { 2 } else { 3 }
}

fn pattern_of(vs: &[(i32, i32)]) -> &'static str {
    match vs.len() {
        0 => "isolated", 1 => "end",
        2 => {
            let (a, b) = (vs[0], vs[1]);
            if a.0 + b.0 == 0 && a.1 + b.1 == 0 { return if a.1 == 0 { "line_h" } else if a.0 == 0 { "line_v" } else { "line_d" }; }
            if a.0 * b.0 + a.1 * b.1 == 0 { "corner" } else { "bend" }
        }
        _ => "junction",
    }
}

const DIRS: [(i32, i32); 8] = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1), (1, -1), (-1, 1)];

pub fn build_keys(res: &Res) -> Vec<Key> {
    let at: HashMap<(i32, i32), usize> = res.dots.iter().enumerate().map(|(i, d)| ((d.ix, d.iy), i)).collect();
    let l1tok: Vec<String> = res.dots.iter().map(|d| {
        // JS: colorBucket(rgba) recalculat din valoarea cuantizata (bucket*bstep); aici e direct bucketul
        format!("{}|n{}|c{},{},{}", LAYER_NAMES[d.layer], normal_bucket(d.nx, d.ny), d.rgb[0], d.rgb[1], d.rgb[2])
    }).collect();
    let mut out = vec![];
    for (i, d) in res.dots.iter().enumerate() {
        let has = |dx: i32, dy: i32| at.contains_key(&(d.ix + dx, d.iy + dy));
        let (mut vs, mut rel) = (vec![], vec![]);
        for &(dx, dy) in &DIRS {
            if dx != 0 && dy != 0 && (has(dx, 0) || has(0, dy)) { continue; }
            if let Some(&j) = at.get(&(d.ix + dx, d.iy + dy)) { vs.push((dx, dy)); rel.push(format!("{dx},{dy}:{}", l1tok[j])); }
        }
        rel.sort();
        let pattern = pattern_of(&vs);
        let l1 = hash64(&l1tok[i]);
        let l2 = chain(&l1, &rel.join(";"));
        let l3 = chain(&l2, pattern);
        out.push(Key { l1, l2, l3, pattern });
    }
    out
}

pub fn count_patterns(keys: &[Key]) -> Vec<(&'static str, usize)> {
    let mut m: Vec<(&'static str, usize)> = vec![];
    for k in keys { match m.iter_mut().find(|e| e.0 == k.pattern) { Some(e) => e.1 += 1, None => m.push((k.pattern, 1)) } }
    m.sort();
    m
}

pub fn classify(counts: &[(&'static str, usize)]) -> &'static str {
    let c = |n: &str| counts.iter().find(|e| e.0 == n).map_or(0, |e| e.1);
    if c("corner") == 4 && c("end") == 0 && c("junction") == 0 && c("bend") == 0 { "rect" }
    else if c("corner") == 0 && c("end") == 0 && c("bend") + c("line_d") >= 8 { "round" }
    else { "unknown" }
}

// imagini sintetice identice cu cele din tests/dots.test.mjs
pub fn synth(kind: &str) -> Img {
    let (w, h) = (200usize, 200usize);
    let (bg, fg) = ([30u8, 30, 40], [200u8, 60, 60]);
    let mut data = vec![255u8; w * h * 4];
    for y in 0..h { for x in 0..w {
        let inside = match kind {
            "circle" => { let (dx, dy) = (x as i64 - 100, y as i64 - 100); dx * dx + dy * dy < 1600 }
            "shifted" => x >= 60 && x < 140 && y >= 52 && y < 132,
            _ => x >= 44 && x < 124 && y >= 44 && y < 124,
        };
        let mut c = if inside { fg } else { bg };
        if kind == "bright" { for v in c.iter_mut() { *v = ((*v as f64 * 1.05).round()).min(255.0) as u8; } }
        let i = (y * w + x) * 4; data[i..i + 3].copy_from_slice(&c);
    } }
    Img { w, h, data }
}
