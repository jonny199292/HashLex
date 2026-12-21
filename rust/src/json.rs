//! JSON minimal (std only): suficient pentru tests/cases/math.json.
#[derive(Debug, Clone)]
pub enum J {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<J>),
    Obj(Vec<(String, J)>),
}

impl J {
    pub fn get(&self, k: &str) -> Option<&J> {
        if let J::Obj(v) = self { v.iter().find(|(n, _)| n == k).map(|(_, x)| x) } else { None }
    }
    pub fn as_str(&self) -> Option<&str> {
        if let J::Str(s) = self { Some(s) } else { None }
    }
}

pub fn parse(src: &str) -> Result<J, String> {
    let b: Vec<char> = src.chars().collect();
    let mut i = 0;
    let v = value(&b, &mut i)?;
    ws(&b, &mut i);
    if i != b.len() { return Err(format!("text in plus la {i}")); }
    Ok(v)
}

fn ws(b: &[char], i: &mut usize) { while *i < b.len() && b[*i].is_whitespace() { *i += 1; } }

fn value(b: &[char], i: &mut usize) -> Result<J, String> {
    ws(b, i);
    let c = *b.get(*i).ok_or("sfarsit neasteptat")?;
    match c {
        '{' => {
            *i += 1; let mut out = vec![];
            loop {
                ws(b, i);
                if b.get(*i) == Some(&'}') { *i += 1; break; }
                let k = match value(b, i)? { J::Str(s) => s, _ => return Err("cheie non-string".into()) };
                ws(b, i);
                if b.get(*i) != Some(&':') { return Err("lipseste ':'".into()); }
                *i += 1;
                out.push((k, value(b, i)?));
                ws(b, i);
                match b.get(*i) { Some(',') => *i += 1, Some('}') => { *i += 1; break; } _ => return Err("obiect invalid".into()) }
            }
            Ok(J::Obj(out))
        }
        '[' => {
            *i += 1; let mut out = vec![];
            loop {
                ws(b, i);
                if b.get(*i) == Some(&']') { *i += 1; break; }
                out.push(value(b, i)?);
                ws(b, i);
                match b.get(*i) { Some(',') => *i += 1, Some(']') => { *i += 1; break; } _ => return Err("lista invalida".into()) }
            }
            Ok(J::Arr(out))
        }
        '"' => {
            *i += 1; let mut s = String::new();
            while *i < b.len() && b[*i] != '"' {
                if b[*i] == '\\' {
                    *i += 1;
                    match b.get(*i) {
                        Some('n') => s.push('\n'), Some('t') => s.push('\t'), Some('"') => s.push('"'),
                        Some('\\') => s.push('\\'), Some('/') => s.push('/'),
                        _ => return Err("escape nesuportat".into()),
                    }
                } else { s.push(b[*i]); }
                *i += 1;
            }
            if *i >= b.len() { return Err("string neinchis".into()); }
            *i += 1;
            Ok(J::Str(s))
        }
        't' if b[*i..].starts_with(&['t', 'r', 'u', 'e']) => { *i += 4; Ok(J::Bool(true)) }
        'f' if b[*i..].starts_with(&['f', 'a', 'l', 's', 'e']) => { *i += 5; Ok(J::Bool(false)) }
        'n' if b[*i..].starts_with(&['n', 'u', 'l', 'l']) => { *i += 4; Ok(J::Null) }
        _ => {
            let st = *i;
            while *i < b.len() && (b[*i].is_ascii_digit() || "+-.eE".contains(b[*i])) { *i += 1; }
            b[st..*i].iter().collect::<String>().parse().map(J::Num).map_err(|_| format!("valoare invalida la {st}"))
        }
    }
}
