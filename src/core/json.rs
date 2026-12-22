//! Zero-dependency RFC 8259 JSON parser, serializer, `Value`, `Map`, and `json!` macro.
use crate::err::{Error, Result};
use std::collections::BTreeMap;
use std::fmt;
use std::ops::Index;

pub type Map<K, V> = BTreeMap<K, V>;

#[derive(Clone, Debug)]
pub enum Value {
    Null,
    Bool(bool),
    Int(i64),
    Uint(u64),
    Float(f64),
    String(String),
    Array(Vec<Value>),
    Object(Map<String, Value>),
}

static NULL_VAL: Value = Value::Null;

impl Value {
    #[inline]
    pub fn is_null(&self) -> bool {
        matches!(self, Value::Null)
    }

    #[inline]
    pub fn get(&self, key: &str) -> Option<&Value> {
        match self {
            Value::Object(m) => m.get(key),
            _ => None,
        }
    }

    #[inline]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    #[inline]
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Value::Bool(b) => Some(*b),
            _ => None,
        }
    }

    #[inline]
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Value::Uint(u) => Some(*u),
            Value::Int(i) if *i >= 0 => Some(*i as u64),
            Value::Float(f) if f.is_finite() && *f >= 0.0 && f.fract() == 0.0 => Some(*f as u64),
            _ => None,
        }
    }

    #[inline]
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Value::Int(i) => Some(*i),
            Value::Uint(u) if *u <= i64::MAX as u64 => Some(*u as i64),
            Value::Float(f) if f.is_finite() && f.fract() == 0.0 => Some(*f as i64),
            _ => None,
        }
    }

    #[inline]
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Value::Float(f) => Some(*f),
            Value::Int(i) => Some(*i as f64),
            Value::Uint(u) => Some(*u as f64),
            _ => None,
        }
    }

    #[inline]
    pub fn as_array(&self) -> Option<&Vec<Value>> {
        match self {
            Value::Array(a) => Some(a),
            _ => None,
        }
    }

    #[inline]
    pub fn as_array_mut(&mut self) -> Option<&mut Vec<Value>> {
        match self {
            Value::Array(a) => Some(a),
            _ => None,
        }
    }

    #[inline]
    pub fn as_object(&self) -> Option<&Map<String, Value>> {
        match self {
            Value::Object(m) => Some(m),
            _ => None,
        }
    }

    #[inline]
    pub fn as_object_mut(&mut self) -> Option<&mut Map<String, Value>> {
        match self {
            Value::Object(m) => Some(m),
            _ => None,
        }
    }
}

impl Index<&str> for Value {
    type Output = Value;
    fn index(&self, key: &str) -> &Value {
        self.get(key).unwrap_or(&NULL_VAL)
    }
}

impl Index<usize> for Value {
    type Output = Value;
    fn index(&self, idx: usize) -> &Value {
        match self {
            Value::Array(a) => a.get(idx).unwrap_or(&NULL_VAL),
            _ => &NULL_VAL,
        }
    }
}

impl PartialEq for Value {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Value::Null, Value::Null) => true,
            (Value::Bool(a), Value::Bool(b)) => a == b,
            (Value::Int(a), Value::Int(b)) => a == b,
            (Value::Uint(a), Value::Uint(b)) => a == b,
            (Value::Int(a), Value::Uint(b)) => *a >= 0 && (*a as u64) == *b,
            (Value::Uint(a), Value::Int(b)) => *b >= 0 && *a == (*b as u64),
            (Value::Float(a), Value::Float(b)) => a == b,
            (Value::String(a), Value::String(b)) => a == b,
            (Value::Array(a), Value::Array(b)) => a == b,
            (Value::Object(a), Value::Object(b)) => a == b,
            _ => false,
        }
    }
}

impl PartialEq<&str> for Value {
    fn eq(&self, other: &&str) -> bool { self.as_str() == Some(*other) }
}
impl PartialEq<str> for Value {
    fn eq(&self, other: &str) -> bool { self.as_str() == Some(other) }
}
impl PartialEq<bool> for Value {
    fn eq(&self, other: &bool) -> bool { self.as_bool() == Some(*other) }
}
impl PartialEq<i32> for Value {
    fn eq(&self, other: &i32) -> bool { self.as_i64() == Some(*other as i64) }
}
impl PartialEq<i64> for Value {
    fn eq(&self, other: &i64) -> bool { self.as_i64() == Some(*other) }
}
impl PartialEq<u64> for Value {
    fn eq(&self, other: &u64) -> bool { self.as_u64() == Some(*other) }
}
impl PartialEq<usize> for Value {
    fn eq(&self, other: &usize) -> bool { self.as_u64() == Some(*other as u64) }
}

pub trait ToJson {
    fn to_json(&self) -> Value;
}

impl ToJson for Value { fn to_json(&self) -> Value { self.clone() } }
impl ToJson for bool { fn to_json(&self) -> Value { Value::Bool(*self) } }
impl ToJson for i32 { fn to_json(&self) -> Value { Value::Int(*self as i64) } }
impl ToJson for i64 { fn to_json(&self) -> Value { Value::Int(*self) } }
impl ToJson for u8 { fn to_json(&self) -> Value { Value::Uint(*self as u64) } }
impl ToJson for u16 { fn to_json(&self) -> Value { Value::Uint(*self as u64) } }
impl ToJson for u32 { fn to_json(&self) -> Value { Value::Uint(*self as u64) } }
impl ToJson for u64 { fn to_json(&self) -> Value { Value::Uint(*self) } }
impl ToJson for usize { fn to_json(&self) -> Value { Value::Uint(*self as u64) } }
impl ToJson for f32 {
    fn to_json(&self) -> Value {
        if self.is_finite() { Value::Float(*self as f64) } else { Value::Null }
    }
}
impl ToJson for f64 {
    fn to_json(&self) -> Value {
        if self.is_finite() { Value::Float(*self) } else { Value::Null }
    }
}
impl ToJson for str { fn to_json(&self) -> Value { Value::String(self.to_string()) } }
impl ToJson for String { fn to_json(&self) -> Value { Value::String(self.clone()) } }
impl<'a> ToJson for std::borrow::Cow<'a, str> { fn to_json(&self) -> Value { Value::String(self.to_string()) } }
impl ToJson for Map<String, Value> { fn to_json(&self) -> Value { Value::Object(self.clone()) } }
impl<T: ToJson + ?Sized> ToJson for &T { fn to_json(&self) -> Value { (*self).to_json() } }
impl<T: ToJson> ToJson for Option<T> {
    fn to_json(&self) -> Value {
        match self { Some(x) => x.to_json(), None => Value::Null }
    }
}
impl<T: ToJson> ToJson for Vec<T> {
    fn to_json(&self) -> Value { Value::Array(self.iter().map(ToJson::to_json).collect()) }
}
impl<T: ToJson> ToJson for [T] {
    fn to_json(&self) -> Value { Value::Array(self.iter().map(ToJson::to_json).collect()) }
}
impl<T: ToJson, const N: usize> ToJson for [T; N] {
    fn to_json(&self) -> Value { Value::Array(self.iter().map(ToJson::to_json).collect()) }
}

impl From<bool> for Value { fn from(v: bool) -> Self { Value::Bool(v) } }
impl From<i32> for Value { fn from(v: i32) -> Self { Value::Int(v as i64) } }
impl From<i64> for Value { fn from(v: i64) -> Self { Value::Int(v) } }
impl From<u8> for Value { fn from(v: u8) -> Self { Value::Uint(v as u64) } }
impl From<u16> for Value { fn from(v: u16) -> Self { Value::Uint(v as u64) } }
impl From<u32> for Value { fn from(v: u32) -> Self { Value::Uint(v as u64) } }
impl From<u64> for Value { fn from(v: u64) -> Self { Value::Uint(v) } }
impl From<usize> for Value { fn from(v: usize) -> Self { Value::Uint(v as u64) } }
impl From<f32> for Value {
    fn from(v: f32) -> Self {
        if v.is_finite() { Value::Float(v as f64) } else { Value::Null }
    }
}
impl From<f64> for Value {
    fn from(v: f64) -> Self {
        if v.is_finite() { Value::Float(v) } else { Value::Null }
    }
}
impl From<&str> for Value { fn from(v: &str) -> Self { Value::String(v.to_string()) } }
impl From<String> for Value { fn from(v: String) -> Self { Value::String(v) } }
impl From<&String> for Value { fn from(v: &String) -> Self { Value::String(v.clone()) } }
impl From<&Value> for Value { fn from(v: &Value) -> Self { v.clone() } }
impl From<Map<String, Value>> for Value { fn from(v: Map<String, Value>) -> Self { Value::Object(v) } }
impl<T: Into<Value>> From<Option<T>> for Value {
    fn from(v: Option<T>) -> Self {
        match v { Some(x) => x.into(), None => Value::Null }
    }
}
impl<T: Into<Value>> From<Vec<T>> for Value {
    fn from(v: Vec<T>) -> Self { Value::Array(v.into_iter().map(Into::into).collect()) }
}
impl<T: Clone + Into<Value>> From<&[T]> for Value {
    fn from(v: &[T]) -> Self { Value::Array(v.iter().cloned().map(Into::into).collect()) }
}
impl<T: Clone + Into<Value>, const N: usize> From<&[T; N]> for Value {
    fn from(v: &[T; N]) -> Self { Value::Array(v.iter().cloned().map(Into::into).collect()) }
}

impl fmt::Display for Value {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut buf = String::new();
        write_json(self, &mut buf, None, 0);
        f.write_str(&buf)
    }
}

pub fn to_string(v: &Value) -> Result<String> {
    let mut s = String::with_capacity(128);
    write_json(v, &mut s, None, 0);
    Ok(s)
}

pub fn to_vec(v: &Value) -> Result<Vec<u8>> {
    Ok(to_string(v)?.into_bytes())
}

pub fn to_vec_pretty(v: &Value) -> Result<Vec<u8>> {
    let mut s = String::with_capacity(256);
    write_json(v, &mut s, Some(2), 0);
    Ok(s.into_bytes())
}

fn write_escaped_str(s: &str, out: &mut String) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn write_indent(out: &mut String, n: usize) {
    for _ in 0..n {
        out.push(' ');
    }
}

fn write_json(v: &Value, out: &mut String, pretty: Option<usize>, depth: usize) {
    use std::fmt::Write;
    match v {
        Value::Null => out.push_str("null"),
        Value::Bool(true) => out.push_str("true"),
        Value::Bool(false) => out.push_str("false"),
        Value::Int(i) => { let _ = write!(out, "{i}"); }
        Value::Uint(u) => { let _ = write!(out, "{u}"); }
        Value::Float(f) => {
            if !f.is_finite() {
                out.push_str("null");
            } else {
                let s = format!("{f}");
                out.push_str(&s);
                if !s.contains('.') && !s.contains('e') && !s.contains('E') {
                    out.push_str(".0");
                }
            }
        }
        Value::String(s) => write_escaped_str(s, out),
        Value::Array(arr) => {
            out.push('[');
            if !arr.is_empty() {
                for (i, item) in arr.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    if let Some(ind) = pretty {
                        out.push('\n');
                        write_indent(out, (depth + 1) * ind);
                    }
                    write_json(item, out, pretty, depth + 1);
                }
                if let Some(ind) = pretty {
                    out.push('\n');
                    write_indent(out, depth * ind);
                }
            }
            out.push(']');
        }
        Value::Object(map) => {
            out.push('{');
            if !map.is_empty() {
                for (i, (k, val)) in map.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    if let Some(ind) = pretty {
                        out.push('\n');
                        write_indent(out, (depth + 1) * ind);
                    }
                    write_escaped_str(k, out);
                    out.push(':');
                    if pretty.is_some() {
                        out.push(' ');
                    }
                    write_json(val, out, pretty, depth + 1);
                }
                if let Some(ind) = pretty {
                    out.push('\n');
                    write_indent(out, depth * ind);
                }
            }
            out.push('}');
        }
    }
}

pub fn from_slice(bytes: &[u8]) -> Result<Value> {
    let s = std::str::from_utf8(bytes).map_err(|e| Error::msg(format!("json utf-8: {e}")))?;
    from_str(s)
}

pub fn from_str(s: &str) -> Result<Value> {
    let mut p = Parser { b: s.as_bytes(), i: 0 };
    let v = p.parse_value(0)?;
    p.skip_ws();
    if p.i != p.b.len() {
        return Err(Error::msg(format!("trailing bytes in json at {}", p.i)));
    }
    Ok(v)
}

struct Parser<'a> {
    b: &'a [u8],
    i: usize,
}

impl<'a> Parser<'a> {
    #[inline]
    fn skip_ws(&mut self) {
        while self.i < self.b.len() && matches!(self.b[self.i], b' ' | b'\t' | b'\r' | b'\n') {
            self.i += 1;
        }
    }

    #[inline]
    fn peek(&self) -> Option<u8> {
        self.b.get(self.i).copied()
    }

    fn parse_value(&mut self, depth: usize) -> Result<Value> {
        if depth > 128 {
            return Err(Error::msg("json nesting too deep"));
        }
        self.skip_ws();
        match self.peek() {
            Some(b'n') => self.expect_lit(b"null", Value::Null),
            Some(b't') => self.expect_lit(b"true", Value::Bool(true)),
            Some(b'f') => self.expect_lit(b"false", Value::Bool(false)),
            Some(b'"') => self.parse_string().map(Value::String),
            Some(b'[') => self.parse_array(depth + 1),
            Some(b'{') => self.parse_object(depth + 1),
            Some(b'-' | b'0'..=b'9') => self.parse_number(),
            Some(c) => Err(Error::msg(format!("unexpected byte '{}' at {}", c as char, self.i))),
            None => Err(Error::msg("unexpected eof in json")),
        }
    }

    fn expect_lit(&mut self, lit: &[u8], v: Value) -> Result<Value> {
        if self.b[self.i..].starts_with(lit) {
            self.i += lit.len();
            Ok(v)
        } else {
            Err(Error::msg(format!("invalid literal at {}", self.i)))
        }
    }

    fn parse_hex4(&mut self) -> Result<u16> {
        if self.i + 4 > self.b.len() {
            return Err(Error::msg("truncated \\u escape"));
        }
        let s = std::str::from_utf8(&self.b[self.i..self.i + 4]).map_err(|_| Error::msg("invalid \\u escape"))?;
        self.i += 4;
        u16::from_str_radix(s, 16).map_err(|_| Error::msg(format!("invalid hex escape '\\u{s}'")))
    }

    fn parse_string(&mut self) -> Result<String> {
        self.i += 1; // skip '"'
        let start = self.i;
        // Fast path: scan for '"' or '\\' without allocating intermediate escapes
        while self.i < self.b.len() {
            let c = self.b[self.i];
            if c == b'"' {
                let s = std::str::from_utf8(&self.b[start..self.i])
                    .map_err(|e| Error::msg(format!("json string utf-8: {e}")))?
                    .to_string();
                self.i += 1;
                return Ok(s);
            }
            if c == b'\\' {
                break;
            }
            if c < 0x20 {
                return Err(Error::msg(format!("control byte in json string at {}", self.i)));
            }
            self.i += 1;
        }
        let mut out = String::from(
            std::str::from_utf8(&self.b[start..self.i]).map_err(|e| Error::msg(format!("json utf-8: {e}")))?,
        );
        while self.i < self.b.len() {
            let c = self.b[self.i];
            if c == b'"' {
                self.i += 1;
                return Ok(out);
            }
            if c == b'\\' {
                self.i += 1;
                let esc = *self.b.get(self.i).ok_or_else(|| Error::msg("truncated escape"))?;
                self.i += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\x08'),
                    b'f' => out.push('\x0c'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let u1 = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&u1) {
                            if self.b[self.i..].starts_with(b"\\u") {
                                self.i += 2;
                                let u2 = self.parse_hex4()?;
                                if (0xDC00..=0xDFFF).contains(&u2) {
                                    let cp = 0x10000 + (((u1 as u32 - 0xD800) << 10) | (u2 as u32 - 0xDC00));
                                    out.push(char::from_u32(cp).unwrap_or('\u{FFFD}'));
                                } else {
                                    out.push('\u{FFFD}');
                                }
                            } else {
                                out.push('\u{FFFD}');
                            }
                        } else {
                            out.push(char::from_u32(u1 as u32).unwrap_or('\u{FFFD}'));
                        }
                    }
                    _ => return Err(Error::msg(format!("invalid escape '\\{}'", esc as char))),
                }
            } else if c < 0x20 {
                return Err(Error::msg(format!("control byte in json string at {}", self.i)));
            } else {
                let s0 = self.i;
                while self.i < self.b.len() && self.b[self.i] != b'"' && self.b[self.i] != b'\\' && self.b[self.i] >= 0x20 {
                    self.i += 1;
                }
                let chunk = std::str::from_utf8(&self.b[s0..self.i]).map_err(|e| Error::msg(format!("json utf-8: {e}")))?;
                out.push_str(chunk);
            }
        }
        Err(Error::msg("unterminated json string"))
    }

    fn parse_number(&mut self) -> Result<Value> {
        let start = self.i;
        let neg = if self.peek() == Some(b'-') {
            self.i += 1;
            true
        } else {
            false
        };
        match self.peek() {
            Some(b'0') => self.i += 1,
            Some(b'1'..=b'9') => {
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.i += 1;
                }
            }
            _ => return Err(Error::msg(format!("invalid json number at {start}"))),
        }
        let mut is_float = false;
        if self.peek() == Some(b'.') {
            is_float = true;
            self.i += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(Error::msg(format!("invalid fraction at {}", self.i)));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.i += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            is_float = true;
            self.i += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.i += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(Error::msg(format!("invalid exponent at {}", self.i)));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.i += 1;
            }
        }
        let raw = std::str::from_utf8(&self.b[start..self.i]).unwrap();
        if !is_float {
            if neg {
                if let Ok(v) = raw.parse::<i64>() {
                    return Ok(Value::Int(v));
                }
            } else if let Ok(v) = raw.parse::<u64>() {
                return Ok(Value::Uint(v));
            }
        }
        let f = raw.parse::<f64>().map_err(|_| Error::msg(format!("invalid number '{raw}'")))?;
        Ok(Value::Float(f))
    }

    fn parse_array(&mut self, depth: usize) -> Result<Value> {
        self.i += 1; // skip '['
        self.skip_ws();
        let mut arr = Vec::new();
        if self.peek() == Some(b']') {
            self.i += 1;
            return Ok(Value::Array(arr));
        }
        loop {
            arr.push(self.parse_value(depth)?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.i += 1,
                Some(b']') => {
                    self.i += 1;
                    return Ok(Value::Array(arr));
                }
                _ => return Err(Error::msg(format!("expected ',' or ']' at {}", self.i))),
            }
        }
    }

    fn parse_object(&mut self, depth: usize) -> Result<Value> {
        self.i += 1; // skip '{'
        self.skip_ws();
        let mut map = Map::new();
        if self.peek() == Some(b'}') {
            self.i += 1;
            return Ok(Value::Object(map));
        }
        loop {
            self.skip_ws();
            if self.peek() != Some(b'"') {
                return Err(Error::msg(format!("expected string key at {}", self.i)));
            }
            let key = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(Error::msg(format!("expected ':' at {}", self.i)));
            }
            self.i += 1;
            let val = self.parse_value(depth)?;
            map.insert(key, val);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.i += 1,
                Some(b'}') => {
                    self.i += 1;
                    return Ok(Value::Object(map));
                }
                _ => return Err(Error::msg(format!("expected ',' or '}}' at {}", self.i))),
            }
        }
    }
}

#[macro_export]
macro_rules! json_internal {
    (@array [$($elems:expr,)*]) => { vec![$($elems),*] };
    (@array [$($elems:expr),*]) => { vec![$($elems),*] };
    (@array [$($elems:expr,)*] null $($rest:tt)*) => {
        $crate::json_internal!(@array [$($elems,)* $crate::json::Value::Null] $($rest)*)
    };
    (@array [$($elems:expr,)*] true $($rest:tt)*) => {
        $crate::json_internal!(@array [$($elems,)* $crate::json::Value::Bool(true)] $($rest)*)
    };
    (@array [$($elems:expr,)*] false $($rest:tt)*) => {
        $crate::json_internal!(@array [$($elems,)* $crate::json::Value::Bool(false)] $($rest)*)
    };
    (@array [$($elems:expr,)*] [$($arr:tt)*] $($rest:tt)*) => {
        $crate::json_internal!(@array [$($elems,)* $crate::json!([$($arr)*])] $($rest)*)
    };
    (@array [$($elems:expr,)*] {$($obj:tt)*} $($rest:tt)*) => {
        $crate::json_internal!(@array [$($elems,)* $crate::json!({$($obj)*})] $($rest)*)
    };
    (@array [$($elems:expr,)*] $next:expr, $($rest:tt)*) => {
        $crate::json_internal!(@array [$($elems,)* $crate::json::ToJson::to_json(&($next)),] $($rest)*)
    };
    (@array [$($elems:expr,)*] $last:expr) => {
        $crate::json_internal!(@array [$($elems,)* $crate::json::ToJson::to_json(&($last))])
    };
    (@array [$($elems:expr),*] , $($rest:tt)*) => {
        $crate::json_internal!(@array [$($elems,)*] $($rest)*)
    };

    (@object $m:ident () () ()) => {};
    (@object $m:ident [$($key:tt)+] ($val:expr) , $($rest:tt)*) => {
        $m.insert(($($key)+).to_string(), $val);
        $crate::json_internal!(@object $m () ($($rest)*) ($($rest)*));
    };
    (@object $m:ident [$($key:tt)+] ($val:expr)) => {
        $m.insert(($($key)+).to_string(), $val);
    };
    (@object $m:ident ($($key:tt)+) (: null $($rest:tt)*) $copy:tt) => {
        $crate::json_internal!(@object $m [$($key)+] ($crate::json::Value::Null) $($rest)*);
    };
    (@object $m:ident ($($key:tt)+) (: true $($rest:tt)*) $copy:tt) => {
        $crate::json_internal!(@object $m [$($key)+] ($crate::json::Value::Bool(true)) $($rest)*);
    };
    (@object $m:ident ($($key:tt)+) (: false $($rest:tt)*) $copy:tt) => {
        $crate::json_internal!(@object $m [$($key)+] ($crate::json::Value::Bool(false)) $($rest)*);
    };
    (@object $m:ident ($($key:tt)+) (: [$($arr:tt)*] $($rest:tt)*) $copy:tt) => {
        $crate::json_internal!(@object $m [$($key)+] ($crate::json!([$($arr)*])) $($rest)*);
    };
    (@object $m:ident ($($key:tt)+) (: {$($obj:tt)*} $($rest:tt)*) $copy:tt) => {
        $crate::json_internal!(@object $m [$($key)+] ($crate::json!({$($obj)*})) $($rest)*);
    };
    (@object $m:ident ($($key:tt)+) (: $val:expr , $($rest:tt)*) $copy:tt) => {
        $crate::json_internal!(@object $m [$($key)+] ($crate::json::ToJson::to_json(&($val))) , $($rest)*);
    };
    (@object $m:ident ($($key:tt)+) (: $val:expr) $copy:tt) => {
        $crate::json_internal!(@object $m [$($key)+] ($crate::json::ToJson::to_json(&($val))));
    };
    (@object $m:ident () ($key:literal : $($rest:tt)*) $copy:tt) => {
        $crate::json_internal!(@object $m ($key) (: $($rest)*) (: $($rest)*));
    };
}

#[macro_export]
macro_rules! json {
    (null) => { $crate::json::Value::Null };
    (true) => { $crate::json::Value::Bool(true) };
    (false) => { $crate::json::Value::Bool(false) };
    ([]) => { $crate::json::Value::Array(Vec::new()) };
    ([ $($tt:tt)+ ]) => { $crate::json::Value::Array($crate::json_internal!(@array [] $($tt)+)) };
    ({}) => { $crate::json::Value::Object($crate::json::Map::new()) };
    ({ $($tt:tt)+ }) => {{
        let mut _m = $crate::json::Map::new();
        $crate::json_internal!(@object _m () ($($tt)+) ($($tt)+));
        $crate::json::Value::Object(_m)
    }};
    ($other:expr) => {
        $crate::json::ToJson::to_json(&($other))
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_parse_and_roundtrip() {
        let src = r#"{"ok":true,"n":-42,"u":18446744073709551615,"f":3.5,"s":"hi\n\"🦀\"\u0041\uD83D\uDE00","arr":[null,1,2]}"#;
        let v = from_str(src).unwrap();
        assert_eq!(v["ok"], true);
        assert_eq!(v["n"], -42);
        assert_eq!(v["u"].as_u64(), Some(u64::MAX));
        assert_eq!(v["f"].as_f64(), Some(3.5));
        assert_eq!(v["s"], "hi\n\"🦀\"A😀");
        assert_eq!(v["arr"][1], 1);
        let s2 = to_string(&v).unwrap();
        let v2 = from_str(&s2).unwrap();
        assert_eq!(v, v2);
    }
}
