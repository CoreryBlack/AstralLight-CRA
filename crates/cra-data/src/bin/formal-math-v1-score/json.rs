use std::collections::BTreeMap;

pub const MAX_INPUT_BYTES: usize = 65_536;
const MAX_DEPTH: usize = 16;
const MAX_NODES: usize = 4_096;
const MAX_STRING_BYTES: usize = 16_384;

#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    Null,
    Bool(bool),
    Number(String),
    String(String),
    Array(Vec<Value>),
    Object(BTreeMap<String, Value>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ErrorKind {
    Invalid,
    Truncated,
    Limit,
}

#[derive(Clone, Debug)]
pub struct JsonError {
    pub kind: ErrorKind,
    pub message: String,
}

pub fn parse(source: &str) -> Result<Value, JsonError> {
    if source.len() > MAX_INPUT_BYTES {
        return Err(JsonError {
            kind: ErrorKind::Limit,
            message: format!("input exceeds {MAX_INPUT_BYTES} byte limit"),
        });
    }
    let mut parser = Parser {
        source,
        bytes: source.as_bytes(),
        offset: 0,
        nodes: 0,
    };
    parser.skip_whitespace();
    let value = parser.value(0)?;
    parser.skip_whitespace();
    if parser.offset != parser.bytes.len() {
        return Err(parser.invalid("trailing data after JSON value"));
    }
    Ok(value)
}

pub fn stringify(value: &Value) -> String {
    let mut out = String::new();
    write_value(value, &mut out);
    out
}

impl Value {
    pub fn object(entries: impl IntoIterator<Item = (String, Value)>) -> Self {
        Self::Object(entries.into_iter().collect())
    }

    pub fn string(value: impl Into<String>) -> Self {
        Self::String(value.into())
    }

    pub fn array(values: impl IntoIterator<Item = Value>) -> Self {
        Self::Array(values.into_iter().collect())
    }

    pub fn get(&self, key: &str) -> Option<&Value> {
        match self {
            Self::Object(object) => object.get(key),
            _ => None,
        }
    }

    pub fn as_object(&self) -> Option<&BTreeMap<String, Value>> {
        match self {
            Self::Object(object) => Some(object),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[Value]> {
        match self {
            Self::Array(array) => Some(array),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(value) => Some(value),
            _ => None,
        }
    }
}

fn write_value(value: &Value, out: &mut String) {
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(value) => out.push_str(if *value { "true" } else { "false" }),
        Value::Number(value) => out.push_str(value),
        Value::String(value) => write_string(value, out),
        Value::Array(values) => {
            out.push('[');
            for (index, value) in values.iter().enumerate() {
                if index != 0 {
                    out.push(',');
                }
                write_value(value, out);
            }
            out.push(']');
        }
        Value::Object(values) => {
            out.push('{');
            for (index, (key, value)) in values.iter().enumerate() {
                if index != 0 {
                    out.push(',');
                }
                write_string(key, out);
                out.push(':');
                write_value(value, out);
            }
            out.push('}');
        }
    }
}

fn write_string(value: &str, out: &mut String) {
    out.push('"');
    for ch in value.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            ch if ch <= '\u{1f}' => out.push_str(&format!("\\u{:04x}", ch as u32)),
            ch => out.push(ch),
        }
    }
    out.push('"');
}

struct Parser<'a> {
    source: &'a str,
    bytes: &'a [u8],
    offset: usize,
    nodes: usize,
}

impl Parser<'_> {
    fn value(&mut self, depth: usize) -> Result<Value, JsonError> {
        if depth > MAX_DEPTH {
            return Err(self.limit("JSON nesting limit exceeded"));
        }
        self.nodes += 1;
        if self.nodes > MAX_NODES {
            return Err(self.limit("JSON node limit exceeded"));
        }
        self.skip_whitespace();
        match self.peek() {
            Some(b'n') => {
                self.literal(b"null")?;
                Ok(Value::Null)
            }
            Some(b't') => {
                self.literal(b"true")?;
                Ok(Value::Bool(true))
            }
            Some(b'f') => {
                self.literal(b"false")?;
                Ok(Value::Bool(false))
            }
            Some(b'"') => self.string().map(Value::String),
            Some(b'[') => self.array(depth + 1),
            Some(b'{') => self.object(depth + 1),
            Some(b'-' | b'0'..=b'9') => self.number().map(Value::Number),
            Some(_) => Err(self.invalid("unexpected character in JSON")),
            None => Err(self.truncated("expected JSON value")),
        }
    }

    fn array(&mut self, depth: usize) -> Result<Value, JsonError> {
        self.offset += 1;
        self.skip_whitespace();
        let mut values = Vec::new();
        if self.consume(b']') {
            return Ok(Value::Array(values));
        }
        loop {
            values.push(self.value(depth)?);
            self.skip_whitespace();
            if self.consume(b']') {
                return Ok(Value::Array(values));
            }
            if !self.consume(b',') {
                return if self.peek().is_none() {
                    Err(self.truncated("unterminated JSON array"))
                } else {
                    Err(self.invalid("expected ',' or ']' in JSON array"))
                };
            }
            self.skip_whitespace();
        }
    }

    fn object(&mut self, depth: usize) -> Result<Value, JsonError> {
        self.offset += 1;
        self.skip_whitespace();
        let mut values = BTreeMap::new();
        if self.consume(b'}') {
            return Ok(Value::Object(values));
        }
        loop {
            if self.peek() != Some(b'"') {
                return if self.peek().is_none() {
                    Err(self.truncated("unterminated JSON object"))
                } else {
                    Err(self.invalid("object keys must be strings"))
                };
            }
            let key = self.string()?;
            self.skip_whitespace();
            if !self.consume(b':') {
                return if self.peek().is_none() {
                    Err(self.truncated("expected ':' after object key"))
                } else {
                    Err(self.invalid("expected ':' after object key"))
                };
            }
            let value = self.value(depth)?;
            if values.insert(key, value).is_some() {
                return Err(self.invalid("duplicate object key"));
            }
            self.skip_whitespace();
            if self.consume(b'}') {
                return Ok(Value::Object(values));
            }
            if !self.consume(b',') {
                return if self.peek().is_none() {
                    Err(self.truncated("unterminated JSON object"))
                } else {
                    Err(self.invalid("expected ',' or '}' in JSON object"))
                };
            }
            self.skip_whitespace();
        }
    }

    fn string(&mut self) -> Result<String, JsonError> {
        self.offset += 1;
        let mut result = String::new();
        while let Some(byte) = self.peek() {
            match byte {
                b'"' => {
                    self.offset += 1;
                    if result.len() > MAX_STRING_BYTES {
                        return Err(self.limit("JSON string limit exceeded"));
                    }
                    return Ok(result);
                }
                b'\\' => {
                    self.offset += 1;
                    let escaped = match self.peek() {
                        Some(b'"') => {
                            self.offset += 1;
                            '"'
                        }
                        Some(92) => {
                            self.offset += 1;
                            char::from(92)
                        }
                        Some(b'/') => {
                            self.offset += 1;
                            '/'
                        }
                        Some(b'b') => {
                            self.offset += 1;
                            char::from(8)
                        }
                        Some(b'f') => {
                            self.offset += 1;
                            char::from(12)
                        }
                        Some(b'n') => {
                            self.offset += 1;
                            char::from(10)
                        }
                        Some(b'r') => {
                            self.offset += 1;
                            char::from(13)
                        }
                        Some(b't') => {
                            self.offset += 1;
                            char::from(9)
                        }
                        Some(b'u') => {
                            self.offset += 1;
                            let first = self.hex_quad()?;
                            let scalar = if (0xd800..=0xdbff).contains(&first) {
                                if self.peek() != Some(92)
                                    || self.bytes.get(self.offset + 1) != Some(&b'u')
                                {
                                    return Err(
                                        self.invalid("high surrogate missing low surrogate")
                                    );
                                }
                                self.offset += 2;
                                let second = self.hex_quad()?;
                                if !(0xdc00..=0xdfff).contains(&second) {
                                    return Err(self.invalid("invalid low surrogate"));
                                }
                                0x1_0000
                                    + (((first - 0xd800) as u32) << 10)
                                    + (second - 0xdc00) as u32
                            } else if (0xdc00..=0xdfff).contains(&first) {
                                return Err(self.invalid("unexpected low surrogate"));
                            } else {
                                first as u32
                            };
                            char::from_u32(scalar)
                                .ok_or_else(|| self.invalid("invalid Unicode scalar"))?
                        }
                        Some(_) => return Err(self.invalid("invalid JSON string escape")),
                        None => return Err(self.truncated("incomplete JSON string escape")),
                    };
                    result.push(escaped);
                }

                0x00..=0x1f => {
                    return Err(self.invalid("unescaped control character in JSON string"));
                }
                _ => {
                    let tail = &self.source[self.offset..];
                    let ch = tail.chars().next().expect("valid UTF-8 source");
                    self.offset += ch.len_utf8();
                    result.push(ch);
                }
            }
            if result.len() > MAX_STRING_BYTES {
                return Err(self.limit("JSON string limit exceeded"));
            }
        }
        Err(self.truncated("unterminated JSON string"))
    }

    fn hex_quad(&mut self) -> Result<u16, JsonError> {
        let mut value = 0u16;
        for _ in 0..4 {
            let Some(byte) = self.peek() else {
                return Err(self.truncated("incomplete Unicode escape"));
            };
            let digit = match byte {
                b'0'..=b'9' => byte - b'0',
                b'a'..=b'f' => byte - b'a' + 10,
                b'A'..=b'F' => byte - b'A' + 10,
                _ => return Err(self.invalid("invalid Unicode escape")),
            };
            value = value * 16 + digit as u16;
            self.offset += 1;
        }
        Ok(value)
    }

    fn number(&mut self) -> Result<String, JsonError> {
        let start = self.offset;
        self.consume(b'-');
        match self.peek() {
            Some(b'0') => {
                self.offset += 1;
                if matches!(self.peek(), Some(b'0'..=b'9')) {
                    return Err(self.invalid("leading zero in JSON number"));
                }
            }
            Some(b'1'..=b'9') => {
                self.offset += 1;
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.offset += 1;
                }
            }
            None => return Err(self.truncated("incomplete JSON number")),
            _ => return Err(self.invalid("invalid JSON number")),
        }
        if self.consume(b'.') {
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return if self.peek().is_none() {
                    Err(self.truncated("incomplete JSON fraction"))
                } else {
                    Err(self.invalid("invalid JSON fraction"))
                };
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.offset += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.offset += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.offset += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return if self.peek().is_none() {
                    Err(self.truncated("incomplete JSON exponent"))
                } else {
                    Err(self.invalid("invalid JSON exponent"))
                };
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.offset += 1;
            }
        }
        Ok(self.source[start..self.offset].to_owned())
    }

    fn literal(&mut self, literal: &[u8]) -> Result<(), JsonError> {
        for expected in literal {
            match self.peek() {
                Some(actual) if actual == *expected => self.offset += 1,
                None => return Err(self.truncated("incomplete JSON literal")),
                _ => return Err(self.invalid("invalid JSON literal")),
            }
        }
        Ok(())
    }

    fn skip_whitespace(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\n' | b'\r' | b'\t')) {
            self.offset += 1;
        }
    }

    fn consume(&mut self, byte: u8) -> bool {
        if self.peek() == Some(byte) {
            self.offset += 1;
            true
        } else {
            false
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.offset).copied()
    }

    fn invalid(&self, message: &str) -> JsonError {
        JsonError {
            kind: ErrorKind::Invalid,
            message: message.to_owned(),
        }
    }

    fn truncated(&self, message: &str) -> JsonError {
        JsonError {
            kind: ErrorKind::Truncated,
            message: message.to_owned(),
        }
    }

    fn limit(&self, message: &str) -> JsonError {
        JsonError {
            kind: ErrorKind::Limit,
            message: message.to_owned(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{ErrorKind, Value, parse, stringify};

    #[test]
    fn parses_and_round_trips_unicode_and_surrogate_pairs() {
        let value = parse(r#"{"label":"λ 🧮 \ud83d\udca1","items":[true,null,-1.25e2]}"#).unwrap();
        let encoded = stringify(&value);
        assert_eq!(parse(&encoded).unwrap(), value);
    }

    #[test]
    fn rejects_duplicate_keys_and_trailing_content() {
        assert_eq!(
            parse(r#"{"x":1,"x":2}"#).unwrap_err().kind,
            ErrorKind::Invalid
        );
        assert_eq!(parse("{} false").unwrap_err().kind, ErrorKind::Invalid);
    }

    #[test]
    fn reports_json_truncation_separately() {
        assert_eq!(
            parse(r#"{"x":"abc""#).unwrap_err().kind,
            ErrorKind::Truncated
        );
        assert_eq!(parse("[1,").unwrap_err().kind, ErrorKind::Truncated);
    }

    #[test]
    fn object_constructor_is_deterministic() {
        let value = Value::object([
            (String::from("z"), Value::Null),
            (String::from("a"), Value::Bool(true)),
        ]);
        assert_eq!(stringify(&value), r#"{"a":true,"z":null}"#);
    }
}
