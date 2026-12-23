//! Zero-dependency, safe-Rust `safetensors` reader (`unsafe_code = "forbid"`).
//!
//! Validates the 8-byte header length, parses JSON tensor metadata (`dtype`, `shape`,
//! `data_offsets`), checks bounds/alignment, and exposes FP32 tensors safely.

use std::collections::HashMap;
use std::fmt;
use std::fs;
use std::path::Path;

/// Errors returned while parsing or reading a `.safetensors` file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SafetensorsError {
    /// I/O error reading the file.
    Io(String),
    /// Truncated header or payload.
    Truncated,
    /// Malformed UTF-8 or JSON header.
    InvalidHeader(String),
    /// Requested tensor name was not found.
    MissingTensor(String),
    /// Tensor dtype or shape did not match expectation.
    Mismatch(String),
}

impl fmt::Display for SafetensorsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(msg) => write!(f, "safetensors I/O error: {msg}"),
            Self::Truncated => write!(f, "safetensors file is truncated"),
            Self::InvalidHeader(msg) => write!(f, "invalid safetensors header: {msg}"),
            Self::MissingTensor(name) => write!(f, "missing tensor: {name}"),
            Self::Mismatch(msg) => write!(f, "tensor mismatch: {msg}"),
        }
    }
}

impl std::error::Error for SafetensorsError {}

/// Metadata for one tensor stored in a `.safetensors` buffer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorInfo {
    /// Tensor dtype string (e.g. `"F32"`).
    pub dtype: String,
    /// Tensor shape dimensions.
    pub shape: Vec<usize>,
    /// Start byte offset relative to the start of the data payload.
    pub start: usize,
    /// End byte offset (exclusive) relative to the start of the data payload.
    pub end: usize,
}

/// Parsed `.safetensors` archive owned in memory.
#[derive(Debug, Clone)]
pub struct SafetensorsFile {
    data: Vec<u8>,
    data_offset: usize,
    tensors: HashMap<String, TensorInfo>,
}

impl SafetensorsFile {
    /// Loads and parses a `.safetensors` file from disk.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, SafetensorsError> {
        let bytes = fs::read(path).map_err(|e| SafetensorsError::Io(e.to_string()))?;
        Self::from_bytes(bytes)
    }

    /// Parses a `.safetensors` buffer in memory.
    pub fn from_bytes(data: Vec<u8>) -> Result<Self, SafetensorsError> {
        if data.len() < 8 {
            return Err(SafetensorsError::Truncated);
        }
        let header_len = u64::from_le_bytes(data[0..8].try_into().unwrap());
        let header_len = usize::try_from(header_len)
            .map_err(|_| SafetensorsError::InvalidHeader("header length overflow".into()))?;
        let data_offset = 8usize
            .checked_add(header_len)
            .ok_or_else(|| SafetensorsError::InvalidHeader("offset overflow".into()))?;
        if data_offset > data.len() {
            return Err(SafetensorsError::Truncated);
        }

        let header_str = std::str::from_utf8(&data[8..data_offset])
            .map_err(|e| SafetensorsError::InvalidHeader(e.to_string()))?;
        let payload_len = data.len() - data_offset;
        let tensors = parse_header_json(header_str, payload_len)?;

        Ok(Self {
            data,
            data_offset,
            tensors,
        })
    }

    /// Returns metadata for a tensor by name.
    #[must_use]
    pub fn tensor_info(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.get(name)
    }

    /// Returns all parsed tensor names.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    /// Reads an `"F32"` tensor of the exact expected shape into a `Vec<f32>`.
    pub fn read_f32(&self, name: &str, expected_shape: &[usize]) -> Result<Vec<f32>, SafetensorsError> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| SafetensorsError::MissingTensor(name.to_owned()))?;
        if info.dtype != "F32" {
            return Err(SafetensorsError::Mismatch(format!(
                "{name}: expected dtype F32, got {}",
                info.dtype
            )));
        }
        if info.shape != expected_shape {
            return Err(SafetensorsError::Mismatch(format!(
                "{name}: expected shape {expected_shape:?}, got {:?}",
                info.shape
            )));
        }
        let n_elems: usize = expected_shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| SafetensorsError::Mismatch(format!("{name}: shape overflow")))?;
        let expected_bytes = n_elems
            .checked_mul(4)
            .ok_or_else(|| SafetensorsError::Mismatch(format!("{name}: byte size overflow")))?;
        if info.end - info.start != expected_bytes {
            return Err(SafetensorsError::Mismatch(format!(
                "{name}: expected {expected_bytes} bytes, got {}",
                info.end - info.start
            )));
        }
        let raw = &self.data[self.data_offset + info.start..self.data_offset + info.end];
        let (chunks, remainder) = raw.as_chunks::<4>();
        debug_assert!(remainder.is_empty());
        let mut out = Vec::with_capacity(n_elems);
        for &chunk in chunks {
            out.push(f32::from_le_bytes(chunk));
        }
        Ok(out)
    }
}

/// Minimal strict recursive-descent JSON parser tailored to safetensors headers.
struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    const fn new(s: &'a str) -> Self {
        Self {
            bytes: s.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && matches!(self.bytes[self.pos], b' ' | b'\t' | b'\n' | b'\r') {
            self.pos += 1;
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.bytes.get(self.pos).copied()
    }

    fn expect_byte(&mut self, b: u8) -> Result<(), SafetensorsError> {
        match self.peek() {
            Some(c) if c == b => {
                self.pos += 1;
                Ok(())
            }
            other => Err(SafetensorsError::InvalidHeader(format!(
                "expected '{}' at {}, got {:?}",
                b as char, self.pos, other
            ))),
        }
    }

    fn parse_string(&mut self) -> Result<String, SafetensorsError> {
        self.expect_byte(b'"')?;
        let mut raw = Vec::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            self.pos += 1;
            match b {
                b'"' => {
                    return String::from_utf8(raw)
                        .map_err(|e| SafetensorsError::InvalidHeader(e.to_string()));
                }
                b'\\' => {
                    if self.pos >= self.bytes.len() {
                        return Err(SafetensorsError::InvalidHeader("unterminated escape".into()));
                    }
                    let esc = self.bytes[self.pos];
                    self.pos += 1;
                    match esc {
                        b'"' => raw.push(b'"'),
                        b'\\' => raw.push(b'\\'),
                        b'/' => raw.push(b'/'),
                        b'b' => raw.push(0x08),
                        b'f' => raw.push(0x0C),
                        b'n' => raw.push(b'\n'),
                        b'r' => raw.push(b'\r'),
                        b't' => raw.push(b'\t'),
                        b'u' => {
                            let cp = self.parse_hex4()?;
                            let ch = if (0xD800..=0xDBFF).contains(&cp) {
                                // UTF-16 high surrogate: must be followed by \uXXXX low surrogate.
                                if self.pos + 2 > self.bytes.len()
                                    || self.bytes[self.pos] != b'\\'
                                    || self.bytes[self.pos + 1] != b'u'
                                {
                                    return Err(SafetensorsError::InvalidHeader(
                                        "unpaired high surrogate in JSON string".into(),
                                    ));
                                }
                                self.pos += 2;
                                let lo = self.parse_hex4()?;
                                if !(0xDC00..=0xDFFF).contains(&lo) {
                                    return Err(SafetensorsError::InvalidHeader(
                                        "invalid low surrogate in JSON string".into(),
                                    ));
                                }
                                let scalar = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                                char::from_u32(scalar).ok_or_else(|| {
                                    SafetensorsError::InvalidHeader("invalid unicode scalar".into())
                                })?
                            } else {
                                char::from_u32(cp).ok_or_else(|| {
                                    SafetensorsError::InvalidHeader("invalid unicode scalar".into())
                                })?
                            };
                            let mut buf = [0u8; 4];
                            raw.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                        }
                        _ => {
                            return Err(SafetensorsError::InvalidHeader(format!(
                                "unsupported escape \\{}",
                                esc as char
                            )));
                        }
                    }
                }
                c => raw.push(c),
            }
        }
        Err(SafetensorsError::InvalidHeader("unterminated string".into()))
    }

    fn parse_hex4(&mut self) -> Result<u32, SafetensorsError> {
        if self.pos + 4 > self.bytes.len() {
            return Err(SafetensorsError::InvalidHeader(
                "truncated unicode escape".into(),
            ));
        }
        let slice = &self.bytes[self.pos..self.pos + 4];
        if !slice.iter().all(u8::is_ascii_hexdigit) {
            return Err(SafetensorsError::InvalidHeader(
                "non-hex digit in unicode escape".into(),
            ));
        }
        let hex = std::str::from_utf8(slice)
            .map_err(|e| SafetensorsError::InvalidHeader(e.to_string()))?;
        let cp = u32::from_str_radix(hex, 16)
            .map_err(|e| SafetensorsError::InvalidHeader(e.to_string()))?;
        self.pos += 4;
        Ok(cp)
    }

    fn parse_usize(&mut self) -> Result<usize, SafetensorsError> {
        self.skip_ws();
        let start = self.pos;
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
            self.pos += 1;
        }
        if self.pos == start {
            return Err(SafetensorsError::InvalidHeader(format!(
                "expected integer at {}",
                self.pos
            )));
        }
        // RFC 8259 forbids leading zeros on multi-digit integers (e.g. "01").
        if self.pos - start > 1 && self.bytes[start] == b'0' {
            return Err(SafetensorsError::InvalidHeader(format!(
                "leading zero in integer at {start}"
            )));
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|e| SafetensorsError::InvalidHeader(e.to_string()))?;
        s.parse::<usize>()
            .map_err(|e| SafetensorsError::InvalidHeader(e.to_string()))
    }

    /// Parses safetensors `__metadata__`: must be a JSON object mapping string keys to string values.
    fn parse_metadata_object(&mut self) -> Result<(), SafetensorsError> {
        self.expect_byte(b'{')?;
        let mut seen = std::collections::HashSet::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(());
        }
        loop {
            let key = self.parse_string()?;
            if !seen.insert(key.clone()) {
                return Err(SafetensorsError::InvalidHeader(format!(
                    "duplicate __metadata__ field: {key}"
                )));
            }
            self.expect_byte(b':')?;
            let _ = self.parse_string()?;
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(());
                }
                _ => {
                    return Err(SafetensorsError::InvalidHeader(
                        "malformed __metadata__ object".into(),
                    ));
                }
            }
        }
    }

    fn parse_usize_array(&mut self) -> Result<Vec<usize>, SafetensorsError> {
        self.expect_byte(b'[')?;
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(items);
        }
        loop {
            items.push(self.parse_usize()?);
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(items);
                }
                _ => {
                    return Err(SafetensorsError::InvalidHeader(format!(
                        "expected ',' or ']' at {}",
                        self.pos
                    )));
                }
            }
        }
    }

    fn skip_value(&mut self, depth: usize) -> Result<(), SafetensorsError> {
        if depth > 32 {
            return Err(SafetensorsError::InvalidHeader(
                "JSON nesting depth exceeded".into(),
            ));
        }
        match self.peek() {
            Some(b'"') => {
                let _ = self.parse_string()?;
                Ok(())
            }
            Some(b'{') => {
                self.pos += 1;
                if self.peek() == Some(b'}') {
                    self.pos += 1;
                    return Ok(());
                }
                loop {
                    let _ = self.parse_string()?;
                    self.expect_byte(b':')?;
                    self.skip_value(depth + 1)?;
                    match self.peek() {
                        Some(b',') => self.pos += 1,
                        Some(b'}') => {
                            self.pos += 1;
                            return Ok(());
                        }
                        _ => return Err(SafetensorsError::InvalidHeader("malformed object".into())),
                    }
                }
            }
            Some(b'[') => {
                self.pos += 1;
                if self.peek() == Some(b']') {
                    self.pos += 1;
                    return Ok(());
                }
                loop {
                    self.skip_value(depth + 1)?;
                    match self.peek() {
                        Some(b',') => self.pos += 1,
                        Some(b']') => {
                            self.pos += 1;
                            return Ok(());
                        }
                        _ => return Err(SafetensorsError::InvalidHeader("malformed array".into())),
                    }
                }
            }
            Some(b't') if self.bytes[self.pos..].starts_with(b"true") => {
                self.pos += 4;
                Ok(())
            }
            Some(b'f') if self.bytes[self.pos..].starts_with(b"false") => {
                self.pos += 5;
                Ok(())
            }
            Some(b'n') if self.bytes[self.pos..].starts_with(b"null") => {
                self.pos += 4;
                Ok(())
            }
            Some(c) if c == b'-' || c.is_ascii_digit() => {
                while self.pos < self.bytes.len()
                    && (self.bytes[self.pos].is_ascii_digit()
                        || matches!(self.bytes[self.pos], b'-' | b'+' | b'.' | b'e' | b'E'))
                {
                    self.pos += 1;
                }
                Ok(())
            }
            _ => Err(SafetensorsError::InvalidHeader(format!(
                "unexpected JSON value at {}",
                self.pos
            ))),
        }
    }

    fn parse_tensor_info(&mut self, payload_len: usize) -> Result<TensorInfo, SafetensorsError> {
        self.expect_byte(b'{')?;
        let mut dtype: Option<String> = None;
        let mut shape: Option<Vec<usize>> = None;
        let mut offsets: Option<Vec<usize>> = None;

        if self.peek() != Some(b'}') {
            loop {
                let key = self.parse_string()?;
                self.expect_byte(b':')?;
                match key.as_str() {
                    "dtype" => {
                        if dtype.replace(self.parse_string()?).is_some() {
                            return Err(SafetensorsError::InvalidHeader("duplicate dtype".into()));
                        }
                    }
                    "shape" => {
                        if shape.replace(self.parse_usize_array()?).is_some() {
                            return Err(SafetensorsError::InvalidHeader("duplicate shape".into()));
                        }
                    }
                    "data_offsets" => {
                        if offsets.replace(self.parse_usize_array()?).is_some() {
                            return Err(SafetensorsError::InvalidHeader(
                                "duplicate data_offsets".into(),
                            ));
                        }
                    }
                    _ => self.skip_value(0)?,
                }
                match self.peek() {
                    Some(b',') => self.pos += 1,
                    Some(b'}') => break,
                    _ => return Err(SafetensorsError::InvalidHeader("malformed tensor entry".into())),
                }
            }
        }
        self.expect_byte(b'}')?;

        let dtype = dtype.ok_or_else(|| SafetensorsError::InvalidHeader("missing dtype".into()))?;
        let shape = shape.ok_or_else(|| SafetensorsError::InvalidHeader("missing shape".into()))?;
        let offsets =
            offsets.ok_or_else(|| SafetensorsError::InvalidHeader("missing data_offsets".into()))?;
        if offsets.len() != 2 || offsets[0] > offsets[1] || offsets[1] > payload_len {
            return Err(SafetensorsError::InvalidHeader(format!(
                "invalid data_offsets {offsets:?} for payload len {payload_len}"
            )));
        }

        Ok(TensorInfo {
            dtype,
            shape,
            start: offsets[0],
            end: offsets[1],
        })
    }
}

fn parse_header_json(
    header: &str,
    payload_len: usize,
) -> Result<HashMap<String, TensorInfo>, SafetensorsError> {
    let mut p = JsonParser::new(header);
    p.expect_byte(b'{')?;
    let mut map = HashMap::new();
    let mut seen_metadata = false;

    if p.peek() != Some(b'}') {
        loop {
            let name = p.parse_string()?;
            p.expect_byte(b':')?;
            if name == "__metadata__" {
                if seen_metadata {
                    return Err(SafetensorsError::InvalidHeader(
                        "duplicate __metadata__ key".into(),
                    ));
                }
                seen_metadata = true;
                p.parse_metadata_object()?;
            } else {
                let info = p.parse_tensor_info(payload_len)?;
                if map.insert(name.clone(), info).is_some() {
                    return Err(SafetensorsError::InvalidHeader(format!(
                        "duplicate tensor key: {name}"
                    )));
                }
            }
            match p.peek() {
                Some(b',') => p.pos += 1,
                Some(b'}') => break,
                _ => return Err(SafetensorsError::InvalidHeader("malformed top-level JSON".into())),
            }
        }
    }
    p.expect_byte(b'}')?;
    if p.peek().is_some() {
        return Err(SafetensorsError::InvalidHeader("trailing bytes in header".into()));
    }

    // Enforce HuggingFace safetensors contiguity: tensor byte ranges must be disjoint
    // and partition 0..payload_len with zero gaps or unreferenced trailing bytes.
    let mut spans: Vec<(usize, usize)> = map.values().map(|i| (i.start, i.end)).collect();
    spans.sort_unstable();
    let mut cursor = 0usize;
    for (start, end) in spans {
        if start != cursor {
            return Err(SafetensorsError::InvalidHeader(format!(
                "non-contiguous or overlapping data_offsets: expected start {cursor}, got {start}..{end}"
            )));
        }
        cursor = end;
    }
    if cursor != payload_len {
        return Err(SafetensorsError::InvalidHeader(format!(
            "unreferenced trailing payload bytes: tensors end at {cursor}, payload is {payload_len}"
        )));
    }

    Ok(map)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_safetensors(header: &str, payload: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&(header.len() as u64).to_le_bytes());
        out.extend_from_slice(header.as_bytes());
        out.extend_from_slice(payload);
        out
    }

    #[test]
    fn roundtrips_valid_f32_tensor_and_rejects_malformed() {
        let vals = [1.25f32, -3.5, 0.0, 42.0];
        let mut payload = Vec::new();
        for v in vals {
            payload.extend_from_slice(&v.to_le_bytes());
        }
        let header = r#"{"__metadata__":{"format":"pt"},"w":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]}}"#;
        let st = SafetensorsFile::from_bytes(make_safetensors(header, &payload)).unwrap();
        assert_eq!(st.read_f32("w", &[2, 2]).unwrap(), vals);
        assert!(st.read_f32("w", &[4]).is_err());
        assert!(st.read_f32("missing", &[2, 2]).is_err());

        // Truncated payload must fail.
        assert!(SafetensorsFile::from_bytes(make_safetensors(header, &payload[..12])).is_err());

        // Duplicate keys and excessive nesting must fail.
        let dup_dtype = r#"{"w":{"dtype":"F32","dtype":"F32","shape":[2,2],"data_offsets":[0,16]}}"#;
        assert!(SafetensorsFile::from_bytes(make_safetensors(dup_dtype, &payload)).is_err());

        let dup_meta = r#"{"__metadata__":{},"__metadata__":{}}"#;
        assert!(SafetensorsFile::from_bytes(make_safetensors(dup_meta, &[])).is_err());

        let deep = format!(r#"{{"__metadata__":{}{}}}"#, "[".repeat(40), "]".repeat(40));
        assert!(SafetensorsFile::from_bytes(make_safetensors(&deep, &[])).is_err());

        // Overlapping data_offsets and unreferenced trailing bytes must fail.
        let overlap = r#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"b":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
        assert!(SafetensorsFile::from_bytes(make_safetensors(overlap, &[0u8; 8])).is_err());
        let trailing = r#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
        assert!(SafetensorsFile::from_bytes(make_safetensors(trailing, &[0u8; 8])).is_err());

        // Non-hex \u+041 must fail; valid UTF-16 surrogate pair in metadata must pass.
        let bad_u = r#"{"\u+041":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
        assert!(SafetensorsFile::from_bytes(make_safetensors(bad_u, &[0u8; 4])).is_err());
        let good_surrogate = r#"{"__metadata__":{"emoji":"\uD83D\uDE00"},"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
        assert!(SafetensorsFile::from_bytes(make_safetensors(good_surrogate, &[0u8; 4])).is_ok());

        // RFC 8259 leading zero in shape and non-string metadata values must fail (matching HF safetensors).
        let leading_zero = r#"{"a":{"dtype":"F32","shape":[01],"data_offsets":[0,4]}}"#;
        assert!(SafetensorsFile::from_bytes(make_safetensors(leading_zero, &[0u8; 4])).is_err());
        let non_str_meta = r#"{"__metadata__":{"epoch":1},"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
        assert!(SafetensorsFile::from_bytes(make_safetensors(non_str_meta, &[0u8; 4])).is_err());
    }
}
