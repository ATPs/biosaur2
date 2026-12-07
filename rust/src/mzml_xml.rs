use std::collections::HashMap;
use std::io::Read;

use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use base64::Engine;
use flate2::read::ZlibDecoder;
use memchr::memmem;

use crate::numpress::{decode_numpress_linear, decode_numpress_pic, decode_numpress_slof};

// ---------------------------------------------------------------------------
// Byte-level XML utilities for mzML
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
#[allow(dead_code)]
pub(crate) struct CvParamOwned {
    pub(crate) accession: String,
    pub(crate) name: String,
    pub(crate) value: String,
    unit_accession: String,
    unit_name: String,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum ArrayKind {
    Unknown,
    Mz,
    Intensity,
    MeanInverseReducedIm,
    Other,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum NumType {
    Unknown,
    F32,
    F64,
    I32,
    I64,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Compression {
    Unknown,
    None,
    Zlib,
    NumpressLinear,
    NumpressPic,
    NumpressSlof,
    NumpressLinearZlib,
    NumpressPicZlib,
    NumpressSlofZlib,
}

pub(crate) enum ParseError {
    Unsupported(String),
    Invalid(String),
}

pub(crate) fn unescape_xml(raw: &[u8]) -> String {
    if !raw.contains(&b'&') {
        return String::from_utf8_lossy(raw).into_owned();
    }
    let mut out = Vec::with_capacity(raw.len());
    let mut i = 0;
    while i < raw.len() {
        if raw[i] == b'&' {
            if let Some(rel_semi) = raw[i + 1..].iter().position(|&b| b == b';') {
                let entity = &raw[i + 1..i + 1 + rel_semi];
                let replaced: Option<&[u8]> = match entity {
                    b"amp" => Some(b"&"),
                    b"lt" => Some(b"<"),
                    b"gt" => Some(b">"),
                    b"quot" => Some(b"\""),
                    b"apos" => Some(b"'"),
                    _ => None,
                };
                if let Some(bytes) = replaced {
                    out.extend_from_slice(bytes);
                    i += rel_semi + 2;
                    continue;
                } else if entity.starts_with(b"#x") || entity.starts_with(b"#X") {
                    if let Ok(s) = std::str::from_utf8(&entity[2..]) {
                        if let Ok(code) = u32::from_str_radix(s, 16) {
                            if let Some(ch) = char::from_u32(code) {
                                let mut buf = [0u8; 4];
                                out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                                i += rel_semi + 2;
                                continue;
                            }
                        }
                    }
                } else if entity.starts_with(b"#") {
                    if let Ok(s) = std::str::from_utf8(&entity[1..]) {
                        if let Ok(code) = s.parse::<u32>() {
                            if let Some(ch) = char::from_u32(code) {
                                let mut buf = [0u8; 4];
                                out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                                i += rel_semi + 2;
                                continue;
                            }
                        }
                    }
                }
            }
        }
        out.push(raw[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Extract attribute value bytes for `attr_name` inside an XML tag slice (between `<name` and `>`).
pub(crate) fn get_attr<'a>(tag_body: &'a [u8], attr_name: &[u8]) -> Option<&'a [u8]> {
    let mut i = 0;
    let n = tag_body.len();
    let alen = attr_name.len();
    while i < n {
        // Skip whitespace
        while i < n && tag_body[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= n || tag_body[i] == b'/' || tag_body[i] == b'>' {
            break;
        }
        let name_start = i;
        while i < n
            && !tag_body[i].is_ascii_whitespace()
            && tag_body[i] != b'='
            && tag_body[i] != b'>'
            && tag_body[i] != b'/'
        {
            i += 1;
        }
        let name = &tag_body[name_start..i];
        while i < n && tag_body[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= n || tag_body[i] != b'=' {
            continue;
        }
        i += 1;
        while i < n && tag_body[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= n {
            break;
        }
        let quote = tag_body[i];
        if quote != b'"' && quote != b'\'' {
            continue;
        }
        i += 1;
        let val_start = i;
        let Some(rel_end) = memchr::memchr(quote, &tag_body[i..]) else {
            break;
        };
        let val = &tag_body[val_start..i + rel_end];
        i += rel_end + 1;

        if name.len() == alen && name == attr_name {
            return Some(val);
        }
    }
    None
}

pub(crate) fn parse_finite_f64_bytes(raw: &[u8], positive: bool) -> Option<f64> {
    let s = std::str::from_utf8(raw).ok()?.trim();
    if s.is_empty() {
        return None;
    }
    let v = s.parse::<f64>().ok()?;
    if !v.is_finite() || (positive && v <= 0.0) {
        return None;
    }
    Some(v)
}

pub(crate) fn parse_nullable_i16_bytes(raw: &[u8]) -> Option<i16> {
    let v = parse_finite_f64_bytes(raw, false)?;
    if v.fract() != 0.0 {
        return None;
    }
    if v < -32768.0 || v > 32767.0 {
        return None;
    }
    Some(v as i16)
}

pub(crate) fn convert_rt_seconds(
    val_raw: &[u8],
    unit_acc: Option<&[u8]>,
    unit_name: Option<&[u8]>,
    default_unit: &str,
) -> Result<f64, ParseError> {
    let s = std::str::from_utf8(val_raw)
        .map_err(|_| ParseError::Invalid("Non-UTF8 scan start time".to_owned()))?
        .trim();
    let v = s
        .parse::<f64>()
        .map_err(|_| ParseError::Invalid(format!("Invalid scan start time: {s}")))?;
    if let Some(acc) = unit_acc {
        if acc == b"UO:0000031" {
            return Ok(v * 60.0);
        }
        if acc == b"UO:0000010" {
            return Ok(v);
        }
    }
    let unit_str = match unit_name {
        Some(u) if !u.is_empty() => std::str::from_utf8(u).unwrap_or(default_unit).trim(),
        _ => default_unit.trim(),
    };
    if unit_str.eq_ignore_ascii_case("minute")
        || unit_str.eq_ignore_ascii_case("minutes")
        || unit_str.eq_ignore_ascii_case("min")
    {
        Ok(v * 60.0)
    } else if unit_str.eq_ignore_ascii_case("second")
        || unit_str.eq_ignore_ascii_case("seconds")
        || unit_str.eq_ignore_ascii_case("sec")
        || unit_str.eq_ignore_ascii_case("s")
    {
        Ok(v)
    } else {
        Err(ParseError::Invalid(format!(
            "Unsupported retention-time unit: {unit_str}"
        )))
    }
}

/// Match `(?:^|\s)scan=(\d+)(?:\s|$)` identically to `spectra.extract_scan_number`.
pub(crate) fn extract_scan_number_str(id: &str) -> Option<i64> {
    let bytes = id.as_bytes();
    let mut start = 0usize;
    while start < bytes.len() {
        let Some(rel) = memmem::find(&bytes[start..], b"scan=") else {
            return None;
        };
        let pos = start + rel;
        let boundary_left = pos == 0 || bytes[pos - 1].is_ascii_whitespace();
        if boundary_left {
            let digits_start = pos + 5;
            let mut digits_end = digits_start;
            while digits_end < bytes.len() && bytes[digits_end].is_ascii_digit() {
                digits_end += 1;
            }
            if digits_end > digits_start
                && (digits_end == bytes.len() || bytes[digits_end].is_ascii_whitespace())
            {
                if let Ok(val) = id[digits_start..digits_end].parse::<i64>() {
                    return Some(val);
                }
            }
        }
        start = pos + 5;
    }
    None
}

/// Extract `<referenceableParamGroup id="...">` definitions from header bytes.
pub(crate) fn parse_referenceable_param_groups(header: &[u8]) -> HashMap<String, Vec<CvParamOwned>> {
    let mut map = HashMap::new();
    let open_finder = memmem::Finder::new(b"<referenceableParamGroup");
    let close_finder = memmem::Finder::new(b"</referenceableParamGroup>");
    let mut pos = 0usize;
    while let Some(rel) = open_finder.find(&header[pos..]) {
        let start = pos + rel;
        let after_tag = start + b"<referenceableParamGroup".len();
        if after_tag >= header.len()
            || (!header[after_tag].is_ascii_whitespace() && header[after_tag] != b'>')
        {
            pos = after_tag;
            continue;
        }
        let Some(tag_end_rel) = memchr::memchr(b'>', &header[after_tag..]) else {
            break;
        };
        let tag_attrs = &header[after_tag..after_tag + tag_end_rel];
        let body_start = after_tag + tag_end_rel + 1;
        let Some(close_rel) = close_finder.find(&header[body_start..]) else {
            break;
        };
        let body = &header[body_start..body_start + close_rel];
        pos = body_start + close_rel + b"</referenceableParamGroup>".len();

        let Some(id_bytes) = get_attr(tag_attrs, b"id") else {
            continue;
        };
        let id = unescape_xml(id_bytes);
        let mut params = Vec::new();
        let mut cur = 0usize;
        while let Some(cv_rel) = memmem::find(&body[cur..], b"<cvParam") {
            let cv_start = cur + cv_rel + b"<cvParam".len();
            let Some(cv_end_rel) = memchr::memchr(b'>', &body[cv_start..]) else {
                break;
            };
            let attrs = &body[cv_start..cv_start + cv_end_rel];
            params.push(CvParamOwned {
                accession: get_attr(attrs, b"accession")
                    .map(unescape_xml)
                    .unwrap_or_default(),
                name: get_attr(attrs, b"name")
                    .map(unescape_xml)
                    .unwrap_or_default(),
                value: get_attr(attrs, b"value")
                    .map(unescape_xml)
                    .unwrap_or_default(),
                unit_accession: get_attr(attrs, b"unitAccession")
                    .map(unescape_xml)
                    .unwrap_or_default(),
                unit_name: get_attr(attrs, b"unitName")
                    .map(unescape_xml)
                    .unwrap_or_default(),
            });
            cur = cv_start + cv_end_rel + 1;
        }
        map.insert(id, params);
    }
    map
}

#[inline]
pub(crate) fn classify_binary_cv(
    acc: &[u8],
    name: &[u8],
    kind: &mut ArrayKind,
    num_type: &mut NumType,
    compression: &mut Compression,
) {
    match acc {
        b"MS:1000514" => *kind = ArrayKind::Mz,
        b"MS:1000515" => *kind = ArrayKind::Intensity,
        b"MS:1003006" => *kind = ArrayKind::MeanInverseReducedIm,
        b"MS:1000516" | b"MS:1000517" | b"MS:1000595" | b"MS:1000617" | b"MS:1000786"
        | b"MS:1000820" | b"MS:1000821" | b"MS:1000822" | b"MS:1002477" | b"MS:1002529"
        | b"MS:1002530" | b"MS:1002742" | b"MS:1002743" | b"MS:1002744" | b"MS:1002745"
        | b"MS:1002893" | b"MS:1003007" | b"MS:1003008" | b"MS:1003143" | b"MS:1003157"
        | b"MS:1003158" => {
            if *kind == ArrayKind::Unknown {
                *kind = ArrayKind::Other;
            }
        }
        b"MS:1000521" => *num_type = NumType::F32,
        b"MS:1000523" => *num_type = NumType::F64,
        b"MS:1000519" => *num_type = NumType::I32,
        b"MS:1000522" => *num_type = NumType::I64,
        b"MS:1000576" => *compression = Compression::None,
        b"MS:1000574" => *compression = Compression::Zlib,
        b"MS:1002312" => *compression = Compression::NumpressLinear,
        b"MS:1002313" => *compression = Compression::NumpressPic,
        b"MS:1002314" => *compression = Compression::NumpressSlof,
        b"MS:1002746" => *compression = Compression::NumpressLinearZlib,
        b"MS:1002747" => *compression = Compression::NumpressPicZlib,
        b"MS:1002748" => *compression = Compression::NumpressSlofZlib,
        _ => match name {
            b"m/z array" => *kind = ArrayKind::Mz,
            b"intensity array" => *kind = ArrayKind::Intensity,
            b"mean inverse reduced ion mobility array" => *kind = ArrayKind::MeanInverseReducedIm,
            b"32-bit float" => *num_type = NumType::F32,
            b"64-bit float" => *num_type = NumType::F64,
            b"32-bit integer" => *num_type = NumType::I32,
            b"64-bit integer" => *num_type = NumType::I64,
            b"no compression" => *compression = Compression::None,
            b"zlib compression" => *compression = Compression::Zlib,
            b"MS-Numpress linear prediction compression" => {
                *compression = Compression::NumpressLinear
            }
            b"MS-Numpress positive integer compression" => {
                *compression = Compression::NumpressPic
            }
            b"MS-Numpress short logged float compression" => {
                *compression = Compression::NumpressSlof
            }
            b"MS-Numpress linear prediction compression followed by zlib compression" => {
                *compression = Compression::NumpressLinearZlib
            }
            b"MS-Numpress positive integer compression followed by zlib compression" => {
                *compression = Compression::NumpressPicZlib
            }
            b"MS-Numpress short logged float compression followed by zlib compression" => {
                *compression = Compression::NumpressSlofZlib
            }
            _ => {}
        },
    }
}

pub(crate) fn decode_binary_array(
    b64_raw: &[u8],
    num_type: NumType,
    compression: Compression,
) -> Result<Vec<f64>, ParseError> {
    if b64_raw.is_empty() {
        return Ok(Vec::new());
    }
    let has_ws = b64_raw.iter().any(|b| b.is_ascii_whitespace());
    let decoded = if has_ws {
        let cleaned: Vec<u8> = b64_raw
            .iter()
            .copied()
            .filter(|b| !b.is_ascii_whitespace())
            .collect();
        if cleaned.is_empty() {
            return Ok(Vec::new());
        }
        BASE64_STANDARD
            .decode(&cleaned)
            .map_err(|e| ParseError::Invalid(format!("Base64 decode failed: {e}")))?
    } else {
        BASE64_STANDARD
            .decode(b64_raw)
            .map_err(|e| ParseError::Invalid(format!("Base64 decode failed: {e}")))?
    };

    if decoded.is_empty() {
        return Ok(Vec::new());
    }

    let inflate = |input: &[u8]| -> Result<Vec<u8>, ParseError> {
        let mut decoder = ZlibDecoder::new(input);
        let mut buf = Vec::with_capacity(input.len() * 3);
        decoder
            .read_to_end(&mut buf)
            .map_err(|e| ParseError::Invalid(format!("Zlib inflate failed: {e}")))?;
        Ok(buf)
    };

    let apply_num_type = |mut out: Vec<f64>| -> Vec<f64> {
        match num_type {
            NumType::F32 => {
                for v in &mut out {
                    *v = (*v as f32) as f64;
                }
            }
            NumType::I32 => {
                for v in &mut out {
                    *v = (*v as i32) as f64;
                }
            }
            NumType::I64 => {
                for v in &mut out {
                    *v = (*v as i64) as f64;
                }
            }
            NumType::F64 | NumType::Unknown => {}
        }
        out
    };

    match compression {
        Compression::NumpressLinear => decode_numpress_linear(&decoded)
            .map(apply_num_type)
            .map_err(ParseError::Invalid),
        Compression::NumpressPic => decode_numpress_pic(&decoded)
            .map(apply_num_type)
            .map_err(ParseError::Invalid),
        Compression::NumpressSlof => decode_numpress_slof(&decoded)
            .map(apply_num_type)
            .map_err(ParseError::Invalid),
        Compression::NumpressLinearZlib => {
            let inflated = inflate(&decoded)?;
            decode_numpress_linear(&inflated)
                .map(apply_num_type)
                .map_err(ParseError::Invalid)
        }
        Compression::NumpressPicZlib => {
            let inflated = inflate(&decoded)?;
            decode_numpress_pic(&inflated)
                .map(apply_num_type)
                .map_err(ParseError::Invalid)
        }
        Compression::NumpressSlofZlib => {
            let inflated = inflate(&decoded)?;
            decode_numpress_slof(&inflated)
                .map(apply_num_type)
                .map_err(ParseError::Invalid)
        }
        Compression::None | Compression::Zlib => {
            let raw_bytes: std::borrow::Cow<'_, [u8]> = if compression == Compression::Zlib {
                std::borrow::Cow::Owned(inflate(&decoded)?)
            } else {
                std::borrow::Cow::Borrowed(&decoded)
            };
            match num_type {
                NumType::F32 => {
                    if raw_bytes.len() % 4 != 0 {
                        return Err(ParseError::Invalid("Misaligned float32 array".to_owned()));
                    }
                    let mut out = Vec::with_capacity(raw_bytes.len() / 4);
                    for c in raw_bytes.chunks_exact(4) {
                        out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f64);
                    }
                    Ok(out)
                }
                NumType::F64 => {
                    if raw_bytes.len() % 8 != 0 {
                        return Err(ParseError::Invalid("Misaligned float64 array".to_owned()));
                    }
                    let mut out = Vec::with_capacity(raw_bytes.len() / 8);
                    for c in raw_bytes.chunks_exact(8) {
                        out.push(f64::from_le_bytes([
                            c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7],
                        ]));
                    }
                    Ok(out)
                }
                NumType::I32 => {
                    if raw_bytes.len() % 4 != 0 {
                        return Err(ParseError::Invalid("Misaligned int32 array".to_owned()));
                    }
                    let mut out = Vec::with_capacity(raw_bytes.len() / 4);
                    for c in raw_bytes.chunks_exact(4) {
                        out.push(i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f64);
                    }
                    Ok(out)
                }
                NumType::I64 => {
                    if raw_bytes.len() % 8 != 0 {
                        return Err(ParseError::Invalid("Misaligned int64 array".to_owned()));
                    }
                    let mut out = Vec::with_capacity(raw_bytes.len() / 8);
                    for c in raw_bytes.chunks_exact(8) {
                        out.push(i64::from_le_bytes([
                            c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7],
                        ]) as f64);
                    }
                    Ok(out)
                }
                NumType::Unknown => {
                    Err(ParseError::Unsupported("Unknown binary numeric dtype".to_owned()))
                }
            }
        }
        Compression::Unknown => Err(ParseError::Unsupported(
            "Unknown binary compression encoding".to_owned(),
        )),
    }
}

