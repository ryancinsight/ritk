//! Shared XML parsing helpers for VTK XML formats (VTI, VTP, VTU).

use anyhow::{Context, Result};

/// Default VTK origin when the attribute is absent.
pub(crate) const DEFAULT_ORIGIN_STR: &str = "0 0 0";
/// Default VTK spacing when the attribute is absent.
pub(crate) const DEFAULT_SPACING_STR: &str = "1 1 1";

/// Return the opening tag string for the first occurrence of `<tag ...>` or
/// `<tag>` in `s`, including the closing `>`.
pub(crate) fn find_tag(s: &str, tag: &str) -> Option<String> {
    let open = format!("<{}", tag);
    let start = s.find(&open)?;
    let end = s[start..].find('>')? + 1;
    Some(s[start..start + end].to_string())
}

/// Return the substring from the first `<tag` to the matching `</tag>` (inclusive).
pub(crate) fn find_section(s: &str, tag: &str) -> Option<String> {
    let open = format!("<{}", tag);
    let close = format!("</{}>", tag);
    let start = s.find(&open)?;
    let end_offset = s[start..].find(&close)? + close.len();
    Some(s[start..start + end_offset].to_string())
}

/// Parse the `name="value"` attribute from an XML tag string.
///
/// The name must start an attribute (be preceded by whitespace), so `type`
/// does not match inside `header_type` and `Name` not inside `ComponentName`.
pub(crate) fn attr_val(tag: &str, name: &str) -> Option<String> {
    let mut pat = name.to_string();
    pat.push('=');
    pat.push('"');
    let mut from = 0;
    while let Some(rel) = tag[from..].find(&pat) {
        let at = from + rel;
        let boundary = tag[..at]
            .chars()
            .next_back()
            .is_none_or(char::is_whitespace);
        if boundary {
            let start = at + pat.len();
            let rest = &tag[start..];
            let end = rest.find('"')?;
            return Some(rest[..end].to_string());
        }
        from = at + pat.len();
    }
    None
}

/// Parse a `usize` attribute from an XML tag string.
pub(crate) fn attr_usize(tag: &str, name: &str) -> Result<usize> {
    let v = attr_val(tag, name)
        .ok_or_else(|| anyhow::anyhow!("attribute '{}' not found in tag: {}", name, tag))?;
    v.parse()
        .with_context(|| format!("cannot parse attribute '{}' as usize: {}", name, v))
}

/// Parse space/newline-delimited values from a string slice.
///
/// Generic over any type parseable via [`std::str::FromStr`].
/// Tokens that fail to parse are silently dropped.
pub(crate) fn parse_floats<T>(s: &str) -> Vec<T>
where
    T: std::str::FromStr,
{
    s.split_whitespace()
        .filter_map(|t| t.parse().ok())
        .collect()
}

/// Parse space/newline-delimited `i64` values from a string slice.
pub(crate) fn parse_i64s(s: &str) -> Vec<i64> {
    parse_floats(s)
}
