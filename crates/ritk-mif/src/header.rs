//! MRtrix `.mif` text header parser.
//!
//! The header follows the MRtrix3 format ("MRtrix image formats" in the
//! MRtrix3 documentation): a first line `mrtrix image`, then `key: value`
//! lines terminated by a bare `END` line. List values (`dim`, `vox`,
//! `layout`, `transform`, `scaling`) are comma-separated, and a key may be
//! repeated: MRtrix writes one `transform:` line per affine row and one
//! `dw_scheme:` line per gradient. Repeated values are kept in order.
//!
//! ```text
//! mrtrix image
//! dim: 96,96,60
//! vox: 2.5,2.5,2.5
//! layout: -0,-1,+2
//! datatype: Int16LE
//! transform: 0.994,0.0,0.105,-125.8
//! transform: 0.0,1.0,0.0,-120.3
//! transform: -0.105,0.0,0.994,-31.7
//! scaling: 0,1.5
//! file: . 512
//! END
//! ```
//!
//! For compatibility with files written by earlier ritk-mif releases,
//! whitespace also separates list values, and a bare `transform:` (or
//! `DW_scheme:`) line may be followed by colon-free continuation rows.
//! Line continuation with a trailing backslash `\` is also accepted.
//! As in MRtrix3, everything from the first `#` on a line is a comment and
//! is ignored, whether it fills the line or follows a value.

use std::collections::HashMap;
use std::io::BufRead;

use anyhow::{anyhow, Context, Result};

/// Parsed `.mif` header key-value map.
#[derive(Debug)]
pub(crate) struct MifHeader {
    pub entries: HashMap<String, HeaderValue>,
}

/// Every value given for one `.mif` header key, in file order.
#[derive(Debug, Clone, Default)]
pub(crate) struct HeaderValue {
    values: Vec<String>,
}

impl HeaderValue {
    /// The first value of the key (the whole value for a single-line key).
    pub fn as_line(&self) -> &str {
        self.values.first().map_or("", String::as_str)
    }

    /// Every non-empty value of the key, one per repeated line or
    /// continuation row.
    pub fn as_block(&self) -> Vec<String> {
        self.values
            .iter()
            .filter(|v| !v.trim().is_empty())
            .cloned()
            .collect()
    }

    /// True when the key carries more than one value.
    #[cfg(test)]
    pub fn is_block(&self) -> bool {
        self.as_block().len() > 1
    }
}

/// Keys whose legacy ritk-mif form puts rows on colon-free continuation lines.
const BLOCK_KEYS: [&str; 2] = ["transform", "dw_scheme"];

/// Parse the `.mif` header from a reader, consuming up through the `END` line.
///
/// Returns a map keyed by lowercased key names. A repeated key accumulates
/// its values in order. The reader is left positioned immediately after the
/// `END\n` line.
pub(crate) fn parse_mif_header<R: BufRead>(reader: &mut R) -> Result<MifHeader> {
    let mut entries: HashMap<String, HeaderValue> = HashMap::new();
    let logical_lines = collect_logical_lines(reader)?;
    let mut current_block_key: Option<String> = None;

    for line in &logical_lines {
        if let Some((key, rest)) = line.split_once(':') {
            let key = key.trim().to_lowercase();
            let rest = rest.trim().to_string();
            entries.entry(key.clone()).or_default().values.push(rest);
            current_block_key = BLOCK_KEYS.contains(&key.as_str()).then_some(key);
        } else if let Some(ref key) = current_block_key {
            // Legacy continuation row of a `transform` / `DW_scheme` block.
            if let Some(value) = entries.get_mut(key) {
                value.values.push(line.trim().to_string());
            }
        }
        // Other colon-free lines (e.g. blank lines) are skipped.
    }

    Ok(MifHeader { entries })
}

/// Read lines from the reader, handling backslash continuation, and stop
/// at the `END` marker.
fn collect_logical_lines<R: BufRead>(reader: &mut R) -> Result<Vec<String>> {
    let mut logical: Vec<String> = Vec::new();
    let mut current = String::new();

    loop {
        let mut physical = String::new();
        let n = reader
            .read_line(&mut physical)
            .context("Failed to read .mif header line")?;
        if n == 0 {
            return Err(anyhow!(".mif header truncated: EOF before END marker"));
        }

        // Everything from the first `#` is a comment, as in MRtrix3
        // `KeyValue::next` (`sbuf.substr (0, sbuf.find_first_of ('#'))`), so
        // `vox: 2,2,2 # mm` carries the value `2,2,2` (#1666).
        let (content, comment) = match physical.split_once('#') {
            Some((content, _)) => (content, true),
            None => (physical.as_str(), false),
        };

        // Detect END marker — case-insensitive, must be alone on its line
        // apart from whitespace and a comment.
        if content.trim().eq_ignore_ascii_case("END") {
            // Flush any pending logical line.
            if !current.is_empty() {
                logical.push(current);
            }
            return Ok(logical);
        }

        // A line that holds only a comment contributes nothing; skipping it
        // also leaves a pending continuation open.
        if comment && content.trim().is_empty() {
            continue;
        }

        // Handle backslash continuation.
        let ends_with_continuation = content.trim_end().ends_with('\\');
        if ends_with_continuation {
            // Strip the trailing backslash (and any whitespace before it)
            // and append to current logical line without a newline separator.
            let stripped = content.trim_end_matches(|c: char| c == '\\' || c.is_whitespace());
            current.push_str(stripped);
            // Next physical line continues this logical line.
        } else {
            // Complete logical line.
            current.push_str(content.trim_end());
            logical.push(std::mem::take(&mut current));
        }
    }
}

// ── Key extractors used by the reader ────────────────────────────────────

/// Split a list value on commas and/or whitespace.
fn list_items(value: &str) -> impl Iterator<Item = &str> {
    value
        .split(|c: char| c == ',' || c.is_whitespace())
        .filter(|s| !s.is_empty())
}

/// Parse a comma- (or whitespace-) separated list of `usize`.
pub(crate) fn parse_dim(value: &str, expected_count: usize) -> Result<Vec<usize>> {
    let parts: Vec<usize> = list_items(value)
        .map(|s| {
            s.parse::<usize>()
                .with_context(|| format!("Invalid dimension component '{}'", s))
        })
        .collect::<Result<_>>()?;
    if parts.len() < expected_count {
        return Err(anyhow!(
            "dim: expected at least {} values, got {} ({:?})",
            expected_count,
            parts.len(),
            parts
        ));
    }
    Ok(parts)
}

/// Parse a comma- (or whitespace-) separated list of `f64`.
pub(crate) fn parse_f64_vec(value: &str) -> Result<Vec<f64>> {
    list_items(value)
        .map(|s| {
            s.parse::<f64>()
                .with_context(|| format!("Invalid float component '{}'", s))
        })
        .collect()
}

/// One `layout` entry: the axis's stride rank (0 = fastest) and whether the
/// axis is stored in reverse.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct LayoutAxis {
    pub rank: usize,
    pub reversed: bool,
}

/// Parse the `layout` value into per-axis stride ranks and signs.
///
/// Per the MRtrix3 format, entry `i` belongs to image axis `i`; its number
/// is the axis's rank in stride order (`+0` varies fastest) and a `-` sign
/// means the axis runs backwards in memory. `+0,+1,+2,+3` is x fastest with
/// volumes outermost; `+1,+2,+3,+0` is volume-interleaved. A `:stride`
/// suffix is tolerated and ignored.
pub(crate) fn parse_layout(value: &str) -> Result<Vec<LayoutAxis>> {
    let axes = list_items(value)
        .map(|s| {
            let (reversed, digits) = if let Some(rest) = s.strip_prefix('-') {
                (true, rest)
            } else {
                (false, s.strip_prefix('+').unwrap_or(s))
            };
            let digits = digits.split(':').next().unwrap_or(digits);
            let rank = digits
                .parse::<usize>()
                .with_context(|| format!("Invalid layout entry '{}'", s))?;
            Ok(LayoutAxis { rank, reversed })
        })
        .collect::<Result<Vec<_>>>()?;
    let mut ranks: Vec<usize> = axes.iter().map(|a| a.rank).collect();
    ranks.sort_unstable();
    if ranks.iter().enumerate().any(|(i, &r)| i != r) {
        return Err(anyhow!(
            "layout '{}' does not rank each axis exactly once",
            value.trim()
        ));
    }
    Ok(axes)
}

/// Parse the `datatype` header value into (byte_size, is_signed, is_float).
pub(crate) fn parse_datatype(value: &str) -> Result<(usize, bool, bool)> {
    let lower = value.trim().to_lowercase();
    // Strip endian suffix to match the base type.
    let base = lower
        .strip_suffix("le")
        .or_else(|| lower.strip_suffix("be"))
        .unwrap_or(&lower);
    match base {
        "float32" => Ok((4, true, true)),
        "float64" => Ok((8, true, true)),
        "int32" => Ok((4, true, false)),
        "uint32" => Ok((4, false, false)),
        "int16" => Ok((2, true, false)),
        "uint16" => Ok((2, false, false)),
        "int64" => Ok((8, true, false)),
        "uint64" => Ok((8, false, false)),
        "int8" => Ok((1, true, false)),
        "uint8" => Ok((1, false, false)),
        _ => Err(anyhow!("Unsupported .mif datatype '{}'", value.trim())),
    }
}

/// Parse a 4×4 affine matrix from the `transform` rows.
///
/// MRtrix writes three rows (one `transform:` line each); a fourth row must
/// be `0,0,0,1`. Returns `[[f64; 4]; 4]` in row-major order.
pub(crate) fn parse_transform(block: &[String]) -> Result<[[f64; 4]; 4]> {
    if block.len() != 3 && block.len() != 4 {
        return Err(anyhow!(
            "transform: expected 3 or 4 rows, got {}",
            block.len()
        ));
    }
    let mut matrix = [[0.0f64; 4]; 4];
    matrix[3] = [0.0, 0.0, 0.0, 1.0];
    for (i, row_str) in block.iter().enumerate() {
        let values: Vec<f64> = list_items(row_str)
            .map(|s| {
                s.parse::<f64>()
                    .with_context(|| format!("transform row {}: invalid float '{}'", i, s))
            })
            .collect::<Result<_>>()?;
        if values.len() != 4 {
            return Err(anyhow!(
                "transform row {}: expected 4 values, got {}",
                i,
                values.len()
            ));
        }
        matrix[i] = [values[0], values[1], values[2], values[3]];
    }
    if matrix[3] != [0.0, 0.0, 0.0, 1.0] {
        return Err(anyhow!(
            "transform row 3 must be 0,0,0,1, got {:?}",
            matrix[3]
        ));
    }
    Ok(matrix)
}

#[cfg(test)]
#[path = "header_tests.rs"]
mod tests;
