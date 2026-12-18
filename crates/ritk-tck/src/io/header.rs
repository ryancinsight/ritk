//! The `.tck` / `.tsf` text header: `key: value` fields up to `END`, and the
//! `file: . <offset>` data location MRtrix3 writes after them.

use std::collections::HashMap;
use std::io::{BufRead, Read, Write};

use super::{TckError, TCK_END_LINE};
use crate::types::{TckDatatype, TckHeader};

/// Read `key: value` header lines up to and including the `END` line,
/// advancing `offset` by every byte consumed.
pub(super) fn read_header_fields(
    reader: &mut impl BufRead,
    offset: &mut usize,
) -> Result<Vec<(String, String)>, TckError> {
    let mut fields: Vec<(String, String)> = Vec::new();
    loop {
        let mut line = String::new();
        let n = reader.read_line(&mut line)?;
        if n == 0 {
            return Err(TckError::UnterminatedHeader { offset: *offset });
        }
        *offset += n;
        let trimmed = line.trim();
        if trimmed == TCK_END_LINE {
            return Ok(fields);
        }
        if trimmed.is_empty() {
            continue;
        }
        let (key, value) =
            parse_header_line(trimmed).ok_or_else(|| TckError::MalformedHeaderLine {
                offset: *offset,
                line: trimmed.to_string(),
            })?;
        fields.push((key.to_string(), value.to_string()));
    }
}

/// Position `reader` at the start of the binary data.
///
/// MRtrix3 records the data location as `file: . <offset>`, the byte offset
/// from the start of the file, and its writer leaves zero padding between
/// `END` and that offset. `header_end` is the offset of the first byte after
/// `END`. A missing `file` key, or a bare `file: .`, means the data follows the
/// header directly. A value naming another file is rejected: this reader only
/// decodes inline data.
pub(super) fn skip_to_data(
    reader: &mut impl BufRead,
    file: Option<&str>,
    header_end: usize,
) -> Result<(), TckError> {
    let Some(value) = file else {
        return Ok(());
    };
    let invalid = || TckError::InvalidDataOffset {
        value: value.to_string(),
        header_end,
    };
    let mut parts = value.split_whitespace();
    if parts.next() != Some(".") {
        return Err(invalid());
    }
    let data_offset = match parts.next() {
        None => return Ok(()),
        Some(text) => text.parse::<usize>().map_err(|_| invalid())?,
    };
    if parts.next().is_some() || data_offset < header_end {
        return Err(invalid());
    }
    let gap = (data_offset - header_end) as u64;
    let skipped = std::io::copy(&mut reader.by_ref().take(gap), &mut std::io::sink())?;
    if skipped != gap {
        return Err(TckError::UnexpectedEof {
            offset: header_end + skipped as usize,
        });
    }
    Ok(())
}

/// Write `head` (every header line but `file` and `END`), then
/// `file: . <offset>` and `END`, then zero padding up to `<offset>`.
///
/// The offset is the header length rounded up to a multiple of four, as
/// MRtrix3 aligns it; it counts its own digits, so the loop settles the
/// digit count first.
pub(super) fn write_data_location(writer: &mut impl Write, head: &[u8]) -> Result<(), TckError> {
    let fixed = head.len() + "file: . \n".len() + "END\n".len();
    let mut digits = 1;
    let (header_len, data_offset) = loop {
        let header_len = fixed + digits;
        let data_offset = header_len.next_multiple_of(4);
        let needed = data_offset.to_string().len();
        if needed == digits {
            break (header_len, data_offset);
        }
        digits = needed;
    };
    writer.write_all(head)?;
    writeln!(writer, "file: . {data_offset}")?;
    writeln!(writer, "{TCK_END_LINE}")?;
    writer.write_all(&[0u8; 3][..data_offset - header_len])?;
    Ok(())
}

/// Parse a header line into `(key, value)`, splitting on the first colon.
fn parse_header_line(line: &str) -> Option<(&str, &str)> {
    let pos = line.find(':')?;
    let key = line[..pos].trim();
    let value = line[pos + 1..].trim();
    if key.is_empty() {
        return None;
    }
    Some((key, value))
}

/// Build a [`TckHeader`] from parsed key-value pairs.
pub(super) fn build_header(fields: &[(String, String)]) -> Result<TckHeader, TckError> {
    let mut header = TckHeader::default();
    let mut map = HashMap::with_capacity(fields.len());

    for (key, value) in fields {
        // MRtrix3 writes a multi-line value as one `key: line` per line and
        // joins repeated keys with '\n' on reading; keep every line.
        map.entry(key.clone())
            .and_modify(|lines: &mut String| {
                lines.push('\n');
                lines.push_str(value);
            })
            .or_insert_with(|| value.clone());
        match key.as_str() {
            "count" => {
                header.count =
                    Some(
                        value
                            .parse::<i64>()
                            .map_err(|_| TckError::MalformedHeaderLine {
                                offset: 0,
                                line: format!("{key}: {value}"),
                            })?,
                    );
            }
            "total_count" => {
                header.total_count =
                    Some(
                        value
                            .parse::<i64>()
                            .map_err(|_| TckError::MalformedHeaderLine {
                                offset: 0,
                                line: format!("{key}: {value}"),
                            })?,
                    );
            }
            "datatype" => {
                header.datatype = TckDatatype::parse(value)
                    .ok_or_else(|| TckError::UnknownDatatype(value.clone()))?;
            }
            "transform" => {
                header.transform = Some(parse_transform(value)?);
            }
            "mrtrix_version" => {
                header.mrtrix_version = Some(value.clone());
            }
            "file" => {
                header.file_path = Some(value.clone());
            }
            "comments" => {
                header.comments = map.get(key).cloned();
            }
            _ => {}
        }
    }

    header.fields = map;
    Ok(header)
}

/// Parse a 16-float `4×4` row-major transform matrix.
fn parse_transform(value: &str) -> Result<[[f64; 4]; 4], TckError> {
    let floats: Vec<f64> = value
        .split_whitespace()
        .filter_map(|s| s.parse::<f64>().ok())
        .collect();
    if floats.len() != 16 {
        return Err(TckError::InvalidTransform {
            count: floats.len(),
        });
    }
    let mut mat = [[0.0; 4]; 4];
    for row in 0..4 {
        for col in 0..4 {
            mat[row][col] = floats[row * 4 + col];
        }
    }
    Ok(mat)
}
