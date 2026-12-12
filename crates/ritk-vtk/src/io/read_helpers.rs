//! Generic VTK I/O reader helpers — ASCII, big-endian binary numeric readers,
//! and shared line/cell parsing utilities.

use anyhow::{bail, Context, Result};
use consus_core::{ByteOrder, EndianScalar};
use consus_io::{bounded_capacity, read_exact_bounded};
use std::io::{BufRead, Read};

/// Read `count` ASCII whitespace-delimited numeric values from a buffered reader.
///
/// Generic over any type parseable from a string (`FromStr`) whose parse error
/// implements `Error + Send + Sync` (required by `anyhow::Context`).
///
/// The output capacity is reserved up front but capped against
/// [`MAX_EAGER_BYTES`] so a hostile `count` cannot force a huge speculative
/// allocation; the vector grows as real values are parsed and the loop bails if
/// the stream ends before `count` values are read.
pub fn read_ascii<T>(reader: &mut dyn BufRead, count: usize, type_name: &str) -> Result<Vec<T>>
where
    T: std::str::FromStr,
    <T as std::str::FromStr>::Err: std::error::Error + Send + Sync + 'static,
{
    let mut out = Vec::with_capacity(bounded_capacity(count, std::mem::size_of::<T>()));
    let mut buf = String::new();
    while out.len() < count {
        buf.clear();
        let n = reader.read_line(&mut buf)?;
        if n == 0 {
            break;
        }
        for tok in buf.split_whitespace() {
            if out.len() >= count {
                break;
            }
            let v: T = tok
                .parse()
                .with_context(|| format!("bad {type_name} token '{tok}'"))?;
            out.push(v);
        }
    }
    if out.len() != count {
        bail!("expected {count} {type_name} values, got {}", out.len());
    }
    Ok(out)
}

/// Read the next non-blank line from a buffered reader.
///
/// Strips leading/trailing whitespace.  Returns `Ok(None)` at EOF, `Err` on
/// I/O failure, and `Ok(Some(line))` for the first non-empty line.
pub(crate) fn read_line(reader: &mut dyn BufRead) -> Result<Option<String>> {
    let mut buf = String::new();
    loop {
        buf.clear();
        let n = reader.read_line(&mut buf)?;
        if n == 0 {
            return Ok(None);
        }
        let trimmed = buf.trim();
        if !trimmed.is_empty() {
            return Ok(Some(trimmed.to_owned()));
        }
    }
}

/// Reconstruct a `Vec<Vec<u32>>` from a flat VTK i32 cell buffer.
///
/// Buffer layout: `[n0, i0_0, …, i0_{n0-1}, n1, i1_0, …]` where `n_k` is the
/// vertex count of cell k. Errors on truncated data, overrun, or a negative
/// count or index.
pub(crate) fn parse_cells_from_ints(raw: &[i32], n_cells: usize) -> Result<Vec<Vec<u32>>> {
    let mut cells = Vec::with_capacity(bounded_capacity(n_cells, std::mem::size_of::<Vec<u32>>()));
    let mut pos = 0;
    for _ in 0..n_cells {
        let Some(&count) = raw.get(pos) else {
            bail!("truncated cell data");
        };
        let count = usize::try_from(count).context("negative cell size")?;
        pos += 1;
        let ids = raw
            .get(pos..pos + count)
            .context("cell overruns data buffer")?;
        if let Some(&bad) = ids.iter().find(|&&i| i < 0) {
            bail!("negative point index {bad} in cell data");
        }
        // Negative indexes were rejected above; all remaining i32 values
        // retain their numeric value under this representation conversion.
        cells.push(ids.iter().copied().map(i32::cast_unsigned).collect());
        pos += count;
    }
    Ok(cells)
}

/// Read `count` big-endian binary numeric values from a reader.
///
/// The intermediate byte buffer (`count * T::BYTE_WIDTH` bytes) is read through
/// [`read_exact_bounded`], so a corrupt or hostile `count` cannot force a huge
/// up-front allocation: the buffer grows by at most [`MAX_EAGER_BYTES`] per
/// confirmed chunk and a count exceeding the available input yields a truncation
/// error. The `count * T::BYTE_WIDTH` product is checked for overflow.
pub fn read_binary_be<T: EndianScalar>(
    reader: &mut dyn Read,
    count: usize,
    type_name: &str,
) -> Result<Vec<T>> {
    let byte_count = count
        .checked_mul(T::BYTE_WIDTH)
        .with_context(|| format!("binary {type_name} length overflow ({count} values)"))?;
    let buf = read_exact_bounded(reader, byte_count)
        .with_context(|| format!("truncated binary {type_name} (need {count} values)"))?;
    Ok(buf
        .chunks_exact(T::BYTE_WIDTH)
        .map(|c| {
            T::from_bytes(c, ByteOrder::BigEndian)
                .expect("invariant: chunks_exact yields BYTE_WIDTH bytes")
        })
        .collect())
}

/// Element type named on a legacy VTK data line (`POINTS n <type>`,
/// `SCALARS name <type>`, `OFFSETS <type>`, …).
///
/// Names follow `vtkDataReader`: the classic C names plus the fixed-width
/// `vtktype*` aliases that VTK ≥ 9 writes for 5.1 cell arrays.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LegacyType {
    Bit,
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    /// `long` / `unsigned_long`: platform-dependent width in VTK.
    Long {
        signed: bool,
    },
    I64,
    U64,
    F32,
    F64,
}

impl LegacyType {
    /// Parse a legacy VTK type name (case-insensitive).
    pub(crate) fn parse(name: &str) -> Result<Self> {
        Ok(match name.to_ascii_lowercase().as_str() {
            "bit" => Self::Bit,
            "char" | "signed_char" | "vtktypeint8" => Self::I8,
            "unsigned_char" | "vtktypeuint8" => Self::U8,
            "short" | "vtktypeint16" => Self::I16,
            "unsigned_short" | "vtktypeuint16" => Self::U16,
            "int" | "vtktypeint32" => Self::I32,
            "unsigned_int" | "vtktypeuint32" => Self::U32,
            "long" => Self::Long { signed: true },
            "unsigned_long" => Self::Long { signed: false },
            "vtkidtype" | "vtktypeint64" | "long_long" | "__int64" => Self::I64,
            "vtktypeuint64" | "unsigned_long_long" | "unsigned___int64" => Self::U64,
            "float" | "vtktypefloat32" => Self::F32,
            "double" | "vtktypefloat64" => Self::F64,
            other => bail!("unsupported VTK legacy data type '{other}'"),
        })
    }

    /// Parse an optional type token, defaulting to `float` when absent.
    pub(crate) fn parse_or_float(token: Option<&&str>) -> Result<Self> {
        token.map_or(Ok(Self::F32), |t| Self::parse(t))
    }
}

/// Read `count` values of the declared legacy type and widen them to `f64`.
///
/// BINARY payloads are big-endian per the legacy specification. `bit` arrays
/// (packed bits) and `long`/`unsigned_long` (whose width depends on the
/// writing platform) are only accepted in ASCII.
pub(crate) fn read_typed(
    reader: &mut dyn BufRead,
    binary: bool,
    ty: LegacyType,
    count: usize,
    what: &str,
) -> Result<Vec<f64>> {
    if !binary {
        return read_ascii::<f64>(reader, count, what);
    }
    macro_rules! be {
        ($t:ty) => {
            read_binary_be::<$t>(reader, count, what)?
                .into_iter()
                .map(|v| v as f64)
                .collect()
        };
    }
    Ok(match ty {
        LegacyType::I8 => be!(i8),
        LegacyType::U8 => be!(u8),
        LegacyType::I16 => be!(i16),
        LegacyType::U16 => be!(u16),
        LegacyType::I32 => be!(i32),
        LegacyType::U32 => be!(u32),
        LegacyType::I64 => be!(i64),
        LegacyType::U64 => be!(u64),
        LegacyType::F32 => be!(f32),
        LegacyType::F64 => be!(f64),
        LegacyType::Bit => bail!("{what}: BINARY 'bit' arrays are not supported"),
        LegacyType::Long { .. } => bail!(
            "{what}: BINARY 'long' arrays have a platform-dependent width; \
             rewrite the file with a fixed-width type"
        ),
    })
}

/// Read `count` values of the declared type as `f32`.
pub(crate) fn read_typed_f32(
    reader: &mut dyn BufRead,
    binary: bool,
    ty: LegacyType,
    count: usize,
    what: &str,
) -> Result<Vec<f32>> {
    Ok(read_typed(reader, binary, ty, count, what)?
        .into_iter()
        .map(|v| v as f32)
        .collect())
}

/// Major version from a `# vtk DataFile Version X.Y` line (0 if unreadable).
pub(crate) fn legacy_major_version(line1: &str) -> u32 {
    line1
        .rsplit(' ')
        .next()
        .and_then(|v| v.split('.').next())
        .and_then(|m| m.trim().parse().ok())
        .unwrap_or(0)
}

fn to_index(v: f64, what: &str) -> Result<usize> {
    if v < 0.0 || v.fract() != 0.0 || !v.is_finite() || v > usize::MAX as f64 {
        bail!("{what} value {v} is not a non-negative integer");
    }
    Ok(v as usize)
}

/// Read a VTK 5.1 cell section body: `OFFSETS <type>` with `n_offsets`
/// values, then `CONNECTIVITY <type>` with `n_conn` values
/// (`vtkDataWriter::WriteCells`). Cell `i` is
/// `connectivity[offsets[i]..offsets[i+1]]`.
pub(crate) fn read_cells_v51(
    reader: &mut dyn BufRead,
    binary: bool,
    n_offsets: usize,
    n_conn: usize,
) -> Result<Vec<Vec<u32>>> {
    let read_array =
        |reader: &mut dyn BufRead, keyword: &str, count: usize| -> Result<Vec<usize>> {
            let line = read_line(reader)?.with_context(|| format!("EOF before {keyword}"))?;
            let toks: Vec<&str> = line.split_whitespace().collect();
            if !toks
                .first()
                .is_some_and(|k| k.eq_ignore_ascii_case(keyword))
            {
                bail!("expected '{keyword} <type>' in VTK 5.1 cell section, got '{line}'");
            }
            let ty = LegacyType::parse_or_float(toks.get(1))?;
            read_typed(reader, binary, ty, count, keyword)?
                .into_iter()
                .map(|v| to_index(v, keyword))
                .collect()
        };
    let offsets = read_array(reader, "OFFSETS", n_offsets)?;
    let conn = read_array(reader, "CONNECTIVITY", n_conn)?;
    if offsets.first().copied().unwrap_or(0) != 0 {
        bail!("VTK 5.1 OFFSETS must start at 0");
    }
    if offsets.last().copied().unwrap_or(0) != conn.len() {
        bail!(
            "VTK 5.1 final offset {:?} does not match CONNECTIVITY length {}",
            offsets.last(),
            conn.len()
        );
    }
    offsets
        .windows(2)
        .map(|w| {
            if w[1] < w[0] {
                bail!("VTK 5.1 OFFSETS decrease ({} then {})", w[0], w[1]);
            }
            conn[w[0]..w[1]]
                .iter()
                .map(|&id| u32::try_from(id).context("point index exceeds u32"))
                .collect()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn legacy_cell_words_preserve_nonnegative_indices_and_reject_negative_indices() {
        let cells = parse_cells_from_ints(&[2, 0, i32::MAX, 0], 2).expect("nonnegative indices");
        assert_eq!(cells, vec![vec![0, 2_147_483_647], vec![]]);
        for invalid in [-1, i32::MIN] {
            let error = parse_cells_from_ints(&[1, invalid], 1).expect_err("negative index");
            assert_eq!(
                error.to_string(),
                format!("negative point index {invalid} in cell data")
            );
        }
    }

    use std::io::Cursor;

    #[test]
    fn read_binary_be_roundtrips_values() {
        let mut payload = Vec::new();
        payload.extend_from_slice(&3.5f32.to_be_bytes());
        payload.extend_from_slice(&(-1.25f32).to_be_bytes());
        let mut cur = Cursor::new(payload);
        let out = read_binary_be::<f32>(&mut cur, 2, "f32").expect("read");
        assert_eq!(out, vec![3.5f32, -1.25f32]);
    }

    #[test]
    fn read_binary_be_rejects_hostile_count_without_oom() {
        // Header claims a billion f32 values (4 GiB) but only 8 bytes follow.
        // The bounded reader must allocate at most one chunk and fail with a
        // truncation error rather than reserving 4 GiB up front.
        let mut cur = Cursor::new(vec![0u8; 8]);
        let err = read_binary_be::<f32>(&mut cur, 1_000_000_000, "f32")
            .expect_err("hostile count must error");
        assert!(
            err.to_string().contains("truncated"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn read_binary_be_rejects_length_overflow() {
        // count * SIZE overflows usize: must error before any allocation.
        let mut cur = Cursor::new(Vec::<u8>::new());
        let err =
            read_binary_be::<f64>(&mut cur, usize::MAX, "f64").expect_err("overflow must error");
        assert!(
            err.to_string().contains("overflow"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn read_ascii_roundtrips_values() {
        let mut cur = Cursor::new(b"3.5 -1.25\n".to_vec());
        let out = read_ascii::<f32>(&mut cur, 2, "f32").expect("read");
        assert_eq!(out, vec![3.5f32, -1.25f32]);
    }

    #[test]
    fn read_ascii_rejects_hostile_count_without_oom() {
        // Capacity is capped at MAX_EAGER_BYTES regardless of the billion-value
        // claim; the truncated stream then triggers a count-mismatch error.
        let mut cur = Cursor::new(b"1.0 2.0".to_vec());
        let err = read_ascii::<f32>(&mut cur, 1_000_000_000, "f32")
            .expect_err("hostile count must error");
        assert!(
            err.to_string().contains("expected"),
            "unexpected error: {err}"
        );
    }
}
