use consus_core::{read_integer, write_to};
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};

use gaia::Polyline;
use leto::geometry::Point3;

use crate::types::{TckDatatype, TckHeader, TckTractogram};

/// Error returned when reading or writing a `.tck` file.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum TckError {
    /// Input exhausted before the expected number of bytes was read.
    #[error("unexpected end of file at byte offset {offset}")]
    UnexpectedEof {
        /// Byte position where the read stopped.
        offset: usize,
    },

    /// The first header line is not `mrtrix tracks`.
    #[error("invalid .tck magic: first line must be 'mrtrix tracks', got {0:?}")]
    InvalidMagic(String),

    /// A header line is not a valid `key: value` pair.
    #[error("malformed header line at byte offset {offset}: {line:?}")]
    MalformedHeaderLine {
        /// Byte offset within the file.
        offset: usize,
        /// The offending line.
        line: String,
    },

    /// The `datatype` header value is missing or unrecognised.
    #[error("unknown or missing datatype: {0:?}")]
    UnknownDatatype(String),

    /// The `transform` header value does not contain 16 floats.
    #[error("invalid transform: expected 16 float values, got {count}")]
    InvalidTransform {
        /// Number of values parsed.
        count: usize,
    },

    /// A coordinate component is NaN or infinite.
    #[error("non-finite coordinate in streamline {index}, point {point_index}")]
    NonFiniteCoordinate {
        /// Streamline index.
        index: usize,
        /// Point index within the streamline.
        point_index: usize,
    },

    /// Gaia rejected the point sequence.
    #[error("invalid streamline {index}: {source}")]
    InvalidPolyline {
        /// Streamline index.
        index: usize,
        /// Error from Gaia.
        #[source]
        source: gaia::PolylineError,
    },

    /// The `file` header value does not name inline data at a usable offset:
    /// it names an external file, its offset is not an integer, or the offset
    /// points inside the header.
    #[error("invalid .tck data location `file: {value}` (header ends at byte {header_end})")]
    InvalidDataOffset {
        /// The `file` header value.
        value: String,
        /// Byte offset of the first byte after the `END` line.
        header_end: usize,
    },

    /// The input ended before the `END` line closed the header.
    #[error("unterminated .tck header: no END line before byte offset {offset}")]
    UnterminatedHeader {
        /// Byte offset where the input ended.
        offset: usize,
    },

    /// An I/O error occurred.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

/// First line of every `.tck` file.
const TCK_MAGIC_LINE: &str = "mrtrix tracks";

/// First line of an MRtrix track-scalar (`.tsf`) file.
const TSF_MAGIC_LINE: &str = "mrtrix track scalars";

/// The `END` sentinel that terminates the header section.
const TCK_END_LINE: &str = "END";

impl TckTractogram {
    /// Read a `.tck` file from any byte source.
    ///
    /// # Errors
    ///
    /// Returns [`TckError`] for invalid magic, missing header fields,
    /// premature EOF, non‑finite coordinates, or invalid Gaia geometry.
    pub fn read(reader: impl Read) -> Result<Self, TckError> {
        let mut buf_reader = BufReader::new(reader);
        let mut offset: usize = 0;

        // ── Header ──────────────────────────────────────────────────────
        let mut first_line = String::new();
        let n = buf_reader.read_line(&mut first_line)?;
        offset += n;
        let first_line = first_line.trim().to_string();
        if first_line != TCK_MAGIC_LINE {
            return Err(TckError::InvalidMagic(first_line));
        }

        let fields = read_header_fields(&mut buf_reader, &mut offset)?;
        let header = build_header(&fields)?;
        skip_to_data(&mut buf_reader, header.file_path.as_deref(), offset)?;

        // ── Streamlines ─────────────────────────────────────────────────
        let mut streamlines: Vec<Polyline<f64>> = Vec::new();
        let mut current_points: Vec<Point3<f64>> = Vec::new();
        let mut buf = [0u8; 24];
        let point_size = header.datatype.bytes_per_point();

        loop {
            match buf_reader.read_exact(&mut buf[..point_size]) {
                Ok(()) => {}
                Err(ref e) if e.kind() == std::io::ErrorKind::UnexpectedEof => {
                    break;
                }
                Err(e) => return Err(TckError::Io(e)),
            }

            let (x, y, z) = decode_point(header.datatype, &buf[..point_size]);

            if x.is_infinite() && y.is_infinite() && z.is_infinite() {
                break;
            }

            if x.is_nan() && y.is_nan() && z.is_nan() {
                if !current_points.is_empty() {
                    let index = streamlines.len();
                    let polyline = Polyline::new(std::mem::take(&mut current_points))
                        .map_err(|source| TckError::InvalidPolyline { index, source })?;
                    streamlines.push(polyline);
                }
                continue;
            }

            if !x.is_finite() || !y.is_finite() || !z.is_finite() {
                return Err(TckError::NonFiniteCoordinate {
                    index: streamlines.len(),
                    point_index: current_points.len(),
                });
            }

            current_points.push(Point3::new(x, y, z));
        }

        if !current_points.is_empty() {
            let index = streamlines.len();
            let polyline = Polyline::new(current_points)
                .map_err(|source| TckError::InvalidPolyline { index, source })?;
            streamlines.push(polyline);
        }

        Ok(Self {
            header,
            streamlines,
        })
    }

    /// Write a tractogram to a `.tck` file.
    ///
    /// Streamlines are expected in scanner-space millimetre coordinates.
    ///
    /// # Errors
    ///
    /// Returns [`TckError`] on write failure.
    pub fn write(&self, writer: &mut impl Write) -> Result<(), TckError> {
        // The header is assembled in memory so the `file: . <offset>` line can
        // carry the real byte offset of the data that follows it.
        let mut head: Vec<u8> = Vec::new();
        self.write_header_fields(&mut head)?;
        write_data_location(writer, &head)?;

        let dt = self.header.datatype;
        for polyline in &self.streamlines {
            for point in polyline.points() {
                encode_and_write(point.x, point.y, point.z, dt, writer)?;
            }
            encode_and_write(f64::NAN, f64::NAN, f64::NAN, dt, writer)?;
        }
        encode_and_write(f64::INFINITY, f64::INFINITY, f64::INFINITY, dt, writer)?;

        Ok(())
    }

    /// Write every header line except `file` and `END`.
    fn write_header_fields(&self, writer: &mut impl Write) -> Result<(), TckError> {
        writeln!(writer, "{}", TCK_MAGIC_LINE)?;
        writeln!(writer, "datatype: {}", self.header.datatype.as_str())?;

        if let Some(ref version) = self.header.mrtrix_version {
            writeln!(writer, "mrtrix_version: {version}")?;
        }
        if let Some(ref comments) = self.header.comments {
            for line in comments.lines() {
                writeln!(writer, "comments: {line}")?;
            }
        }
        let count = self.streamlines.len();
        writeln!(writer, "count: {count}")?;
        writeln!(writer, "total_count: {count}")?;

        if let Some(ref t) = self.header.transform {
            write!(
                writer,
                "transform: {} {} {} {} {} {} {} {} {} {} {} {} {} {} {} {}",
                t[0][0],
                t[0][1],
                t[0][2],
                t[0][3],
                t[1][0],
                t[1][1],
                t[1][2],
                t[1][3],
                t[2][0],
                t[2][1],
                t[2][2],
                t[2][3],
                t[3][0],
                t[3][1],
                t[3][2],
                t[3][3],
            )?;
            writeln!(writer)?;
        }

        for (key, value) in &self.header.fields {
            if matches!(
                key.as_str(),
                "datatype"
                    | "mrtrix_version"
                    | "file"
                    | "comments"
                    | "count"
                    | "total_count"
                    | "transform"
            ) {
                continue;
            }
            writeln!(writer, "{key}: {value}")?;
        }
        Ok(())
    }
}

/// Read `key: value` header lines up to and including the `END` line,
/// advancing `offset` by every byte consumed.
fn read_header_fields(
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
fn skip_to_data(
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
fn write_data_location(writer: &mut impl Write, head: &[u8]) -> Result<(), TckError> {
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
fn build_header(fields: &[(String, String)]) -> Result<TckHeader, TckError> {
    let mut header = TckHeader::default();
    let mut map = HashMap::with_capacity(fields.len());

    for (key, value) in fields {
        map.insert(key.clone(), value.clone());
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
                header.comments = Some(value.clone());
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

/// Decode three scalars from a byte buffer according to `datatype`.
fn decode_point(dt: TckDatatype, buf: &[u8]) -> (f64, f64, f64) {
    let width = dt.scalar_width();
    (
        decode_scalar(dt, buf),
        decode_scalar(dt, &buf[width..]),
        decode_scalar(dt, &buf[2 * width..]),
    )
}

/// Encode three `f64` scalars and write them using `datatype`.
fn encode_and_write(
    x: f64,
    y: f64,
    z: f64,
    dt: TckDatatype,
    writer: &mut impl Write,
) -> Result<(), TckError> {
    for value in [x, y, z] {
        write_scalar(writer, dt, value as f32, value)?;
    }
    Ok(())
}

/// Write a MRtrix3‑compatible weights sidecar file.
///
/// The MRtrix3 `.tck` format does not store per‑point scalars inline.
/// Instead, scalars such as FA or MD are written to a separate file using
/// the same binary layout as streamline data: one scalar value per point,
/// streamlines delimited by NaN, and end‑of‑file signalled by Inf.
///
/// `scalars` must have one entry per streamline; each inner `Box<[f32]>`
/// must contain one scalar per streamline point.  The output is an MRtrix3
/// track-scalar file (`.tsf`, first line `mrtrix track scalars`), the format
/// read by the `tsf*` commands and `tckmap -scalar_map`. It is not the
/// plain-text per-streamline weights file that `-tck_weights_in` takes.
///
/// # Errors
///
/// Returns [`TckError`] on write failure.
pub fn write_tck_weights(
    scalars: &[Box<[f32]>],
    datatype: TckDatatype,
    writer: &mut impl Write,
) -> Result<(), TckError> {
    let mut head: Vec<u8> = Vec::new();
    writeln!(head, "{TSF_MAGIC_LINE}")?;
    writeln!(head, "datatype: {}", datatype.as_str())?;
    writeln!(head, "count: {}", scalars.len())?;
    write_data_location(writer, &head)?;

    for values in scalars {
        for &v in values.iter() {
            write_scalar(writer, datatype, v, f64::from(v))?;
        }
        write_scalar(writer, datatype, f32::NAN, f64::NAN)?;
    }
    write_scalar(writer, datatype, f32::INFINITY, f64::INFINITY)?;

    Ok(())
}

/// Read a MRtrix3 weights sidecar file back into per‑streamline scalar
/// values.
///
/// This is the inverse of [`write_tck_weights`].  Unlike the `.tck`
/// streamline reader (which expects 3 values per point), the weights
/// format uses one scalar per point with NaN delimiter and Inf barrier.
///
/// # Errors
///
/// Returns [`TckError`] for invalid magic, missing header fields,
/// premature EOF, or malformed data.
pub fn read_tck_weights(reader: impl Read) -> Result<Vec<Box<[f32]>>, TckError> {
    let mut buf_reader = BufReader::new(reader);

    let mut first_line = String::new();
    let mut offset = buf_reader.read_line(&mut first_line)?;
    // `mrtrix track scalars` is the MRtrix3 magic; `mrtrix tracks` is what
    // earlier ritk versions wrote, still accepted so those files reload.
    if !matches!(first_line.trim(), TSF_MAGIC_LINE | TCK_MAGIC_LINE) {
        return Err(TckError::InvalidMagic(first_line.trim().to_string()));
    }

    let fields = read_header_fields(&mut buf_reader, &mut offset)?;
    let mut datatype = TckDatatype::Float32LE;
    let mut file = None;
    for (key, value) in &fields {
        match key.as_str() {
            "datatype" => {
                datatype = TckDatatype::parse(value)
                    .ok_or_else(|| TckError::UnknownDatatype(value.clone()))?;
            }
            "file" => file = Some(value.as_str()),
            _ => {}
        }
    }
    skip_to_data(&mut buf_reader, file, offset)?;

    let mut result: Vec<Box<[f32]>> = Vec::new();
    let mut current: Vec<f32> = Vec::new();

    let scalar_size = datatype.scalar_width();
    let mut buf = vec![0u8; scalar_size];

    loop {
        match buf_reader.read_exact(&mut buf) {
            Ok(()) => {}
            Err(ref e) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(e) => return Err(TckError::Io(e)),
        }

        let val: f64 = decode_scalar(datatype, &buf);

        if val.is_infinite() {
            break;
        }
        if val.is_nan() {
            if !current.is_empty() {
                result.push(current.into_boxed_slice());
                current = Vec::new();
            }
            continue;
        }

        current.push(val as f32);
    }

    if !current.is_empty() {
        result.push(current.into_boxed_slice());
    }

    Ok(result)
}

/// Decode a single scalar from the start of `buf` according to `datatype`.
fn decode_scalar(dt: TckDatatype, buf: &[u8]) -> f64 {
    let order = dt.byte_order();
    match dt {
        TckDatatype::Float32LE | TckDatatype::Float32BE => {
            read_integer::<f32>(buf, order).map(f64::from)
        }
        TckDatatype::Float64LE | TckDatatype::Float64BE => read_integer::<f64>(buf, order),
    }
    .expect("invariant: the buffer holds one scalar of the datatype's width")
}

/// Write one scalar in `datatype`: `single` for the 32-bit datatypes, `double`
/// for the 64-bit ones, so each writes exactly the bits it was given.
fn write_scalar(
    writer: &mut impl Write,
    dt: TckDatatype,
    single: f32,
    double: f64,
) -> Result<(), TckError> {
    let order = dt.byte_order();
    match dt {
        TckDatatype::Float32LE | TckDatatype::Float32BE => write_to(writer, single, order)?,
        TckDatatype::Float64LE | TckDatatype::Float64BE => write_to(writer, double, order)?,
    }
    Ok(())
}
