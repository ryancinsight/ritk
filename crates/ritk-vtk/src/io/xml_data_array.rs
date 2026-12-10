//! Shared `<DataArray>` decoder for the VTK XML readers (VTI, VTP, VTU).
//!
//! VTK describes every array payload with a handful of attributes spread over
//! three elements. This module reads all of them, so a file written by stock
//! VTK, ParaView or pyvista decodes to the values VTK itself would return:
//!
//! - `<VTKFile byte_order header_type compressor>`: element byte order
//!   (`LittleEndian`/`BigEndian`), the width of the block-size header words
//!   (`UInt32`/`UInt64`), and the block compressor (none or
//!   `vtkZLibDataCompressor`; LZ4 and LZMA are rejected with an error).
//! - `<DataArray type format offset>`: the element type (`Int8` … `UInt64`,
//!   `Float32`, `Float64`) and where the payload lives (`ascii` text inline,
//!   `binary` base64 inline, or `appended` at a byte/char offset).
//! - `<AppendedData encoding>`: `raw` bytes or `base64` text.
//!
//! ## Binary block layout (VTK XML file-format documentation)
//!
//! Uncompressed: `[nbytes]` then `nbytes` of data. Compressed:
//! `[nblocks, blocksize, lastblocksize, compsize_0 … compsize_{n-1}]`, then
//! the compressed blocks back to back; each block inflates to `blocksize`
//! bytes except the last, which inflates to `lastblocksize` when that is
//! non-zero. Header words are `header_type` integers in `byte_order`.
//!
//! In base64 the uncompressed header and data form one stream, whereas the
//! compressed header is encoded on its own (separately padded) ahead of the
//! encoded blocks, matching `vtkXMLWriter::WriteBinaryDataInternal`.
//!
//! Every decode is strict: a token that is not a number, a truncated block or
//! an unknown type is an error rather than a silently shortened array.

use super::xml_helpers::attr_val;
use crate::domain::vtk_data_object::AttributeArray;
use anyhow::{anyhow, bail, Context, Result};
use base64::engine::general_purpose::{GeneralPurpose, GeneralPurposeConfig};
use base64::engine::DecodePaddingMode;
use base64::Engine as _;
use std::collections::HashMap;
use std::io::Read;

/// Base64 engine that accepts both padded and unpadded quanta, since VTK
/// splits one logical payload into separately padded base64 runs.
const BASE64: GeneralPurpose = GeneralPurpose::new(
    &base64::alphabet::STANDARD,
    GeneralPurposeConfig::new()
        .with_decode_padding_mode(DecodePaddingMode::Indifferent)
        .with_decode_allow_trailing_bits(true),
);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ByteOrder {
    Little,
    Big,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Compressor {
    None,
    Zlib,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AppendedEncoding {
    Raw,
    Base64,
}

/// Element type declared by `DataArray type="…"`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ElementType {
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    I64,
    U64,
    F32,
    F64,
}

impl ElementType {
    fn parse(name: &str) -> Result<Self> {
        Ok(match name {
            "Int8" | "Char" => Self::I8,
            "UInt8" | "UnsignedChar" => Self::U8,
            "Int16" | "Short" => Self::I16,
            "UInt16" | "UnsignedShort" => Self::U16,
            "Int32" | "Int" => Self::I32,
            "UInt32" | "UnsignedInt" => Self::U32,
            "Int64" | "Long" | "LongLong" => Self::I64,
            "UInt64" | "UnsignedLong" | "UnsignedLongLong" => Self::U64,
            "Float32" | "Float" => Self::F32,
            "Float64" | "Double" => Self::F64,
            other => bail!("unsupported VTK XML DataArray type '{other}'"),
        })
    }

    const fn width(self) -> usize {
        match self {
            Self::I8 | Self::U8 => 1,
            Self::I16 | Self::U16 => 2,
            Self::I32 | Self::U32 | Self::F32 => 4,
            Self::I64 | Self::U64 | Self::F64 => 8,
        }
    }

    fn decode(self, bytes: &[u8], order: ByteOrder) -> Vec<f64> {
        macro_rules! conv {
            ($t:ty) => {
                bytes
                    .chunks_exact(std::mem::size_of::<$t>())
                    .map(|c| {
                        let arr = c.try_into().expect("chunk width equals element width");
                        let v = match order {
                            ByteOrder::Little => <$t>::from_le_bytes(arr),
                            ByteOrder::Big => <$t>::from_be_bytes(arr),
                        };
                        v as f64
                    })
                    .collect()
            };
        }
        match self {
            Self::I8 => conv!(i8),
            Self::U8 => conv!(u8),
            Self::I16 => conv!(i16),
            Self::U16 => conv!(u16),
            Self::I32 => conv!(i32),
            Self::U32 => conv!(u32),
            Self::I64 => conv!(i64),
            Self::U64 => conv!(u64),
            Self::F32 => conv!(f32),
            Self::F64 => conv!(f64),
        }
    }
}

/// One `<DataArray>` element: its opening tag and its inline text content
/// (empty for a self-closing tag).
#[derive(Debug, Clone, Copy)]
pub(crate) struct DataArrayElement<'a> {
    pub(crate) tag: &'a str,
    pub(crate) content: &'a str,
}

impl DataArrayElement<'_> {
    pub(crate) fn name(&self) -> Option<String> {
        attr_val(self.tag, "Name")
    }

    pub(crate) fn num_components(&self) -> Result<usize> {
        match attr_val(self.tag, "NumberOfComponents") {
            None => Ok(1),
            Some(v) => {
                let n: usize = v
                    .trim()
                    .parse()
                    .with_context(|| format!("bad NumberOfComponents '{v}'"))?;
                if n == 0 {
                    bail!("NumberOfComponents must be at least 1");
                }
                Ok(n)
            }
        }
    }
}

/// Split every `<DataArray>` element of `section`, in document order.
///
/// Handles both `<DataArray …>text</DataArray>` and self-closing
/// `<DataArray … />` (the form VTK uses for appended arrays).
pub(crate) fn data_arrays(section: &str) -> Result<Vec<DataArrayElement<'_>>> {
    const OPEN: &str = "<DataArray";
    const CLOSE: &str = "</DataArray>";
    let mut out = Vec::new();
    let mut pos = 0;
    while let Some(rel) = section[pos..].find(OPEN) {
        let start = pos + rel;
        let tag_end = section[start..]
            .find('>')
            .map(|e| start + e + 1)
            .ok_or_else(|| anyhow!("unterminated <DataArray> tag"))?;
        let tag = &section[start..tag_end];
        if tag.ends_with("/>") {
            out.push(DataArrayElement { tag, content: "" });
            pos = tag_end;
        } else {
            let close = section[tag_end..]
                .find(CLOSE)
                .map(|e| tag_end + e)
                .ok_or_else(|| anyhow!("<DataArray> without matching </DataArray>"))?;
            out.push(DataArrayElement {
                tag,
                content: &section[tag_end..close],
            });
            pos = close + CLOSE.len();
        }
    }
    Ok(out)
}

/// Find the `<DataArray>` whose `Name` is `name` in `section`.
pub(crate) fn named_data_array<'a>(
    section: &'a str,
    name: &str,
) -> Result<Option<DataArrayElement<'a>>> {
    Ok(data_arrays(section)?
        .into_iter()
        .find(|da| da.name().as_deref() == Some(name)))
}

/// A parsed VTK XML document: the XML text, the file-level encoding
/// attributes and the `<AppendedData>` payload, if any.
#[derive(Debug, Clone)]
pub(crate) struct XmlDocument<'a> {
    /// XML text up to (not including) the appended-data `_` marker, or the
    /// whole document when it has no appended data.
    pub(crate) xml: &'a str,
    byte_order: ByteOrder,
    header_u64: bool,
    compressor: Compressor,
    appended: Option<(AppendedEncoding, &'a [u8])>,
}

impl<'a> XmlDocument<'a> {
    /// Split `data` into XML text and appended payload and read the
    /// `<VTKFile>` encoding attributes.
    pub(crate) fn parse(data: &'a [u8]) -> Result<Self> {
        let (xml_bytes, appended) = match find_bytes(data, b"<AppendedData") {
            None => (data, None),
            Some(ad_pos) => {
                let gt = data[ad_pos..]
                    .iter()
                    .position(|&b| b == b'>')
                    .map(|p| ad_pos + p)
                    .ok_or_else(|| anyhow!("<AppendedData> opening tag has no closing `>`"))?;
                let ad_tag = std::str::from_utf8(&data[ad_pos..=gt])
                    .context("<AppendedData> tag is not valid UTF-8")?;
                let encoding = match attr_val(ad_tag, "encoding").as_deref() {
                    None | Some("raw") => AppendedEncoding::Raw,
                    Some("base64") => AppendedEncoding::Base64,
                    Some(other) => bail!("unsupported AppendedData encoding '{other}'"),
                };
                let us = data[gt + 1..]
                    .iter()
                    .position(|&b| b == b'_')
                    .map(|p| gt + 1 + p)
                    .ok_or_else(|| {
                        anyhow!("no `_` marker found in AppendedData block after opening tag")
                    })?;
                (&data[..us], Some((encoding, &data[us + 1..])))
            }
        };
        let xml = std::str::from_utf8(xml_bytes).context("VTK XML header is not valid UTF-8")?;

        let (byte_order, header_u64, compressor) = match super::xml_helpers::find_tag(
            xml, "VTKFile",
        ) {
            None => (ByteOrder::Little, false, Compressor::None),
            Some(root) => {
                let byte_order = match attr_val(&root, "byte_order").as_deref() {
                    None | Some("LittleEndian") => ByteOrder::Little,
                    Some("BigEndian") => ByteOrder::Big,
                    Some(other) => bail!("unsupported VTKFile byte_order '{other}'"),
                };
                let header_u64 = match attr_val(&root, "header_type").as_deref() {
                    None | Some("UInt32") => false,
                    Some("UInt64") => true,
                    Some(other) => bail!("unsupported VTKFile header_type '{other}'"),
                };
                let compressor = match attr_val(&root, "compressor").as_deref() {
                        None | Some("") => Compressor::None,
                        Some("vtkZLibDataCompressor") => Compressor::Zlib,
                        Some(other) => bail!(
                            "unsupported VTKFile compressor '{other}' (only vtkZLibDataCompressor is supported)"
                        ),
                    };
                (byte_order, header_u64, compressor)
            }
        };

        Ok(Self {
            xml,
            byte_order,
            header_u64,
            compressor,
            appended,
        })
    }

    const fn header_width(&self) -> usize {
        if self.header_u64 {
            8
        } else {
            4
        }
    }

    fn header_word(&self, bytes: &[u8], index: usize) -> Result<usize> {
        let w = self.header_width();
        let chunk = bytes
            .get(index * w..(index + 1) * w)
            .ok_or_else(|| anyhow!("binary block header truncated"))?;
        let value = match (self.header_u64, self.byte_order) {
            (false, ByteOrder::Little) => {
                u64::from(u32::from_le_bytes(chunk.try_into().expect("4 bytes")))
            }
            (false, ByteOrder::Big) => {
                u64::from(u32::from_be_bytes(chunk.try_into().expect("4 bytes")))
            }
            (true, ByteOrder::Little) => u64::from_le_bytes(chunk.try_into().expect("8 bytes")),
            (true, ByteOrder::Big) => u64::from_be_bytes(chunk.try_into().expect("8 bytes")),
        };
        usize::try_from(value).context("binary block header value exceeds usize")
    }

    /// Decode one `<DataArray>` to `f64` values, whatever its format, type,
    /// byte order, header width and compression.
    pub(crate) fn decode(&self, da: &DataArrayElement<'_>) -> Result<Vec<f64>> {
        let label = da.name().unwrap_or_else(|| "<unnamed>".to_string());
        self.decode_inner(da)
            .with_context(|| format!("DataArray '{label}'"))
    }

    fn decode_inner(&self, da: &DataArrayElement<'_>) -> Result<Vec<f64>> {
        let ty = match attr_val(da.tag, "type") {
            Some(t) => ElementType::parse(&t)?,
            // Pre-0.1 writers omitted `type`; Float32 is the historical default.
            None => ElementType::F32,
        };
        let format = attr_val(da.tag, "format").unwrap_or_else(|| "ascii".to_string());
        let bytes = match format.as_str() {
            "ascii" => {
                return da
                    .content
                    .split_whitespace()
                    .map(|t| {
                        t.parse::<f64>()
                            .with_context(|| format!("invalid ASCII value '{t}'"))
                    })
                    .collect();
            }
            "binary" => {
                let text: Vec<u8> = da
                    .content
                    .bytes()
                    .filter(|b| !b.is_ascii_whitespace())
                    .collect();
                self.read_base64_block(&text)?
            }
            "appended" => {
                let offset: usize = attr_val(da.tag, "offset")
                    .ok_or_else(|| anyhow!("appended DataArray has no offset"))?
                    .trim()
                    .parse()
                    .context("bad appended offset")?;
                let (encoding, block) = self
                    .appended
                    .ok_or_else(|| anyhow!("appended DataArray but no <AppendedData>"))?;
                let tail = block.get(offset..).ok_or_else(|| {
                    anyhow!(
                        "offset {offset} exceeds appended data length {}",
                        block.len()
                    )
                })?;
                match encoding {
                    AppendedEncoding::Raw => self.read_raw_block(tail)?,
                    AppendedEncoding::Base64 => self.read_base64_block(tail)?,
                }
            }
            other => bail!("unsupported DataArray format '{other}'"),
        };
        if !bytes.len().is_multiple_of(ty.width()) {
            bail!(
                "payload of {} bytes is not a whole number of {}-byte elements",
                bytes.len(),
                ty.width()
            );
        }
        Ok(ty.decode(&bytes, self.byte_order))
    }

    /// Read one header-prefixed block from raw bytes starting at `tail[0]`.
    fn read_raw_block(&self, tail: &[u8]) -> Result<Vec<u8>> {
        let hw = self.header_width();
        match self.compressor {
            Compressor::None => {
                let n = self.header_word(tail, 0)?;
                let end = hw
                    .checked_add(n)
                    .ok_or_else(|| anyhow!("block size overflow"))?;
                Ok(tail
                    .get(hw..end)
                    .ok_or_else(|| {
                        anyhow!("data region of {n} bytes exceeds appended data length")
                    })?
                    .to_vec())
            }
            Compressor::Zlib => {
                let nblocks = self.header_word(tail, 0)?;
                let header_len = nblocks
                    .checked_add(3)
                    .and_then(|w| w.checked_mul(hw))
                    .ok_or_else(|| anyhow!("compression header size overflow"))?;
                let header = tail
                    .get(..header_len)
                    .ok_or_else(|| anyhow!("compression header truncated"))?;
                let comp_total = self.compressed_total(header, nblocks)?;
                let blocks = tail
                    .get(header_len..header_len + comp_total)
                    .ok_or_else(|| anyhow!("compressed blocks exceed appended data length"))?;
                self.inflate(header, nblocks, blocks)
            }
        }
    }

    /// Read one header-prefixed block from base64 text starting at `text[0]`.
    fn read_base64_block(&self, text: &[u8]) -> Result<Vec<u8>> {
        let hw = self.header_width();
        let first = decode_b64_prefix(text, hw)?;
        match self.compressor {
            Compressor::None => {
                let n = self.header_word(&first, 0)?;
                let total = hw
                    .checked_add(n)
                    .ok_or_else(|| anyhow!("block size overflow"))?;
                let all = decode_b64_prefix(text, total)?;
                Ok(all[hw..total].to_vec())
            }
            Compressor::Zlib => {
                let nblocks = self.header_word(&first, 0)?;
                let header_len = nblocks
                    .checked_add(3)
                    .and_then(|w| w.checked_mul(hw))
                    .ok_or_else(|| anyhow!("compression header size overflow"))?;
                let header = decode_b64_prefix(text, header_len)?;
                let header_chars = b64_chars(header_len);
                let comp_total = self.compressed_total(&header, nblocks)?;
                let rest = text
                    .get(header_chars..)
                    .ok_or_else(|| anyhow!("compressed data missing"))?;
                let blocks = decode_b64_prefix(rest, comp_total)?;
                self.inflate(&header, nblocks, &blocks[..comp_total])
            }
        }
    }

    fn compressed_total(&self, header: &[u8], nblocks: usize) -> Result<usize> {
        (0..nblocks).try_fold(0usize, |acc, i| {
            acc.checked_add(self.header_word(header, 3 + i)?)
                .ok_or_else(|| anyhow!("compressed size overflow"))
        })
    }

    fn inflate(&self, header: &[u8], nblocks: usize, blocks: &[u8]) -> Result<Vec<u8>> {
        let block_size = self.header_word(header, 1)?;
        let last_size = self.header_word(header, 2)?;
        let mut out = Vec::new();
        let mut pos = 0;
        for i in 0..nblocks {
            let comp = self.header_word(header, 3 + i)?;
            let expect = if i + 1 == nblocks && last_size != 0 {
                last_size
            } else {
                block_size
            };
            let src = blocks
                .get(pos..pos + comp)
                .ok_or_else(|| anyhow!("compressed block {i} truncated"))?;
            let before = out.len();
            flate2::read::ZlibDecoder::new(src)
                .take(expect as u64)
                .read_to_end(&mut out)
                .with_context(|| format!("zlib block {i} failed to inflate"))?;
            if out.len() - before != expect {
                bail!(
                    "zlib block {i} inflated to {} bytes, header says {expect}",
                    out.len() - before
                );
            }
            pos += comp;
        }
        Ok(out)
    }

    /// Decode every `<DataArray>` of a PointData/CellData `section` into an
    /// attribute map, requiring each to hold `n_tuples` tuples.
    ///
    /// Component interpretation: 3 components → `Vectors` (or `Normals` when
    /// the name contains "normal"), 2 → `TextureCoords { dim: 2 }`, otherwise
    /// `Scalars` with that component count.
    pub(crate) fn decode_attrs(
        &self,
        section: &str,
        n_tuples: Option<usize>,
    ) -> Result<HashMap<String, AttributeArray>> {
        let mut map = HashMap::new();
        for da in data_arrays(section)? {
            let Some(name) = da.name().filter(|n| !n.is_empty()) else {
                continue;
            };
            let ncomp = da.num_components()?;
            let values: Vec<f32> = self.decode(&da)?.into_iter().map(|v| v as f32).collect();
            if !values.len().is_multiple_of(ncomp) {
                bail!(
                    "DataArray '{name}': {} values is not a multiple of {ncomp} components",
                    values.len()
                );
            }
            if let Some(n) = n_tuples.filter(|&n| values.len() != n * ncomp) {
                bail!(
                    "DataArray '{name}': expected {} values ({n} tuples × {ncomp}), got {}",
                    n * ncomp,
                    values.len()
                );
            }
            map.insert(name.clone(), attribute_from(&name, ncomp, values));
        }
        Ok(map)
    }

    /// Decode the single 3-component `<DataArray>` of a `<Points>` section.
    pub(crate) fn decode_points(&self, section: &str, n_points: usize) -> Result<Vec<[f32; 3]>> {
        let da = data_arrays(section)?
            .into_iter()
            .next()
            .ok_or_else(|| anyhow!("<Points> has no DataArray"))?;
        let coords = self.decode(&da).context("<Points>")?;
        let expected = n_points
            .checked_mul(3)
            .ok_or_else(|| anyhow!("NumberOfPoints overflow"))?;
        if coords.len() != expected {
            bail!(
                "expected {expected} coord values for {n_points} points, got {}",
                coords.len()
            );
        }
        Ok(coords
            .chunks_exact(3)
            .map(|c| [c[0] as f32, c[1] as f32, c[2] as f32])
            .collect())
    }

    /// Rebuild cells from a section's `connectivity` and `offsets` arrays.
    ///
    /// Cell `i` is `connectivity[offsets[i-1]..offsets[i]]` (with
    /// `offsets[-1] = 0`). Offsets must be non-decreasing and the last one
    /// must consume the whole connectivity array. When `expected` is given,
    /// the offsets array must hold exactly that many cells.
    pub(crate) fn decode_cells(
        &self,
        section: &str,
        label: &str,
        expected: Option<usize>,
    ) -> Result<Vec<Vec<u32>>> {
        let conn = named_data_array(section, "connectivity")?
            .ok_or_else(|| anyhow!("{label}: missing connectivity DataArray"))?;
        let offs = named_data_array(section, "offsets")?
            .ok_or_else(|| anyhow!("{label}: missing offsets DataArray"))?;
        let connectivity = to_indices(&self.decode(&conn)?, "connectivity")?;
        let offsets = to_indices(&self.decode(&offs)?, "offsets")?;
        if let Some(n) = expected.filter(|&n| offsets.len() != n) {
            bail!(
                "{label}: offsets count {} != declared cell count {n}",
                offsets.len()
            );
        }
        let mut cells = Vec::with_capacity(offsets.len());
        let mut prev = 0usize;
        for (i, &off) in offsets.iter().enumerate() {
            if off < prev {
                bail!("{label}: offset {off} at cell {i} is less than previous offset {prev}");
            }
            let ids = connectivity.get(prev..off).ok_or_else(|| {
                anyhow!(
                    "{label}: offset {off} exceeds connectivity length {}",
                    connectivity.len()
                )
            })?;
            cells.push(
                ids.iter()
                    .map(|&id| {
                        u32::try_from(id)
                            .with_context(|| format!("{label}: point index {id} exceeds u32"))
                    })
                    .collect::<Result<Vec<u32>>>()?,
            );
            prev = off;
        }
        if prev != connectivity.len() {
            bail!(
                "{label}: final offset {prev} does not consume connectivity length {}",
                connectivity.len()
            );
        }
        Ok(cells)
    }
}

/// Build an [`AttributeArray`] from decoded values by component count.
pub(crate) fn attribute_from(name: &str, ncomp: usize, values: Vec<f32>) -> AttributeArray {
    match ncomp {
        3 => {
            let v3: Vec<[f32; 3]> = values.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
            if name.to_lowercase().contains("normal") {
                AttributeArray::Normals { values: v3 }
            } else {
                AttributeArray::Vectors { values: v3 }
            }
        }
        2 => AttributeArray::TextureCoords { values, dim: 2 },
        n => AttributeArray::Scalars {
            values,
            num_components: n,
        },
    }
}

/// Convert decoded values to non-negative integer indices.
pub(crate) fn to_indices(values: &[f64], field: &str) -> Result<Vec<usize>> {
    values
        .iter()
        .map(|&v| {
            if v < 0.0 || v.fract() != 0.0 || !v.is_finite() || v > usize::MAX as f64 {
                bail!("{field} value {v} is not a non-negative integer");
            }
            Ok(v as usize)
        })
        .collect()
}

/// Number of base64 characters that encode `n` bytes.
const fn b64_chars(n: usize) -> usize {
    n.div_ceil(3) * 4
}

/// Decode the base64 characters that hold the first `n` bytes of `text`.
fn decode_b64_prefix(text: &[u8], n: usize) -> Result<Vec<u8>> {
    let chars = b64_chars(n);
    let src = text
        .get(..chars)
        .ok_or_else(|| anyhow!("base64 payload truncated: need {chars} characters"))?;
    let out = BASE64.decode(src).context("invalid base64 payload")?;
    if out.len() < n {
        bail!("base64 payload decodes to {} bytes, need {n}", out.len());
    }
    Ok(out)
}

fn find_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

#[cfg(test)]
#[path = "tests_xml_data_array.rs"]
mod tests;
