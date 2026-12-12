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
use anyhow::{anyhow, bail, Context, Result};

mod binary_block;
mod sections;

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
        self.decode_as(
            da,
            |t, _| {
                t.parse::<f64>()
                    .with_context(|| format!("invalid ASCII value '{t}'"))
            },
            |ty, bytes, order| Ok(ty.decode(bytes, order)),
        )
    }

    /// Decode topology indices at their declared integer precision.
    pub(crate) fn decode_indices<T>(&self, da: &DataArrayElement<'_>) -> Result<Vec<T>>
    where
        T: TryFrom<i64> + TryFrom<u64>,
    {
        let omitted_type = attr_val(da.tag, "type").is_none();
        self.decode_as(
            da,
            |token, ty| {
                macro_rules! checked {
                    ($t:ty, $wide:ty) => {
                        T::try_from(<$wide>::from(token.parse::<$t>()?))
                            .map_err(|_| anyhow!("cell index out of range: {token}"))
                    };
                }
                match ty {
                    ElementType::I8 => checked!(i8, i64),
                    ElementType::U8 => checked!(u8, u64),
                    ElementType::I16 => checked!(i16, i64),
                    ElementType::U16 => checked!(u16, u64),
                    ElementType::I32 => checked!(i32, i64),
                    ElementType::U32 => checked!(u32, u64),
                    ElementType::I64 => checked!(i64, i64),
                    ElementType::U64 => checked!(u64, u64),
                    // Historical ASCII writers omitted type.
                    ElementType::F32 if omitted_type => checked!(u64, u64),
                    _ => bail!("cell index array requires integer type"),
                }
            },
            |ty, bytes, order| {
                macro_rules! convert {
                    ($t:ty, $wide:ty) => {
                        bytes
                            .chunks_exact(std::mem::size_of::<$t>())
                            .map(|c| {
                                let a = c.try_into().expect("validated element width");
                                let v = match order {
                                    ByteOrder::Little => <$t>::from_le_bytes(a),
                                    ByteOrder::Big => <$t>::from_be_bytes(a),
                                };
                                T::try_from(<$wide>::from(v))
                                    .map_err(|_| anyhow!("cell index out of range: {v}"))
                            })
                            .collect()
                    };
                }
                match ty {
                    ElementType::I8 => convert!(i8, i64),
                    ElementType::U8 => convert!(u8, u64),
                    ElementType::I16 => convert!(i16, i64),
                    ElementType::U16 => convert!(u16, u64),
                    ElementType::I32 => convert!(i32, i64),
                    ElementType::U32 => convert!(u32, u64),
                    ElementType::I64 => convert!(i64, i64),
                    ElementType::U64 => convert!(u64, u64),
                    _ => bail!("binary cell index array requires integer type"),
                }
            },
        )
        .with_context(|| format!("DataArray {:?}", da.name()))
    }

    /// Decode one `<DataArray>` through a per-type `ascii` token parser or
    /// `binary` element converter. Only this dispatch is generic; reading the
    /// payload lives in [`Self::payload`], compiled once for every `T`.
    fn decode_as<T>(
        &self,
        da: &DataArrayElement<'_>,
        ascii: impl Fn(&str, ElementType) -> Result<T>,
        binary: impl Fn(ElementType, &[u8], ByteOrder) -> Result<Vec<T>>,
    ) -> Result<Vec<T>> {
        match self.payload(da)? {
            (ty, Payload::Ascii(text)) => text.split_whitespace().map(|t| ascii(t, ty)).collect(),
            (ty, Payload::Bytes(bytes)) => binary(ty, &bytes, self.byte_order),
        }
    }

    /// Read a `<DataArray>`'s element type and payload: inline ASCII text, or
    /// decoded bytes from inline base64 or `<AppendedData>`, checked to hold a
    /// whole number of elements.
    fn payload<'d>(&self, da: &DataArrayElement<'d>) -> Result<(ElementType, Payload<'d>)> {
        let ty = match attr_val(da.tag, "type") {
            Some(t) => ElementType::parse(&t)?,
            // Pre-0.1 writers omitted `type`; Float32 is the historical default.
            None => ElementType::F32,
        };
        let format = attr_val(da.tag, "format").unwrap_or_else(|| "ascii".to_string());
        let bytes = match format.as_str() {
            "ascii" => return Ok((ty, Payload::Ascii(inline_payload(da.content)?))),
            "binary" => {
                let text: Vec<u8> = inline_payload(da.content)?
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
        Ok((ty, Payload::Bytes(bytes)))
    }
}

/// A `<DataArray>` payload before per-type decoding.
enum Payload<'d> {
    /// Whitespace-separated ASCII values.
    Ascii(&'d str),
    /// Raw element bytes in the file's byte order.
    Bytes(Vec<u8>),
}

/// Return inline numeric/base64 text, validating any trailing VTK information
/// keys separately. VTK writers place metadata such as L2_NORM_RANGE after
/// the payload; those numbers are not array elements.
fn inline_payload(content: &str) -> Result<&str> {
    use quick_xml::{events::Event, Reader};

    let Some(start) = content.find('<') else {
        return Ok(content);
    };
    let (payload, metadata) = content.split_at(start);
    let mut reader = Reader::from_str(metadata);
    loop {
        match reader.read_event().context("DataArray metadata XML")? {
            Event::Start(key) if key.name().as_ref() == b"InformationKey" => {
                reader
                    .read_to_end(key.name())
                    .context("unterminated DataArray InformationKey")?;
            }
            Event::Empty(key) if key.name().as_ref() == b"InformationKey" => {}
            Event::Text(text) if text.as_ref().iter().all(u8::is_ascii_whitespace) => {}
            Event::Comment(_) => {}
            Event::Eof => return Ok(payload),
            _ => bail!("unexpected content after inline DataArray payload"),
        }
    }
}

fn find_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

#[cfg(test)]
#[path = "tests_xml_data_array.rs"]
mod tests;
