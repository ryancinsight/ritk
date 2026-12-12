//! PLY reader → VtkPolyData.
//!
//! Parses the PLY 1.0 header to determine format and element schemas, then
//! reads vertex and face data in ASCII or binary little-endian encoding.
//!
//! # Supported header subset
//! - `format ascii 1.0` and `format binary_little_endian 1.0`
//!   (big-endian returns `Err`)
//! - Any elements and properties (scalar or list) in any order. The body is
//!   walked element by element in header order; vertex `x y z` (and optional
//!   `nx ny nz`) and the face `vertex_indices`/`vertex_index` list are kept,
//!   and every other property or element (colours, texture coordinates,
//!   `edge`, `material`, …) is consumed by its declared size and skipped.
//! - Property types: `char` `uchar` `short` `ushort` `int` `uint` `float` `double`
//!   and their sized aliases (`int8` … `float64`).
//! - `comment` and `obj_info` lines: skipped.

use super::types::{PlyElement, PlyFormat, PlyHeader, PlyPropKind, PlyProperty, PlyType};
use crate::domain::vtk_data_object::{AttributeArray, CellArray, VtkPolyData};
use anyhow::{bail, Context, Result};
use consus_io::bounded_capacity;
use std::path::Path;

// ── Public interface ──────────────────────────────────────────────────────────

/// Read a PLY file (ASCII or binary little-endian) → [`VtkPolyData`].
pub fn read_ply_mesh(path: impl AsRef<Path>) -> Result<VtkPolyData> {
    let path = path.as_ref();
    let bytes =
        std::fs::read(path).with_context(|| format!("reading PLY file {}", path.display()))?;
    parse_ply(&bytes)
}

/// Parse PLY from a byte slice.  Exposed for in-memory testing.
pub(crate) fn parse_ply(bytes: &[u8]) -> Result<VtkPolyData> {
    let data_off = find_data_offset(bytes).context("PLY file missing 'end_header'")?;
    let header_text =
        std::str::from_utf8(&bytes[..data_off]).context("PLY header is not valid UTF-8")?;
    let hdr = parse_header(header_text)?;

    match hdr.format {
        PlyFormat::Ascii => parse_ascii_body(
            std::str::from_utf8(&bytes[data_off..]).context("PLY ASCII body is not UTF-8")?,
            &hdr,
        ),
        PlyFormat::BinaryLe => parse_binary_le_body(&bytes[data_off..], &hdr),
        PlyFormat::BinaryBe => bail!("big-endian PLY not supported for read"),
    }
}

// ── Header parser ─────────────────────────────────────────────────────────────

fn find_data_offset(bytes: &[u8]) -> Option<usize> {
    const MARKER: &[u8] = b"end_header";
    bytes
        .windows(MARKER.len())
        .position(|w| w == MARKER)
        .map(|pos| {
            let after = pos + MARKER.len();
            if after < bytes.len()
                && bytes[after] == b'\r'
                && after + 1 < bytes.len()
                && bytes[after + 1] == b'\n'
            {
                after + 2
            } else if after < bytes.len() && bytes[after] == b'\n' {
                after + 1
            } else {
                after
            }
        })
}

fn parse_header(text: &str) -> Result<PlyHeader> {
    let mut lines = text.lines();
    let first = lines.next().context("PLY file is empty")?.trim();
    if first != "ply" {
        bail!("not a PLY file (first line: '{}')", first);
    }

    let mut format = PlyFormat::Ascii;
    let mut elements: Vec<PlyElement> = Vec::new();

    for line in lines {
        let line = line.trim();
        if line.is_empty() || line.starts_with("comment") || line.starts_with("obj_info") {
            continue;
        }
        let toks: Vec<&str> = line.split_whitespace().collect();
        match toks[0] {
            "format" if toks.len() >= 2 => {
                format = match toks[1] {
                    "ascii" => PlyFormat::Ascii,
                    "binary_little_endian" => PlyFormat::BinaryLe,
                    "binary_big_endian" => PlyFormat::BinaryBe,
                    other => bail!("unknown PLY format '{}'", other),
                };
            }
            "element" if toks.len() >= 3 => {
                let count: usize = toks[2]
                    .parse()
                    .with_context(|| format!("bad element count '{}'", toks[2]))?;
                elements.push(PlyElement {
                    name: toks[1].to_string(),
                    count,
                    props: Vec::new(),
                });
            }
            "property" => {
                let element = elements
                    .last_mut()
                    .with_context(|| format!("PLY property before any element: '{line}'"))?;
                let prop = if toks.get(1) == Some(&"list") {
                    if toks.len() < 5 {
                        bail!("malformed PLY list property: '{line}'");
                    }
                    let count = PlyType::from_str(toks[2])?;
                    if !count.is_integer() {
                        bail!("PLY list count type must be an integer: '{line}'");
                    }
                    PlyProperty {
                        name: toks[4].to_string(),
                        kind: PlyPropKind::List {
                            count,
                            item: PlyType::from_str(toks[3])?,
                        },
                    }
                } else {
                    if toks.len() < 3 {
                        bail!("malformed PLY property: '{line}'");
                    }
                    PlyProperty {
                        name: toks[2].to_string(),
                        kind: PlyPropKind::Scalar(PlyType::from_str(toks[1])?),
                    }
                };
                element.props.push(prop);
            }
            "end_header" => break,
            _ => {}
        }
    }

    let missing_xyz = |e: &&PlyElement| {
        e.name == "vertex" && e.count > 0 && ["x", "y", "z"].iter().any(|n| e.scalar(n).is_none())
    };
    if elements.iter().any(|e| missing_xyz(&e)) {
        bail!("PLY vertex element is missing x, y, or z property");
    }
    if elements
        .iter()
        .any(|e| e.name == "face" && e.count > 0 && face_index_prop(e).is_none())
    {
        bail!("PLY face element has no 'vertex_indices' (or 'vertex_index') list property");
    }

    Ok(PlyHeader { format, elements })
}

/// Index of the face connectivity list (`vertex_indices`, or `vertex_index`
/// as written by some exporters).
fn face_index_prop(face: &PlyElement) -> Option<usize> {
    face.props.iter().position(|p| {
        matches!(p.kind, PlyPropKind::List { .. })
            && (p.name == "vertex_indices" || p.name == "vertex_index")
    })
}

// ── Body walker ───────────────────────────────────────────────────────────────

/// A source of property values: ASCII tokens or little-endian bytes.
trait ValueSource {
    /// Read one scalar of type `ty`; `None` at end of data.
    fn next(&mut self, ty: PlyType) -> Result<Option<f64>>;
}

struct AsciiSource<'a> {
    tokens: std::str::SplitWhitespace<'a>,
}

impl ValueSource for AsciiSource<'_> {
    fn next(&mut self, ty: PlyType) -> Result<Option<f64>> {
        self.tokens.next().map(|t| ty.parse_ascii(t)).transpose()
    }
}

struct BinaryLeSource<'a> {
    body: &'a [u8],
    off: usize,
}

impl ValueSource for BinaryLeSource<'_> {
    fn next(&mut self, ty: PlyType) -> Result<Option<f64>> {
        let size = ty.byte_size();
        if self.off + size > self.body.len() {
            return Ok(None);
        }
        let v = ty.read_le(self.body, self.off);
        self.off += size;
        Ok(Some(v))
    }
}

fn to_u32_index(v: f64, what: &str) -> Result<u32> {
    if v < 0.0 || v.fract() != 0.0 || v > f64::from(u32::MAX) {
        bail!("{what} value {v} is not a valid vertex index");
    }
    Ok(v as u32)
}

/// Walk every element in header order, keeping vertex `x/y/z(/nx/ny/nz)` and
/// face `vertex_indices`, and consuming every other property by its declared
/// type so the cursor never desynchronises.
fn walk_body(src: &mut dyn ValueSource, hdr: &PlyHeader) -> Result<VtkPolyData> {
    let mut points: Vec<[f32; 3]> = Vec::new();
    let mut normals: Option<Vec<[f32; 3]>> = None;
    let mut polygons = CellArray::new();
    let mut ids: Vec<u32> = Vec::new();

    for element in &hdr.elements {
        let is_vertex = element.name == "vertex";
        let is_face = element.name == "face";
        let (xyz, nxyz) = if is_vertex {
            let idx = |n| element.scalar(n);
            let xyz = [idx("x"), idx("y"), idx("z")];
            let nxyz = [idx("nx"), idx("ny"), idx("nz")];
            (
                xyz.iter().all(Option::is_some).then_some(xyz),
                nxyz.iter().all(Option::is_some).then_some(nxyz),
            )
        } else {
            (None, None)
        };
        let face_list = if is_face {
            face_index_prop(element)
        } else {
            None
        };
        if is_vertex {
            points.reserve(bounded_capacity(
                element.count,
                std::mem::size_of::<[f32; 3]>(),
            ));
            if nxyz.is_some() {
                normals = Some(Vec::with_capacity(bounded_capacity(
                    element.count,
                    std::mem::size_of::<[f32; 3]>(),
                )));
            }
        } else if is_face {
            polygons.reserve(
                bounded_capacity(element.count, std::mem::size_of::<usize>()),
                bounded_capacity(element.count, 3 * std::mem::size_of::<u32>()),
            );
        }

        let mut values = vec![0.0f64; element.props.len()];
        for instance in 0..element.count {
            let truncated = || {
                if is_vertex {
                    format!("truncated vertex data at vertex {instance}")
                } else if is_face {
                    format!("truncated face data at face {instance}")
                } else {
                    format!(
                        "truncated '{}' element data at item {instance}",
                        element.name
                    )
                }
            };
            for (pi, prop) in element.props.iter().enumerate() {
                match prop.kind {
                    PlyPropKind::Scalar(ty) => {
                        values[pi] = src.next(ty)?.with_context(truncated)?;
                    }
                    PlyPropKind::List { count, item } => {
                        let n = src.next(count)?.with_context(truncated)?;
                        if n < 0.0 || n.fract() != 0.0 {
                            bail!("{}: bad list length {n}", truncated());
                        }
                        let n = n as usize;
                        if Some(pi) == face_list {
                            ids.clear();
                            for _ in 0..n {
                                let v = src.next(item)?.with_context(|| {
                                    format!("binary PLY face {instance} index data truncated (need {n} indices)")
                                })?;
                                ids.push(to_u32_index(v, "vertex_indices")?);
                            }
                            polygons.push(&ids);
                        } else {
                            for _ in 0..n {
                                src.next(item)?.with_context(truncated)?;
                            }
                        }
                    }
                }
            }
            if let Some([x, y, z]) = xyz {
                let g = |i: Option<usize>| values[i.expect("checked above")] as f32;
                points.push([g(x), g(y), g(z)]);
                if let (Some([nx, ny, nz]), Some(ns)) = (nxyz, normals.as_mut()) {
                    ns.push([g(nx), g(ny), g(nz)]);
                }
            }
        }
    }

    build_ply_poly(points, polygons, normals)
}

fn parse_ascii_body(text: &str, hdr: &PlyHeader) -> Result<VtkPolyData> {
    walk_body(
        &mut AsciiSource {
            tokens: text.split_whitespace(),
        },
        hdr,
    )
}

fn parse_binary_le_body(body: &[u8], hdr: &PlyHeader) -> Result<VtkPolyData> {
    walk_body(&mut BinaryLeSource { body, off: 0 }, hdr)
}

// ── Shared builder ────────────────────────────────────────────────────────────

fn build_ply_poly(
    points: Vec<[f32; 3]>,
    polygons: CellArray,
    normals: Option<Vec<[f32; 3]>>,
) -> Result<VtkPolyData> {
    let mut poly = VtkPolyData {
        points,
        polygons,
        ..Default::default()
    };
    if let Some(values) = normals {
        poly.point_data
            .insert("Normals".to_string(), AttributeArray::Normals { values });
    }
    poly.validate().map_err(|e| anyhow::anyhow!("PLY: {e}"))?;
    Ok(poly)
}
