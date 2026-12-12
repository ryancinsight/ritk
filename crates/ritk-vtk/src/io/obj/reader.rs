//! OBJ ASCII reader → VtkPolyData.
//!
//! # Specification
//! - `v x y z`  → `points`
//! - `vn nx ny nz` → accumulated normal list; per-face normal index references
//!   are mapped to point positions (last-seen reference wins per vertex).
//! - `f v1 v2 v3 …` (variants: `v`, `v/t`, `v/t/n`, `v//n`) → `polygons`
//!   (OBJ indices are 1-based; stored as 0-based `u32`).
//! - `l v1 v2 …` (variants: `v`, `v/t`) → `lines`.
//! - Negative indices are relative: `-1` is the most recently defined `v`
//!   (or `vt`/`vn`) record, per the Wavefront OBJ specification.
//! - A vertex or normal index that does not resolve to a record defined so
//!   far is an error, so no dangling index reaches downstream filters.
//! - `vt`, `o`, `g`, `usemtl`, `mtllib`, `s`: skipped (`vt` is counted so
//!   relative texture indices resolve).
//! - `#` comment lines: skipped.
//! - Unknown directives: skipped (forward-compatible).
//! - Returns `Err` on malformed `v`, `vn`, `f` or `l` values.

use crate::domain::vtk_data_object::{AttributeArray, VtkPolyData};
use anyhow::{bail, Context, Result};
use std::io::{BufRead, BufReader};
use std::path::Path;

/// Read an OBJ file from `path` and return a [`VtkPolyData`].
pub fn read_obj_mesh(path: impl AsRef<Path>) -> Result<VtkPolyData> {
    let path = path.as_ref();
    let file = std::fs::File::open(path)
        .with_context(|| format!("opening OBJ file {}", path.display()))?;
    parse_obj(BufReader::new(file))
}

/// Parse OBJ from any [`BufRead`] source.  Exposed for in-memory testing.
pub(crate) fn parse_obj(reader: impl BufRead) -> Result<VtkPolyData> {
    let mut points: Vec<[f32; 3]> = Vec::new();
    let mut normals_raw: Vec<[f32; 3]> = Vec::new();
    let mut polygons = gaia::domain::topology::PackedRowsBuilder::try_with_capacity(0, 0)?;
    // Slot per point: normal assigned via the last face that references it.
    let mut point_normals: Vec<Option<[f32; 3]>> = Vec::new();
    let mut has_face_normals = false;
    let mut lines = gaia::domain::topology::PackedRowsBuilder::try_with_capacity(0, 0)?;
    let mut n_texcoords = 0usize;

    for (line_idx, line) in reader.lines().enumerate() {
        let line = line.with_context(|| format!("I/O error on line {}", line_idx + 1))?;
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }

        // Split directive from the rest of the line on the first whitespace run.
        let mut iter = line.splitn(2, |c: char| c.is_ascii_whitespace());
        let directive = iter.next().unwrap_or("");
        let rest = iter.next().unwrap_or("").trim();

        match directive {
            "v" => {
                let p = parse_vec3(rest).with_context(|| {
                    format!("line {}: malformed vertex '{}'", line_idx + 1, rest)
                })?;
                points.push(p);
                point_normals.push(None);
            }
            "vn" => {
                let n = parse_vec3(rest).with_context(|| {
                    format!("line {}: malformed normal '{}'", line_idx + 1, rest)
                })?;
                normals_raw.push(n);
            }
            "f" => {
                let counts = RecordCounts {
                    vertices: points.len(),
                    texcoords: n_texcoords,
                    normals: normals_raw.len(),
                };
                let face = parse_element_line(rest, line_idx + 1, counts, 3, "face")?;
                polygons.try_push_results(face.map(|item| {
                    let (vi, _, ni_opt) = item?;
                    if let Some(ni) = ni_opt {
                        point_normals[vi as usize] = Some(normals_raw[ni as usize]);
                        has_face_normals = true;
                    }
                    Ok::<u32, anyhow::Error>(vi)
                }))?;
            }
            "l" => {
                let counts = RecordCounts {
                    vertices: points.len(),
                    texcoords: n_texcoords,
                    normals: normals_raw.len(),
                };
                let line = parse_element_line(rest, line_idx + 1, counts, 2, "line")?;
                lines.try_push_results(line.map(|item| item.map(|(vi, _, _)| vi)))?;
            }
            "vt" => n_texcoords += 1,
            // Recognised but unsupported directives – skip silently.
            "o" | "g" | "usemtl" | "mtllib" | "s" => {}
            _ => {} // Unknown directives ignored for forward compatibility.
        }
    }

    let mut poly = VtkPolyData {
        points,
        lines: lines.finish(),
        polygons: polygons.finish(),
        ..Default::default()
    };

    if has_face_normals {
        let normals: Vec<[f32; 3]> = point_normals
            .into_iter()
            .map(|n| n.unwrap_or([0.0, 0.0, 0.0]))
            .collect();
        poly.point_data.insert(
            "Normals".to_string(),
            AttributeArray::Normals { values: normals },
        );
    }

    Ok(poly)
}

// ── Parsing helpers ───────────────────────────────────────────────────────────

fn parse_vec3(s: &str) -> Result<[f32; 3]> {
    let mut parts = s.split_whitespace();
    let x: f32 = parts
        .next()
        .context("missing x coordinate")?
        .parse()
        .context("x")?;
    let y: f32 = parts
        .next()
        .context("missing y coordinate")?
        .parse()
        .context("y")?;
    let z: f32 = parts
        .next()
        .context("missing z coordinate")?
        .parse()
        .context("z")?;
    Ok([x, y, z])
}

type ObjFaceVertex = (u32, Option<u32>, Option<u32>);

/// Number of `v`, `vt` and `vn` records defined before the current line,
/// against which relative (negative) indices resolve.
#[derive(Debug, Clone, Copy)]
struct RecordCounts {
    vertices: usize,
    texcoords: usize,
    normals: usize,
}

/// Parse the vertex references of an `f` or `l` line.
///
/// Streams validated zero-based vertex, texture and normal references.
fn parse_element_line<'a>(
    s: &'a str,
    line_no: usize,
    counts: RecordCounts,
    min_vertices: usize,
    kind: &str,
) -> Result<impl Iterator<Item = Result<ObjFaceVertex>> + use<'a>> {
    let tokens = s.split_whitespace();
    if tokens.clone().count() < min_vertices {
        bail!(
            "line {}: {} has fewer than {} vertices",
            line_no,
            kind,
            min_vertices
        );
    }
    Ok(tokens.map(move |tok| parse_face_vertex(tok, line_no, counts)))
}

fn parse_face_vertex(
    token: &str,
    line_no: usize,
    counts: RecordCounts,
) -> Result<(u32, Option<u32>, Option<u32>)> {
    let mut parts = token.split('/');
    let vi = parse_obj_index(
        parts.next().context("missing vertex index")?,
        line_no,
        "vertex",
        counts.vertices,
        true,
    )?;
    let ti = parts
        .next()
        .filter(|s| !s.is_empty())
        .map(|s| parse_obj_index(s, line_no, "texcoord", counts.texcoords, false))
        .transpose()?;
    let ni = parts
        .next()
        .filter(|s| !s.is_empty())
        .map(|s| parse_obj_index(s, line_no, "normal", counts.normals, true))
        .transpose()?;
    Ok((vi, ti, ni))
}

/// Resolve an OBJ index to a 0-based `u32`.
///
/// Positive indices are 1-based; negative indices count back from the most
/// recent record (`-1` is the last of the `defined` records so far); `0` is
/// invalid. With `check_range`, the resolved index must name a record that
/// has already been defined.
fn parse_obj_index(
    s: &str,
    line_no: usize,
    kind: &str,
    defined: usize,
    check_range: bool,
) -> Result<u32> {
    let idx: i64 = s
        .parse()
        .with_context(|| format!("line {}: invalid {} index '{}'", line_no, kind, s))?;
    if idx == 0 {
        bail!(
            "line {}: {} index 0 is invalid (OBJ indices are 1-based, or negative for relative)",
            line_no,
            kind
        );
    }
    let resolved = if idx > 0 {
        idx - 1
    } else {
        i64::try_from(defined).unwrap_or(i64::MAX) + idx
    };
    let in_range = resolved >= 0 && usize::try_from(resolved).is_ok_and(|r| r < defined);
    if check_range && !in_range {
        bail!(
            "line {}: {} index {} is out of range ({} defined so far)",
            line_no,
            kind,
            idx,
            defined
        );
    }
    u32::try_from(resolved.max(0))
        .with_context(|| format!("line {}: {} index {} exceeds u32", line_no, kind, idx))
}
