//! FreeSurfer surface annotations (`lh.aparc.annot`).
//!
//! An annotation assigns each vertex of a surface to a structure of an
//! embedded colour table. It stores the assignment by *colour*: each vertex
//! carries the packed RGB value of its structure, and the structure is found by
//! matching that value against the table.
//!
//! # Format
//!
//! Big-endian `i32` throughout, per FreeSurfer's `matlab/read_annotation.m`
//! (<https://github.com/freesurfer/freesurfer/blob/dev/matlab/read_annotation.m>)
//! and nibabel's `freesurfer/io.py` `read_annot`/`write_annot`
//! (<https://github.com/nipy/nibabel/blob/master/nibabel/freesurfer/io.py>):
//!
//! ```text
//! vertex count      n
//! n × (vertex, value)   value = red + green·2⁸ + blue·2¹⁶, 0 = unlabelled
//! colour-table tag  1
//! colour table, one of:
//!   old format:  entry count (> 0), path length, path,
//!                entry count × (name length, name, r, g, b, t)   index = position
//!   version 2:   -2, max index, path length, path, entry count,
//!                entry count × (index, name length, name, r, g, b, t)
//! ```
//!
//! Names and the path carry their terminating NUL inside the stated length.
//! [`SurfaceAnnotation::write`] emits version 2, as `write_annot` does.
//!
//! # Labels
//!
//! A vertex's label is its structure's colour-table index. An unlabelled vertex
//! (value `0`) reads as [`crate::BACKGROUND`], which coincides with index `0` —
//! FreeSurfer's own tables reserve that index for `unknown`, so the collision is
//! the convention rather than a loss. Two table entries with the same colour
//! make the file ambiguous and are rejected. A vertex value no entry has reads
//! as [`crate::BACKGROUND`] too, as FreeSurfer's `CTABfindAnnotation` returns
//! `-1` ("unlabelled") for it; [`SurfaceAnnotation::read_strict`] rejects it
//! instead.

use std::collections::{HashMap, HashSet};
use std::io::{Read, Write};

use ritk_annotation::{LabelTable, RgbaBytes};

use super::big_endian::{bounded_count, read_count, reserve_for, write_count};
use super::lut::{color_from_stored, stored_components};
use super::surface::MAX_ELEMENTS;
use super::{FreeSurferError, FreeSurferFormat};
use crate::BACKGROUND;
use consus_core::{read_from, write_to, ByteOrder};

const FORMAT: FreeSurferFormat = FreeSurferFormat::Annotation;

/// Largest colour-table index accepted.
///
/// FreeSurfer's full `FreeSurferColorLUT.txt` tops out near 15,000; a million
/// is far past any real table and short of what a corrupt field would demand.
const MAX_TABLE_INDEX: usize = 1_000_000;

/// Longest name or path string accepted, in bytes (`PATH_MAX` on Linux).
const MAX_STRING: usize = 4096;

/// The `-2` that opens a version 2 colour table.
const CTAB_VERSION_2: i32 = -2;

/// Per-vertex structure labels with the colour table that names them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SurfaceAnnotation {
    vertex_labels: Box<[u32]>,
    color_table: LabelTable,
}

impl SurfaceAnnotation {
    /// An annotation from per-vertex labels and the table naming them.
    ///
    /// # Errors
    ///
    /// [`FreeSurferError::Malformed`] when a vertex carries a label other than
    /// [`BACKGROUND`] that the table lacks, or two entries share a colour.
    pub fn new(
        vertex_labels: Box<[u32]>,
        color_table: LabelTable,
    ) -> Result<Self, FreeSurferError> {
        unique_colors(&color_table)?;
        let known: HashSet<u32> = color_table
            .entries()
            .iter()
            .map(|entry| u32::from(entry.id))
            .collect();
        if let Some((vertex, label)) = vertex_labels
            .iter()
            .enumerate()
            .find(|(_, label)| **label != BACKGROUND && !known.contains(*label))
        {
            return Err(FreeSurferError::malformed(
                FORMAT,
                "vertex",
                vertex,
                format!("label {label} is not in the colour table"),
            ));
        }
        Ok(Self {
            vertex_labels,
            color_table,
        })
    }

    /// Read an annotation file.
    ///
    /// A vertex whose value matches no colour-table entry reads as
    /// [`BACKGROUND`] (unlabelled), as FreeSurfer's `MRISreadAnnotation` and
    /// nibabel's `read_annot` load such files; merged or edited annotations
    /// and reduced colour tables produce them. Use [`Self::read_strict`] to
    /// reject them.
    ///
    /// # Errors
    ///
    /// [`FreeSurferError::InvalidCount`] for a count outside what a real file
    /// holds; [`FreeSurferError::Unsupported`] for a missing colour table or a
    /// table version other than 2; [`FreeSurferError::Malformed`] for a vertex
    /// index outside the surface, a colour component outside `0..=255`, a name
    /// that is not UTF-8, or duplicate entries; [`FreeSurferError::Io`] for a
    /// file shorter than its counts promise.
    pub fn read(reader: impl Read) -> Result<Self, FreeSurferError> {
        Self::read_with(reader, false)
    }

    /// Read an annotation file, rejecting a vertex value that matches no
    /// colour-table entry.
    ///
    /// # Errors
    ///
    /// Everything [`Self::read`] reports, plus [`FreeSurferError::Malformed`]
    /// for a vertex value no entry has.
    pub fn read_strict(reader: impl Read) -> Result<Self, FreeSurferError> {
        Self::read_with(reader, true)
    }

    fn read_with(mut reader: impl Read, strict: bool) -> Result<Self, FreeSurferError> {
        let vertex_count = read_count(&mut reader, FORMAT, "vertex count", MAX_ELEMENTS)?;
        let mut pairs = Vec::with_capacity(reserve_for(vertex_count));
        for _ in 0..vertex_count {
            pairs.push((
                read_from::<i32, _>(&mut reader, ByteOrder::BigEndian)?,
                read_from::<i32, _>(&mut reader, ByteOrder::BigEndian)?,
            ));
        }

        let tag = read_from::<i32, _>(&mut reader, ByteOrder::BigEndian)?;
        if tag != 1 {
            return Err(FreeSurferError::Unsupported {
                format: FORMAT,
                field: "colour-table tag",
                got: i64::from(tag),
            });
        }
        let color_table = read_color_table(&mut reader)?;
        let by_value = unique_colors(&color_table)?;

        let mut vertex_labels = vec![BACKGROUND; vertex_count].into_boxed_slice();
        for (position, (vertex, value)) in pairs.into_iter().enumerate() {
            let slot = usize::try_from(vertex)
                .ok()
                .and_then(|vertex| vertex_labels.get_mut(vertex))
                .ok_or_else(|| {
                    FreeSurferError::malformed(
                        FORMAT,
                        "vertex record",
                        position,
                        format!("vertex {vertex} outside 0..{vertex_count}"),
                    )
                })?;
            if value == 0 {
                *slot = BACKGROUND;
                continue;
            }
            let label = u32::try_from(value)
                .ok()
                .and_then(|value| by_value.get(&value).copied());
            *slot = match label {
                Some(label) => label,
                None if !strict => BACKGROUND,
                None => {
                    return Err(FreeSurferError::malformed(
                        FORMAT,
                        "vertex record",
                        position,
                        format!("value {value:#08x} matches no colour-table entry"),
                    ))
                }
            };
        }
        Ok(Self {
            vertex_labels,
            color_table,
        })
    }

    /// Write the annotation with a version 2 colour table.
    ///
    /// # Errors
    ///
    /// [`FreeSurferError::Io`] on write failure;
    /// [`FreeSurferError::InvalidCount`] when a count exceeds the `i32` fields.
    pub fn write(&self, mut writer: impl Write) -> Result<(), FreeSurferError> {
        let writer = &mut writer;
        let entries = self.color_table.entries();
        let value_of: HashMap<u32, u32> = entries
            .iter()
            .map(|entry| (u32::from(entry.id), annotation_value(entry.color)))
            .collect();
        write_count(writer, FORMAT, "vertex count", self.vertex_labels.len())?;
        for (vertex, label) in self.vertex_labels.iter().enumerate() {
            write_count(writer, FORMAT, "vertex", vertex)?;
            let value = match value_of.get(label) {
                Some(value) if *label != BACKGROUND => *value,
                _ => 0,
            };
            write_count(writer, FORMAT, "annotation value", value as usize)?;
        }
        write_to(writer, 1_i32, ByteOrder::BigEndian)?;
        write_to(writer, CTAB_VERSION_2, ByteOrder::BigEndian)?;
        let max_index = entries
            .iter()
            .map(|entry| u32::from(entry.id) as usize + 1)
            .max()
            .unwrap_or(0);
        write_count(writer, FORMAT, "max index", max_index)?;
        write_string(writer, "NOFILE")?;
        write_count(writer, FORMAT, "entry count", entries.len())?;
        for entry in entries {
            write_count(writer, FORMAT, "entry index", u32::from(entry.id) as usize)?;
            write_string(writer, &entry.name)?;
            for component in stored_components(entry.color) {
                write_to(writer, i32::from(component), ByteOrder::BigEndian)?;
            }
        }
        Ok(())
    }

    /// Per-vertex labels: colour-table indices, [`BACKGROUND`] where unlabelled.
    #[must_use]
    pub fn vertex_labels(&self) -> &[u32] {
        &self.vertex_labels
    }

    /// The embedded colour table, keyed by structure index.
    #[must_use]
    pub const fn color_table(&self) -> &LabelTable {
        &self.color_table
    }

    /// Number of vertices.
    #[must_use]
    pub fn vertex_count(&self) -> usize {
        self.vertex_labels.len()
    }
}

/// The value identifying a colour in an `.annot` file:
/// `red + green·2⁸ + blue·2¹⁶` (`read_annotation.m`, colour table column 5).
const fn annotation_value(color: RgbaBytes) -> u32 {
    let [red, green, blue, _] = color.0;
    red as u32 | (green as u32) << 8 | (blue as u32) << 16
}

/// Map annotation value to label, rejecting a colour two entries share.
fn unique_colors(table: &LabelTable) -> Result<HashMap<u32, u32>, FreeSurferError> {
    let mut by_value = HashMap::with_capacity(table.len());
    for entry in table.entries() {
        let label = u32::from(entry.id);
        if let Some(previous) = by_value.insert(annotation_value(entry.color), label) {
            return Err(FreeSurferError::malformed(
                FORMAT,
                "colour-table entry",
                label as usize,
                format!("shares its colour with entry {previous}"),
            ));
        }
    }
    Ok(by_value)
}

/// Read the colour table in either the old or the version 2 layout.
fn read_color_table(reader: &mut impl Read) -> Result<LabelTable, FreeSurferError> {
    let first = read_from::<i32, _>(reader, ByteOrder::BigEndian)?;
    let mut table = LabelTable::new();
    if first > 0 {
        let count = bounded_count(first, FORMAT, "entry count", MAX_TABLE_INDEX)?;
        read_string(reader, 0)?;
        for index in 0..count {
            add_entry(&mut table, reader, index)?;
        }
    } else if first == CTAB_VERSION_2 {
        let max_index = read_count(reader, FORMAT, "max index", MAX_TABLE_INDEX)?;
        read_string(reader, 0)?;
        let count = read_count(reader, FORMAT, "entry count", max_index)?;
        for position in 0..count {
            let index = read_from::<i32, _>(reader, ByteOrder::BigEndian)?;
            let index = usize::try_from(index)
                .ok()
                .filter(|index| *index < max_index)
                .ok_or_else(|| {
                    FreeSurferError::malformed(
                        FORMAT,
                        "colour-table entry",
                        position,
                        format!("index {index} outside 0..{max_index}"),
                    )
                })?;
            add_entry(&mut table, reader, index)?;
        }
    } else {
        return Err(FreeSurferError::Unsupported {
            format: FORMAT,
            field: "colour-table version",
            got: -i64::from(first),
        });
    }
    Ok(table)
}

/// Read one entry's name and colour into `table`; `index` is its structure
/// index.
fn add_entry(
    table: &mut LabelTable,
    reader: &mut impl Read,
    index: usize,
) -> Result<(), FreeSurferError> {
    let name = read_string(reader, index)?;
    let mut components = [0_u8; 4];
    for slot in &mut components {
        let value = read_from::<i32, _>(reader, ByteOrder::BigEndian)?;
        *slot = u8::try_from(value).map_err(|_| {
            FreeSurferError::malformed(
                FORMAT,
                "colour-table entry",
                index,
                format!("colour component {value} outside 0..=255"),
            )
        })?;
    }
    let label = u32::try_from(index).map_err(|_| {
        FreeSurferError::malformed(FORMAT, "colour-table entry", index, "index exceeds u32")
    })?;
    table
        .add_label(label, name, color_from_stored(components))
        .map_err(|error| {
            FreeSurferError::malformed(FORMAT, "colour-table entry", index, error.to_string())
        })
}

/// Read a length-prefixed string whose length counts its trailing NUL.
fn read_string(reader: &mut impl Read, index: usize) -> Result<String, FreeSurferError> {
    let length = read_count(reader, FORMAT, "string length", MAX_STRING)?;
    let mut bytes = vec![0_u8; length];
    reader.read_exact(&mut bytes)?;
    let text = bytes.strip_suffix(&[0]).unwrap_or(&bytes);
    String::from_utf8(text.to_vec()).map_err(|_| {
        FreeSurferError::malformed(FORMAT, "colour-table entry", index, "name is not UTF-8")
    })
}

/// Write a string with its trailing NUL counted in the length prefix.
fn write_string(writer: &mut impl Write, text: &str) -> Result<(), FreeSurferError> {
    write_count(writer, FORMAT, "string length", text.len() + 1)?;
    writer.write_all(text.as_bytes())?;
    writer.write_all(&[0])?;
    Ok(())
}

#[cfg(test)]
mod tests;
