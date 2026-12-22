//! DICOM Overlay Plane (group 60xx) decode.
//!
//! PS3.3 C.9.2 stores a graphic overlay as its own 1-bit plane. Bits run left
//! to right, top to bottom, least-significant bit first inside each 16-bit
//! Overlay Data word. The viewer samples a displayed pixel by inverting the
//! same flip-then-rotate orientation it applies to the image, then applying
//! the overlay origin.

use std::ops::RangeInclusive;

use ritk_dicom::dataset::{DataElement, Dataset};
use ritk_dicom::DicomTag;
use thiserror::Error;

/// Group numbers of the Overlay Plane Module's repeating groups.
///
/// PS3.5 7.6 and PS3.3 C.9.2: overlays repeat in the sixteen even groups
/// 6000 through 601E. Use [`overlay_groups`] or [`is_overlay_group`]; the
/// odd numbers inside this range are private groups.
pub const OVERLAY_GROUPS: RangeInclusive<u16> = 0x6000..=0x601E;

/// The sixteen even overlay groups, 0x6000 through 0x601E, in order.
pub fn overlay_groups() -> impl Iterator<Item = u16> {
    OVERLAY_GROUPS.step_by(2)
}

/// Whether `group` is one of the sixteen even overlay groups.
#[must_use]
pub fn is_overlay_group(group: u16) -> bool {
    is_repeating_group(&OVERLAY_GROUPS, group)
}

/// Group numbers of the retired Curve Module's repeating groups.
///
/// PS3.5 7.6: curves repeated in the sixteen even groups 5000 through 501E,
/// and PS3.15 Table E.1-1 still removes them (row (50xx,xxxx), action X). Use
/// [`is_curve_group`]; the odd numbers inside this range are private groups.
pub const CURVE_GROUPS: RangeInclusive<u16> = 0x5000..=0x501E;

/// Whether `group` is one of the sixteen even curve groups.
#[must_use]
pub fn is_curve_group(group: u16) -> bool {
    is_repeating_group(&CURVE_GROUPS, group)
}

/// Whether `group` is an even group of the repeating range `groups`.
fn is_repeating_group(groups: &RangeInclusive<u16>, group: u16) -> bool {
    groups.contains(&group) && group.is_multiple_of(2)
}

/// An overlay group that does not describe a separate 1-bit Overlay Data plane.
///
/// In the retired usage of PS3.5 8.1.2 and PS3.3 C.9.2.1.1, an overlay lives
/// in unused bits of each Pixel Data cell: (60xx,0100) Overlay Bits Allocated
/// equal to Bits Allocated, (60xx,0102) Overlay Bit Position naming the bit,
/// and no (60xx,3000). A current plane has Bits Allocated 1 and Bit Position 0.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EmbeddedOverlay {
    /// Even group number, 0x6000 through 0x601E.
    pub group: u16,
    /// Overlay Bit Position (60xx,0102), 0 when absent.
    pub bit_position: u16,
}

/// Every overlay group whose bits may be stored inside Pixel Data.
///
/// A group qualifies when its Overlay Bits Allocated is present and not 1,
/// or its Overlay Bit Position is present and not 0.
#[must_use]
pub fn embedded_overlays(dataset: &Dataset) -> Vec<EmbeddedOverlay> {
    overlay_groups()
        .filter_map(|group| {
            let bits = number(dataset, group, 0x0100);
            let bit_position = number(dataset, group, 0x0102);
            (bits.is_some_and(|bits| bits != 1) || bit_position.is_some_and(|bit| bit != 0)).then(
                || EmbeddedOverlay {
                    group,
                    bit_position: bit_position.unwrap_or(0),
                },
            )
        })
        .collect()
}

/// Why an overlay group cannot become a bit plane.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum OverlayDecodeError {
    /// Overlay Rows or Overlay Columns is missing or zero.
    #[error("overlay group {group:#06x} has no positive rows and columns")]
    Dimensions { group: u16 },
    /// Overlay Origin must be two signed values.
    #[error("overlay group {group:#06x} origin must contain two values")]
    Origin { group: u16 },
    /// Only a separate 1-bit Overlay Data plane is decoded.
    #[error("overlay group {group:#06x} is not a 1-bit overlay plane")]
    BitsAllocated { group: u16 },
    /// Overlay Data does not contain one bit for every overlay pixel.
    #[error("overlay group {group:#06x} data is shorter than its {rows} by {columns} plane")]
    Truncated { group: u16, rows: u16, columns: u16 },
    /// More than one overlay frame is a different object than a single plane.
    #[error("overlay group {group:#06x} contains {frames} frames")]
    MultipleFrames { group: u16, frames: u16 },
}

/// One decoded 60xx overlay plane.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OverlayPlane {
    /// Even group number, 0x6000 through 0x601E.
    pub group: u16,
    rows: u16,
    columns: u16,
    /// 1-based row and column of the overlay's first pixel on the image.
    origin: (i16, i16),
    /// Packed bits, one `u16` word, least-significant bit first.
    words: Vec<u16>,
}

impl OverlayPlane {
    /// Overlay row count.
    #[must_use]
    pub const fn rows(&self) -> u16 {
        self.rows
    }

    /// Overlay column count.
    #[must_use]
    pub const fn columns(&self) -> u16 {
        self.columns
    }

    /// 1-based `(row, column)` of overlay pixel `(0, 0)` on the stored image.
    #[must_use]
    pub const fn origin(&self) -> (i16, i16) {
        self.origin
    }

    /// Bit at overlay `(row, column)`, or `None` outside the plane.
    #[must_use]
    pub fn bit(&self, row: u32, column: u32) -> Option<bool> {
        if row >= u32::from(self.rows) || column >= u32::from(self.columns) {
            return None;
        }
        let index = row * u32::from(self.columns) + column;
        let word = self.words.get((index / 16) as usize).copied()?;
        Some(((word >> (index % 16)) & 1) == 1)
    }

    /// Bit covering one stored image pixel, or `None` when the overlay does not.
    ///
    /// `image_row` and `image_column` are 0-based. The origin is DICOM's
    /// 1-based anchor.
    #[must_use]
    pub fn image_bit(&self, image_row: i32, image_column: i32) -> Option<bool> {
        let row = image_row.checked_sub(i32::from(self.origin.0) - 1)?;
        let column = image_column.checked_sub(i32::from(self.origin.1) - 1)?;
        if row < 0 || column < 0 {
            return None;
        }
        self.bit(u32::try_from(row).ok()?, u32::try_from(column).ok()?)
    }

    /// Bit under a displayed pixel after the image orientation.
    ///
    /// Flips are applied first, then `clockwise_quarter_turns` (0 through 3).
    /// That is the same order as the viewer's image orientation. `image_columns`
    /// and `image_rows` are the stored image size.
    #[must_use]
    pub fn displayed_bit(
        &self,
        image_columns: u32,
        image_rows: u32,
        orientation: ImageOrientation,
        display_column: u32,
        display_row: u32,
    ) -> Option<bool> {
        let (column, row) = stored_pixel(
            image_columns,
            image_rows,
            orientation,
            display_column,
            display_row,
        )?;
        self.image_bit(row, column)
    }
}

/// Flips, then clockwise quarter turns, matching the image view orientation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ImageOrientation {
    /// Left and right are exchanged.
    pub flip_horizontal: bool,
    /// Top and bottom are exchanged.
    pub flip_vertical: bool,
    /// Clockwise quarter turns applied after the flips. Only 0, 1, 2, and 3
    /// are orientations; any other value maps no pixel.
    pub clockwise_quarter_turns: u8,
}

/// Decode every even overlay group from 0x6000 through 0x601E.
///
/// A group with neither rows nor overlay data is not an overlay. A group that
/// starts an overlay and then omits required data is an error.
///
/// # Errors
/// Returns the first malformed overlay group.
pub fn decode_overlay_planes(dataset: &Dataset) -> Result<Vec<OverlayPlane>, OverlayDecodeError> {
    let mut planes = Vec::new();
    for group in overlay_groups() {
        if dataset.get(tag(group, 0x0010)).is_some() || dataset.get(tag(group, 0x3000)).is_some() {
            planes.push(decode_group(dataset, group)?);
        }
    }
    Ok(planes)
}

fn decode_group(dataset: &Dataset, group: u16) -> Result<OverlayPlane, OverlayDecodeError> {
    let frames = number(dataset, group, 0x0015).unwrap_or(1);
    if frames != 1 {
        return Err(OverlayDecodeError::MultipleFrames { group, frames });
    }
    let rows = number(dataset, group, 0x0010).unwrap_or(0);
    let columns = number(dataset, group, 0x0011).unwrap_or(0);
    if rows == 0 || columns == 0 {
        return Err(OverlayDecodeError::Dimensions { group });
    }
    let bits = number(dataset, group, 0x0100).unwrap_or(0);
    let bit_position = number(dataset, group, 0x0102).unwrap_or(0);
    if bits != 1 || bit_position != 0 {
        return Err(OverlayDecodeError::BitsAllocated { group });
    }
    let origin = origin(dataset, group)?;
    let words = words(dataset, group, rows, columns)?;
    Ok(OverlayPlane {
        group,
        rows,
        columns,
        origin,
        words,
    })
}

fn origin(dataset: &Dataset, group: u16) -> Result<(i16, i16), OverlayDecodeError> {
    let Some(element) = dataset.get(tag(group, 0x0050)) else {
        return Ok((1, 1));
    };
    let values = element
        .to_numbers::<i16>()
        .map_err(|_| OverlayDecodeError::Origin { group })?;
    match values.as_slice() {
        [row, column, ..] => Ok((*row, *column)),
        _ => Err(OverlayDecodeError::Origin { group }),
    }
}

fn words(
    dataset: &Dataset,
    group: u16,
    rows: u16,
    columns: u16,
) -> Result<Vec<u16>, OverlayDecodeError> {
    let pixels = u32::from(rows) * u32::from(columns);
    let needed = pixels.div_ceil(16) as usize;
    let Some(element) = dataset.get(tag(group, 0x3000)) else {
        return Err(OverlayDecodeError::Truncated {
            group,
            rows,
            columns,
        });
    };
    let parsed = overlay_words(element);
    if parsed.len() < needed {
        return Err(OverlayDecodeError::Truncated {
            group,
            rows,
            columns,
        });
    }
    Ok(parsed[..needed].to_vec())
}

fn overlay_words(element: &DataElement) -> Vec<u16> {
    let Some(primitive) = element.value().primitive() else {
        return Vec::new();
    };
    match primitive {
        ritk_dicom::dataset::PrimitiveValue::U16(values) => values.to_vec(),
        ritk_dicom::dataset::PrimitiveValue::Bytes(bytes) => bytes
            .chunks_exact(2)
            .map(|pair| u16::from_le_bytes([pair[0], pair[1]]))
            .collect(),
        _ => Vec::new(),
    }
}

fn number(dataset: &Dataset, group: u16, element: u16) -> Option<u16> {
    dataset
        .get(tag(group, element))
        .and_then(|value| value.to_num::<u16>().ok())
}

fn tag(group: u16, element: u16) -> DicomTag {
    DicomTag::new(group, element)
}

fn stored_pixel(
    image_columns: u32,
    image_rows: u32,
    orientation: ImageOrientation,
    display_column: u32,
    display_row: u32,
) -> Option<(i32, i32)> {
    if image_columns == 0 || image_rows == 0 || orientation.clockwise_quarter_turns > 3 {
        return None;
    }
    let turned = orientation.clockwise_quarter_turns % 2 == 1;
    let (display_columns, display_rows) = if turned {
        (image_rows, image_columns)
    } else {
        (image_columns, image_rows)
    };
    if display_column >= display_columns || display_row >= display_rows {
        return None;
    }
    let (mut column, mut row) = match orientation.clockwise_quarter_turns {
        0 => (display_column, display_row),
        1 => (display_row, image_rows - 1 - display_column),
        2 => (
            image_columns - 1 - display_column,
            image_rows - 1 - display_row,
        ),
        _ => (image_columns - 1 - display_row, display_column),
    };
    if orientation.flip_horizontal {
        column = image_columns - 1 - column;
    }
    if orientation.flip_vertical {
        row = image_rows - 1 - row;
    }
    Some((i32::try_from(column).ok()?, i32::try_from(row).ok()?))
}

#[cfg(test)]
mod tests {
    use super::{
        decode_overlay_planes, embedded_overlays, overlay_groups, EmbeddedOverlay,
        ImageOrientation, OverlayDecodeError,
    };
    use ritk_dicom::dataset::{Dataset, VR};

    fn plane(words: &[u16], rows: u16, columns: u16, origin: Option<(i16, i16)>) -> Dataset {
        let mut dataset = Dataset::new();
        dataset.put_value(ritk_dicom::DicomTag::new(0x6000, 0x0010), VR::US, rows);
        dataset.put_value(ritk_dicom::DicomTag::new(0x6000, 0x0011), VR::US, columns);
        dataset.put_value(ritk_dicom::DicomTag::new(0x6000, 0x0100), VR::US, 1_u16);
        if let Some((row, column)) = origin {
            dataset.put_value(
                ritk_dicom::DicomTag::new(0x6000, 0x0050),
                VR::SS,
                [row, column],
            );
        }
        let bytes = words
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .collect::<Vec<_>>();
        dataset.put_value(ritk_dicom::DicomTag::new(0x6000, 0x3000), VR::OW, bytes);
        dataset
    }

    #[test]
    fn packed_bits_keep_their_pixels_and_follow_the_origin() {
        // 2×2: row 0 is 1,0 and row 1 is 0,1. Each row continues in the same
        // 16-bit word because the plane is only four bits.
        let dataset = plane(&[0b1001], 2, 2, Some((2, 3)));
        let overlays = decode_overlay_planes(&dataset).expect("one overlay");
        let overlay = &overlays[0];
        assert_eq!(overlay.bit(0, 0), Some(true));
        assert_eq!(overlay.bit(0, 1), Some(false));
        assert_eq!(overlay.bit(1, 0), Some(false));
        assert_eq!(overlay.bit(1, 1), Some(true));
        assert_eq!(overlay.image_bit(1, 2), Some(true));
        assert_eq!(overlay.image_bit(0, 0), None);
        let wide = &decode_overlay_planes(&plane(&[0x0100], 1, 9, None)).expect("wide")[0];
        assert_eq!(wide.bit(0, 0), Some(false));
        assert_eq!(wide.bit(0, 8), Some(true));
    }

    #[test]
    fn horizontal_flip_and_clockwise_turn_move_the_same_bit() {
        let dataset = plane(&[0b0001], 2, 2, None);
        let overlay = &decode_overlay_planes(&dataset).expect("overlay")[0];
        let flipped = ImageOrientation {
            flip_horizontal: true,
            ..ImageOrientation::default()
        };
        assert_eq!(
            overlay.displayed_bit(2, 2, flipped, 1, 0),
            Some(true),
            "a left-edge bit is displayed on the right after a horizontal flip"
        );
        let turned = ImageOrientation {
            clockwise_quarter_turns: 1,
            ..ImageOrientation::default()
        };
        assert_eq!(overlay.displayed_bit(2, 2, turned, 0, 0), Some(false));
        assert_eq!(
            overlay.displayed_bit(2, 2, turned, 1, 0),
            Some(true),
            "a 90 degree clockwise turn moves image pixel (0, 0) to display column 1, row 0"
        );
    }

    #[test]
    fn truncated_and_embedded_overlays_are_rejected() {
        let mut short = plane(&[0], 2, 2, None);
        short.put_value(
            ritk_dicom::DicomTag::new(0x6000, 0x3000),
            VR::OW,
            Vec::<u8>::new(),
        );
        assert!(matches!(
            decode_overlay_planes(&short),
            Err(OverlayDecodeError::Truncated { .. })
        ));
        let mut embedded = plane(&[1], 1, 1, None);
        embedded.put_value(ritk_dicom::DicomTag::new(0x6000, 0x0100), VR::US, 16_u16);
        assert!(matches!(
            decode_overlay_planes(&embedded),
            Err(OverlayDecodeError::BitsAllocated { group: 0x6000 })
        ));
    }

    #[test]
    fn overlay_groups_are_the_sixteen_even_groups_and_embedded_ones_are_found() {
        let groups: Vec<u16> = overlay_groups().collect();
        assert_eq!(groups.len(), 16);
        assert_eq!((groups[0], groups[15]), (0x6000, 0x601E));
        let mut dataset = plane(&[1], 1, 1, None);
        assert!(embedded_overlays(&dataset).is_empty());
        dataset.put_value(ritk_dicom::DicomTag::new(0x6002, 0x0100), VR::US, 16_u16);
        dataset.put_value(ritk_dicom::DicomTag::new(0x6002, 0x0102), VR::US, 12_u16);
        assert_eq!(
            embedded_overlays(&dataset),
            [EmbeddedOverlay {
                group: 0x6002,
                bit_position: 12
            }]
        );
    }
}
