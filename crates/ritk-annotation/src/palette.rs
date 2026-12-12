//! Default display metadata for label IDs that arrive without a table entry.
//!
//! Importers, writers and editors all name and color an unlisted label ID the
//! same way, so a mask keeps its look across file formats and table orders.

use super::color::RgbaBytes;
use super::types::LabelId;

/// Deterministic overlay color for a label ID without a supplied color.
///
/// The same ID keeps its color across file formats and table insertion orders.
/// The palette can repeat, so the ID alone identifies the label.
pub fn default_label_color(id: LabelId) -> RgbaBytes {
    let seed = u32::from(id).wrapping_mul(0x9E37_79B9);
    let channel = |shift: u32| 40 + ((seed >> shift) & 0x7F) as u8;
    RgbaBytes::new(channel(0), channel(8), channel(16), 180)
}

/// Display name for a label ID without a supplied name.
pub fn default_label_name(id: LabelId) -> String {
    format!("Label {id}")
}

#[cfg(test)]
#[path = "tests_palette.rs"]
mod tests;
