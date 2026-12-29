//! Bounded, patient-independent labels for non-spatial dimension ordinals.
use anyhow::{anyhow, Result};
use arrayvec::ArrayString;
use ritk_io::EnhancedPetSelection;
use std::fmt::Write as _;

/// A DICOM Dimension Index Value is a positive ordinal, not elapsed time,
/// milliseconds or percent. Keep axes in file order. V is the one-based
/// rank of the complete key in the reader's ordered reconstruction set.
/// It also disambiguates repeated or unrecognized non-spatial axes.
pub(in crate::presentation::native_session) fn key(
    selection: Option<&EnhancedPetSelection>,
    compact: bool,
) -> Result<ArrayString<40>> {
    let mut label = ArrayString::new();
    let Some(selection) = selection else {
        return Ok(label);
    };
    let index = selection.selected_index();
    write!(label, "[V{}", index + 1).map_err(|_| anyhow!("PET volume index too long"))?;
    let start = label.len();
    if !compact {
        for dim in &selection.volumes()[index].dimensions {
            let axis = match (dim.attribute.group, dim.attribute.element) {
                (0x0020, 0x9128) => "T",
                (0x0020, 0x9056) => "S",
                _ => match dim
                    .required_functional_group()
                    .map(|tag| (tag.group, tag.element))
                {
                    Some((0x0018, 0x9118)) => "C",
                    Some((0x0020, 0x9253)) => "R",
                    _ => "D",
                },
            };
            if write!(label, " {axis}{}", dim.ordinal).is_err() || label.is_full() {
                label.truncate(start);
                break;
            }
        }
    }
    label
        .try_push(']')
        .map_err(|_| anyhow!("PET volume label too long"))?;
    Ok(label)
}
