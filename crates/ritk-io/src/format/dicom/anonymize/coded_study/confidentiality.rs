//! Table A, from [`SunriseIiProfile`]. The walk applies its overrides
//! recursively; verify them again on the serialized data, nested items
//! included, with the engine's general action check.
use super::super::verify::{check_tag_actions, VerifyIssue};
use super::super::SunriseIiProfile;
use super::CodedExportError;
use ritk_dicom::dataset::{DataElement, Dataset, PrimitiveValue};

pub(super) fn populate(data: &mut Dataset, code: &str) {
    for (tag, vr) in SunriseIiProfile::SUBJECT_ID_TARGETS {
        data.put_value(tag, vr, code);
    }
    for (tag, vr) in SunriseIiProfile::TABLE_A_EMPTY {
        data.put(DataElement::new(tag, vr, PrimitiveValue::Empty));
    }
}

/// The subject code targets hold `code` with their VR wherever present,
/// and at the top level they and the Table A Empty attributes must exist.
fn check_targets(data: &Dataset, code: &str, root: bool) -> Result<(), CodedExportError> {
    for (tag, vr) in SunriseIiProfile::SUBJECT_ID_TARGETS {
        if (root || data.get(tag).is_some())
            && !data.get(tag).is_some_and(|e| {
                e.vr() == vr && e.to_str().is_ok_and(|value| value.as_ref() == code)
            })
        {
            return Err(CodedExportError::Attribute(tag));
        }
    }
    for (tag, vr) in SunriseIiProfile::TABLE_A_EMPTY {
        if data.get(tag).is_some_and(|e| e.vr() != vr) || root && data.get(tag).is_none() {
            return Err(CodedExportError::Attribute(tag));
        }
    }
    for items in data.iter().filter_map(|e| e.value().items()) {
        for item in items {
            check_targets(item, code, false)?;
        }
    }
    Ok(())
}

pub(super) fn verify(data: &Dataset, code: &str) -> Result<(), CodedExportError> {
    check_targets(data, code, true)?;
    match check_tag_actions(data, &SunriseIiProfile::table_a()).first() {
        Some(VerifyIssue::ActionNotApplied { tag, .. }) => Err(CodedExportError::Attribute(*tag)),
        Some(_) => Err(CodedExportError::Verification),
        None => Ok(()),
    }
}
