//! Table A, from [`SunriseIiProfile`]. The walk applies its overrides
//! recursively; verify them again on the serialized data, nested items
//! included, with the engine's general action check.
use super::super::verify::{check_tag_actions, VerifyIssue};
use super::super::{SubjectId, SunriseIiProfile};
use super::CodedExportError;
use ritk_dicom::dataset::{Dataset, DicomTag, VR};

const TARGETS: [(DicomTag, VR); 2] = SunriseIiProfile::SUBJECT_ID_TARGETS;

/// The subject code targets hold `id` with their VR wherever present,
/// and at the top level they and the Table A Empty attributes must exist.
fn check_targets(data: &Dataset, id: SubjectId, root: bool) -> Result<(), CodedExportError> {
    let mismatch = if root {
        id.first_mismatch(data, &TARGETS)
    } else {
        TARGETS
            .iter()
            .filter(|&&(tag, _)| data.get(tag).is_some())
            .find_map(|target| id.first_mismatch(data, std::slice::from_ref(target)))
    };
    if let Some(tag) = mismatch {
        return Err(CodedExportError::Attribute(tag));
    }
    for (tag, vr) in SunriseIiProfile::TABLE_A_EMPTY {
        if data.get(tag).is_some_and(|e| e.vr() != vr) || root && data.get(tag).is_none() {
            return Err(CodedExportError::Attribute(tag));
        }
    }
    for items in data.iter().filter_map(|e| e.value().items()) {
        for item in items {
            check_targets(item, id, false)?;
        }
    }
    Ok(())
}

pub(super) fn verify(data: &Dataset, id: SubjectId) -> Result<(), CodedExportError> {
    check_targets(data, id, true)?;
    match check_tag_actions(data, SunriseIiProfile::table_a()).first() {
        Some(VerifyIssue::ActionNotApplied { tag, .. }) => Err(CodedExportError::Attribute(*tag)),
        Some(_) => Err(CodedExportError::Verification),
        None => Ok(()),
    }
}
