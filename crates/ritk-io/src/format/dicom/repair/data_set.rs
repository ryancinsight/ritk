//! Value rewrites applied through one data set and its nested items.

#[cfg(test)]
mod tests;

use super::protection::{is_integrity_tag, ORIGINAL_ATTRIBUTES};
use super::{value, RepairLocation, RepairSequenceItem};
use crate::format::dicom::identity::uid_is_valid;
use ritk_dicom::dataset::Dataset;
use ritk_dicom::dataset::Value;
use ritk_dicom::dataset::{PrimitiveValue, VR};

const MAX_NESTING: usize = 254;

/// Values rewritten in one data set, nested items included.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RepairSummary {
    /// DA values rewritten as `YYYYMMDD`.
    pub dates: usize,
    /// TM values rewritten into conformant, precision-preserving spellings.
    pub times: usize,
    /// UI values rewritten without spaces or leading zeros.
    pub uids: usize,
}

/// Nonconformant values retained because a lossless rewrite is not known.
/// Empty values are excluded; counts are not a complete DICOM IOD audit.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct UnresolvedRepairCounts {
    /// Nonempty DA text values left unchanged.
    pub dates: usize,
    /// Nonempty TM text values left unchanged, including ambiguous precision.
    pub times: usize,
    /// Nonempty UI text values left unchanged.
    pub uids: usize,
    /// Elements with one of these VRs but an unsupported nontext representation.
    pub nontext_elements: usize,
}

impl UnresolvedRepairCounts {
    /// Whether any value or element requires review.
    #[must_use]
    pub fn has_unresolved(self) -> bool {
        self != Self::default()
    }
}

/// Rewrites and unresolved counts for a data set, including nested items.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RepairValueReport {
    /// Values rewritten losslessly.
    pub rewritten: RepairSummary,
    /// Values preserved for review rather than guessed or deleted.
    pub unresolved: UnresolvedRepairCounts,
}

/// Why a data set was left unrepaired.
#[derive(Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum RepairError {
    /// A sequence nests beyond the supported repair depth.
    #[error("sequences nest deeper than {limit} levels")]
    NestedTooDeep {
        /// Deepest nesting an address reaches.
        limit: usize,
    },
    /// The dataset contains digital-signature or MAC information. Rewriting
    /// values cannot establish the continued validity of the signature.
    #[error("signed DICOM dataset requires byte-preserving handling")]
    SignatureProtected,
}

type Repair = fn(&str) -> Option<String>;
type Validate = fn(&str) -> bool;
type Count = fn(&mut RepairValueReport) -> (&mut usize, &mut usize);
type Rule = (char, Repair, Validate, Count);

/// Examine a borrowed value before allocating; keep unknown values intact.
/// Build a replacement joined string only on the first actual rewrite.
fn rewrite(
    stored: &mut PrimitiveValue,
    rule: Rule,
    report: &mut RepairValueReport,
    location: RepairLocation<'_>,
    emit: &mut impl FnMut(RepairLocation<'_>),
) {
    let (padding, repair, valid, count) = rule;
    let mut spelled = |index: usize, raw: &str| {
        let value = raw.trim_end_matches(padding);
        if value.is_empty() || valid(value) {
            return None;
        }
        let (changed, unresolved) = count(report);
        match repair(value) {
            Some(repaired) => {
                *changed += 1;
                Some(repaired)
            }
            None => {
                *unresolved += 1;
                emit(RepairLocation {
                    component_index: Some(index),
                    ..location
                });
                None
            }
        }
    };
    match stored {
        PrimitiveValue::Str(text) => {
            let mut output: Option<String> = None;
            let mut offset = 0;
            for (index, raw) in text.split('\\').enumerate() {
                if let Some(repaired) = spelled(index, raw) {
                    output
                        .get_or_insert_with(|| text[..offset].to_owned())
                        .push_str(&repaired);
                } else if let Some(out) = &mut output {
                    out.push_str(raw);
                }
                offset += raw.len();
                if offset < text.len() {
                    if let Some(out) = &mut output {
                        out.push('\\');
                    }
                    offset += 1;
                }
            }
            if let Some(repaired) = output {
                *text = repaired;
            }
        }
        PrimitiveValue::Strs(values) => {
            for (index, raw) in values.iter_mut().enumerate() {
                if let Some(repaired) = spelled(index, raw) {
                    *raw = repaired;
                }
            }
        }
        PrimitiveValue::Empty => {}
        _ => {
            report.unresolved.nontext_elements += 1;
            emit(location);
        }
    }
}

// Check the whole tree before applying any changes. The existing limit
// keeps repair's all-or-nothing behavior for an in-memory object.
fn check_depth(root: &Dataset) -> Result<(), RepairError> {
    let mut pending = vec![(0, root)];
    let mut protected = false;
    while let Some((depth, dataset)) = pending.pop() {
        if depth > MAX_NESTING {
            return Err(RepairError::NestedTooDeep { limit: MAX_NESTING });
        }
        for element in dataset {
            protected |= is_integrity_tag(element.tag());
            if let Value::Sequence(sequence) = element.value() {
                pending.extend(sequence.items().iter().map(|item| (depth + 1, item)));
            }
        }
    }
    if protected {
        return Err(RepairError::SignatureProtected);
    }
    Ok(())
}

fn apply(
    dataset: &mut Dataset,
    report: &mut RepairValueReport,
    sequence_items: &mut Vec<RepairSequenceItem>,
    emit: &mut impl FnMut(RepairLocation<'_>),
) {
    for element in dataset.iter_mut() {
        let tag = element.tag();
        // PS3.3 C.12.1.1.9: previous correction history is not a live value.
        if tag == ORIGINAL_ATTRIBUTES {
            continue;
        }
        let vr = element.vr();
        let rule: Rule = match vr {
            VR::DA => (' ', value::date, value::date_is_valid, |r| {
                (&mut r.rewritten.dates, &mut r.unresolved.dates)
            }),
            VR::TM => (' ', value::time, value::time_is_valid, |r| {
                (&mut r.rewritten.times, &mut r.unresolved.times)
            }),
            VR::UI => ('\0', value::uid, uid_is_valid, |r| {
                (&mut r.rewritten.uids, &mut r.unresolved.uids)
            }),
            _ => {
                if let Value::Sequence(sequence) = element.value_mut() {
                    for (item_index, item) in sequence.items_mut().iter_mut().enumerate() {
                        sequence_items.push(RepairSequenceItem {
                            sequence_tag: tag,
                            item_index,
                        });
                        apply(item, report, sequence_items, emit);
                        sequence_items.pop();
                    }
                }
                continue;
            }
        };
        let location = RepairLocation {
            sequence_items,
            tag,
            vr,
            component_index: None,
        };
        if let Value::Primitive(stored) = element.value_mut() {
            rewrite(stored, rule, report, location, emit);
        } else {
            report.unresolved.nontext_elements += 1;
            emit(location);
        }
    }
}

/// Rewrite the nonconformant date, time and UID values of `object` and of
/// every live item nested in it. Existing Original Attributes Sequence
/// history is left untouched. Digital-signature or MAC information protects
/// the dataset against mutation.
///
/// Only DA, TM and UI elements holding text are read. Trailing padding (space
/// for DA and TM, NUL for UI) is ignored when a value is matched and dropped
/// from a value that is rewritten. An element keeps its value representation
/// and its number of values.
///
/// A UID rewrite changes the bytes other objects use to refer to this one, so
/// the objects of a study are repaired together; equal inputs always get the
/// same rewrite.
///
/// # Errors
/// Returns [`RepairError::NestedTooDeep`], with `object` unchanged, when a
/// sequence nests beyond the supported repair depth, or
/// [`RepairError::SignatureProtected`] before modifying a signed dataset.
///
/// # Examples
/// ```
/// use ritk_dicom::dataset::{DataElement, PrimitiveValue, DicomTag, VR};
/// use ritk_dicom::dataset::Dataset;
/// use ritk_io::format::dicom::repair::repair_values;
///
/// let study_date = DicomTag::new(0x0008, 0x0020);
/// let mut object = Dataset::new();
/// object.put(DataElement::new(study_date, VR::DA, PrimitiveValue::from("1994.07.21")));
///
/// let summary = repair_values(&mut object)?;
///
/// assert_eq!(summary.dates, 1);
/// assert_eq!(object.element(study_date)?.to_str()?, "19940721");
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn repair_values(object: &mut Dataset) -> Result<RepairSummary, RepairError> {
    repair_values_with_report(object).map(|report| report.rewritten)
}

/// Repair lossless spellings and report the nonconformant values retained.
/// Counts include nested items and individual text components, never raw values.
/// This is a scoped DA/TM/UI repair report, not full IOD validation.
///
/// # Errors
/// Returns the same transactional preflight errors as [`repair_values`].
pub fn repair_values_with_report(object: &mut Dataset) -> Result<RepairValueReport, RepairError> {
    repair_values_with_locations(object, |_| {})
}

/// Repair lossless spellings and visit every retained unresolved value.
///
/// The visitor borrows the nested sequence path; only the active path needs
/// storage. Indices are zero-based, including empty joined components.
/// No original value text is passed to the visitor. The depth preflight
/// completes before any mutation or notification.
///
/// # Errors
/// Returns the same transactional preflight errors as [`repair_values`].
pub fn repair_values_with_locations(
    object: &mut Dataset,
    mut emit: impl FnMut(RepairLocation<'_>),
) -> Result<RepairValueReport, RepairError> {
    check_depth(object)?;
    let mut report = RepairValueReport::default();
    apply(object, &mut report, &mut Vec::new(), &mut emit);
    Ok(report)
}
