//! Protocol checks that compare a de-identified copy with its source.
//!
//! The general gate ([`super::verify_dicom_file`]) inspects one exported file.
//! A receiving protocol usually also fixes what must survive: attributes that
//! must stay populated, values that must equal the source byte for byte, the
//! encodings the receiver can read, and a source-to-copy UID mapping that is
//! consistent across the whole batch. These checks take that protocol as data
//! so any profile can supply it; the SUNRISE-II request v1.0 Table B and
//! §§6.2–6.5 is one such protocol.
//!
//! Every issue names a tag or a transfer syntax UID, never an attribute value,
//! so a report can be logged without disclosing source data.

use super::VerifyIssue;
use crate::format::dicom::anonymize::TagAction;
use ritk_dicom::dataset::{DataElement, Dataset, DicomFile, DicomTag, PrimitiveValue, Value, VR};
use ritk_dicom::{tags, TransferSyntaxKind};
use std::collections::HashMap;

/// Attributes a protocol requires in every copy, and those it requires unchanged.
///
/// File meta tags (group 0002) are read from the file meta information:
/// (0002,0002), (0002,0003) and (0002,0010). File Meta Information Version
/// (0002,0001) is always present on a parsed or written [`DicomFile`], so this
/// policy cannot fail it; check the serialized bytes where that matters.
#[derive(Debug, Clone, Copy, Default)]
pub struct RetentionPolicy<'a> {
    /// Present with a non-empty value in every copy.
    pub required: &'a [DicomTag],
    /// Present with a non-empty value in a copy whose source has one.
    pub required_if_in_source: &'a [DicomTag],
    /// Identical in source and copy: VR and value, and absence where absent.
    pub unchanged: &'a [DicomTag],
    /// Never the source value in the copy: identifiers the protocol requires
    /// replaced, such as Study, Series and SOP Instance UIDs. An absent tag is
    /// left to [`Self::required`].
    pub replaced: &'a [DicomTag],
}

/// Check `copy` against `source` under `policy`.
///
/// Returns one [`VerifyIssue::RequiredAttributeMissing`] per missing or
/// empty required tag, one [`VerifyIssue::RetainedValueChanged`] per tag
/// whose value differs from the source and one [`VerifyIssue::ValueNotReplaced`]
/// per replaced tag that still holds the source value.
#[must_use]
pub fn check_retention(
    source: &DicomFile,
    copy: &DicomFile,
    policy: &RetentionPolicy<'_>,
) -> Vec<VerifyIssue> {
    let conditional = policy
        .required_if_in_source
        .iter()
        .filter(|&&tag| populated(source, tag));
    let mut issues: Vec<VerifyIssue> = policy
        .required
        .iter()
        .chain(conditional)
        .filter(|&&tag| !populated(copy, tag))
        .map(|&tag| VerifyIssue::RequiredAttributeMissing { tag })
        .collect();
    issues.extend(
        policy
            .unchanged
            .iter()
            .filter(|&&tag| !same(source, copy, tag))
            .map(|&tag| VerifyIssue::RetainedValueChanged { tag }),
    );
    issues.extend(
        policy
            .replaced
            .iter()
            .filter(|&&tag| kept(source, copy, tag))
            .map(|&tag| VerifyIssue::ValueNotReplaced { tag }),
    );
    issues
}

fn meta_value(object: &DicomFile, tag: DicomTag) -> Option<&str> {
    let meta = object.meta();
    match tag.element {
        0x0002 => Some(meta.media_storage_sop_class_uid()),
        0x0003 => Some(meta.media_storage_sop_instance_uid()),
        0x0010 => Some(meta.transfer_syntax()),
        _ => None,
    }
}

fn populated(object: &DicomFile, tag: DicomTag) -> bool {
    if tag.group == 0x0002 {
        return tag.element == 0x0001 || meta_value(object, tag).is_some_and(|v| !v.is_empty());
    }
    object.get(tag).is_some_and(has_value)
}

/// Whether `copy` holds the source's non-empty value at `tag`, ignoring
/// trailing padding.
fn kept(source: &DicomFile, copy: &DicomFile, tag: DicomTag) -> bool {
    if tag.group == 0x0002 {
        return meta_value(source, tag)
            .is_some_and(|value| !value.is_empty() && meta_value(copy, tag) == Some(value));
    }
    text(source, tag).is_some_and(|value| text(copy, tag) == Some(value))
}

fn same(source: &DicomFile, copy: &DicomFile, tag: DicomTag) -> bool {
    if tag.group == 0x0002 {
        return meta_value(source, tag) == meta_value(copy, tag);
    }
    source.get(tag) == copy.get(tag)
}

/// Whether `element` holds a value: a non-blank text component, a number,
/// a byte, a sequence item or a non-empty pixel fragment.
pub(in crate::format::dicom::anonymize) fn has_value(element: &DataElement) -> bool {
    match element.value() {
        Value::Sequence(sequence) => !sequence.items().is_empty(),
        Value::PixelSequence(fragments) => fragments.fragments().iter().any(|f| !f.is_empty()),
        Value::Primitive(PrimitiveValue::Empty) => false,
        Value::Primitive(PrimitiveValue::Bytes(bytes))
            if matches!(
                element.vr(),
                VR::OB | VR::OD | VR::OF | VR::OL | VR::OV | VR::OW | VR::UN
            ) =>
        {
            !bytes.is_empty()
        }
        // Text, or text held as raw bytes: some component must be non-blank.
        Value::Primitive(
            PrimitiveValue::Str(_) | PrimitiveValue::Strs(_) | PrimitiveValue::Bytes(_),
        ) => element.to_str().is_ok_and(|text| {
            text.split('\\')
                .any(|v| !v.trim_matches([' ', '\0']).is_empty())
        }),
        // Numbers and tags are values as stored; never format them to text.
        Value::Primitive(value) => value.cardinality() > 0,
    }
}

/// The transfer syntaxes a receiver accepts.
#[derive(Debug, Clone, Copy)]
pub struct TransferSyntaxPolicy<'a> {
    /// Accepted encodings; every other one, including an unknown UID, fails.
    pub allowed: &'a [TransferSyntaxKind],
}

impl TransferSyntaxPolicy<'_> {
    /// Whether `syntax` is accepted.
    #[must_use]
    pub fn allows(&self, syntax: &TransferSyntaxKind) -> bool {
        self.allowed.contains(syntax)
    }

    /// [`VerifyIssue::TransferSyntaxNotAllowed`] when the file meta transfer
    /// syntax of `object` is not accepted.
    #[must_use]
    pub fn check(&self, object: &DicomFile) -> Option<VerifyIssue> {
        let uid = object.meta().transfer_syntax();
        (!self.allows(&TransferSyntaxKind::from_uid(uid))).then(|| {
            VerifyIssue::TransferSyntaxNotAllowed {
                uid: uid.to_owned(),
            }
        })
    }
}

/// Study Instance UID (0020,000D) and Series Instance UID (0020,000E).
const ENTITY_UIDS: [DicomTag; 2] = [tags::STUDY_INSTANCE_UID, tags::SERIES_INSTANCE_UID];

/// Source-to-copy Study and Series Instance UID mapping across one batch.
///
/// Instances that share a source UID must share the exported UID, and
/// instances with different source UIDs must not share one, so the receiver
/// reassembles exactly the source studies and series.
#[derive(Debug, Default)]
pub struct UidConsistency {
    forward: HashMap<(DicomTag, String), String>,
    backward: HashMap<(DicomTag, String), String>,
}

impl UidConsistency {
    /// Record one source and copy pair.
    ///
    /// # Errors
    /// [`VerifyIssue::UidMappingInconsistent`] naming the first tag whose
    /// mapping disagrees with an earlier pair, or that is absent in one of
    /// the two objects.
    pub fn observe(&mut self, source: &DicomFile, copy: &DicomFile) -> Result<(), VerifyIssue> {
        for tag in ENTITY_UIDS {
            let inconsistent = VerifyIssue::UidMappingInconsistent { tag };
            let (Some(before), Some(after)) = (text(source, tag), text(copy, tag)) else {
                return Err(inconsistent);
            };
            let mapped = self
                .forward
                .entry((tag, before.clone()))
                .or_insert_with(|| after.clone());
            let origin = self
                .backward
                .entry((tag, after.clone()))
                .or_insert(before.clone());
            if *mapped != after || *origin != before {
                return Err(inconsistent);
            }
        }
        Ok(())
    }
}

/// The value at `tag` without trailing padding, when not empty.
fn text(object: &DicomFile, tag: DicomTag) -> Option<String> {
    let text = object.get(tag)?.to_str().ok()?;
    let value = text.trim_end_matches([' ', '\0']);
    (!value.is_empty()).then(|| value.to_owned())
}

/// Tags in `dataset`, at any sequence depth, that a profile's `actions` did
/// not take effect on: a Remove tag still present, an Empty tag holding a
/// value, or any private (odd group) element.
///
/// `actions` is a profile list such as [`AnonymizationProfile::tag_actions_with`]
/// returns. Keep, Dummy and ReplaceUid entries are not checked here: their
/// results depend on configured values the caller verifies directly.
///
/// [`AnonymizationProfile::tag_actions_with`]: crate::format::dicom::anonymize::AnonymizationProfile::tag_actions_with
#[must_use]
pub fn check_tag_actions(dataset: &Dataset, actions: &[(DicomTag, TagAction)]) -> Vec<VerifyIssue> {
    let mut issues = Vec::new();
    collect_unapplied(dataset, actions, &mut issues);
    issues
}

fn collect_unapplied(
    dataset: &Dataset,
    actions: &[(DicomTag, TagAction)],
    issues: &mut Vec<VerifyIssue>,
) {
    for element in dataset {
        let tag = element.tag();
        let action = actions
            .binary_search_by_key(&tag, |&(t, _)| t)
            .ok()
            .and_then(|index| actions.get(index))
            .map(|&(_, action)| action);
        let unapplied = match action {
            _ if tag.group & 1 == 1 => Some(TagAction::Remove),
            Some(TagAction::Remove) => Some(TagAction::Remove),
            Some(TagAction::Empty) if has_value(element) => Some(TagAction::Empty),
            _ => None,
        };
        if let Some(action) = unapplied {
            issues.push(VerifyIssue::ActionNotApplied { tag, action });
        }
        for item in element.value().items().unwrap_or_default() {
            collect_unapplied(item, actions, issues);
        }
    }
}
