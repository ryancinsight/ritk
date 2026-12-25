//! SR free-text regression tests for DICOM anonymization (PS 3.15 Annex E).
//!
//! Structured Report content items carry operator-authored free text in
//! `TextValue (0040,A160)`. Table E.1-1 has no row for TextValue itself; the
//! text is governed through `ContentSequence (0040,A730)`, whose action D
//! the profiles do apply — the sequence is replaced by a dummy. But a
//! content item's TextValue is not always inside a ContentSequence: the SR
//! root content item is the top-level data set itself, so a document whose
//! root item is a TEXT item carries its TextValue at the top level, and a
//! TextValue carried through any other sequence is likewise reached by the
//! walk without any action applying to it. No profile — Basic through
//! Enhanced — assigned TextValue an action of its own, so in those
//! positions the free text survived anonymization byte-identical.
//!
//! The fix these tests pin down is the one the neighbouring SR content
//! attributes already use: PersonName (0040,A123) and DateTime (0040,A120)
//! are removed by the Basic list, and TextValue is removed alongside them,
//! at every nesting level the walk reaches.
//!
//! All names, institutions and findings in this file are synthetic.
//!
//! # Test Coverage Index (this file)
//! 1. every_profile_assigns_remove_to_text_value
//! 2. root_item_text_value_is_removed_under_every_profile
//! 3. text_value_carried_by_another_sequence_is_removed
//! 4. content_sequence_text_does_not_survive_any_profile

use super::{anonymize_object, AnonymizationProfile, AnonymizeOptions, TagAction};
use ritk_dicom::dataset::FileMetaBuilder;
use ritk_dicom::dataset::{DataElement, DicomTag, VR};
use ritk_dicom::dataset::{Dataset, DicomFile};
use ritk_dicom::dataset::{PrimitiveValue, Sequence, Value};

// ─── Tags ────────────────────────────────────────────────────────────────────

const CONTENT_SEQUENCE: DicomTag = DicomTag::new(0x0040, 0xA730);
const TEXT_VALUE: DicomTag = DicomTag::new(0x0040, 0xA160);
const RELATIONSHIP_TYPE: DicomTag = DicomTag::new(0x0040, 0xA010);
const VALUE_TYPE: DicomTag = DicomTag::new(0x0040, 0xA040);
const CONCEPT_NAME_CODE_SEQUENCE: DicomTag = DicomTag::new(0x0040, 0xA043);
const MEASURED_VALUE_SEQUENCE: DicomTag = DicomTag::new(0x0040, 0xA300);
const NUMERIC_VALUE: DicomTag = DicomTag::new(0x0040, 0xA30A);
const REFERENCED_IMAGE_SEQUENCE: DicomTag = DicomTag::new(0x0008, 0x1140);
const CODE_VALUE: DicomTag = DicomTag::new(0x0008, 0x0100);
const CODING_SCHEME_DESIGNATOR: DicomTag = DicomTag::new(0x0008, 0x0102);
const CODE_MEANING: DicomTag = DicomTag::new(0x0008, 0x0104);

/// Synthetic free text that must not survive anonymization.
const TEXT_FINDING: &str = "Fictional patient Jane Doe was seen on 2026-01-01";
/// Synthetic free text nested one ContentSequence deeper.
const TEXT_NESTED: &str = "Follow-up arranged with Dr Fictional at Mercy General";

// ─── Helpers ─────────────────────────────────────────────────────────────────

fn text(tag: DicomTag, vr: VR, value: &str) -> DataElement {
    DataElement::new(tag, vr, PrimitiveValue::from(value))
}

fn sequence(tag: DicomTag, items: Vec<Dataset>) -> DataElement {
    DataElement::new(tag, VR::SQ, Value::Sequence(Sequence::from(items)))
}

fn code_item(value: &str, scheme: &str, meaning: &str) -> Dataset {
    Dataset::from_elements([
        text(CODE_VALUE, VR::SH, value),
        text(CODING_SCHEME_DESIGNATOR, VR::SH, scheme),
        text(CODE_MEANING, VR::LO, meaning),
    ])
}

fn concept_name(value: &str, scheme: &str, meaning: &str) -> DataElement {
    sequence(
        CONCEPT_NAME_CODE_SEQUENCE,
        vec![code_item(value, scheme, meaning)],
    )
}

fn with_sr_meta(dataset: Dataset) -> DicomFile {
    dataset
        .with_meta(
            FileMetaBuilder::new()
                .media_storage_sop_class_uid("1.2.840.10008.5.1.4.1.1.88.33")
                .media_storage_sop_instance_uid("1.2.3.4.5")
                .transfer_syntax("1.2.840.10008.1.2.1"),
        )
        .expect("invariant: synthetic meta table is valid")
}

/// A synthetic SR whose root content item is itself a TEXT item: its
/// TextValue sits at the top level, outside any ContentSequence. A NUM
/// child item rides in the ContentSequence below it.
fn sr_root_text_object() -> DicomFile {
    let measured = Dataset::from_elements([text(NUMERIC_VALUE, VR::DS, "42.5")]);
    let num_item = Dataset::from_elements([
        text(RELATIONSHIP_TYPE, VR::CS, "CONTAINS"),
        text(VALUE_TYPE, VR::CS, "NUM"),
        concept_name("121206", "DCM", "Distance"),
        sequence(MEASURED_VALUE_SEQUENCE, vec![measured]),
    ]);
    with_sr_meta(Dataset::from_elements([
        text(VALUE_TYPE, VR::CS, "TEXT"),
        concept_name("121111", "DCM", "Summary"),
        text(TEXT_VALUE, VR::UT, TEXT_FINDING),
        sequence(CONTENT_SEQUENCE, vec![num_item]),
    ]))
}

/// A synthetic SR whose ContentSequence holds a TEXT item and a container
/// item with a nested ContentSequence carrying a second TEXT item.
fn sr_content_object() -> DicomFile {
    let text_item = Dataset::from_elements([
        text(RELATIONSHIP_TYPE, VR::CS, "CONTAINS"),
        text(VALUE_TYPE, VR::CS, "TEXT"),
        concept_name("121111", "DCM", "Summary"),
        text(TEXT_VALUE, VR::UT, TEXT_FINDING),
    ]);
    let nested_text_item = Dataset::from_elements([
        text(RELATIONSHIP_TYPE, VR::CS, "CONTAINS"),
        text(VALUE_TYPE, VR::CS, "TEXT"),
        concept_name("121111", "DCM", "Summary"),
        text(TEXT_VALUE, VR::UT, TEXT_NESTED),
    ]);
    let container_item = Dataset::from_elements([
        text(RELATIONSHIP_TYPE, VR::CS, "CONTAINS"),
        text(VALUE_TYPE, VR::CS, "CONTAINER"),
        concept_name("121064", "DCM", "Current Procedure Descriptions"),
        sequence(CONTENT_SEQUENCE, vec![nested_text_item]),
    ]);
    with_sr_meta(Dataset::from_elements([sequence(
        CONTENT_SEQUENCE,
        vec![text_item, container_item],
    )]))
}

/// A TextValue carried through a sequence that is not a ContentSequence:
/// the walk reaches it, but only a TextValue action of its own strips it.
fn carried_text_object() -> DicomFile {
    let item = Dataset::from_elements([
        text(VALUE_TYPE, VR::CS, "TEXT"),
        text(TEXT_VALUE, VR::UT, TEXT_FINDING),
    ]);
    with_sr_meta(Dataset::from_elements([sequence(
        REFERENCED_IMAGE_SEQUENCE,
        vec![item],
    )]))
}

fn all_profiles() -> [AnonymizationProfile; 4] {
    [
        AnonymizationProfile::Basic,
        AnonymizationProfile::BasicReplaceUids,
        AnonymizationProfile::Aggressive,
        AnonymizationProfile::Enhanced,
    ]
}

fn options(profile: AnonymizationProfile) -> AnonymizeOptions {
    AnonymizeOptions {
        profile,
        ..AnonymizeOptions::default()
    }
}

/// Count `TextValue` elements anywhere in the tree, at any depth.
fn text_value_count(dataset: &Dataset) -> usize {
    dataset
        .iter()
        .map(|element| {
            let here = usize::from(element.tag() == TEXT_VALUE);
            match element.value() {
                Value::Sequence(sequence) => {
                    here + sequence.items().iter().map(text_value_count).sum::<usize>()
                }
                _ => here,
            }
        })
        .sum()
}

/// Collect every primitive string value in the tree, at every depth.
fn all_values(dataset: &Dataset, out: &mut Vec<String>) {
    for element in dataset.iter() {
        match element.value() {
            Value::Primitive(primitive) => out.push(primitive.to_str().trim().to_owned()),
            Value::Sequence(sequence) => {
                for item in sequence.items() {
                    all_values(item, out);
                }
            }
            Value::PixelSequence(_) => {}
        }
    }
}

/// Whether `needle` survives anywhere in the object, at any depth.
fn leaked(object: &DicomFile, needle: &str) -> bool {
    let mut values = Vec::new();
    all_values(object, &mut values);
    values.iter().any(|value| value.contains(needle))
}

/// The items of the sequence at `tag` in `dataset`.
fn items_of(dataset: &Dataset, tag: DicomTag) -> Vec<Dataset> {
    match dataset.element(tag).ok().map(|e| e.value()) {
        Some(Value::Sequence(sequence)) => sequence.items().to_vec(),
        _ => Vec::new(),
    }
}

/// Read an attribute of a data set as trimmed text.
fn read(dataset: &Dataset, tag: DicomTag) -> Option<String> {
    dataset
        .element(tag)
        .ok()
        .and_then(|element| element.value().to_str().ok())
        .map(|value| value.trim().to_owned())
}

/// Assert no SR free text survives in `anon`, in any position.
fn assert_no_sr_text(anon: &DicomFile, label: &str) {
    assert_eq!(
        text_value_count(anon),
        0,
        "{label}: a TextValue element survived anonymization"
    );
    for needle in [TEXT_FINDING, TEXT_NESTED, "Jane Doe", "Mercy General"] {
        assert!(
            !leaked(anon, needle),
            "{label}: SR free text {needle:?} survived anonymization"
        );
    }
}

// ─── Profile table ───────────────────────────────────────────────────────────

#[test]
fn every_profile_assigns_remove_to_text_value() {
    for profile in all_profiles() {
        let actions = profile.tag_actions();
        let action = actions
            .iter()
            .find(|(tag, _)| *tag == TEXT_VALUE)
            .map(|(_, action)| *action);
        assert_eq!(
            action,
            Some(TagAction::Remove),
            "{profile:?} must remove TextValue (0040,A160)"
        );
    }
}

// ─── The leak: positions ContentSequence's dummy cannot reach ────────────────

#[test]
fn root_item_text_value_is_removed_under_every_profile() {
    for profile in all_profiles() {
        let label = format!("{profile:?}");
        let (anon, _) = anonymize_object(sr_root_text_object(), &options(profile))
            .expect("anonymize_object must succeed");
        assert_no_sr_text(&anon, &label);
        // The root item's structure survives: only its free text goes.
        assert_eq!(read(&anon, VALUE_TYPE).as_deref(), Some("TEXT"), "{label}");
        let concept = items_of(&anon, CONCEPT_NAME_CODE_SEQUENCE);
        assert_eq!(concept.len(), 1, "{label}");
        assert_eq!(
            read(&concept[0], CODE_VALUE).as_deref(),
            Some("121111"),
            "{label}"
        );
        assert_eq!(
            read(&concept[0], CODE_MEANING).as_deref(),
            Some("Summary"),
            "{label}"
        );
        // The ContentSequence below the root is still present (its Basic
        // action D replaces it with a dummy, it does not remove it).
        assert_eq!(items_of(&anon, CONTENT_SEQUENCE).len(), 1, "{label}");
    }
}

#[test]
fn text_value_carried_by_another_sequence_is_removed() {
    for profile in all_profiles() {
        let label = format!("{profile:?}");
        let (anon, _) = anonymize_object(carried_text_object(), &options(profile))
            .expect("anonymize_object must succeed");
        assert_no_sr_text(&anon, &label);
        // The carrying sequence and its item survive; only the text goes.
        let items = items_of(&anon, REFERENCED_IMAGE_SEQUENCE);
        assert_eq!(items.len(), 1, "{label}");
        assert_eq!(
            read(&items[0], VALUE_TYPE).as_deref(),
            Some("TEXT"),
            "{label}"
        );
    }
}

// ─── The ContentSequence path (already governed by action D) ─────────────────

#[test]
fn content_sequence_text_does_not_survive_any_profile() {
    for profile in all_profiles() {
        let label = format!("{profile:?}");
        let (anon, _) = anonymize_object(sr_content_object(), &options(profile))
            .expect("anonymize_object must succeed");
        assert_no_sr_text(&anon, &label);
        // ContentSequence itself is D-coded in Table E.1-1: present as a
        // dummy (one empty item), never removed outright.
        assert_eq!(items_of(&anon, CONTENT_SEQUENCE).len(), 1, "{label}");
    }
}
