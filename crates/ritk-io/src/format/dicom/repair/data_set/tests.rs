//! Rewrites applied through a data set and its nested items.

use super::{
    repair_values, repair_values_with_report, RepairError, RepairSummary, UnresolvedRepairCounts,
};
use ritk_dicom::dataset::Dataset;
use ritk_dicom::dataset::Sequence;
use ritk_dicom::dataset::{DataElement, DicomTag, PrimitiveValue, VR};

type TestResult = Result<(), Box<dyn std::error::Error>>;

const STUDY_DATE: DicomTag = DicomTag::new(0x0008, 0x0020);
const STUDY_TIME: DicomTag = DicomTag::new(0x0008, 0x0030);
const STUDY_DESCRIPTION: DicomTag = DicomTag::new(0x0008, 0x1030);
const REFERENCED_SOP_UIDS: DicomTag = DicomTag::new(0x0008, 0x1155);
const REFERENCED_SERIES: DicomTag = DicomTag::new(0x0008, 0x1115);

fn text(tag: DicomTag, vr: VR, value: &str) -> DataElement {
    DataElement::new(tag, vr, PrimitiveValue::from(value))
}

fn sequence(tag: DicomTag, items: Vec<Dataset>) -> Dataset {
    let mut outer = Dataset::new();
    outer.put(DataElement::new(tag, VR::SQ, Sequence::from(items)));
    outer
}

/// The text an element stores, padding included: one entry for joined text,
/// one per value for separate values.
fn stored(object: &Dataset, tag: DicomTag) -> Result<Vec<String>, Box<dyn std::error::Error>> {
    match object.element(tag)?.value().primitive() {
        Some(PrimitiveValue::Str(text)) => Ok(vec![text.clone()]),
        Some(PrimitiveValue::Strs(values)) => Ok(values.to_vec()),
        other => Err(format!("{tag} holds {other:?}, not text").into()),
    }
}

/// Every element of `object`, nested items included. Two data sets holding a
/// sequence never compare equal, because an undefined length equals nothing.
fn rendered(object: &Dataset) -> String {
    format!("{object:?}")
}

#[test]
fn values_are_rewritten_in_every_item_and_other_elements_are_untouched() -> TestResult {
    let mut first = Dataset::new();
    first.put(text(STUDY_TIME, VR::TM, "10:20:30.5"));
    first.put(text(REFERENCED_SOP_UIDS, VR::UI, "1.02.3\\1.2.4\\1.2.05"));
    let mut second = Dataset::new();
    second.put(text(STUDY_TIME, VR::TM, "11:00"));
    let mut object = sequence(REFERENCED_SERIES, vec![first, second]);
    object.put(text(STUDY_DATE, VR::DA, "1994.07.21 "));
    object.put(text(STUDY_DESCRIPTION, VR::LO, "1994.07.21"));

    let summary = repair_values(&mut object)?;

    assert_eq!(
        summary,
        RepairSummary {
            dates: 1,
            times: 2,
            uids: 2
        }
    );
    assert_eq!(stored(&object, STUDY_DATE)?, ["19940721"]);
    assert_eq!(object.element(STUDY_DATE)?.vr(), VR::DA);
    assert_eq!(stored(&object, STUDY_DESCRIPTION)?, ["1994.07.21"]);
    let items = object
        .element(REFERENCED_SERIES)?
        .items()
        .ok_or("the sequence lost its items")?;
    assert_eq!(stored(&items[0], STUDY_TIME)?, ["102030.5"]);
    assert_eq!(
        stored(&items[0], REFERENCED_SOP_UIDS)?,
        ["1.2.3\\1.2.4\\1.2.5"]
    );
    assert_eq!(stored(&items[1], STUDY_TIME)?, ["1100"]);
    Ok(())
}

#[test]
fn separate_values_stay_separate_and_unrewritten_ones_keep_their_bytes() -> TestResult {
    let mut object = Dataset::new();
    object.put(DataElement::new(
        REFERENCED_SOP_UIDS,
        VR::UI,
        PrimitiveValue::Strs(
            ["1.02.3", "1.2.4\0", "1.2.5 "]
                .into_iter()
                .map(String::from)
                .collect(),
        ),
    ));

    let summary = repair_values(&mut object)?;

    assert_eq!(summary.uids, 2);
    assert_eq!(
        stored(&object, REFERENCED_SOP_UIDS)?,
        ["1.2.3", "1.2.4\0", "1.2.5"]
    );
    Ok(())
}

#[test]
fn a_nontext_time_is_preserved() -> TestResult {
    let mut object = Dataset::new();
    let time = PrimitiveValue::from(102030u32);
    object.put(DataElement::new(STUDY_TIME, VR::TM, time.clone()));

    let summary = repair_values(&mut object)?;

    assert_eq!(summary, RepairSummary::default());
    assert_eq!(object.element(STUDY_TIME)?.value().primitive(), Some(&time));
    Ok(())
}

#[test]
fn a_conformant_data_set_is_returned_unchanged() -> TestResult {
    let mut item = Dataset::new();
    item.put(text(REFERENCED_SOP_UIDS, VR::UI, "1.2.3\\1.2.4"));
    let mut object = sequence(REFERENCED_SERIES, vec![item]);
    object.put(text(STUDY_DATE, VR::DA, "19940721 "));
    object.put(text(STUDY_TIME, VR::TM, "1020"));
    let before = rendered(&object);

    let summary = repair_values(&mut object)?;

    assert_eq!(summary, RepairSummary::default());
    assert_eq!(rendered(&object), before);
    Ok(())
}

/// A date held `depth` sequences below the root.
fn date_nested(depth: usize) -> Dataset {
    let mut object = Dataset::new();
    object.put(text(STUDY_DATE, VR::DA, "1994.07.21"));
    (0..depth).fold(object, |inner, _| sequence(REFERENCED_SERIES, vec![inner]))
}

#[test]
fn the_deepest_addressable_item_is_repaired_and_one_level_more_is_refused() -> TestResult {
    let mut deepest = date_nested(254);
    assert_eq!(
        repair_values(&mut deepest)?,
        RepairSummary {
            dates: 1,
            ..RepairSummary::default()
        }
    );

    let mut too_deep = date_nested(255);
    let before = rendered(&too_deep);
    assert_eq!(
        repair_values(&mut too_deep),
        Err(RepairError::NestedTooDeep { limit: 254 })
    );
    assert_eq!(rendered(&too_deep), before);
    Ok(())
}

#[test]
fn clock_repairs_are_idempotent_and_ambiguous_values_are_preserved() -> TestResult {
    let mut object = Dataset::new();
    object.put(text(
        STUDY_TIME,
        VR::TM,
        " 10:20:30. \\235960\\102030.1234560\\1020.5\\246000",
    ));

    let summary = repair_values(&mut object)?;
    assert_eq!(summary.times, 2);
    assert_eq!(
        stored(&object, STUDY_TIME)?,
        ["102030\\235960\\102030.123456\\1020.5\\246000"]
    );
    assert_eq!(repair_values(&mut object)?, RepairSummary::default());
    Ok(())
}

#[test]
fn unresolved_values_are_counted_without_changing_them_or_blank_components() -> TestResult {
    let mut object = Dataset::new();
    object.put(text(STUDY_DATE, VR::DA, "19940230"));
    object.put(text(
        STUDY_TIME,
        VR::TM,
        "\\102030\\1:2:3\\1020.5\\102030.1234567\\246000\\ ",
    ));
    object.put(text(REFERENCED_SOP_UIDS, VR::UI, "1..2"));
    let mut item = Dataset::new();
    item.put(DataElement::new(
        STUDY_TIME,
        VR::TM,
        PrimitiveValue::from(102030_u32),
    ));
    object.put(DataElement::new(
        REFERENCED_SERIES,
        VR::SQ,
        Sequence::from(vec![item]),
    ));

    let report = repair_values_with_report(&mut object)?;
    assert_eq!(report.rewritten.times, 1);
    assert_eq!(
        report.unresolved,
        UnresolvedRepairCounts {
            dates: 1,
            times: 3,
            uids: 1,
            nontext_elements: 1,
        }
    );
    assert_eq!(
        stored(&object, STUDY_TIME)?,
        ["\\102030\\010203\\1020.5\\102030.1234567\\246000\\ "]
    );
    let before = rendered(&object);
    let again = repair_values_with_report(&mut object)?;
    assert_eq!(again.rewritten, RepairSummary::default());
    assert_eq!(again.unresolved, report.unresolved);
    assert_eq!(rendered(&object), before);
    Ok(())
}

#[test]
fn unresolved_locations_identify_nested_items_and_joined_components() -> TestResult {
    use super::super::{repair_values_with_locations, RepairSequenceItem};

    let mut object = Dataset::new();
    object.put(text(STUDY_TIME, VR::TM, "102030\\ \\1020.5\\1:2:3\\246000"));
    let mut first = Dataset::new();
    first.put(text(STUDY_TIME, VR::TM, "102030"));
    let mut second = Dataset::new();
    second.put(DataElement::new(
        STUDY_TIME,
        VR::TM,
        PrimitiveValue::from(102030_u32),
    ));
    second.put(text(STUDY_DATE, VR::DA, "19940230"));
    object.put(DataElement::new(
        REFERENCED_SERIES,
        VR::SQ,
        Sequence::from(vec![first, second]),
    ));
    let mut locations = Vec::new();
    let report = repair_values_with_locations(&mut object, |location| {
        locations.push((
            location.sequence_items.to_vec(),
            location.tag,
            location.vr,
            location.component_index,
        ));
    })?;

    assert_eq!(report.rewritten.times, 1);
    assert_eq!(report.unresolved.times, 2);
    assert_eq!(report.unresolved.dates, 1);
    assert_eq!(report.unresolved.nontext_elements, 1);
    let nested = vec![RepairSequenceItem {
        sequence_tag: REFERENCED_SERIES,
        item_index: 1,
    }];
    assert_eq!(locations.len(), 4);
    assert!(locations.contains(&(Vec::new(), STUDY_TIME, VR::TM, Some(2))));
    assert!(locations.contains(&(Vec::new(), STUDY_TIME, VR::TM, Some(4))));
    assert!(locations.contains(&(nested.clone(), STUDY_DATE, VR::DA, Some(0))));
    assert!(locations.contains(&(nested, STUDY_TIME, VR::TM, None)));
    assert_eq!(
        stored(&object, STUDY_TIME)?,
        ["102030\\ \\1020.5\\010203\\246000"]
    );
    Ok(())
}

#[test]
fn rejected_repair_depth_emits_no_provisional_locations_or_mutations() {
    use super::super::repair_values_with_locations;

    let mut object = date_nested(255);
    object.put(text(STUDY_DATE, VR::DA, "1994.07.21"));
    object.put(text(STUDY_TIME, VR::TM, "246000"));
    let before = rendered(&object);
    let mut notifications = 0;

    assert_eq!(
        repair_values_with_locations(&mut object, |_| notifications += 1),
        Err(RepairError::NestedTooDeep { limit: 254 })
    );
    assert_eq!(notifications, 0);
    assert_eq!(rendered(&object), before);
}

#[test]
fn existing_original_attributes_are_not_repaired_as_live_metadata() -> TestResult {
    use super::super::protection::ORIGINAL_ATTRIBUTES;
    let mut prior = Dataset::new();
    prior.put(text(STUDY_DATE, VR::DA, "1994.07.21"));
    prior.put(text(STUDY_TIME, VR::TM, "10:20:30"));
    let before = rendered(&prior);
    let mut object = sequence(ORIGINAL_ATTRIBUTES, vec![prior]);
    object.put(text(STUDY_DATE, VR::DA, "1994.07.22"));
    let report = repair_values_with_report(&mut object)?;
    assert_eq!(report.rewritten.dates, 1);
    assert_eq!(report.rewritten.times, 0);
    assert_eq!(report.unresolved, UnresolvedRepairCounts::default());
    let history = object
        .element(ORIGINAL_ATTRIBUTES)?
        .items()
        .ok_or("history missing")?;
    assert_eq!(rendered(&history[0]), before);
    assert_eq!(stored(&object, STUDY_DATE)?, ["19940722"]);
    Ok(())
}

#[test]
fn nested_signatures_protect_the_entire_dataset_before_mutation() -> TestResult {
    for tag in [
        DicomTag::new(0x4ffe, 0x0001),
        DicomTag::new(0xfffa, 0xfffa),
    ] {
        let signed = sequence(tag, vec![Dataset::new()]);
        let mut object = sequence(REFERENCED_SERIES, vec![signed]);
        object.put(text(STUDY_DATE, VR::DA, "1994.07.22"));
        let before = rendered(&object);
        let mut emitted = 0;
        let result = super::repair_values_with_locations(&mut object, |_| emitted += 1);
        assert_eq!(result, Err(RepairError::SignatureProtected));
        assert_eq!(emitted, 0);
        assert_eq!(rendered(&object), before);
    }
    Ok(())
}
