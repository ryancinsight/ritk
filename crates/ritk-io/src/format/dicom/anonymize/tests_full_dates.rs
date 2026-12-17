//! The Retain Longitudinal Temporal Information with Full Dates Option
//! (PS3.15 E.3.6.1) in the profiles that keep study dates (#1365).
//!
//! Basic and BasicReplaceUids keep the Study, Series and Acquisition dates, so
//! they also keep the dates and times the option marks K in Table E.1-1. A PET
//! copy then keeps the injection and decay-correction times its SUV
//! calibration reads (`reader/pet_calibration.rs`,
//! `multiframe/enhanced_pet.rs`). Aggressive and Enhanced keep no dates and
//! apply the Basic codes: X removes, D replaces with a dummy.

use super::tests_verify::build_object;
use super::{anonymize_object, AnonymizationProfile, AnonymizeOptions};
use ritk_dicom::dataset::{DataElement, Dataset, DicomTag, PrimitiveValue, Sequence, Value, VR};

type TestResult = Result<(), Box<dyn std::error::Error>>;

const RADIOPHARMACEUTICAL_INFORMATION: DicomTag = DicomTag::new(0x0054, 0x0016);
const PER_FRAME_FUNCTIONAL_GROUPS: DicomTag = DicomTag::new(0x5200, 0x9230);
const FRAME_CONTENT: DicomTag = DicomTag::new(0x0020, 0x9111);
/// Radiopharmaceutical Start DateTime and Start Time (X, K).
const START_DATETIME: (DicomTag, VR, &str) =
    (DicomTag::new(0x0018, 0x1078), VR::DT, "20240102081500");
const START_TIME: (DicomTag, VR, &str) = (DicomTag::new(0x0018, 0x1072), VR::TM, "081500");
/// Decay Correction DateTime (D, K).
const DECAY_CORRECTION: (DicomTag, VR, &str) =
    (DicomTag::new(0x0018, 0x9701), VR::DT, "20240102090000");
/// Frame Reference DateTime and Frame Acquisition DateTime (D, K).
const FRAME_REFERENCE: (DicomTag, VR, &str) =
    (DicomTag::new(0x0018, 0x9151), VR::DT, "20240102090000");
const FRAME_ACQUISITION: (DicomTag, VR, &str) =
    (DicomTag::new(0x0018, 0x9074), VR::DT, "20240102090500");

fn element((tag, vr, value): (DicomTag, VR, &str)) -> DataElement {
    DataElement::new(tag, vr, PrimitiveValue::from(value))
}

fn sequence(tag: DicomTag, item: Dataset) -> DataElement {
    DataElement::new(tag, VR::SQ, Value::Sequence(Sequence::from(vec![item])))
}

/// The first item of the sequence `tag` in `dataset`.
fn item(dataset: &Dataset, tag: DicomTag) -> Option<&Dataset> {
    dataset.get(tag)?.items()?.first()
}

/// The values of the SUV timing attributes in an anonymized PET copy,
/// `None` where an attribute is absent.
fn anonymized_timing(profile: AnonymizationProfile) -> Result<Vec<Option<String>>, String> {
    let mut object = build_object("2.25.13650", "2.25.13651", "2.25.13652");
    object.put(element(DECAY_CORRECTION));
    object.put(sequence(
        RADIOPHARMACEUTICAL_INFORMATION,
        Dataset::from_elements([element(START_DATETIME), element(START_TIME)]),
    ));
    let content = Dataset::from_elements([element(FRAME_REFERENCE), element(FRAME_ACQUISITION)]);
    object.put(sequence(
        PER_FRAME_FUNCTIONAL_GROUPS,
        Dataset::from_elements([sequence(FRAME_CONTENT, content)]),
    ));
    let options = AnonymizeOptions::with_fresh_salt(profile).map_err(|e| e.to_string())?;
    let (output, _) = anonymize_object(object, &options).map_err(|e| e.to_string())?;
    let text = |dataset: Option<&Dataset>, tag: DicomTag| {
        dataset
            .and_then(|dataset| dataset.get(tag))
            .and_then(|element| element.to_str().ok())
            .map(|text| text.trim_end_matches(['\0', ' ']).to_owned())
    };
    let isotope = item(&output, RADIOPHARMACEUTICAL_INFORMATION);
    let frame =
        item(&output, PER_FRAME_FUNCTIONAL_GROUPS).and_then(|frame| item(frame, FRAME_CONTENT));
    Ok(vec![
        text(isotope, START_DATETIME.0),
        text(isotope, START_TIME.0),
        text(Some(&output), DECAY_CORRECTION.0),
        text(frame, FRAME_REFERENCE.0),
        text(frame, FRAME_ACQUISITION.0),
    ])
}

const SOURCE: [&str; 5] = [
    START_DATETIME.2,
    START_TIME.2,
    DECAY_CORRECTION.2,
    FRAME_REFERENCE.2,
    FRAME_ACQUISITION.2,
];

#[test]
fn date_retaining_profiles_keep_the_pet_suv_timing() -> TestResult {
    for profile in [
        AnonymizationProfile::Basic,
        AnonymizationProfile::BasicReplaceUids,
    ] {
        let expected: Vec<Option<String>> = SOURCE
            .iter()
            .map(|value| Some((*value).to_owned()))
            .collect();
        assert_eq!(anonymized_timing(profile.clone())?, expected, "{profile:?}");
    }
    Ok(())
}

#[test]
fn profiles_without_retained_dates_still_discard_the_pet_suv_timing() -> TestResult {
    for profile in [
        AnonymizationProfile::Aggressive,
        AnonymizationProfile::Enhanced,
    ] {
        let timing = anonymized_timing(profile.clone())?;
        // X removes the radiopharmaceutical start; D leaves a dummy.
        assert_eq!(timing[..2], [None, None], "{profile:?}");
        for (value, source) in timing.iter().zip(SOURCE).skip(2) {
            assert!(
                value.as_deref().is_some_and(|value| value != source),
                "{profile:?}: {value:?} for source {source}"
            );
        }
    }
    Ok(())
}
