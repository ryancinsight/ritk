//! Only an identified, single-frame classic MR instance can describe a
//! timepoint of a series without introducing a temporal frame dimension.
use super::{classify_sop_class, Dataset, DicomTag, SopClassKind};

pub(super) fn classic_timepoint(obj: &Dataset, count: u32) -> bool {
    let scalar = |tag| obj.get(tag)?.to_str().ok()?.trim().parse::<u32>().ok();
    let frames = DicomTag::new(0x28, 8);
    obj.get(ritk_dicom::tags::SOP_CLASS_UID)
        .and_then(|e| e.to_str().ok())
        .is_some_and(|s| {
            classify_sop_class(s.trim_end_matches(['\0', ' '])) == SopClassKind::MrImageStorage
        })
        && (obj.get(frames).is_none() || scalar(frames) == Some(1))
        && scalar(DicomTag::new(0x20, 0x100)).is_some_and(|i| (1..=count).contains(&i))
}

#[test]
fn temporal_count_requires_one_identified_classic_mr_timepoint() {
    use ritk_dicom::dataset::VR;
    let path = std::path::Path::new("timepoint.dcm");
    let mut obj = Dataset::new();
    obj.put_value(
        ritk_dicom::tags::SOP_CLASS_UID,
        VR::UI,
        "1.2.840.10008.5.1.4.1.1.4",
    );
    obj.put_value(DicomTag::new(0x20, 0x105), VR::IS, "4");
    let accepted = |d: &Dataset| super::reject_temporal_organization(path, d).is_ok();
    assert!(!accepted(&obj));
    for (id, expected) in [("0", false), ("5", false), ("1\\2", false), ("4", true)] {
        obj.put_value(DicomTag::new(0x20, 0x100), VR::IS, id);
        assert_eq!(accepted(&obj), expected);
    }
    obj.put_value(DicomTag::new(0x28, 8), VR::IS, "2");
    assert!(!accepted(&obj));
    obj.put_value(DicomTag::new(0x28, 8), VR::IS, "1");
    assert!(accepted(&obj));
    obj.put_value(
        ritk_dicom::tags::SOP_CLASS_UID,
        VR::UI,
        "1.2.840.10008.5.1.4.1.1.4.1",
    );
    assert!(!accepted(&obj));
}
