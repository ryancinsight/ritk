//! Owned single-member classification and storage lifetime.
use super::*;
use crate::DicomReadBudget;
use anyhow::Result;

#[test]
fn owned_scalar_obeys_exact_bounds_and_does_not_cache_by_path() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("member.dcm");
    for value in [400, 900] {
        let mut samples = [value; 16];
        samples[9] = 100;
        padding::write_enhanced_ct_dataset(&path, padding::enhanced_ct(false, None, &samples));
        let bytes = std::fs::read(&path)?;
        std::fs::remove_file(&path)?;
        let budget = |retained, decoded| {
            DicomReadBudget::try_new(DicomReadBudget::DEFAULT.parser(), retained, decoded)
        };
        // Sixteen f32 samples plus one packed padding word.
        let len = bytes.len();
        assert!(
            InspectedDicomMember::inspect(&path, bytes.clone(), &budget(len - 1, 72)?).is_err()
        );
        let short = InspectedDicomMember::inspect(&path, bytes.clone(), &budget(len, 71)?)?;
        assert!(short.decode_scalar().is_err());
        let member = InspectedDicomMember::inspect(&path, bytes, &budget(len, 72)?)?;
        assert_eq!(member.frames(), 2);
        let (volume, source) = member.decode_scalar()?;
        assert_eq!(source.n_frames, 2);
        assert_eq!(volume.shape, [2, 2, 4]);
        assert_eq!(volume.data.len(), 16);
        for (i, &sample) in samples.iter().enumerate() {
            let expected = f32::from(i16::try_from(sample - 1024)?);
            assert_eq!(volume.data[i].to_bits(), expected.to_bits());
            assert_eq!(volume.padding.is_padding(i), Some(i == 9));
        }
    }
    Ok(())
}

#[test]
fn other_readers_get_the_original_allocation_back() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("member.dcm");
    for (frames, channels) in [("1", 1_u16), ("2", 3)] {
        let mut obj = padding::enhanced_ct(false, None, &[123; 16]);
        obj.put(DataElement::new(
            DicomTag::new(0x28, 8),
            VR::IS,
            PrimitiveValue::from(frames),
        ));
        obj.put(DataElement::new(
            DicomTag::new(0x28, 2),
            VR::US,
            PrimitiveValue::from(channels),
        ));
        padding::write_enhanced_ct_dataset(&path, obj);
        let mut bytes = std::fs::read(&path)?;
        bytes.reserve(4096);
        let address = bytes.as_ptr();
        let original = bytes.clone();
        let member = InspectedDicomMember::inspect(&path, bytes, &DicomReadBudget::DEFAULT)?;
        assert_eq!(member.frames(), frames.parse::<usize>()?);
        assert_eq!(member.samples_per_pixel(), usize::from(channels));
        let returned = member.into_bytes();
        assert_eq!(returned.as_ptr(), address);
        assert_eq!(returned, original);
    }
    Ok(())
}

#[test]
fn repaired_age_cannot_admit_a_scalar_volume() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("member.dcm");
    let mut obj = padding::enhanced_ct(false, None, &[123; 16]);
    obj.put(DataElement::new(
        DicomTag::new(0x10, 0x1010),
        VR::AS,
        PrimitiveValue::from("040Y"),
    ));
    // The compatibility rule is confined to classic CT and MR. Use a
    // classic CT class in both headers, retaining the two-frame declaration.
    let class = "1.2.840.10008.5.1.4.1.1.2";
    obj.put(DataElement::new(
        DicomTag::new(8, 0x16),
        VR::UI,
        PrimitiveValue::from(class),
    ));
    let mut bytes = Vec::new();
    obj.with_meta(
        FileMetaBuilder::new()
            .media_storage_sop_class_uid(class)
            .media_storage_sop_instance_uid("2.25.1305.2")
            .transfer_syntax("1.2.840.10008.1.2.1"),
    )?
    .write_all(&mut bytes)?;
    let pos = bytes
        .windows(4)
        .position(|s| s == b"040Y")
        .expect("age field");
    bytes[pos] = 0xff;
    assert_eq!(read_multiframe_info_from_bytes(&path, &bytes)?.n_frames, 2);
    assert!(load_dicom_multiframe_flat_from_bytes(&path, &bytes).is_err());
    let member = InspectedDicomMember::inspect(&path, bytes, &DicomReadBudget::DEFAULT)?;
    assert!(member.decode_scalar().is_err());
    Ok(())
}
