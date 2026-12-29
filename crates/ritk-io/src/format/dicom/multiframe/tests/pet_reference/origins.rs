//! Retained per-plane origins for sub-pitch differences in Enhanced PET.

use super::{
    group, item_with_items, scan, static_pet, trace, write_dynamic_gated_pet_concatenation,
    write_pet_instance, FRAMES, POSITION,
};
use crate::{DicomReadBudget, DicomSliceMetadata, EnhancedPetSelection};
use anyhow::Result;
use ritk_dicom::{
    dataset::{DicomFile, VR},
    tags, DicomTag as Tag,
};

fn decode(members: &[DicomSliceMetadata], bytes: usize) -> Result<EnhancedPetSelection> {
    let b = DicomReadBudget::DEFAULT;
    let budget = DicomReadBudget::try_new(b.parser(), b.max_retained_bytes(), bytes)?;
    EnhancedPetSelection::from_instances(members, &budget)
}

fn phases() -> Result<Vec<DicomSliceMetadata>> {
    let dir = tempfile::tempdir()?;
    let [first, second] = write_dynamic_gated_pet_concatenation(dir.path());
    // The upper frames precede the lower frames, with the last gate first.
    // Every phase contains one stored 2, so every mask retains one word.
    for path in [&first, &second] {
        let mut obj = (*DicomFile::open(path)?).clone();
        obj.put_value(Tag::new(0x28, 0x0120), VR::US, 2_u16);
        if path == &first {
            let mut frames = obj.element(FRAMES)?.items().expect("frames").to_vec();
            for (frame, point) in frames
                .iter_mut()
                .zip([r"0.00004\-0.00003\7", r"-0.00001\0\7"])
            {
                group(frame, POSITION, tags::IMAGE_POSITION_PATIENT, point);
            }
            item_with_items(&mut obj, FRAMES, frames);
        }
        write_pet_instance(&obj, path);
    }
    let mut members = crate::scan_dicom_path(second)?.metadata.slices;
    members.reverse();
    Ok(members)
}

#[test]
fn enhanced_pet_charges_origins_across_the_phase_set() -> Result<()> {
    let _trace = trace();
    let members = tracing::info_span!("arrange").in_scope(phases)?;
    // Four two-sample display/SUV volumes and four packed words. Only
    // the last two phases depart from their affine, by < 1e-4 mm.
    let payload = 4 * (2 * 2 * size_of::<f32>() + size_of::<u64>()) + 2 * 2 * size_of::<[f64; 3]>();
    let act = tracing::info_span!("act").entered();
    let short = decode(&members, payload - 1);
    let selection = decode(&members, payload)?;
    drop(act);
    let _assert = tracing::info_span!("assert").entered();
    let error = short.expect_err("one byte short for measured plane origins");
    assert!(
        error.to_string().contains("decoded-byte budget"),
        "{error:#}"
    );
    assert_eq!(selection.volumes().len(), 4);
    Ok(())
}

#[test]
fn enhanced_pet_selected_frame_origin_tracks_retained_phase_and_permutation() -> Result<()> {
    let _trace = trace();
    let members = tracing::info_span!("arrange").in_scope(phases)?;
    let mut selection = tracing::info_span!("act").in_scope(|| super::select(&members))?;
    drop(members);
    let _assert = tracing::info_span!("assert").entered();
    let initial = selection.clone();
    let upper = [
        [0., 0., 7.],
        [0., 0., 7.],
        [-0.00001, 0., 7.],
        [0.00004, -0.00003, 7.],
    ];
    for phase in [3, 1, 2, 0, 3] {
        let v = selection.select(phase).expect("retained phase");
        assert_eq!(v.origin.to_array(), [0., 0., 4.]);
        assert_eq!(v.spacing.to_array(), [3., 2., 2.]);
        assert!(selection.selected_has_patient_geometry());
        assert_eq!(selection.selected_frame_origin(0), Some([0., 0., 4.]));
        assert_eq!(selection.selected_frame_origin(1), Some(upper[phase]));
        assert_eq!(selection.selected_frame_origin(2), None);
        assert_eq!(selection.selected_frame_origin(usize::MAX), None);
        assert_eq!(selection.selected_padding().is_padding(1), Some(phase < 2));
    }
    assert!(selection.select(4).is_none());
    assert_eq!(selection.selected_frame_origin(1), Some(upper[3]));
    assert_eq!(initial.selected_frame_origin(1), Some(upper[0]));
    let manual = EnhancedPetSelection::new(selection.volumes().to_vec()).expect("phases");
    assert_eq!(manual.selected_frame_origin(0), None);
    Ok(())
}

#[test]
fn enhanced_pet_origins_preserve_decimal_coordinates_in_depth_order() -> Result<()> {
    let _trace = trace();
    // The middle z is off the nominal grid by 1e-5 mm. 1.973 mm also
    // distinguishes a direct DS parse from a round trip through metres.
    let members = tracing::info_span!("arrange").in_scope(|| {
        scan(&static_pet(&[
            r"1.973\-2\9",
            r"1.973\-2\3",
            r"1.973\-2\6.00001",
        ]))
    })?;
    let selection = tracing::info_span!("act").in_scope(|| super::select(&members))?;
    let _assert = tracing::info_span!("assert").entered();
    assert_eq!(selection.volumes()[0].data.as_slice(), [6., 12., 2.]);
    for (depth, z) in [3., 6.00001, 9.].into_iter().enumerate() {
        assert_eq!(
            selection.selected_frame_origin(depth),
            Some([1.973, -2., z])
        );
    }
    Ok(())
}

#[test]
fn enhanced_pet_regularity_and_admission_control_origin_storage() -> Result<()> {
    let _trace = trace();
    for (middle, expected) in [(r"1\-2\6", Some([1., -2., 6.])), (r"1\-2\6.01", None)] {
        let members = tracing::info_span!("arrange")
            .in_scope(|| scan(&static_pet(&[r"1\-2\9", middle, r"1\-2\3"])))?;
        // Only the reader's existing sample arrays and mask preflight fit.
        let payload = 3 * 2 * size_of::<f32>() + size_of::<u64>();
        let selection = tracing::info_span!("act").in_scope(|| decode(&members, payload))?;
        let _assert = tracing::info_span!("assert").entered();
        assert_eq!(
            selection.selected_has_patient_geometry(),
            expected.is_some()
        );
        assert_eq!(selection.selected_frame_origin(1), expected);
    }
    Ok(())
}

#[test]
fn enhanced_pet_regular_origin_follows_the_negative_patient_axis() -> Result<()> {
    let _trace = trace();
    let members = tracing::info_span!("arrange").in_scope(|| -> Result<_> {
        let mut obj = static_pet(&[r"-2\9\-3", r"2\9\-3", r"0\9\-3"]);
        let mut shared = obj.element(super::SHARED)?.items().expect("shared")[0].clone();
        // The row/column direction cosine cross product is negative X.
        group(
            &mut shared,
            super::ORIENTATION,
            tags::IMAGE_ORIENTATION_PATIENT,
            r"0\0\1\0\1\0",
        );
        item_with_items(&mut obj, super::SHARED, vec![shared]);
        scan(&obj)
    })?;
    let payload = 3 * 2 * size_of::<f32>() + size_of::<u64>();
    let selection = tracing::info_span!("act").in_scope(|| decode(&members, payload))?;
    let _assert = tracing::info_span!("assert").entered();
    assert_eq!(selection.volumes()[0].data.as_slice(), [6., 12., 2.]);
    for (depth, x) in [2., 0., -2.].into_iter().enumerate() {
        assert_eq!(selection.selected_frame_origin(depth), Some([x, 9., -3.]));
    }
    Ok(())
}
