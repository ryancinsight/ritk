//! Frame-qualified Enhanced PET fusion admission at the Part 10 boundary.

use super::super::test_fixture::{
    dynamic_gated, item_with_items, write_dynamic_gated_pet_concatenation, write_pet_instance,
};
use anyhow::Result;
use ritk_dicom::{
    dataset::{Dataset, VR},
    tags, DicomTag as Tag,
};

fn trace() -> tracing::subscriber::DefaultGuard {
    tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_test_writer()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .finish(),
    )
}

const SHARED: Tag = Tag::new(0x5200, 0x9229);
const MEASURES: Tag = Tag::new(0x28, 0x9110);

fn group(obj: &mut Dataset, sequence: Tag, attribute: Tag, value: &str) {
    let mut item = Dataset::new();
    item.put_value(attribute, VR::DS, value);
    item_with_items(obj, sequence, vec![item]);
}

#[test]
fn enhanced_pet_rejects_nonpositive_spacing_without_panicking() -> Result<()> {
    let _trace = trace();
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("pet.dcm");
    for value in [r"0\2", r"2\-1"] {
        tracing::info_span!("arrange", value).in_scope(|| {
            let mut obj =
                dynamic_gated(Tag::new(0x18, 0x9118), Tag::new(0x20, 0x9153), [100., 350.]);
            let mut shared = Dataset::new();
            group(&mut shared, MEASURES, tags::PIXEL_SPACING, value);
            item_with_items(&mut obj, SHARED, vec![shared]);
            write_pet_instance(&obj, &path);
        });
        let result =
            tracing::info_span!("act").in_scope(|| crate::load_enhanced_pet_volumes(&path));
        let _assert = tracing::info_span!("assert").entered();
        let error = result.expect_err("reject the invalid grid");
        assert!(error.to_string().contains("spacing"), "{error:#}");
    }
    Ok(())
}

const FRAMES: Tag = Tag::new(0x5200, 0x9230);
const ORIENTATION: Tag = Tag::new(0x20, 0x9116);
const POSITION: Tag = Tag::new(0x20, 0x9113);
const FOR: Tag = Tag::new(0x20, 0x0052);
const IOP: &str = r"0\1\0\-1\0\0";

fn static_pet(positions: &[&str]) -> Dataset {
    use ritk_dicom::dataset::PrimitiveValue;

    let mut obj = dynamic_gated(Tag::new(0x18, 0x9118), Tag::new(0x20, 0x9153), [100., 350.]);
    for tag in [
        Tag::new(0x20, 0x9221),
        Tag::new(0x20, 0x9222),
        tags::PIXEL_SPACING,
        tags::IMAGE_ORIENTATION_PATIENT,
    ] {
        obj.remove_element(tag);
    }
    obj.put_value(tags::STUDY_INSTANCE_UID, VR::UI, "2.25.323");
    obj.put_value(FOR, VR::UI, "2.25.326");
    obj.put_value(Tag::new(0x28, 8), VR::IS, positions.len().to_string());
    let mut shared = Dataset::new();
    group(&mut shared, MEASURES, tags::PIXEL_SPACING, r"2\4");
    group(
        &mut shared,
        ORIENTATION,
        tags::IMAGE_ORIENTATION_PATIENT,
        IOP,
    );
    item_with_items(&mut obj, SHARED, vec![shared]);
    let frames = positions
        .iter()
        .enumerate()
        .map(|(i, position)| {
            let mut frame = Dataset::new();
            group(&mut frame, POSITION, tags::IMAGE_POSITION_PATIENT, position);
            group(
                &mut frame,
                Tag::new(0x28, 0x9145),
                Tag::new(0x28, 0x1053),
                &(i + 2).to_string(),
            );
            frame
        })
        .collect();
    item_with_items(&mut obj, FRAMES, frames);
    let pixels = (1..=u16::try_from(positions.len()).expect("frame count")).collect::<Vec<_>>();
    obj.put_value(
        Tag::new(0x7fe0, 0x0010),
        VR::OW,
        PrimitiveValue::U16(pixels.into()),
    );
    obj
}

#[test]
fn enhanced_pet_orders_unindexed_planes_with_their_rescale() -> Result<()> {
    let _trace = trace();
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("descending.dcm");
    tracing::info_span!("arrange").in_scope(|| {
        let obj = static_pet(&[r"1\-2\9", r"1\-2\6", r"1\-2\3"]);
        write_pet_instance(&obj, &path);
    });
    let volumes =
        tracing::info_span!("act").in_scope(|| crate::load_enhanced_pet_volumes(&path))?;
    let _assert = tracing::info_span!("assert").entered();
    assert_eq!(volumes.len(), 1);
    let v = &volumes[0];
    assert_eq!(v.data.as_slice(), [3. * 4., 2. * 3., 1. * 2.]);
    assert_eq!(v.origin.to_array(), [1., -2., 3.]);
    assert_eq!(
        v.direction.to_column_major(),
        [0., 0., 1., -1., 0., 0., 0., 1., 0.]
    );
    assert_eq!(v.spacing.to_array(), [3., 2., 4.]);
    Ok(())
}
use crate::{DicomReadBudget, DicomSliceMetadata, EnhancedPetSelection};

const REFERENCE: (&str, &str, &str) = ("2.25.323", "2.25.325", "2.25.326");

fn scan(obj: &Dataset) -> Result<Vec<DicomSliceMetadata>> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("selection.dcm");
    write_pet_instance(obj, &path);
    Ok(crate::scan_dicom_path(path)?.metadata.slices)
}

fn select(members: &[DicomSliceMetadata]) -> Result<EnhancedPetSelection> {
    EnhancedPetSelection::from_instances(members, &DicomReadBudget::DEFAULT)
}

#[test]
fn enhanced_pet_binds_identity_to_retained_members_and_quantitative_buffers() -> Result<()> {
    let _trace = trace();
    let mut members = tracing::info_span!("arrange").in_scope(|| -> Result<_> {
        let dir = tempfile::tempdir()?;
        let [_, second] = write_dynamic_gated_pet_concatenation(dir.path());
        Ok(crate::scan_dicom_path(second)?.metadata.slices)
    })?;
    let _act = tracing::info_span!("act").entered();
    members.reverse();
    let mut selection = select(&members)?;
    let manual = EnhancedPetSelection::new(selection.volumes().to_vec()).expect("four volumes");
    let other = select(&members)?;
    members[1].sop_instance_uid = members[0].sop_instance_uid;
    let mismatched = select(&members)?;
    drop(_act);
    let _assert = tracing::info_span!("assert").entered();
    for index in 0..4 {
        let suv = selection
            .select(index)
            .expect("phase")
            .suv_bw
            .as_ref()
            .expect("SUV");
        assert!(suv.shares_samples_with(&suv.clone()));
        assert!(!suv.shares_samples_with(other.volumes()[index].suv_bw.as_ref().expect("SUV")));
        assert!(selection.selected_has_patient_geometry());
        assert_eq!(selection.selected_spatial_reference(), Some(REFERENCE));
    }
    assert!(!manual.selected_has_patient_geometry());
    assert_eq!(manual.selected_spatial_reference(), None);
    assert!(mismatched.selected_has_patient_geometry());
    assert_eq!(mismatched.selected_spatial_reference(), None);
    Ok(())
}

#[test]
fn enhanced_pet_missing_orientation_withholds_only_the_contributing_gate() -> Result<()> {
    let _trace = trace();
    let members = tracing::info_span!("arrange").in_scope(|| -> Result<_> {
        let mut obj = dynamic_gated(Tag::new(0x18, 0x9118), Tag::new(0x20, 0x9153), [100., 350.]);
        obj.put_value(tags::STUDY_INSTANCE_UID, VR::UI, REFERENCE.0);
        obj.put_value(FOR, VR::UI, REFERENCE.2);
        let mut frames = obj.element(FRAMES)?.items().expect("frames").to_vec();
        for (i, frame) in frames.iter_mut().enumerate() {
            group(frame, MEASURES, tags::PIXEL_SPACING, r"2\2");
            // Source frame zero is the upper plane of the last sorted gate.
            // All phases still have correct top-level orientation for display.
            if i != 0 {
                group(
                    frame,
                    ORIENTATION,
                    tags::IMAGE_ORIENTATION_PATIENT,
                    r"1\0\0\0\1\0",
                );
            }
        }
        item_with_items(&mut obj, FRAMES, frames);
        scan(&obj)
    })?;
    let mut selection = tracing::info_span!("act").in_scope(|| select(&members))?;
    let _assert = tracing::info_span!("assert").entered();
    for index in [3, 0, 1, 2, 3] {
        let phase = selection.select(index).expect("phase remains viewable");
        let data = if index < 2 { [1., 2.] } else { [2., 3.] };
        assert_eq!(phase.data.as_slice(), data);
        assert_eq!(selection.selected_has_patient_geometry(), index != 3);
        assert_eq!(
            selection.selected_spatial_reference(),
            (index != 3).then_some(REFERENCE)
        );
    }
    assert!(selection.select(4).is_none());
    assert_eq!(selection.selected_spatial_reference(), None);
    Ok(())
}
#[test]
fn enhanced_pet_static_planes_must_follow_the_acquired_affine() -> Result<()> {
    let _trace = trace();
    for (points, qualifies, resampled) in [
        (&[r"0\0\6", r"0\0\3", r"0\0\0"][..], true, false),
        (&[r"0\0\0"], false, false),
        (&[r"0\0\0", r"0.0001\0\3"], true, false),
        (&[r"0\0\0", r"0.0001000000001\0\3"], false, false),
        (&[r"0\0\0", r"-0.1\0\3"], false, false),
        // Both gaps are within 1% of the median. The middle plane lies
        // 0.01 mm from its reconstructed depth, beyond DS rounding.
        (&[r"0\0\0", r"0\0\3.01", r"0\0\6"], false, false),
        (&[r"0\0\0", r"0\0\3", r"0\0\9", r"0\0\12"], false, true),
    ] {
        let slices =
            tracing::info_span!("arrange", ?points).in_scope(|| scan(&static_pet(points)))?;
        let selection = tracing::info_span!("act").in_scope(|| select(&slices))?;
        let _assert = tracing::info_span!("assert", ?points).entered();
        assert_eq!(selection.volumes()[0].slice_provenance.is_some(), resampled);
        assert_eq!(selection.selected_has_patient_geometry(), qualifies);
        assert_eq!(
            selection.selected_spatial_reference(),
            qualifies.then_some(REFERENCE)
        );
    }
    Ok(())
}

#[test]
fn enhanced_pet_rejects_inferred_ambiguous_or_invalid_macros() -> Result<()> {
    let _trace = trace();
    let original = static_pet(&[r"1\-2\3", r"1\-2\6"]);
    for case in [
        "missing",
        "duplicate",
        "multiple",
        "bad_vm",
        "scaled",
        "skew",
        "pitch",
        "position",
        "varying",
    ] {
        let slices = tracing::info_span!("arrange", case).in_scope(|| -> Result<_> {
            let mut obj = original.clone();
            let mut shared = obj.element(SHARED)?.items().expect("shared")[0].clone();
            let mut frames = obj.element(FRAMES)?.items().expect("frames").to_vec();
            match case {
                "missing" => {
                    shared.remove_element(MEASURES);
                    obj.put_value(tags::PIXEL_SPACING, VR::DS, r"2\4");
                }
                "duplicate" => group(
                    &mut frames[1],
                    ORIENTATION,
                    tags::IMAGE_ORIENTATION_PATIENT,
                    IOP,
                ),
                "multiple" => {
                    let item =
                        shared.element(ORIENTATION)?.items().expect("orientation")[0].clone();
                    item_with_items(&mut shared, ORIENTATION, vec![item.clone(), item]);
                }
                "bad_vm" => group(
                    &mut shared,
                    ORIENTATION,
                    tags::IMAGE_ORIENTATION_PATIENT,
                    r"0\1\0\-1\0\0\1",
                ),
                "scaled" => group(
                    &mut shared,
                    ORIENTATION,
                    tags::IMAGE_ORIENTATION_PATIENT,
                    r"0\2\0\-1\0\0",
                ),
                "skew" => group(
                    &mut shared,
                    ORIENTATION,
                    tags::IMAGE_ORIENTATION_PATIENT,
                    r"0\1\0\-0.8\0.6\0",
                ),
                "pitch" => {
                    let mut measures =
                        shared.element(MEASURES)?.items().expect("measures")[0].clone();
                    measures.put_value(Tag::new(0x18, 0x88), VR::DS, "4");
                    item_with_items(&mut shared, MEASURES, vec![measures]);
                }
                "position" => {
                    frames[1].remove_element(POSITION);
                    obj.put_value(tags::IMAGE_POSITION_PATIENT, VR::DS, r"1\-2\6");
                }
                "varying" => {
                    shared.remove_element(MEASURES);
                    group(&mut frames[0], MEASURES, tags::PIXEL_SPACING, r"2\4");
                    group(&mut frames[1], MEASURES, tags::PIXEL_SPACING, r"4\2");
                }
                _ => unreachable!(),
            }
            item_with_items(&mut obj, SHARED, vec![shared]);
            item_with_items(&mut obj, FRAMES, frames);
            scan(&obj)
        })?;
        let selection = tracing::info_span!("act").in_scope(|| select(&slices))?;
        let _assert = tracing::info_span!("assert", case).entered();
        assert_eq!(selection.volumes()[0].data.as_slice(), [2., 6.]);
        assert!(!selection.selected_has_patient_geometry(), "{case}");
        assert_eq!(selection.selected_spatial_reference(), None);
    }
    Ok(())
}

#[test]
fn enhanced_pet_geometry_cannot_substitute_for_reference_identity() -> Result<()> {
    let _trace = trace();
    for value in [
        None,
        Some((VR::LO, "2.25.326")),
        Some((VR::UI, "2.25.0326")),
    ] {
        let slices = tracing::info_span!("arrange").in_scope(|| {
            let mut obj = static_pet(&[r"1\-2\3", r"1\-2\6"]);
            obj.remove_element(FOR);
            if let Some((vr, text)) = value {
                obj.put_value(FOR, vr, text);
            }
            scan(&obj)
        })?;
        let selection = tracing::info_span!("act").in_scope(|| select(&slices))?;
        let _assert = tracing::info_span!("assert").entered();
        assert!(selection.selected_has_patient_geometry());
        assert_eq!(selection.selected_spatial_reference(), None);
    }
    Ok(())
}

mod concatenation;
mod coordinates;
mod declarations;
mod origins;
