//! Frame-qualified Enhanced PET fusion admission at the Part 10 boundary.

use super::super::test_fixture::{dynamic_gated, item_with_items, write_pet_instance};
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
