//! A frame's logical ordinals need not equal the nominal dimension values.

use super::{
    item_with_items, select, trace, write_dynamic_gated_pet_concatenation, write_pet_instance,
    FRAMES, REFERENCE,
};
use crate::{DicomSliceMetadata, EnhancedPetCoordinate};
use anyhow::Result;
use ritk_dicom::{
    dataset::{DicomFile, VR},
    DicomTag as Tag,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Case {
    Consistent,
    MissingOptional,
    Temporal,
    Stack,
    Gate,
    Partial,
}

#[derive(Debug, Clone, Copy)]
enum Pointer {
    Intact,
    Omit(usize),
    Redirect(usize),
}

fn members(case: Case, pointer: Pointer) -> Result<Vec<DicomSliceMetadata>> {
    let directory = tempfile::tempdir()?;
    let paths = write_dynamic_gated_pet_concatenation(directory.path());
    let content_tag = Tag::new(0x20, 0x9111);
    let cycle_tag = Tag::new(0x18, 0x9118);
    let delay = Tag::new(0x20, 0x9153);
    for (member, path) in paths.iter().enumerate() {
        let mut obj = (*DicomFile::open(path)?).clone();
        if let Pointer::Omit(axis) | Pointer::Redirect(axis) = pointer {
            let dimensions = Tag::new(0x20, 0x9222);
            let group = Tag::new(0x20, 0x9167);
            let mut axes = obj
                .element(dimensions)?
                .items()
                .expect("dimensions")
                .to_vec();
            axes[axis].remove_element(group);
            if matches!(pointer, Pointer::Redirect(_)) {
                axes[axis].put_value(group, VR::AT, Tag::new(0x20, 0x9113));
            }
            item_with_items(&mut obj, dimensions, axes);
        }
        let mut frames = obj.element(FRAMES)?.items().expect("frame groups").to_vec();
        for (index, frame) in frames.iter_mut().enumerate() {
            // Upper plane of the last time/gate, stored first.
            let changed = member == 0 && index == 0;
            let mut content =
                frame.element(content_tag)?.items().expect("frame content")[0].clone();
            let temporal = if changed && case == Case::Temporal {
                31_u32
            } else if index < 2 {
                25
            } else {
                15
            };
            let stack = if changed && case == Case::Stack {
                "STACK-B"
            } else {
                "STACK-A"
            };
            content.put_value(Tag::new(0x20, 0x9128), VR::UL, temporal);
            content.put_value(Tag::new(0x20, 0x9056), VR::SH, stack);
            item_with_items(frame, content_tag, vec![content]);
            let mut cycle = frame.element(cycle_tag)?.items().expect("cardiac cycle")[0].clone();
            if changed && case == Case::Gate {
                cycle.put_value(delay, VR::FD, 355.0);
            } else if (changed && case == Case::Partial)
                || (case == Case::MissingOptional && index.is_multiple_of(2))
            {
                cycle.remove_element(delay);
            }
            item_with_items(frame, cycle_tag, vec![cycle]);
        }
        item_with_items(&mut obj, FRAMES, frames);
        write_pet_instance(&obj, path);
    }
    Ok(crate::scan_dicom_path(&paths[0])?.metadata.slices)
}

#[test]
fn enhanced_pet_fusion_requires_consistent_nominal_coordinates_within_each_key() -> Result<()> {
    let _trace = trace();
    for case in [
        Case::Temporal,
        Case::Stack,
        Case::Gate,
        Case::Partial,
        Case::Consistent,
        Case::MissingOptional,
    ] {
        let mut slices =
            tracing::info_span!("arrange", ?case).in_scope(|| members(case, Pointer::Intact))?;
        for _ in 0..2 {
            slices.reverse();
            let mut selection = tracing::info_span!("act").in_scope(|| select(&slices))?;
            let _assert = tracing::info_span!("assert", ?case).entered();
            assert_eq!(selection.volumes().len(), 4);
            for index in [3, 1, 0, 2] {
                let phase = selection.select(index).expect("viewable phase");
                let admitted =
                    index != 3 || matches!(case, Case::Consistent | Case::MissingOptional);
                assert_eq!(
                    phase.data.as_slice(),
                    if index < 2 { [1., 2.] } else { [2., 3.] }
                );
                if admitted {
                    let time = &phase.dimensions[0];
                    let expected = if index < 2 { 15 } else { 25 };
                    assert_eq!(
                        time.coordinate,
                        Some(EnhancedPetCoordinate::TemporalPosition(expected))
                    );
                    assert_eq!(
                        phase.dimensions[1].coordinate,
                        Some(EnhancedPetCoordinate::Label("STACK-A".into()))
                    );
                    assert_eq!(
                        phase.dimensions[2].coordinate.is_none(),
                        case == Case::MissingOptional && index % 2 == 1
                    );
                }
                assert_eq!(
                    selection.selected_spatial_reference(),
                    admitted.then_some(REFERENCE),
                    "{case:?}, phase {index}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn enhanced_pet_missing_or_misdirected_group_cannot_hide_a_dimension_conflict() -> Result<()> {
    let _trace = trace();
    let mut admitted = Vec::new();
    for (axis, case) in [Case::Temporal, Case::Stack, Case::Gate, Case::Consistent]
        .into_iter()
        .enumerate()
    {
        for pointer in [Pointer::Omit(axis), Pointer::Redirect(axis)] {
            let slices = tracing::info_span!("arrange", ?case, ?pointer)
                .in_scope(|| members(case, pointer))?;
            let mut selection = tracing::info_span!("act").in_scope(|| select(&slices))?;
            let _assert = tracing::info_span!("assert", ?case, ?pointer).entered();
            // Both members share the malformed dimension definition. It
            // cannot establish any gate, even with otherwise valid values.
            for index in [3, 0, 1, 2] {
                let phase = selection.select(index).expect("viewable phase");
                assert_eq!(
                    phase.data.as_slice(),
                    if index < 2 { [1., 2.] } else { [2., 3.] }
                );
                if selection.selected_spatial_reference().is_some()
                    || selection.selected_has_patient_geometry()
                {
                    admitted.push((pointer, index));
                }
            }
        }
    }
    assert!(
        admitted.is_empty(),
        "accepted invalid pointers {admitted:?}"
    );
    Ok(())
}
