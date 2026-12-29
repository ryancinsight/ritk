//! A projection can carry the same affine as an acquired axial stack.
use super::*;
use crate::format::dicom::multiframe::test_fixture::mapping;
use aequitas::systems::si::units::GramPerCubicCentimeter;
use ritk_dicom::dataset::Value;

const PROPERTIES: Tag = Tag::new(0x8, 0x9206);
const PET_FRAME_TYPE: Tag = Tag::new(0x18, 0x9751);

fn items(obj: &mut Dataset, sequence: Tag) -> &mut [Dataset] {
    let Value::Sequence(seq) = obj.get_mut(sequence).expect("fixture").value_mut() else {
        panic!("expected SQ")
    };
    seq.items_mut()
}

#[test]
fn enhanced_pet_rejects_non_volume_properties_on_either_scope() -> Result<()> {
    let _trace = trace();
    for scope in [None, Some(SHARED), Some(FRAMES)] {
        for value in ["VOLUME", "DISTORTED", "SAMPLED", "UNKNOWN"] {
            let members = tracing::info_span!("arrange", ?scope, value).in_scope(|| {
                let mut obj = static_pet(&[r"0\0\4", r"0\0\7"]);
                if let Some(tag) = scope {
                    let mut kind = Dataset::new();
                    kind.put_value(PROPERTIES, VR::CS, value);
                    let group = items(&mut obj, tag).last_mut().expect("functional group");
                    item_with_items(group, PET_FRAME_TYPE, vec![kind]);
                    obj.put_value(PROPERTIES, VR::CS, "VOLUME");
                } else {
                    obj.put_value(PROPERTIES, VR::CS, value);
                }
                scan(&obj)
            })?;
            let selection = tracing::info_span!("act").in_scope(|| select(&members))?;
            let _assert = tracing::info_span!("assert").entered();
            assert_eq!(
                selection.selected_spatial_reference(),
                (value == "VOLUME").then_some(REFERENCE),
                "{scope:?} {value}"
            );
        }
    }
    Ok(())
}

#[test]
fn enhanced_pet_current_and_legacy_ucum_body_weight_suv_codes_are_distinct_from_other_units(
) -> Result<()> {
    let _trace = trace();
    for (unit, expected) in [
        ("g/ml{SUVbw}", true),
        ("{SUVbw}g/ml", true),
        ("g/ml{SUVlbm}", false),
        ("g/ml", false),
    ] {
        let members = tracing::info_span!("arrange", unit).in_scope(|| {
            let mut obj = static_pet(&[r"0\0\4", r"0\0\7"]);
            for frame in items(&mut obj, FRAMES) {
                let law = mapping(unit, Some(vec![0.25, 1.5, 2., 4.]));
                item_with_items(frame, Tag::new(0x40, 0x9096), vec![law]);
            }
            scan(&obj)
        })?;
        let selection = tracing::info_span!("act").in_scope(|| select(&members))?;
        let _assert = tracing::info_span!("assert").entered();
        let measured = selection.volumes()[0].suv_bw.as_ref().map(|suv| {
            [0, 1].map(|i| {
                suv.at(i)
                    .expect("sample")
                    .in_unit::<GramPerCubicCentimeter>()
            })
        });
        assert_eq!(measured, expected.then_some([0.25, 1.5]), "{unit}");
    }
    Ok(())
}
