//! Real acquisitions remain outside the repository. The qualification driver
//! derives the reference from the classic source files before launching us.
use super::*;
use std::env::var;

#[test]
#[ignore = "requires verified external TCIA files via scripts/qualify_pet/regions.py"]
fn open_fdg_native_regions() -> Result<()> {
    let _trace = crate::tests::trace();
    let folder = std::path::PathBuf::from(var("RITK_PET_STUDY")?);
    let pet = var("RITK_PET_UID")?;
    let ct = var("RITK_CT_UID")?;
    for (first, second, centre, name, mean, max) in [
        (
            &pet,
            &ct,
            200.,
            "Primary",
            var("RITK_PRIMARY_MEAN")?,
            var("RITK_PRIMARY_MAX")?,
        ),
        (
            &ct,
            &pet,
            256.,
            "Fused",
            var("RITK_FUSED_MEAN")?,
            var("RITK_FUSED_MAX")?,
        ),
    ] {
        let mut session = tracing::info_span!("arrange", name)
            .in_scope(|| pet_comparison(&folder, first, second))?;
        // More than one screen pixel per source pixel. Rounding the pointer
        // position leaves both edges between the same neighbouring centres.
        session.handle_events(&[WindowEvent::Resized {
            width: 2304,
            height: 1024,
        }])?;
        let lines = tracing::info_span!("act", name).in_scope(|| {
            draw(
                &mut session,
                2,
                ToolKind::RoiRect,
                [[centre - 8.; 2], [centre + 8.; 2]],
            )
        })?;
        let _assert = tracing::info_span!("assert", name).entered();
        assert_eq!(
            &lines[1..],
            [
                format!("{name} SUVbw mean {mean} g/mL"),
                format!("{name} SUVbw max {max} n=256/256"),
            ]
        );
    }
    Ok(())
}
