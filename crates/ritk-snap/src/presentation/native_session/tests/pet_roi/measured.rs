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
        // visit_rect covers every touched pixel. Aim at the centres of
        // the two extreme pixels of [centre - 8, centre + 8). The panel
        // exceeds 512 px on each axis, so rounding each pointer to the
        // nearest screen pixel moves it by less than half a source pixel.
        session.handle_events(&[WindowEvent::Resized {
            width: 2304,
            height: 1024,
        }])?;
        let lines = tracing::info_span!("act", name).in_scope(|| {
            draw(
                &mut session,
                2,
                ToolKind::RoiRect,
                [[centre - 7.5; 2], [centre + 7.5; 2]],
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

#[test]
#[ignore = "requires verified external TCIA files via scripts/qualify_pet/regions.py"]
fn open_pet_native_planes() -> Result<()> {
    let _trace = crate::tests::trace();
    let folder = std::path::PathBuf::from(var("RITK_PET_STUDY")?);
    let expected = std::path::PathBuf::from(var("RITK_PET_PLANES")?);
    let pet = var("RITK_PET_UID")?;
    let ct = var("RITK_CT_UID")?;
    for (first, second, order) in [(&ct, &pet, "CT"), (&pet, &ct, "PT")] {
        let references = tracing::info_span!("arrange", order).in_scope(|| {
            std::array::from_fn::<_, 3, _>(|i| {
                std::fs::read(expected.join(format!("{order}-{i}.rgba")))
            })
        });
        let session = tracing::info_span!("act", order)
            .in_scope(|| pet_comparison(&folder, first, second))?;
        let _assert = tracing::info_span!("assert", order).entered();
        let views = [
            &session.views[0],
            &session.compare_panels[0].view,
            &session.compare_panels[1].view,
        ];
        for (index, (reference, view)) in references.into_iter().zip(views).enumerate() {
            let frame = view.frame();
            let bytes = reference?;
            let actual = frame.rgba();
            assert_eq!(frame.width(), frame.height());
            assert!(!actual.is_empty());
            assert_eq!(actual.len(), bytes.len());
            if let Some(off) = actual.iter().zip(&bytes).position(|(a, b)| a != b) {
                let pixel = off / 4;
                let width = usize::try_from(frame.width())?;
                let (x, y) = (pixel % width, pixel / width);
                anyhow::bail!(
                    "{order} pane {index} ({x},{y}) channel {} expected {} got {}",
                    off % 4,
                    bytes[off],
                    actual[off]
                );
            }
        }
    }
    Ok(())
}
