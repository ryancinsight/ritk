//! Native source units, precise windowing and padding through Part 10 admission.
use super::{check, comparison, write, NativeViewerSession, PresentationFrame, Result, SECONDARY};
use crate::render::{render_fused_slice, FusedSliceParams, NamedColorMap, WindowLevel};
use ritk_dicom::dataset::{
    DataElement, Dataset, DicomFile, DicomTag, PrimitiveValue, Sequence, VR,
};
use ritk_io::format::dicom::classic_pet_fixture::ClassicPetImage;
use std::path::Path;

const PET: &str = "2.25.110021.3";
const PRIMARY_BYTES: [u8; 8] = [82, 88, 94, 100, 58, 64, 70, 76];
const PIXELS: DicomTag = DicomTag::new(0x7fe0, 0x0010);

pub(super) fn pet_series(folder: &Path) -> Result<()> {
    // 70 kg and 350 MBq, decay corrected to administration. 5000 Bq/mL
    // is exactly one SUVbw. Use the primary's first two columns.
    let phantom = ClassicPetImage {
        decay_correction: Some("ADMIN"),
        ..ClassicPetImage::ONE_HOUR
    };
    for instance in 1..=3 {
        let path = folder.join(format!("pet-{instance}.dcm"));
        phantom.write(&path, instance, 0);
        let mut file = DicomFile::open(&path)?;
        let position = format!(r"{}\20\30", 8 + instance * 2);
        for (group, element, vr, value) in [
            (0x10, 0x20, VR::LO, "RITK-TEST-001"),
            (0x10, 0x10, VR::PN, "FIXTURE^PATIENT"),
            (0x20, 0x0d, VR::UI, "2.25.20260905"),
            (0x20, 0x52, VR::UI, "2.25.181590"),
            (0x20, 0x32, VR::DS, position.as_str()),
            (0x20, 0x37, VR::DS, r"0\1\0\0\0\1"),
            (0x28, 0x30, VR::DS, r"1.5\0.5"),
            (0x28, 0x1050, VR::DS, "5000"),
            (0x28, 0x1051, VR::DS, "10001"),
        ] {
            file.put_value(DicomTag::new(group, element), vr, value);
        }
        file.write_to_file(&path)?;
    }
    Ok(())
}

fn check_standalone_suv(session: &NativeViewerSession) -> Result<()> {
    let params = |volume, center, width| FusedSliceParams {
        volume,
        axis: 0,
        slice: 1,
        wl: WindowLevel::new(center, width),
        colormap: NamedColorMap::Grayscale,
    };
    let primary = session.app.loaded.as_ref().expect("CT");
    let secondary = session.compare_panels[0].app.loaded.as_ref().expect("PT");
    let direct = render_fused_slice(params(primary, 108., 256.), params(secondary, 3., 7.), 1.)?;
    // Direct rendering works in unrotated source order. The explicit SUV
    // window maps [1, 1.5, 0, 0.8] by round(255*(v+0.5)/6).
    let expected = [64, 85, 70, 76, 21, 55, 94, 100];
    assert_eq!(
        direct.pixels(),
        expected.map(|v| [v, v, v, 255]).as_flattened()
    );
    Ok(())
}

#[test]
fn calibrated_pet_uses_modality_voi_in_native_pane_and_suv_in_direct_render() -> Result<()> {
    let _trace = crate::tests::trace();
    let arrange = tracing::info_span!("arrange").entered();
    let dir = tempfile::tempdir()?;
    write(dir.path())?;
    pet_series(dir.path())?;
    let mut session = comparison(dir.path(), PET)?;
    drop(arrange);
    let act = tracing::info_span!("act").entered();
    session.open_fusion()?;
    session.refresh_frame()?;
    drop(act);
    let _assert = tracing::info_span!("assert").entered();
    check_standalone_suv(&session)?;
    check(session.views[0].frame(), PRIMARY_BYTES);
    // DICOM LINEAR maps [0,4000,5000,7500] (after reading orientation)
    // to [0,102,128,191]. Hot ramps each channel over 85 successive codes.
    let source = [
        [0, 0, 0, 255],
        [255, 51, 0, 255],
        [255, 129, 0, 255],
        [255, 255, 63, 255],
    ];
    assert_eq!(
        session.compare_panels[0].view.frame().rgba(),
        source.as_flattened()
    );
    let blended = [
        [41, 41, 41, 255],
        [172, 70, 44, 255],
        [94, 94, 94, 255],
        [100, 100, 100, 255],
        [157, 94, 29, 255],
        [160, 160, 64, 255],
        [70, 70, 70, 255],
        [76, 76, 76, 255],
    ];
    assert_eq!(
        session.compare_panels[1].view.frame().rgba(),
        blended.as_flattened()
    );
    Ok(())
}

#[test]
fn pet_table_indexes_activity_even_when_suv_calibration_is_available() -> Result<()> {
    let _trace = crate::tests::trace();
    let arrange = tracing::info_span!("arrange").entered();
    let dir = tempfile::tempdir()?;
    write(dir.path())?;
    pet_series(dir.path())?;
    let middle = dir.path().join("pet-2.dcm");
    let mut file = DicomFile::open(&middle)?;
    file.remove_element(DicomTag::new(0x28, 0x1050));
    file.remove_element(DicomTag::new(0x28, 0x1051));
    // The table clamps activity <= 4999 to black and >= 5000 to white.
    // In SUVbw all four samples are below 2 and would present as black.
    let mut item = Dataset::new();
    item.put_value(
        DicomTag::new(0x28, 0x3002),
        VR::US,
        PrimitiveValue::U16([2, 4999, 8].as_slice().into()),
    );
    item.put_value(
        DicomTag::new(0x28, 0x3006),
        VR::OW,
        PrimitiveValue::U16([0, 255].as_slice().into()),
    );
    file.put(DataElement::new(
        DicomTag::new(0x28, 0x3010),
        VR::SQ,
        Sequence::from(vec![item]),
    ));
    file.write_to_file(middle)?;
    let mut session = comparison(dir.path(), PET)?;
    drop(arrange);
    tracing::info_span!("act").in_scope(|| {
        session.open_fusion()?;
        session.refresh_frame()
    })?;
    let _assert = tracing::info_span!("assert").entered();
    check_standalone_suv(&session)?;
    let source = &session.compare_panels[0].view;
    assert!(source.voi_table);
    assert_eq!(
        source.frame().rgba(),
        [0, 0, 255, 255].map(|v| [v, v, v, 255]).as_flattened()
    );
    check(session.views[0].frame(), PRIMARY_BYTES);
    let table = [41, 44, 94, 100, 157, 160, 70, 76];
    check(session.compare_panels[1].view.frame(), table);
    drop(_assert);
    // A table has no numeric width. Starting a manual adjustment must use
    // the acquisition's opening window, even if the P2 user selected a
    // white-only interval before creating this comparison.
    let mut changed = comparison(dir.path(), PET)?;
    let white = crate::render::FileWindow::try_new(-1000., 2.).expect("finite source VOI");
    assert!(changed.compare_panels[0].app.assign_user_window(white));
    changed.open_fusion()?;
    for viewer in [&mut session, &mut changed] {
        viewer.active_panel = 2;
        viewer.refresh_frame()?;
        check(viewer.compare_panels[1].view.frame(), table);
        super::controls::select(viewer, 12)?;
    }
    let adjusted = session.compare_panels[1].view.frame().rgba();
    let actual = changed.compare_panels[1].view.frame().rgba();
    assert_ne!(adjusted, table.map(|v| [v, v, v, 255]).as_flattened());
    assert_eq!(actual, adjusted);
    super::controls::select(&mut changed, 16)?;
    check(changed.compare_panels[1].view.frame(), table);
    assert_eq!(
        changed.compare_panels[0].app.viewer_state.window,
        Some(white)
    );
    Ok(())
}

// Use the shifted secondary grid, where only columns 2 and 3 overlap.
fn rewrite_secondary(folder: &Path, edit: impl Fn(&mut DicomFile)) -> Result<()> {
    write(folder)?;
    for suffix in ['a', 'b', 'c'] {
        let path = folder
            .join(SECONDARY)
            .join(format!("{SECONDARY}_{suffix}.dcm"));
        let mut file = DicomFile::open(&path)?;
        edit(&mut file);
        file.write_to_file(path)?;
    }
    Ok(())
}

#[test]
fn adjacent_large_samples_keep_exact_window_contrast_on_all_axes() -> Result<()> {
    let _trace = crate::tests::trace();
    let arrange = tracing::info_span!("arrange").entered();
    let dir = tempfile::tempdir()?;
    rewrite_secondary(dir.path(), |file| {
        // The center is exactly representable. Adjacent values are not.
        let c = 1_u64 << 40;
        let samples = [c - 1, c + 1, c - 1, c, c + 1, c - 1, c, c - 1];
        let raw: Vec<u8> = samples.into_iter().flat_map(u64::to_le_bytes).collect();
        file.put_value(PIXELS, VR::OW, PrimitiveValue::from(raw));
        for (element, value) in [(0x100, 64_u16), (0x101, 64), (0x102, 63)] {
            file.put_value(DicomTag::new(0x28, element), VR::US, value);
        }
        for (element, value) in [
            (0x1050, c.to_string()),
            (0x1051, "1".into()),
            (0x1052, "0".into()),
            (0x1053, "1".into()),
        ] {
            file.put_value(DicomTag::new(0x28, element), VR::DS, value);
        }
    })?;
    let mut session = comparison(dir.path(), SECONDARY)?;
    drop(arrange);
    let act = tracing::info_span!("act").entered();
    session.open_fusion()?;
    session.refresh_frame()?;
    drop(act);
    let _assert = tracing::info_span!("assert").entered();
    let voxels = super::data(&session.compare_panels[0].app);
    assert!(voxels.windows(2).all(|pair| pair[0] == pair[1]));
    check(session.views[0].frame(), PRIMARY_BYTES);
    // Width 1 splits the exact integers at c - 0.5.
    check(
        session.compare_panels[0].view.frame(),
        [255, 0, 255, 0, 0, 255, 0, 255],
    );
    check(
        session.compare_panels[1].view.frame(),
        [169, 44, 94, 100, 29, 160, 70, 76],
    );
    // Raw reformat rows advance along depth. Depth 0 is uncovered.
    let app = &session.compare_panels[1].app;
    let volume = app.loaded.as_ref().expect("CT");
    for (axis, expected) in [
        (
            1,
            &[10_u8, 16, 22, 28, 29, 160, 70, 76, 53, 184, 118, 124][..],
        ),
        (2, &[10, 34, 29, 169, 53, 193][..]),
    ] {
        let mut frame = PresentationFrame::from_slice(
            volume,
            axis,
            0,
            WindowLevel::new(108., 256.),
            NamedColorMap::Grayscale,
        )?;
        assert_eq!(
            app.overlays
                .paint_comparison(volume, axis, 0, &mut frame)?
                .label(),
            Some("Fusion 50%")
        );
        let rgba: Vec<_> = expected.iter().flat_map(|&v| [v, v, v, 255]).collect();
        assert_eq!(frame.rgba(), rgba);
    }
    Ok(())
}

fn padded_comparison(folder: &Path, covered: [u8; 4]) -> Result<NativeViewerSession> {
    rewrite_secondary(folder, |file| {
        let [a, b, c, d] = covered;
        file.put_value(DicomTag::new(0x28, 0x120), VR::US, 250_u16);
        file.put_value(
            PIXELS,
            VR::OB,
            PrimitiveValue::from(vec![20, 21, a, b, 24, 25, c, d]),
        );
    })?;
    comparison(folder, SECONDARY)
}

#[test]
fn secondary_padding_leaves_primary_unchanged_at_each_masked_voxel() -> Result<()> {
    let _trace = crate::tests::trace();
    let dir = tempfile::tempdir()?;
    let mut session = tracing::info_span!("arrange")
        .in_scope(|| padded_comparison(dir.path(), [250, 23, 26, 250]))?;
    tracing::info_span!("act").in_scope(|| {
        session.open_fusion()?;
        session.refresh_frame()
    })?;
    let _assert = tracing::info_span!("assert").entered();
    check(session.views[0].frame(), PRIMARY_BYTES);
    check(
        session.compare_panels[0].view.frame(),
        [50, 52, 54, 0, 42, 44, 0, 48],
    );
    // Stored 250 would saturate. The two real mapped samples display as
    // 2*26+1 and 2*23+1 on the secondary's first acquired plane.
    check(
        session.compare_panels[1].view.frame(),
        [68, 88, 94, 100, 58, 56, 70, 76],
    );
    Ok(())
}

#[test]
fn reject_padding_only_overlap_without_discarding_source_panes() -> Result<()> {
    let _trace = crate::tests::trace();
    let dir = tempfile::tempdir()?;
    let mut session =
        tracing::info_span!("arrange").in_scope(|| padded_comparison(dir.path(), [250; 4]))?;
    let opened = tracing::info_span!("act").in_scope(|| session.open_fusion());
    let _assert = tracing::info_span!("assert").entered();
    let error = opened.expect_err("all overlapping voxels are padding");
    assert!(error.to_string().contains("no overlapping samples"));
    session.refresh_frame()?;
    assert_eq!(session.compare_panels.len(), 1);
    check(session.views[0].frame(), PRIMARY_BYTES);
    check(
        session.compare_panels[0].view.frame(),
        [50, 52, 0, 0, 42, 44, 0, 0],
    );
    Ok(())
}

#[test]
fn padded_plane_rejects_window_edit_and_preserves_file_voi() -> Result<()> {
    use crate::app::overlays::fusion::{Adjustment, WindowChange};
    let _trace = crate::tests::trace();
    let dir = tempfile::tempdir()?;
    let mut session = tracing::info_span!("arrange").in_scope(|| {
        rewrite_secondary(dir.path(), |file| {
            file.put_value(DicomTag::new(0x28, 0x120), VR::US, 250_u16);
            if file
                .element(DicomTag::new(0x20, 0x32))
                .expect("IPP")
                .to_str()
                .expect("DS")
                .starts_with("14\\")
            {
                file.put_value(PIXELS, VR::OB, PrimitiveValue::from(vec![250_u8; 8]));
            }
        })?;
        comparison(dir.path(), SECONDARY)
    })?;
    let act = tracing::info_span!("act").entered();
    session.open_fusion()?;
    let app = &mut session.compare_panels[1].app;
    let raise = Adjustment::Window(WindowChange::Raise);
    app.set_displayed_plane(0, 2);
    let edit = app.adjust_fusion(raise);
    drop(act);
    let _assert = tracing::info_span!("assert").entered();
    assert!(edit
        .expect_err("all padding")
        .to_string()
        .contains("no overlapping samples"));
    assert!(app.overlays.selected_fusion_setting(Adjustment::FollowFile));
    app.set_displayed_plane(0, 1);
    assert!(app.adjust_fusion(raise)?.contains("W 256 L 171"));
    Ok(())
}
