//! Top-level instance positions cannot qualify a multi-gate reconstruction.
use super::*;
use crate::dicom::loader::tests::fixtures::{write_oriented_study_with_windows, PositionedSlices};
use ritk_dicom::dataset::{DicomFile, DicomTag, VR};

#[test]
fn fusion_rejects_instance_geometry_for_gated_pet_in_either_role() -> Result<()> {
    let _trace = crate::tests::trace();
    let dir = tempfile::tempdir()?;
    let mut session = tracing::info_span!("arrange").in_scope(|| -> Result<_> {
        let files = ritk_io::write_dynamic_gated_pet_concatenation(dir.path());
        for (path, z) in files.into_iter().zip([4, 7]) {
            let mut file = DicomFile::open(&path)?;
            file.put_value(DicomTag::new(0x20, 0x0d), VR::UI, "2.25.20260905");
            file.put_value(DicomTag::new(0x20, 0x52), VR::UI, "2.25.181590");
            file.put_value(DicomTag::new(0x20, 0x32), VR::DS, format!(r"0\0\{z}"));
            file.write_to_file(path)?;
        }
        write_oriented_study_with_windows(
            &dir.path().join(PRIMARY),
            "CT",
            PRIMARY,
            &std::array::from_fn::<_, 24, _>(|i| u8::try_from(2 * i + 1).expect("24 samples")),
            (Some([2., 2.]), true),
            PositionedSlices {
                origins: [4, 7, 10].map(|z| [0, 0, z]),
                orientation: r"1\0\0\0\1\0",
                frame: Some("2.25.181590"),
            },
            [Some((108., 256.)); 3],
        )?;
        comparison(dir.path(), "2.25.325")
    })?;
    session.refresh_frame()?;
    for order in [0, 1] {
        tracing::info_span!("act").in_scope(|| controls::select(&mut session, order))?;
        let _assert = tracing::info_span!("assert").entered();
        assert_eq!(session.viewports.len(), 2, "must keep the two source panes");
        let status = &session.active_app().status_message;
        assert!(status.contains("Enhanced PET"), "{status}");
        assert_eq!(
            session.compare_panels[0]
                .app
                .enhanced_pet_selection()
                .expect("source still open")
                .selected_index(),
            0
        );
    }
    Ok(())
}
