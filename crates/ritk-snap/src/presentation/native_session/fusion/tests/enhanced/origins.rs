//! A source position must survive the native CT–Enhanced PET comparison.
use super::*;

#[test]
fn signed_half_pixel_limits_use_original_millimetres() -> Result<()> {
    let _trace = crate::tests::trace();
    // A one-column image accepts exactly (-0.5, 0.5). CT columns are
    // 2 mm apart, so starting at -1 mm also excludes the next at +1 mm.
    for (ct, pet, overlaps) in [
        ("1.973", "0.973", false),
        ("1.972999", "0.973", true),
        ("-1.973", "-0.973", false),
        ("-1.972999", "-0.973", true),
    ] {
        let root = tempfile::tempdir()?;
        let mut session = tracing::info_span!("arrange", ct, pet).in_scope(|| {
            let tag = DicomTag::new(0x20, 0x32);
            study(root.path(), |file| {
                for frame in items(file, 0x5200, 0x9230) {
                    let plane = &mut items(frame, 0x20, 0x9113)[0];
                    let old = plane
                        .element(tag)
                        .expect("position")
                        .to_str()
                        .expect("DS")
                        .into_owned();
                    plane.put_value(tag, VR::DS, format!("{pet}{}", &old[1..]));
                }
            })?;
            for (suffix, z) in [('a', 10), ('b', 7), ('c', 4)] {
                let path = root
                    .path()
                    .join(PRIMARY)
                    .join(format!("{PRIMARY}_{suffix}.dcm"));
                let mut file = DicomFile::open(&path)?;
                file.put_value(tag, VR::DS, format!(r"{ct}\0\{z}"));
                file.write_to_file(path)?;
            }
            comparison(root.path(), "2.25.325")
        })?;
        session.refresh_frame()?;
        tracing::info_span!("act").in_scope(|| controls::select(&mut session, 0))?;
        let _assert = tracing::info_span!("assert").entered();
        let status = &session.active_app().status_message;
        assert_eq!(
            session.viewports.len(),
            if overlaps { 3 } else { 2 },
            "{ct} {status}"
        );
        if !overlaps {
            assert!(status.contains("overlap"), "{status}");
        }
    }
    Ok(())
}
