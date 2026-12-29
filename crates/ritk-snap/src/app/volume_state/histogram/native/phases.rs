//! One real PET concatenation has raw temporal populations {1,2} and
//! {2,3}. Each includes both end bins, unless 3 is marked as padding.
use super::SnapApp;
use crate::dicom::loader::load_volume_from_path;
use anyhow::Result;
use ritk_dicom::dataset::{DicomFile, DicomTag, VR};
use std::time::{Duration, Instant};

fn live_job(app: &SnapApp) -> crate::app::load_tasks::LoadCancellation {
    let super::Job {
        _cancel: super::CancelOnDrop(token),
        ..
    } = app.histogram_job.as_ref().expect("pending histogram");
    assert!(!token.is_cancelled(), "the active population must be live");
    token.clone()
}

fn settle(app: &mut SnapApp) {
    // Only polling can publish a finished worker, including when the
    // decoded volume is small enough to finish before its first poll.
    let active = live_job(app);
    let deadline = Instant::now() + Duration::from_secs(3);
    while app.histogram_job.is_some() {
        assert!(
            Instant::now() < deadline,
            "phase histogram did not complete"
        );
        app.poll_histogram();
        std::thread::yield_now();
    }
    assert!(active.is_cancelled(), "the finished job must be retired");
    assert!(!app.status_message.contains("failed"));
}

fn interval(app: &SnapApp, range: (f32, f32)) {
    let histogram = app.cached_histogram.as_ref().expect("published PET bins");
    assert_eq!((histogram.min(), histogram.max()), range);
    let mut expected = [0; 256];
    expected[0] = 1;
    expected[255] = 1;
    assert_eq!(histogram.counts, expected);
}

#[test]
fn phase_histogram_clears_old_bins_and_recomputes_with_selected_padding() -> Result<()> {
    let _trace = crate::tests::trace();
    let arrange = tracing::info_span!("arrange").entered();
    let dir = tempfile::tempdir()?;
    let paths = ritk_io::write_dynamic_gated_pet_concatenation(dir.path());
    for path in &paths {
        let mut file = DicomFile::open(path)?;
        file.put_value(DicomTag::new(0x28, 0x120), VR::US, 3_u16);
        file.write_to_file(path)?;
    }
    let mut app = SnapApp::default();
    app.load_volume(load_volume_from_path(&paths[1])?, String::new());
    interval(&app, (1., 2.));
    drop(arrange);
    let act = tracing::info_span!("act").entered();
    assert!(app.select_enhanced_pet_phase(2));
    assert!(app.cached_histogram.is_none(), "old bins remain visible");
    settle(&mut app);
    assert!(app
        .loaded
        .as_ref()
        .expect("phase 2")
        .is_padding_at([1, 0, 0]));
    assert!(
        app.cached_histogram.is_none(),
        "one valid sample has no span"
    );
    assert!(app.select_enhanced_pet_phase(0));
    settle(&mut app);
    drop(act);
    let _assert = tracing::info_span!("assert").entered();
    interval(&app, (1., 2.));
    Ok(())
}

#[test]
fn phase_histogram_supersedes_an_unpublished_load_and_preserves_edits() -> Result<()> {
    let _trace = crate::tests::trace();
    let arrange = tracing::info_span!("arrange").entered();
    let dir = tempfile::tempdir()?;
    let paths = ritk_io::write_dynamic_gated_pet_concatenation(dir.path());
    let mut app = SnapApp::default();
    app.load_interactive(load_volume_from_path(&paths[1])?, String::new());
    let first = live_job(&app);
    let editor = app.ensure_label_editor().expect("loaded grid");
    assert_eq!(editor.paint_voxel([1, 0, 0]).expect("in bounds"), 1);
    drop(arrange);
    let act = tracing::info_span!("act").entered();
    // Advance before the initial worker can publish. The intermediate gate
    // is superseded as well, without an intervening idle tick.
    assert!(app.select_enhanced_pet_phase(1));
    assert!(first.is_cancelled());
    let second = live_job(&app);
    assert!(app.select_enhanced_pet_phase(2));
    assert!(second.is_cancelled());
    assert!(app.cached_histogram.is_none());
    settle(&mut app);
    drop(act);
    let _assert = tracing::info_span!("assert").entered();
    interval(&app, (2., 3.));
    let editor = app.label_editor.as_mut().expect("edits retained");
    assert_eq!(editor.current_map().label_at([1, 0, 0]), 1);
    assert!(editor.undo());
    assert_eq!(editor.current_map().label_at([1, 0, 0]), 0);
    Ok(())
}
