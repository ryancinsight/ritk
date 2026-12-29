//! Native import through the Métis event loop, using synthetic Part 10 inputs.
use super::*;
use tracing::info_span;

fn folder(root: &Path, name: &str, uid: &str, samples: &[u8]) {
    fixtures::write_study(&root.join(name), "CT", uid, samples).expect("write Part 10 slices");
}

#[test]
fn idle_host_presents_the_import_without_pointer_input() {
    let _trace = crate::tests::trace();
    let (mut viewer, _old, root) = info_span!("arrange").in_scope(|| {
        let (viewer, old) = session();
        let root = tempfile::tempdir().expect("root");
        folder(root.path(), "A", "2.25.11", &fixtures::SAMPLES);
        folder(root.path(), "B", "2.25.12", &fixtures::SAMPLES);
        (viewer, old, root)
    });
    let repainted = info_span!("act").in_scope(|| {
        viewer
            .begin_study_open_path(root.path().into())
            .expect("queue");
        let deadline = Instant::now() + Duration::from_secs(3);
        while Instant::now() < deadline {
            let flow = viewer.handle_events(&[]).expect("idle tick");
            if viewer.series_browser.as_ref().is_some_and(|b| b.len() == 2)
                && matches!(flow, NativeFlow::Continue { repaint: true })
            {
                return true;
            }
            std::thread::yield_now();
        }
        false
    });
    let _assert = info_span!("assert").entered();
    assert!(
        repainted,
        "idle Métis ticks never presented the two acquired series"
    );
    assert_eq!(
        viewer.app.loaded.as_ref().expect("first").data.as_slice(),
        fixtures::displayed_samples(&fixtures::SAMPLES)
    );
    assert_eq!(viewer.study_root.as_deref(), Some(root.path()));
}

#[test]
fn later_bad_directory_retains_the_first_complete_series_and_reports_partial_import() {
    let _trace = crate::tests::trace();
    let arrange = info_span!("arrange").entered();
    let (mut viewer, _old) = session();
    let root = tempfile::tempdir().expect("root");
    let mut samples = fixtures::SAMPLES;
    samples.reverse();
    folder(root.path(), "A", "2.25.21", &samples);
    std::fs::create_dir(root.path().join("B")).expect("subfolder");
    std::fs::write(root.path().join("B/unreadable.dcm"), b"broken").expect("malformed member");
    drop(arrange);
    info_span!("act").in_scope(|| {
        viewer
            .begin_study_open_path(root.path().into())
            .expect("queue");
        viewer.wait_for_study_open();
    });
    let _assert = info_span!("assert").entered();
    assert_eq!(
        viewer.study_root.as_deref(),
        Some(root.path()),
        "the earlier acquisition was lost"
    );
    assert_eq!(
        viewer.app.loaded.as_ref().expect("first").data.as_slice(),
        fixtures::displayed_samples(&samples)
    );
    assert_eq!(
        viewer
            .series_browser
            .as_ref()
            .expect("partial catalog")
            .len(),
        1
    );
    assert!(viewer.app.status_message.contains("Incomplete import"));
    assert!(!viewer.app.status_message.contains("unreadable.dcm"));
}

#[test]
fn header_progress_precedes_later_reads_and_matches_the_catalog() -> Result<()> {
    let _trace = crate::tests::trace();
    let arrange = info_span!("arrange").entered();
    let root = tempfile::tempdir()?;
    folder(root.path(), "A", "2.25.31", &fixtures::SAMPLES);
    let path = root.path().join("A");
    let expected = ritk_io::DicomStudyCatalog::display_entries(&path)?;
    drop(arrange);
    let mut observations = Vec::new();
    let act = info_span!("act").entered();
    let observed = ritk_io::DicomStudyCatalog::display_entries_with_progress(
        &path,
        |patient, uid, frames| {
            observations.push((patient.to_owned(), uid.to_owned(), frames));
            Ok(())
        },
    )?;
    // Removing the last member on the first notification distinguishes true
    // streaming from replaying observations after reading an entire batch.
    let mut seen = 0;
    let broken = ritk_io::DicomStudyCatalog::display_entries_with_progress(&path, |_, _, _| {
        seen += 1;
        if seen == 1 {
            std::fs::remove_file(path.join("2.25.31_c.dcm"))?;
        }
        Ok(())
    });
    drop(act);
    let _assert = info_span!("assert").entered();
    assert_eq!(observed, expected);
    assert_eq!(
        observations,
        vec![("RITK-TEST-001".to_string(), "2.25.31".to_string(), Some(1)); 3]
    );
    assert_eq!(seen, 2);
    let cause = broken.expect_err("deleted instance");
    assert_eq!(
        cause
            .downcast_ref::<std::io::Error>()
            .map(std::io::Error::kind),
        Some(std::io::ErrorKind::NotFound)
    );
    Ok(())
}

use super::export_profile::{AnonymizationScope, Deidentification};
use crate::dicom::study_open::stream::{Import, Progress};
use std::sync::mpsc;

/// Rendezvous at real header admissions. Neither the reader nor the decoder
/// is substituted. The test controls only when the next read may begin.
fn stepping(path: &Path, append: bool) -> (Import, mpsc::Receiver<Progress>, mpsc::SyncSender<()>) {
    let (seen, headers) = mpsc::sync_channel(0);
    let (resume, next) = mpsc::sync_channel(0);
    let import = Import::observed(
        path.to_owned(),
        append,
        Some(move |counts| {
            if seen.send(counts).is_ok() {
                let _ = next.recv_timeout(Duration::from_secs(10));
            }
        }),
    );
    (import, headers, resume)
}

fn second_patient(path: &Path, uid: &str) -> Result<()> {
    let files = fixtures::write_study(path, "CT", uid, &fixtures::SAMPLES)?;
    for (name, mut data) in files {
        let original = b"RITK-TEST-001";
        let at = data
            .windows(original.len())
            .position(|w| w == original)
            .expect("Patient ID");
        data[at..at + original.len()].copy_from_slice(b"RITK-TEST-002");
        std::fs::write(path.join(name), data)?;
    }
    Ok(())
}

#[test]
fn frames_show_growing_counts_and_early_selection_survives_append() -> Result<()> {
    let _trace = crate::tests::trace();
    let arrange = info_span!("arrange").entered();
    let (mut viewer, _old) = session();
    let root = tempfile::tempdir()?;
    let mut reversed = fixtures::SAMPLES;
    reversed.reverse();
    folder(root.path(), "A", "2.25.41", &fixtures::SAMPLES);
    folder(root.path(), "B", "2.25.42", &reversed);
    second_patient(&root.path().join("C"), "2.25.43")?;
    let (import, headers, resume) = stepping(root.path(), false);
    let mut prior = Vec::new();
    let mut selected = None;
    drop(arrange);
    let act = info_span!("act").entered();
    viewer.begin_import(import)?;
    for n in 1usize..=9 {
        let counts = headers.recv_timeout(Duration::from_secs(10))?;
        let flow = viewer.handle_events(&[])?;
        let damage = viewer.take_damage();
        let _check = info_span!("assert", n).entered();
        assert!(matches!(flow, NativeFlow::Continue { repaint: true }));
        assert_eq!(counts.images(), (n, "slices"));
        assert_eq!(counts.series, n.div_ceil(3));
        assert_eq!(counts.current(), ((n - 1) % 3 + 1, "slices"));
        assert_eq!(counts.patients, if n <= 6 { 1 } else { 2 });
        assert_eq!(viewer.window_chrome.progress, Some(counts));
        let ready = (n - 1) / 3;
        assert_eq!(
            viewer.series_browser.as_ref().map_or(0, SeriesBrowser::len),
            ready
        );
        let frame = viewer.framebuffer();
        let top = usize::try_from((frame.height() - 26) * frame.width())?;
        if n == 4 || n == 7 {
            assert_eq!(damage, metis_platform::Damage::Full);
        } else {
            let rect = metis_platform::Rect::new(
                0,
                i32::try_from(frame.height() - 26)?,
                i32::try_from(frame.width())?,
                26,
            );
            assert_eq!(damage, metis_platform::Damage::Region(rect));
        }
        let status = &frame.pixels()[top..];
        assert_ne!(
            status, &prior,
            "the status bar did not change on header {n}"
        );
        prior = status.to_vec();
        if n == 5 {
            let incremental = viewer.framebuffer.pixels().to_vec();
            viewer.refresh_frame()?;
            assert_eq!(
                viewer.framebuffer.pixels(),
                incremental,
                "regional redraw must equal full composition"
            );
        }
        if n == 4 {
            assert_eq!(
                viewer.app.loaded.as_ref().expect("A").data.as_slice(),
                fixtures::displayed_samples(&fixtures::SAMPLES)
            );
            assert_eq!(viewer.study_root.as_deref(), Some(root.path()));
        }
        if n == 7 {
            super::series_browser::click_series(&mut viewer, 1);
            let data = &viewer.app.loaded.as_ref().expect("B").data;
            assert_eq!(data.as_slice(), fixtures::displayed_samples(&reversed));
            selected = Some(Arc::clone(data));
            let output = root.path().join("partial");
            assert!(viewer
                .anonymize_to(&output, AnonymizationScope::Study, Deidentification::Strict)
                .expect_err("whole-study export while scanning")
                .to_string()
                .contains("Incomplete import"));
            assert!(!output.exists());
        }
        // Complete any separate overlay repaint before testing the next
        // count-only region. The input worker is still at this exact header.
        if n == 4 || n == 7 {
            let deadline = Instant::now() + Duration::from_secs(3);
            while viewer.app.cached_histogram.is_none() {
                assert!(Instant::now() < deadline, "no histogram on idle ticks");
                viewer.handle_events(&[])?;
                std::thread::yield_now();
            }
        }
        resume.send(())?;
    }
    viewer.wait_for_study_open();
    drop(act);
    let _check = info_span!("assert").entered();
    let browser = viewer.series_browser.as_ref().expect("complete");
    assert_eq!(
        (
            browser.len(),
            browser.active_index(),
            viewer.primary_series_index
        ),
        (3, 1, Some(1))
    );
    assert!(!browser.incomplete);
    assert_eq!(browser.study_count(), 2);
    assert_eq!(browser.patient_count(), 2);
    assert_eq!(browser.choice(0).expect("first").study_series_count, 2);
    assert_eq!(browser.choice(2).expect("last").patient_number, 2);
    assert!(Arc::ptr_eq(
        &selected.expect("clicked"),
        &viewer.app.loaded.as_ref().expect("kept").data
    ));
    assert!(viewer
        .app
        .status_message
        .contains("9 slices · 3 series · 2 patients"));
    assert!(viewer.window_chrome.progress.is_none());
    Ok(())
}

#[test]
fn add_cancel_and_reopen_keep_only_published_rows_and_the_selected_pixels() -> Result<()> {
    let _trace = crate::tests::trace();
    let arrange = info_span!("arrange").entered();
    let (mut viewer, _old) = session();
    let original = super::series_browser::four_series_study();
    viewer.open_study_path(original.path())?;
    super::series_browser::click_series(&mut viewer, 1);
    let before = Arc::clone(&viewer.app.loaded.as_ref().expect("active").data);
    let root = tempfile::tempdir()?;
    folder(root.path(), "A", "2.25.51", &fixtures::SAMPLES);
    folder(root.path(), "B", "2.25.52", &fixtures::SAMPLES);
    let (import, headers, resume) = stepping(root.path(), true);
    drop(arrange);
    let act = info_span!("act").entered();
    viewer.begin_import(import)?;
    for _ in 0..3 {
        headers.recv_timeout(Duration::from_secs(10))?;
        resume.send(())?;
    }
    let _fourth = headers.recv_timeout(Duration::from_secs(10))?;
    viewer.handle_events(&[])?;
    viewer.handle_events(&[WindowEvent::KeyDown {
        virtual_key: 0x1b,
        repeated: false,
        modifiers: ModifierState::NONE,
    }])?;
    resume.send(())?;
    assert!(matches!(
        headers.recv_timeout(Duration::from_secs(10)),
        Err(mpsc::RecvTimeoutError::Disconnected)
    ));
    viewer.handle_events(&[])?;
    {
        let _check = info_span!("assert").entered();
        let browser = viewer.series_browser.as_ref().expect("partial add");
        assert!(browser.incomplete);
        assert_eq!((browser.len(), browser.active_index()), (5, 1));
        assert!(viewer.app.status_message.contains("Cancelled"));
    }
    viewer.begin_add_study_path(root.path().into())?;
    viewer.wait_for_study_open();
    viewer.begin_add_study_path(root.path().into())?;
    viewer.wait_for_study_open();
    drop(act);
    let _check = info_span!("assert").entered();
    let browser = viewer.series_browser.as_ref().expect("combined");
    assert_eq!((browser.len(), browser.active_index()), (6, 1));
    assert!(viewer.app.status_message.contains("already in the catalog"));
    assert!(Arc::ptr_eq(
        &before,
        &viewer.app.loaded.as_ref().expect("kept").data
    ));
    Ok(())
}

#[test]
fn multiframe_counts_are_frames_and_replacement_discards_late_work() -> Result<()> {
    let _trace = crate::tests::trace();
    let arrange = info_span!("arrange").entered();
    let (mut viewer, _old) = session();
    let source = tempfile::tempdir()?;
    fixtures::write_multiframe(source.path(), 2, None)?;
    let (import, headers, resume) = stepping(source.path(), false);
    let replacement = tempfile::tempdir()?;
    folder(replacement.path(), "next", "2.25.91", &fixtures::SAMPLES);
    drop(arrange);
    let act = info_span!("act").entered();
    viewer.begin_import(import)?;
    let report = headers.recv_timeout(Duration::from_secs(10))?;
    viewer.handle_events(&[])?;
    viewer.begin_study_open_path(replacement.path().into())?;
    resume.send(())?;
    viewer.wait_for_study_open();
    viewer.handle_events(&[])?;
    drop(act);
    let _assert = info_span!("assert").entered();
    assert_eq!(report.images(), (2, "frames"));
    assert_eq!(viewer.study_root.as_deref(), Some(replacement.path()));
    assert_eq!(
        viewer
            .app
            .loaded
            .as_ref()
            .expect("replacement")
            .data
            .as_slice(),
        fixtures::displayed_samples(&fixtures::SAMPLES)
    );
    assert_eq!(viewer.series_browser.as_ref().expect("catalog").len(), 1);
    Ok(())
}

/// Two full repository phantom series. Exercise the same public reader
/// as desktop import and compare every file, stack qualifier and modality.
#[test]
fn phantom_catalog_matches_parallel_discovery_for_all_503_slices() -> Result<()> {
    use ritk_io::DicomStudyCatalog;
    let _trace = crate::tests::trace();
    let root = info_span!("arrange")
        .in_scope(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../../test_data"));
    for (name, expected) in [("2_head_mri_t2", 94), ("3_head_ct_mridir", 409)] {
        let path = root.join(name).join("DICOM");
        let act = info_span!("act", expected).entered();
        let start = Instant::now();
        let reference = DicomStudyCatalog::display_entries(&path)?;
        let bulk = start.elapsed();
        let mut count = 0;
        let mut first = None;
        let start = Instant::now();
        let streamed = DicomStudyCatalog::display_entries_with_progress(&path, |_, _, frames| {
            first.get_or_insert_with(|| start.elapsed());
            assert_eq!(frames, Some(1));
            count += 1;
            Ok(())
        })?;
        tracing::info!(?first, ?bulk, streamed = ?start.elapsed(), count);
        drop(act);
        let _assert = info_span!("assert").entered();
        assert_eq!(count, expected);
        assert_eq!(streamed, reference);
        assert_eq!(streamed.len(), 1);
        assert_eq!(streamed[0].file_paths.len(), expected);
    }
    Ok(())
}

#[test]
fn interleaved_files_count_the_current_series_without_exposing_a_prefix() -> Result<()> {
    let _trace = crate::tests::trace();
    let arrange = info_span!("arrange").entered();
    let root = tempfile::tempdir()?;
    for (i, uid) in ["2.25.61", "2.25.62"].iter().enumerate() {
        let files = fixtures::write_study(root.path(), "CT", uid, &fixtures::SAMPLES)?;
        for (j, (file, _)) in files.into_iter().enumerate() {
            std::fs::rename(
                root.path().join(file),
                root.path().join(format!("{j}-{i}.dcm")),
            )?;
        }
    }
    let (mut viewer, _old) = session();
    let (import, headers, resume) = stepping(root.path(), false);
    drop(arrange);
    let act = info_span!("act").entered();
    viewer.begin_import(import)?;
    for n in 1usize..=6 {
        let counts = headers.recv_timeout(Duration::from_secs(10))?;
        viewer.handle_events(&[])?;
        let _check = info_span!("assert", n).entered();
        assert_eq!(counts.current(), (n.div_ceil(2), "slices"));
        assert_eq!((counts.series, counts.patients), (n.min(2), 1));
        assert!(viewer.series_browser.is_none());
        resume.send(())?;
    }
    viewer.wait_for_study_open();
    drop(act);
    let _assert = info_span!("assert").entered();
    let catalog = viewer.series_browser.as_ref().expect("two stacks");
    assert_eq!(catalog.len(), 2);
    for i in 0..2 {
        assert_eq!(catalog.choice(i).expect("series").image_count, 3);
    }
    Ok(())
}

mod card;
mod indexed;
mod linked;
mod mixed_views;
mod unindexed;
