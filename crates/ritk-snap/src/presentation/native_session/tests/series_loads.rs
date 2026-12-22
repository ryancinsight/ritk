//! Acceptance for off-thread study loading.
//!
//! Once a catalog is available, every selected series decodes on a
//! worker while the UI thread stays free. Panels publish independently as
//! their workers finish, cancellation drops every in-flight decode through
//! the generation guard, and the final pixels match a synchronous decode.

use super::series_browser::{assert_panel_displays_its_own_pixels, four_series_study};
use super::support::session;
use crate::dicom::loader::load_volume_from_series_info;
use crate::presentation::native_session::NativeViewerSession;
use metis_platform::native::{ModifierState, NativeApplication, WindowEvent};

fn open_two_series(viewer: &mut NativeViewerSession) -> (tempfile::TempDir, Vec<String>) {
    let study = four_series_study();
    viewer
        .open_study_path(study.path())
        .expect("open four-series study");
    // Both requested cards must be new to exercise two independent decodes.
    viewer
        .assign_series_to_panel(3, 0)
        .expect("start on an unrelated card");
    let uids = [0, 1]
        .iter()
        .map(|&index| {
            viewer
                .series_browser
                .as_ref()
                .expect("study catalog remains available")
                .choice(index)
                .expect("fixture series is catalogued")
                .acquisition
                .series_instance_uid()
                .to_owned()
        })
        .collect();
    viewer
        .open_selected_series(&[0, 1])
        .expect("queue two series without blocking");
    (study, uids)
}

/// Nothing decodes on the calling thread: right after the open call every
/// panel is still empty while the progress line reports the pending work.
#[test]
fn opening_series_does_not_block_on_decoding() {
    let (mut viewer, _initial_root) = session();
    let (_study, _uids) = open_two_series(&mut viewer);

    assert!(viewer.app.loaded.is_none());
    assert!(viewer
        .compare_panels
        .iter()
        .all(|panel| panel.app.loaded.is_none()));
    assert_eq!(viewer.series_load_total, 2);
    assert_eq!(viewer.app.status_message, "Loading series 0/2\u{2026}");
}

/// Joining only the primary worker publishes the first panel while the
/// second panel stays unpublished, even if its worker already finished
/// decoding: publication happens only through an explicit poll or join.
#[test]
fn panels_publish_independently_as_their_workers_finish() {
    let (mut viewer, _study_root) = session();
    let (_study, uids) = open_two_series(&mut viewer);

    viewer.app.wait_for_load_tasks();

    let primary = viewer.app.loaded.as_ref().expect("primary panel published");
    assert_eq!(
        primary
            .metadata
            .as_ref()
            .expect("primary metadata")
            .series_instance_uid
            .as_deref(),
        Some(uids[0].as_str()),
        "primary panel shows the first selected series"
    );
    assert!(
        viewer.compare_panels[0].app.loaded.is_none(),
        "second panel stays unpublished until it is polled"
    );

    viewer.wait_for_series_loads();
    viewer.refresh_frame().expect("render loaded series");
    assert_eq!(
        viewer.compare_panels[0]
            .app
            .loaded
            .as_ref()
            .expect("second panel published")
            .metadata
            .as_ref()
            .expect("second panel metadata")
            .series_instance_uid
            .as_deref(),
        Some(uids[1].as_str()),
        "second panel publishes the second series"
    );
    assert_panel_displays_its_own_pixels(&viewer, &[uids[0].as_str(), uids[1].as_str()]);
}

/// The asynchronously published pixels match a synchronous decode exactly.
#[test]
fn async_load_matches_synchronous_decode_pixel_for_pixel() {
    let (mut viewer, _study_root) = session();
    let (_study, uids) = open_two_series(&mut viewer);
    let reference: Vec<_> = [0, 1]
        .iter()
        .map(|&index| {
            let acquisition = viewer
                .series_browser
                .as_ref()
                .expect("study catalog remains available")
                .choice(index)
                .expect("fixture series is catalogued")
                .acquisition
                .clone();
            (
                uids[index].clone(),
                load_volume_from_series_info(&acquisition).expect("synchronous reference decode"),
            )
        })
        .collect();

    viewer.wait_for_series_loads();

    let panels =
        std::iter::once(&viewer.app).chain(viewer.compare_panels.iter().map(|panel| &panel.app));
    for ((uid, expected), app) in reference.iter().zip(panels) {
        let actual = app.loaded.as_ref().expect("panel published");
        assert_eq!(
            actual.data.as_slice(),
            expected.data.as_slice(),
            "series {uid} async pixels match the synchronous decode"
        );
    }
}

/// Cancelling clears every in-flight decode, so a later drain publishes
/// nothing; generations are bumped, which also discards workers that
/// already finished decoding but were never polled.
#[test]
fn cancelling_a_study_load_publishes_nothing() {
    let (mut viewer, _study_root) = session();
    let (_study, _uids) = open_two_series(&mut viewer);

    viewer
        .handle_events(&[WindowEvent::KeyDown {
            virtual_key: 0x1b,
            repeated: false,
            modifiers: ModifierState::NONE,
        }])
        .expect("cancel loading with Escape");
    assert_eq!(viewer.app.status_message, "Series loading cancelled.");

    viewer.wait_for_series_loads();
    viewer.refresh_frame().expect("render empty panels");

    assert!(viewer.app.loaded.is_none());
    assert!(viewer
        .compare_panels
        .iter()
        .all(|panel| panel.app.loaded.is_none()));
    assert!(!viewer.cancel_series_loads(), "second cancel is a no-op");
}

#[test]
fn async_open_changes_workspace_only_for_the_first_readable_volume() {
    use crate::dicom::loader::tests::fixtures;
    use std::sync::Arc;

    let (mut viewer, _initial) = session();
    let (_old_study, _old_uids) = open_two_series(&mut viewer);
    viewer.wait_for_series_loads();
    viewer.refresh_frame().expect("render old workspace");
    let old_volume = Arc::clone(&viewer.app.loaded.as_ref().expect("primary").data);
    let old_peer = Arc::clone(
        &viewer.compare_panels[0]
            .app
            .loaded
            .as_ref()
            .expect("peer")
            .data,
    );
    let old_frame = viewer.compare_panels[0].view.frame().clone();
    let old_layout = viewer.workspace_layout;
    let old_root = viewer.study_root.clone();
    let old_index = viewer.primary_series_index;
    let export = tempfile::tempdir().expect("previous export");
    viewer.exported_copy = Some(export.path().into());

    let next = tempfile::tempdir().expect("replacement study");
    fixtures::grayscale::write_grayscale_presentation(next.path(), "MONOCHROME3", None)
        .expect("first ranked acquisition cannot render");
    viewer
        .begin_study_open_path(next.path().into())
        .expect("queue bad-only study");
    viewer.wait_for_study_open();
    assert_eq!(
        viewer.app.status_message,
        "Could not open study: no series in the selected study could be opened"
    );
    assert!(Arc::ptr_eq(
        &old_volume,
        &viewer.app.loaded.as_ref().expect("retained primary").data
    ));
    assert!(Arc::ptr_eq(
        &old_peer,
        &viewer.compare_panels[0]
            .app
            .loaded
            .as_ref()
            .expect("retained peer")
            .data
    ));
    assert_eq!(
        viewer.compare_panels[0].view.frame().rgba(),
        old_frame.rgba()
    );
    assert_eq!(viewer.workspace_layout, old_layout);
    assert_eq!(viewer.primary_series_index, old_index);
    assert_eq!(
        viewer
            .series_browser
            .as_ref()
            .map(|browser| (browser.active_index(), browser.len())),
        Some((0, 4))
    );
    assert_eq!(viewer.study_root, old_root);
    assert_eq!(viewer.exported_copy.as_deref(), Some(export.path()));

    fixtures::write_study(next.path(), "CT", fixtures::SERIES_UID, &fixtures::SAMPLES)
        .expect("add later readable acquisition");
    viewer
        .begin_study_open_path(next.path().into())
        .expect("queue mixed study");
    viewer
        .handle_events(&[WindowEvent::KeyDown {
            virtual_key: 0x1b,
            repeated: false,
            modifiers: ModifierState::NONE,
        }])
        .expect("Escape cancels Open Study");
    assert_eq!(viewer.app.status_message, "Study opening cancelled.");
    viewer.wait_for_study_open();
    assert_eq!(viewer.study_root, old_root);
    assert_eq!(viewer.exported_copy.as_deref(), Some(export.path()));

    viewer
        .begin_study_open_path(next.path().into())
        .expect("reopen mixed study");
    assert!(Arc::ptr_eq(
        &old_volume,
        &viewer
            .app
            .loaded
            .as_ref()
            .expect("still old while pending")
            .data
    ));
    viewer.wait_for_study_open();
    let browser = viewer.series_browser.as_ref().expect("new catalog");
    assert_eq!((browser.active_index(), browser.len()), (1, 2));
    assert_eq!(viewer.primary_series_index, Some(1));
    assert_eq!(viewer.study_root.as_deref(), Some(next.path()));
    assert_eq!(viewer.exported_copy, None);
    assert!(viewer.compare_panels.is_empty());
    assert_eq!(
        viewer
            .app
            .loaded
            .as_ref()
            .expect("later readable volume")
            .data
            .as_slice(),
        fixtures::displayed_samples(&fixtures::SAMPLES)
    );
    assert!(viewer
        .app
        .status_message
        .contains("skipped 1 unreadable series"));
}
