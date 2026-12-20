//! RITK startup discovery for the native Métis session.

use super::{NativeViewerObservation, NativeViewerSession, SeriesBrowser};
use crate::app::SnapApp;
use crate::dicom::input_path::{classify_dicom_input_path, DicomInputPath};
use crate::dicom::loader::{load_volume_from_path, scan_folder_for_series};
use crate::launch::NativePresentationSelection;
use anyhow::{anyhow, ensure, Context, Result};
use std::path::Path;
use std::sync::Arc;

pub(super) fn create_session(
    path: Option<&Path>,
    selected_uid: Option<&str>,
    capture_requested: bool,
    presentation_mode: NativePresentationSelection,
    capture_application: bool,
    comparison_uid: Option<&str>,
    observation: Arc<NativeViewerObservation>,
) -> Result<NativeViewerSession> {
    ensure!(
        selected_uid.is_none() || path.is_some(),
        "--series-instance-uid requires a startup study folder"
    );
    if let Some(path) = path.filter(|path| super::registered::manifest_path(path)) {
        ensure!(
            selected_uid.is_none() && comparison_uid.is_none(),
            "registered workspaces specify exact source acquisitions"
        );
        let (app, state, projection, views) =
            super::registered::prepare(path, presentation_mode)?;
        let mut session = NativeViewerSession::new_with_browser(
            SnapApp::default(),
            observation,
            capture_requested,
            NativePresentationSelection::Fixed(crate::launch::NativePresentationMode::Orthogonal),
            capture_application,
            None,
            None,
        )?;
        session.app = app;
        session.install_registered(state, projection, views);
        session.refresh_frame()?;
        session.observation.initial_frame_width.store(
            session.views[0].frame().width(),
            std::sync::atomic::Ordering::Relaxed,
        );
        session.observation.initial_frame_height.store(
            session.views[0].frame().height(),
            std::sync::atomic::Ordering::Relaxed,
        );
        return Ok(session);
    }
    let mut app = SnapApp::default();
    let browser = match path {
        Some(path) => prepare_initial_study(&mut app, path, selected_uid, capture_requested)?,
        None => None,
    };
    let mut session = NativeViewerSession::new_with_browser(
        app,
        observation,
        capture_requested,
        presentation_mode,
        capture_application,
        browser,
        comparison_uid,
    )?;
    session.study_root = path.map(Path::to_path_buf);
    Ok(session)
}

pub(super) fn prepare_initial_study(
    app: &mut SnapApp,
    path: &Path,
    selected_uid: Option<&str>,
    capture_requested: bool,
) -> Result<Option<SeriesBrowser>> {
    if selected_uid.is_some() && !path.is_dir() {
        return Err(anyhow!(
            "--series-instance-uid requires a DICOM study folder"
        ));
    }
    let input = classify_dicom_input_path(path);
    if input.dicom_root().is_some() {
        let single_instance = matches!(&input, DicomInputPath::SingleDicomFile { .. });
        let discovery_path = match &input {
            DicomInputPath::SingleDicomFile { root, .. } if root.as_os_str().is_empty() => {
                Path::new(".")
            }
            _ => path,
        };
        let tree =
            scan_folder_for_series(discovery_path).context("discover initial DICOM input")?;
        let series_count = tree.total_series();
        if series_count == 0 {
            if selected_uid.is_some() {
                return Err(anyhow!(
                    "requested SeriesInstanceUID is absent from the selected folder"
                ));
            }
            let volume = load_volume_from_path(path).context("open initial RITK study")?;
            app.load_volume(volume, "Loaded DICOM study.".to_owned());
            return Ok(None);
        }

        if capture_requested && series_count > 1 && selected_uid.is_none() && !single_instance {
            return Err(anyhow!(
                "native capture requires --series-instance-uid for multiple DICOM series"
            ));
        }
        let mut browser = SeriesBrowser::from_tree(&tree, selected_uid)?;
        let (volume, status) = if single_instance {
            let instance = path
                .canonicalize()
                .context("resolve selected DICOM instance")?;
            let index = browser
                .index_for_instance(&instance)
                .context("selected DICOM instance is not in the study catalog")?;
            browser.load_instance(index, &instance)?
        } else {
            browser.load_initial(selected_uid.map(|_| browser.active_index()))?
        };
        app.load_volume(volume, status);
        Ok(Some(browser))
    } else {
        let volume = load_volume_from_path(path).context("open initial RITK study")?;
        app.load_volume(volume, "Loaded DICOM study.".to_owned());
        Ok(None)
    }
}
