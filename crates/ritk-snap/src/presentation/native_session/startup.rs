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
        let (app, state, projection, views) = super::registered::prepare(path, presentation_mode)?;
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

#[cfg(test)]
mod stack_qualification {
    #![allow(clippy::print_stdout)] // Test output is the workflow's measurement contract.
    use super::*;
    use crate::launch::NativePresentationMode;
    use crate::session::{save_to_file, workspace::tests::fixture};
    use std::process::Command;

    // Run each stack reservation in a separate process. A real stack overflow
    // aborts Rust's process and must not terminate the controlling test.
    #[test]
    #[ignore = "isolated child of registered_startup_stack_matrix"]
    fn registered_startup_stack_child() -> Result<()> {
        let path = std::path::PathBuf::from(
            std::env::var_os("RITK_STACK_FIXTURE").context("fixture path")?,
        );
        let bytes: usize = std::env::var("RITK_STACK_BYTES")?.parse()?;
        std::thread::Builder::new()
            .stack_size(bytes)
            .spawn(move || -> Result<()> {
                let session = create_session(
                    Some(&path),
                    None,
                    false,
                    NativePresentationSelection::Fixed(NativePresentationMode::Orthogonal),
                    true,
                    None,
                    Arc::new(NativeViewerObservation::default()),
                )?;
                std::hint::black_box(&session);
                Ok(())
            })?
            .join()
            .map_err(|_| anyhow!("startup worker panicked"))??;
        Ok(())
    }

    // This measures the minimum tested passing reservation, not high-water
    // stack usage. The OS may round requested thread stack sizes.
    #[test]
    #[ignore = "explicit startup stack reservation qualification"]
    fn registered_startup_stack_matrix() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let path = directory.path().join("workspace.json");
        save_to_file(&fixture(&path)?, &path)?;
        let executable = std::env::current_exe()?;
        let mut first_pass = None;
        println!("requested_stack_bytes,status");
        for kib in [256, 512, 768, 1024, 1536, 2048, 4096] {
            let bytes = kib * 1024;
            let output = Command::new(&executable)
                .args([
                    "registered_startup_stack_child",
                    "--ignored",
                    "--test-threads=1",
                    "--nocapture",
                ])
                .env("RITK_STACK_FIXTURE", &path)
                .env("RITK_STACK_BYTES", bytes.to_string())
                .output()?;
            let stdout = String::from_utf8_lossy(&output.stdout);
            let stderr = String::from_utf8_lossy(&output.stderr);
            if output.status.success() {
                ensure!(
                    stdout.contains("1 passed"),
                    "child test did not execute: {stdout}"
                );
                first_pass.get_or_insert(bytes);
                println!("{bytes},pass");
            } else {
                let overflow = stderr.to_ascii_lowercase().contains("stack overflow")
                    || output.status.code() == Some(0xc00000fdu32 as i32);
                ensure!(
                    overflow,
                    "unexpected child failure at {bytes}: {}\n{stdout}\n{stderr}",
                    output.status
                );
                println!("{bytes},stack_overflow");
            }
        }
        if std::env::var_os("RITK_PROFILE_STARTUP").is_some() {
            for (program, options) in [
                ("/usr/bin/time", &["-o", "startup-rss.txt", "-f", "%M"][..]),
                (
                    "valgrind",
                    &[
                        "--tool=massif",
                        "--stacks=yes",
                        "--heap=no",
                        "--time-unit=B",
                        "--massif-out-file=startup.massif",
                    ][..],
                ),
            ] {
                let output = Command::new(program)
                    .args(options)
                    .arg(&executable)
                    .args([
                        "registered_startup_stack_child",
                        "--ignored",
                        "--test-threads=1",
                    ])
                    .env("RITK_STACK_FIXTURE", &path)
                    .env("RITK_STACK_BYTES", "4194304")
                    .output()?;
                let stdout = String::from_utf8_lossy(&output.stdout);
                ensure!(
                    output.status.success() && stdout.contains("1 passed"),
                    "{program} failed: {stdout} {}",
                    String::from_utf8_lossy(&output.stderr)
                );
            }
        }
        let minimum = first_pass.context("no stack reservation passed")?;
        println!("minimum_tested_passing_stack_bytes={minimum}");
        Ok(())
    }
}
