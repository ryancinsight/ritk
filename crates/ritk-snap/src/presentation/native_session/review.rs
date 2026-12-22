//! Reproducible local viewing state shared by desktop review and frame capture.
use super::*;
use anyhow::{ensure, Context};
use serde::Deserialize;
use std::path::PathBuf;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Review {
    labels: Option<PathBuf>,
    tracts: Option<PathBuf>,
    pet: Option<PathBuf>,
    pet_opacity: Option<f32>,
    voxel: [usize; 3],
    window: Option<[f32; 2]>,
}
impl Review {
    pub(super) fn apply(&self, session: &mut NativeViewerSession, uid: Option<&str>) -> Result<()> {
        use crate::dicom::input_path::{classify_dicom_input_path, DicomInputPath};
        if let Some(catalog) = &session.series_browser {
            let path = session
                .study_root
                .as_deref()
                .context("review requires a study path")?;
            if !matches!(
                classify_dicom_input_path(path),
                DicomInputPath::SingleDicomFile { .. }
            ) {
                let mut matches = (0..catalog.len()).filter(|&i| {
                    catalog.choice(i).is_some_and(|c| {
                        uid.is_none_or(|id| c.acquisition.series_instance_uid() == id)
                    })
                });
                ensure!(matches.next()==Some(catalog.active_index()) && matches.next().is_none(),
                  "review requires one unambiguous acquisition, select a unique series or instance");
            }
        }
        let app = &mut session.app;
        let volume = app.loaded.as_ref().context("review needs a loaded image")?;
        let shape = volume.shape;
        let window = if let Some([c, w]) = self.window {
            crate::render::FileWindow::try_display(c, w)
        } else {
            // Exclude padded air for a robust preview of registered scalar MR.
            let mut values: Vec<_> = volume
                .data
                .iter()
                .copied()
                .filter(|x| x.is_finite() && *x > 0.)
                .collect();
            ensure!(
                !values.is_empty(),
                "supply a display window for nonpositive data"
            );
            let rank = (values.len() - 1) * 999 / 1000;
            let high = *values.select_nth_unstable_by(rank, f32::total_cmp).1;
            crate::render::FileWindow::try_display(high * 0.5, high)
        }
        .context("invalid display window")?;
        for (axis, index) in self.voxel.into_iter().enumerate() {
            ensure!(index < shape[axis], "review point outside image");
            app.set_slice_for_axis(axis, index);
        }
        app.assign_user_window(window);
        app.show_crosshair = false;
        if let Some(path) = &self.labels {
            app.load_segmentation_nifti_file(path);
            ensure!(app.label_editor.is_some(), "{}", app.status_message);
        }
        ensure!(
            self.pet.is_some() || self.pet_opacity.is_none(),
            "PET opacity requires a PET source"
        );
        if let Some(path) = &self.pet {
            app.status_message = app.attach_pet(path, self.pet_opacity.unwrap_or(0.5))?;
        }
        if let Some(path) = &self.tracts {
            app.status_message = app.attach_tracts(path)?;
        }
        app.bump_visual_revision();
        session.refresh_frame()?;
        Ok(())
    }
}

/// Open an image at an explicit voxel, optionally importing labels after checking the lattice.
///
/// # Errors
/// Returns input, grid, presentation or capture errors.
pub fn run_review(
    path: &Path,
    uid: Option<&str>,
    settings: &Path,
    capture: Option<&Path>,
) -> Result<()> {
    use crate::dicom::input_path::{classify_dicom_input_path, DicomInputPath};
    let input = classify_dicom_input_path(path);
    let path = match &input {
        DicomInputPath::DicomDirFile { file, .. } if !file.is_file() => {
            anyhow::bail!("selected DICOMDIR does not exist")
        }
        DicomInputPath::DicomDirFile { root, .. } if root.as_os_str().is_empty() => Path::new("."),
        DicomInputPath::DicomDirFile { root, .. } => root.as_path(),
        _ => path,
    };
    let review = serde_json::from_slice(&std::fs::read(settings)?)?;
    super::desktop::present(
        Some(path),
        uid,
        capture,
        NativePresentationSelection::Fixed(NativePresentationMode::Orthogonal),
        false,
        None,
        Some(review),
    )?;
    Ok(())
}

#[cfg(test)]
#[test]
fn workflow_missing_index_must_not_select_a_sibling_acquisition() -> Result<()> {
    use crate::dicom::loader::tests::fixtures::*;
    let _trace = crate::tests::trace();
    let arrange = tracing::info_span!("arrange").entered();
    let root = tempfile::tempdir()?;
    write_study(root.path(), "CT", SERIES_UID, &SAMPLES)?;
    let request = root.path().join("review.json");
    std::fs::write(&request, r#"{"voxel":[1,1,1],"window":[100,200]}"#)?;
    let png = root.path().join("capture.png");
    drop(arrange);
    let act = tracing::info_span!("act").entered();
    let result = run_review(&root.path().join("DICOMDIR"), None, &request, Some(&png));
    drop(act);
    let _assert = tracing::info_span!("assert").entered();
    ensure!(result.is_err() && !png.exists());
    Ok(())
}
