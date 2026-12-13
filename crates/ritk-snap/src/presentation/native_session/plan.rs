//! Explicit, offline study plans use the same admission, registration and strict
//! export boundaries as the interactive viewer. Never import external poses.
use super::{
    export_profile::{AnonymizationScope, Deidentification},
    startup, NativePresentationMode, NativePresentationSelection, NativeViewerObservation,
};
use crate::{
    registration::{estimate, resample, scalar_input},
    render::reslice::sampling::validate_volume,
    LoadedVolume,
};
use anyhow::{ensure, Context, Result};
use coeus_core::SequentialBackend;
use ritk_registration::AffineTransform;
use ritk_spatial::{Direction, Point, Spacing};
use serde::Deserialize;
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Path, PathBuf},
    sync::{atomic::AtomicBool, Arc},
};
mod contour;
mod source;
use source::Source;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Plan {
    output: PathBuf,
    reference: Source,
    ct_window: Option<[f32; 2]>,
    #[serde(default)]
    omit_reference: bool,
    segmentation: Option<contour::Segmentation>,
    #[serde(default)]
    moving: Vec<Source>,
    #[serde(default)]
    export_studies: Vec<String>,
    #[serde(default)]
    check_only: bool,
}

fn frame(v: &LoadedVolume) -> Option<(String, String)> {
    v.metadata
        .as_deref()?
        .common_spatial_reference()
        .map(|(s, f)| (s.into(), f.into()))
}
fn confirm_grid(fixed: &LoadedVolume, volume: &LoadedVolume) -> Result<()> {
    use crate::app::segmentation::grid::Grid;
    ensure!(fixed.shape == volume.shape, "reference dimensions changed");
    let grid = Grid::new(fixed)?;
    let loaded = Grid::new(volume)?;
    for a in 0..3 {
        grid.axis(
            a,
            std::array::from_fn(|i| volume.direction[3 * i + a]),
            volume.spacing[a],
        )?;
    }
    for z in [0., grid.extent(0)?] {
        for y in [0., grid.extent(1)?] {
            for x in [0., grid.extent(2)?] {
                let p = [z, y, x];
                grid.point(p, loaded.affine.voxel_to_patient(p))?;
            }
        }
    }
    Ok(())
}

fn save(
    fixed: &LoadedVolume,
    dir: &Path,
    name: &str,
    v: LoadedVolume,
    pose: AffineTransform,
) -> Result<()> {
    let image = ritk_image::Image::<f32, SequentialBackend, 3>::from_flat(
        Arc::unwrap_or_clone(v.data),
        v.shape,
        Point::new(v.origin),
        Spacing::new(v.spacing),
        Direction::from_row_major(v.direction),
    )?;
    let path = dir.join(format!("{name}.nii.gz"));
    ritk_nifti::write_nifti(&path, &image, &SequentialBackend)?;
    let reread = crate::dicom::loader::load_nifti_volume(&path)?;
    confirm_grid(fixed, &reread)?;
    ensure!(
        image.data_slice()? == reread.data.as_slice(),
        "image roundtrip failed"
    );
    fs::write(
        dir.join(format!("{name}.json")),
        serde_json::to_vec(pose.as_array())?,
    )?;
    Ok(())
}

/// Open the selected DICOM acquisitions and run a local JSON plan.
///
/// # Errors
/// Rejects invalid or ambiguous inputs, reused output directories, unqualified
/// spatial references, failed fits and incomplete exports. Only a fully written
/// run receives a completion record.
pub fn run_study_plan(root: &Path, plan: &Path) -> Result<()> {
    let plan: Plan = serde_json::from_slice(&fs::read(plan)?)?;
    let root = root.canonicalize()?;
    let dir = &plan.output;
    let mut names = BTreeSet::new();
    let mut aliases = BTreeSet::new();
    let mut folders = BTreeSet::new();
    if let Some([c, w]) = plan.ct_window {
        let (lo, hi) = (c - w * 0.5, c + w * 0.5);
        ensure!(
            crate::render::FileWindow::try_display(c, w).is_some()
                && lo.is_finite()
                && hi.is_finite()
                && lo < hi,
            "invalid CT window"
        );
    }
    for src in std::iter::once(&plan.reference).chain(&plan.moving) {
        let stem = src.name.to_ascii_lowercase();
        ensure!(
            !matches!(
                stem.as_str(),
                "lesion" | "expanded" | "overlay" | "measurements"
            ) && aliases.insert(stem),
            "output name collision"
        );
        let folder = src.folder(&root)?;
        ensure!(
            !folders
                .iter()
                .any(|(path, index): &(PathBuf, Option<usize>)| *path == folder
                    && (index.is_none() || src.partition.is_none() || *index == src.partition)),
            "overlapping acquisition inputs"
        );
        folders.insert((folder, src.partition));
        ensure!(
            !src.name.is_empty()
                && src
                    .name
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
                && names.insert(&src.name),
            "invalid or duplicate acquisition name"
        );
    }
    ensure!(
        plan.reference.pose_from.is_none() && plan.export_studies.iter().all(|n| names.contains(n)),
        "invalid plan references"
    );
    if !plan.check_only {
        ensure!(
            !dir.parent()
                .context("missing output parent")?
                .canonicalize()?
                .starts_with(&root),
            "destination overlaps input"
        );
    }
    let fixed = plan.reference.load(&root)?;
    let fixed_frame = frame(&fixed);
    let grid = scalar_input(&fixed)?;
    if let Some(s) = &plan.segmentation {
        contour::verify_reference(&grid, s)?;
    }
    if !plan.check_only {
        fs::create_dir(dir)?;
    }
    let mut instances = BTreeSet::new();
    tracing::info!("reference {:?} {:?}", grid.shape, grid.spacing);
    // Only the registration metric uses the optional window. Resampling
    // and export always see the original calibrated signal.
    let metric_input = |v: &LoadedVolume| {
        let mut image = v.clone();
        if let Some([c, w]) = plan
            .ct_window
            .filter(|_| v.modality.as_deref() == Some("CT"))
        {
            let (lo, hi) = (c - w * 0.5, c + w * 0.5);
            image.data = Arc::new(v.data.iter().map(|n| n.clamp(lo, hi)).collect());
        }
        image
    };
    let metric_grid = metric_input(&grid);
    let cancel = AtomicBool::new(false);
    let mut poses = BTreeMap::new();
    for src in std::iter::once(&plan.reference).chain(&plan.moving) {
        let name = &src.name;
        tracing::info!("opening {name}");
        let moving = if name == &plan.reference.name {
            fixed.clone()
        } else {
            src.load(&root).with_context(|| format!("load {name}"))?
        };
        let metadata = moving
            .metadata
            .as_deref()
            .context("missing acquisition metadata")?;
        for slice in &metadata.slices {
            let uid = slice
                .sop_instance_uid
                .as_deref()
                .filter(|v| !v.is_empty())
                .context("missing SOP instance identity")?;
            ensure!(
                instances.insert(uid.to_owned()),
                "overlapping DICOM instances"
            );
        }
        let spatial = frame(&moving);
        let shared = spatial
            .as_ref()
            .zip(fixed_frame.as_ref())
            .is_some_and(|(a, b)| a.1 == b.1);
        let input = scalar_input(&moving)?;
        tracing::info!("{name} {:?} shared={shared}", input.shape);
        if !plan.check_only && plan.export_studies.contains(name) {
            let uid = moving
                .metadata
                .as_deref()
                .and_then(|m| m.series_instance_uid.as_deref())
                .context("missing series UID")?;
            let mut session = startup::create_session(
                Some(&root),
                Some(uid),
                true,
                NativePresentationSelection::Fixed(NativePresentationMode::Orthogonal),
                false,
                None,
                Arc::new(NativeViewerObservation::default()),
            )?;
            session.anonymize_to(
                &dir.join(format!("strict-{name}")),
                AnonymizationScope::Study,
                Deidentification::Strict,
            )?;
            tracing::info!("verified strict export {name}");
        }
        let pose = if let Some(prior) = &src.pose_from {
            let (other, p) = poses
                .get(prior)
                .context("pose source must precede dependent volumes")?;
            ensure!(
                spatial.is_some() && other == &spatial,
                "pose reuse requires the same study and frame"
            );
            *p
        } else if name == &plan.reference.name || plan.check_only {
            AffineTransform::IDENTITY
        } else {
            let metric_volume = metric_input(&input);
            estimate(
                &metric_grid,
                &metric_volume,
                validate_volume(&metric_grid)?,
                validate_volume(&metric_volume)?,
                shared,
                &cancel,
            )?
        };
        poses.insert(name, (spatial, pose));
        if !(plan.check_only || plan.omit_reference && name == &plan.reference.name) {
            let result = if name == &plan.reference.name {
                input
            } else {
                resample(&grid, &input, &pose, &cancel)?
            };
            save(&grid, dir, name, result, pose)?;
            tracing::info!("verified {name}");
        }
    }
    if let Some(s) = &plan.segmentation {
        contour::segment((!plan.check_only).then_some(dir.as_path()), &grid, s)?;
    }
    if !plan.check_only {
        fs::write(dir.join("COMPLETE"),"AsterSlice research draft. Matrices map reference LPS mm to source LPS mm, row-major. Pixel review required.\n")?;
    }
    Ok(())
}

#[cfg(test)]
mod tests;
