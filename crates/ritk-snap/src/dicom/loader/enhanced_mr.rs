//! Resolve one Enhanced MR group against the validated bytes retained by the scan.
use crate::dicom::series_tree::DiscoveredSeries;
use crate::{AcquiredPlanes, LoadedVolume};
use aequitas::systems::si::{quantities::Length, units::Millimeter};
use anyhow::{ensure, Context, Result};
use ritk_io::format::dicom::{
    load_initial_mr_stack_with_budget, load_selected_mr_stack_with_budget, mr_stacks_with_budget,
    MrStack, MultiFrameVolume,
};
use ritk_io::{DicomReadMetadata, DicomSeriesInfo, ScannedDicomSeries};
use std::sync::Arc;

pub(super) fn enhanced(meta: &DicomReadMetadata) -> bool {
    meta.slices.first().and_then(|s| s.sop_class_uid.as_deref())
        == Some("1.2.840.10008.5.1.4.1.1.4.1")
}

fn source(meta: &DicomReadMetadata) -> Result<&[u8]> {
    ensure!(
        meta.slices.len() == 1 && enhanced(meta),
        "Select one Enhanced MR object"
    );
    meta.slices[0]
        .part10_bytes
        .as_deref()
        .context("missing Enhanced MR source")
}

pub(crate) fn append(
    entries: &mut Vec<DiscoveredSeries>,
    info: DicomSeriesInfo,
    meta: &DicomReadMetadata,
    budget: &ritk_io::DicomReadBudget,
) -> Result<()> {
    if enhanced(meta) {
        let stacks = mr_stacks_with_budget(source(meta)?, budget)?;
        if !stacks.is_empty() {
            for stack in stacks {
                entries.push(DiscoveredSeries::new(
                    info.clone().with_mr_stack(stack),
                    meta,
                ));
            }
            return Ok(());
        }
    }
    entries.push(DiscoveredSeries::new(info, meta));
    Ok(())
}

pub(super) fn initial(
    scan: &ScannedDicomSeries,
    budget: &ritk_io::DicomReadBudget,
) -> Result<Option<LoadedVolume>> {
    let bytes = source(&scan.metadata)?;
    load_initial_mr_stack_with_budget(bytes, budget)?
        .map(|(stack, flat)| present(scan, stack, flat))
        .transpose()
}

pub(crate) fn load(
    scan: &ScannedDicomSeries,
    stack: &MrStack,
    budget: &ritk_io::DicomReadBudget,
) -> Result<LoadedVolume> {
    let flat = load_selected_mr_stack_with_budget(source(&scan.metadata)?, stack, budget)?;
    present(scan, stack.clone(), flat)
}

fn present(
    scan: &ScannedDicomSeries,
    stack: MrStack,
    flat: MultiFrameVolume,
) -> Result<LoadedVolume> {
    let mut meta = scan.metadata.clone_without_part10_bytes();
    let slice = &mut meta.slices[0];
    slice.mr_stack = Some(Arc::new(stack));
    // Exact samples use object-local frame indices. A resampled plane has none.
    slice.exact_pixels = None;
    meta.dimensions = [flat.shape[1], flat.shape[2], flat.shape[0]];
    meta.spacing = flat.spacing.to_array().map(Length::from_unit::<Millimeter>);
    meta.origin = flat.origin.to_array().map(Length::from_unit::<Millimeter>);
    meta.direction = flat.direction.to_column_major();
    let acquired = if flat.slice_provenance.is_none() {
        AcquiredPlanes::ObjectFrames
    } else {
        AcquiredPlanes::Unqualified
    };
    let mut volume = super::dicom_load::loaded_volume_from_scalar_data(
        Arc::new(flat.data),
        flat.shape,
        meta.spacing_mm(),
        meta.origin_mm(),
        flat.direction.to_row_major(),
        meta,
        acquired,
    )?;
    volume.padding = flat.padding.into_shared();
    Ok(volume)
}

pub(crate) fn preview(scan: &ScannedDicomSeries, stack: &MrStack) -> Result<LoadedVolume> {
    let budget = super::dicom_load::preview::preview_budget()?;
    let flat = ritk_io::format::dicom::load_selected_mr_stack_with_budget(
        source(&scan.metadata)?,
        stack,
        &budget,
    )?;
    present(scan, stack.clone(), flat)
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn preview_file(path: &std::path::Path, stack: &MrStack) -> Result<LoadedVolume> {
    let scan = ritk_io::scan_dicom_files_with_budget(
        &[path.to_owned()],
        &super::dicom_load::preview::preview_budget()?,
    )?;
    preview(&scan, stack)
}
