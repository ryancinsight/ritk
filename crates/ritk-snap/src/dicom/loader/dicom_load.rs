//! DICOM series loading into LoadedVolume.

use std::borrow::Cow;
use std::path::Path;
use std::sync::Arc;

use super::disk_budget;
use anyhow::{Context, Result};
#[cfg(not(target_arch = "wasm32"))]
pub(crate) use preview::load_volume_from_dicom_instance;
#[cfg(target_arch = "wasm32")]
pub(crate) use preview::load_volume_from_preview_bytes;
use ritk_io::format::dicom::StandaloneCt;
use ritk_io::{
    decode_dicom_series, load_color_multiframe_flat_from_bytes_with_budget,
    load_dicom_multiframe_flat_from_bytes_with_budget, DicomReadBudget, EnhancedPetSelection,
};
use tracing::info;

use crate::{AcquiredPlanes, LoadedVolume};

mod admission;
use admission::{is_enhanced_pet, multiframe_info_for_series};

pub(super) mod preview;
mod selection;
pub(crate) use selection::load_volume_from_series_info;

/// Load a DICOM series from a pre-scanned series descriptor into a [`LoadedVolume`].
///
/// This is the zero-disk counterpart of [`load_dicom_volume`]: callers that
/// have already obtained a scanned series descriptor (e.g. via
/// [`ritk_io::scan_dicom_instances`] or [`ritk_io::scan_dicom_part10_bytes`])
/// pass it directly instead of re-scanning a directory. Pixel decode uses
/// `part10_bytes` from the slice metadata when present, falling back to
/// file-path I/O otherwise.
///
/// Both scalar and RGB color series are supported.
pub fn load_volume_from_scanned_series(
    series: ritk_io::ScannedDicomSeries,
) -> Result<LoadedVolume> {
    load_scanned_series(Cow::Owned(series), Source::Memory)
}

pub(crate) fn load_disk_series(series: ritk_io::ScannedDicomSeries) -> Result<LoadedVolume> {
    if is_enhanced_pet(&series)
        && series
            .metadata
            .slices
            .iter()
            .all(|s| s.part10_bytes.is_some())
    {
        let mut metadata = series.metadata;
        let (selection, slices) =
            EnhancedPetSelection::from_owned_instances(metadata.slices, disk_budget())?;
        metadata.slices = slices;
        return present_pet(metadata, selection);
    }
    let mut volume = load_scanned_series(Cow::Owned(series), Source::Disk)?;
    // Match scalar reconstruction. Disk reload revalidates the acquisition.
    // Do not pin or clone hundreds of MiB of encoded pixels in every pane.
    if let Some(metadata) = volume.metadata.as_mut() {
        for slice in &mut metadata.slices {
            slice.part10_bytes = None;
        }
    }
    Ok(volume)
}

/// Decode a catalog entry while leaving its validated bytes available for reload and export.
#[cfg(any(target_arch = "wasm32", test))]
pub(crate) fn load_volume_from_borrowed_series(
    series: &ritk_io::ScannedDicomSeries,
) -> Result<LoadedVolume> {
    load_scanned_series(Cow::Borrowed(series), Source::Memory)
}

enum Source {
    Disk,
    Memory,
}

fn load_scanned_series(
    mut series: Cow<'_, ritk_io::ScannedDicomSeries>,
    source: Source,
) -> Result<LoadedVolume> {
    let budget = match source {
        Source::Disk => disk_budget(),
        Source::Memory => &DicomReadBudget::DEFAULT,
    };
    if super::enhanced_mr::enhanced(&series.metadata)
        && let Some(volume) = super::enhanced_mr::initial(&series, budget)?
    {
        return Ok(volume);
    }
    if is_enhanced_pet(&series) {
        return load_enhanced_pet_from_scanned_series(series, budget);
    }
    if let Some(mut info) = multiframe_info_for_series(&series, budget)? {
        if let (Source::Disk, Cow::Owned(scan)) = (source, &mut series)
            && info.owned.is_none()
        {
            info.owned = scan.metadata.slices[0].part10_bytes.take();
        }
        return load_dicom_multiframe_volume_from_scanned_series(series, info, budget);
    }

    let is_rgb = series
        .metadata
        .photometric_interpretation
        .as_deref()
        .is_some_and(|pi| {
            ritk_io::format::dicom::TransferSyntaxKind::from_uid(
                series
                    .metadata
                    .slices
                    .first()
                    .and_then(|s| s.transfer_syntax_uid.as_deref())
                    .unwrap_or(""),
            )
            .decodes_to_rgb(pi)
        });
    if is_rgb {
        let (flat, dims) = ritk_io::decode_color_series_with_budget(&series.metadata, budget)
            .with_context(|| "failed to load DICOM RGB series from scanned instances")?;
        return Ok(loaded_volume_from_color_flat(
            flat,
            dims,
            volume_metadata(series),
            None,
        ));
    }
    let mosaic = super::mosaic::inspect(&series);
    let decoded = match series {
        Cow::Owned(series) => decode_dicom_series(series, budget),
        Cow::Borrowed(series) => ritk_io::decode_dicom_series_borrowed(series, budget),
    }
    .with_context(|| "failed to load DICOM series from scanned instances")?;
    mosaic.process(loaded_volume_from_decoded_series(decoded)?, budget)
}

pub(super) fn load_standalone(image: StandaloneCt) -> Result<LoadedVolume> {
    loaded_volume_from_decoded_series(image.decode()?)
}

fn loaded_volume_from_decoded_series(decoded: ritk_io::DecodedDicomSeries) -> Result<LoadedVolume> {
    let acquired_planes = if decoded.resampled_slice_grid {
        AcquiredPlanes::Unqualified
    } else {
        AcquiredPlanes::SourceInstances
    };
    let mut volume = loaded_volume_from_scalar_data(
        Arc::new(decoded.volume),
        decoded.shape,
        decoded.spacing.to_array(),
        decoded.origin.to_array(),
        decoded.direction.to_row_major(),
        decoded.metadata,
        acquired_planes,
    )?;
    volume.padding = decoded.padding.into_shared();
    Ok(volume)
}

/// Convert a substrate-free scalar buffer and resolved DICOM metadata into a
/// viewer volume. This is shared by the conventional series reader and the
/// single-object multi-frame reader.
pub(super) fn loaded_volume_from_scalar_data(
    pixels: Arc<Vec<f32>>,
    shape: [usize; 3],
    spacing: [f64; 3],
    origin: [f64; 3],
    direction: [f64; 9],
    meta: ritk_io::DicomReadMetadata,
    acquired_planes: AcquiredPlanes,
) -> Result<LoadedVolume> {
    let modality = meta.modality;
    let patient_name = meta.patient_name.clone();
    let patient_id = meta.patient_id.clone();
    let study_date = meta.study_date;
    let series_description = meta.series_description.clone();
    let series_time = meta.series_time;
    let patient_weight_kg = meta.patient_weight_kg;
    let injected_dose_bq = meta.radionuclide_total_dose_bq;
    let radionuclide_half_life_s = meta.radionuclide_half_life_s;
    let radiopharmaceutical_start_time = meta.radiopharmaceutical_start_time;
    let decay_correction = meta.decay_correction;
    let samples = pixels.len();
    let volume = LoadedVolume {
        data: pixels,
        shape,
        channels: 1,
        spacing,
        origin,
        direction,
        metadata: Some(Box::new(meta)),
        acquired_planes,
        source: None,
        modality,
        patient_name,
        patient_id,
        study_date,
        series_description,
        series_time,
        patient_weight_kg,
        injected_dose_bq,
        radionuclide_half_life_s,
        radiopharmaceutical_start_time,
        decay_correction,
        padding: ritk_io::StoredPaddingMask::new(samples),
    };
    crate::render::GrayscalePresentation::for_volume(&volume)
        .map_err(|error| anyhow::anyhow!("invalid DICOM grayscale presentation: {error}"))?;
    if volume
        .metadata
        .as_deref()
        .is_some_and(crate::render::grayscale::has_alternative_voi_lut)
    {
        if crate::render::grayscale::qualified_window_source(&volume, 0, 0).is_none() {
            anyhow::bail!(
                "DICOM VOI LUT Sequence cannot be applied and authored windows have no qualified acquired-plane mapping"
            );
        }
        crate::render::grayscale::validate_voi_luts(&volume)
            .map_err(|error| anyhow::anyhow!("invalid DICOM VOI LUT: {error}"))?;
    }
    Ok(volume)
}

fn volume_metadata(series: Cow<'_, ritk_io::ScannedDicomSeries>) -> ritk_io::DicomReadMetadata {
    match series {
        Cow::Owned(series) => series.metadata,
        Cow::Borrowed(series) => series.metadata.clone_without_part10_bytes(),
    }
}

fn load_enhanced_pet_from_scanned_series(
    series: Cow<'_, ritk_io::ScannedDicomSeries>,
    budget: &DicomReadBudget,
) -> Result<LoadedVolume> {
    let selection = EnhancedPetSelection::from_instances(&series.metadata.slices, budget)?;
    present_pet(volume_metadata(series), selection)
}

fn present_pet(
    mut meta: ritk_io::DicomReadMetadata,
    selection: EnhancedPetSelection,
) -> Result<LoadedVolume> {
    let first = &selection.volumes()[0];
    let data = Arc::clone(&first.data);
    let shape = first.shape;
    let spacing = first.spacing.to_array();
    let origin = first.origin.to_array();
    let direction = first.direction.to_row_major();
    meta.enhanced_pet_selection = Some(selection);
    let mut loaded = loaded_volume_from_scalar_data(
        data,
        shape,
        spacing,
        origin,
        direction,
        meta,
        AcquiredPlanes::Unqualified,
    )?;
    loaded
        .select_enhanced_pet_volume(0)
        .context("Enhanced PET initial volume is unavailable")?;
    Ok(loaded)
}

/// Load one scalar multi-frame object through the RITK multi-frame reader.
///
/// This path is deliberately selected before the ordinary series loader, whose
/// per-slice decoder requests frame zero by contract. It preserves every
/// spatial frame and adopts the multi-frame reader's geometry and rescale
/// decisions into the viewer's format-erased volume carrier.
fn load_dicom_multiframe_volume_from_scanned_series(
    series: Cow<'_, ritk_io::ScannedDicomSeries>,
    admission::MultiFrame {
        info: info_samples,
        owned,
    }: admission::MultiFrame,
    budget: &DicomReadBudget,
) -> Result<LoadedVolume> {
    let [slice] = series.metadata.slices.as_slice() else {
        anyhow::bail!("DICOM multi-frame loading requires exactly one object");
    };
    let bytes = slice
        .part10_bytes
        .as_deref()
        .or(owned.as_deref())
        .context("missing validated multi-frame source")?;
    if info_samples.samples_per_pixel == 3 {
        let color = load_color_multiframe_flat_from_bytes_with_budget(&slice.path, bytes, budget)
            .context("failed to load DICOM RGB multi-frame object")?;
        let mut metadata = volume_metadata(series);
        metadata.dimensions = [color.shape[1], color.shape[2], color.shape[0]];
        metadata.spacing = color.spacing.to_array().map(
            aequitas::systems::si::quantities::Length::from_unit::<
                aequitas::systems::si::units::Millimeter,
            >,
        );
        metadata.origin = color.origin.to_array().map(
            aequitas::systems::si::quantities::Length::from_unit::<
                aequitas::systems::si::units::Millimeter,
            >,
        );
        metadata.direction = color.direction.to_column_major();
        return Ok(loaded_volume_from_color_flat(
            color.data,
            color.shape,
            metadata,
            None,
        ));
    }
    if info_samples.samples_per_pixel != 1 {
        anyhow::bail!("DICOM multi-frame viewer requires scalar or RGB SamplesPerPixel");
    }

    let flat = if let Some(payload) = owned {
        ritk_io::format::dicom::load_dicom_multiframe_flat_from_owned_with_budget(
            &slice.path,
            payload,
            budget,
        )
    } else {
        load_dicom_multiframe_flat_from_bytes_with_budget(&slice.path, bytes, budget)
    }
    .context("failed to load DICOM multi-frame object")?;

    let mut metadata = volume_metadata(series);
    // Resampled frames have no one-to-one source frame; acquired frames
    // share the object's top-level attributes (PS3.3 C.11.2 for VOI).
    let acquired_planes = if flat.slice_provenance.is_some() {
        AcquiredPlanes::Unqualified
    } else {
        AcquiredPlanes::ObjectFrames
    };
    if flat.slice_provenance.is_some() {
        for slice in &mut metadata.slices {
            slice.exact_pixels = None;
        }
    } else if let Some(raw) = metadata
        .slices
        .first_mut()
        .and_then(|s| s.exact_pixels.as_mut())
    {
        raw.set_frame_rescale(
            info_samples
                .per_frame
                .iter()
                .map(|frame| {
                    [
                        frame.rescale_slope.unwrap_or(info_samples.rescale_slope),
                        frame
                            .rescale_intercept
                            .unwrap_or(info_samples.rescale_intercept),
                    ]
                })
                .collect(),
        );
    }
    metadata.slice_sources = flat.rectified_sources;
    metadata.enhanced_pet_suv = flat.suv_bw;
    metadata.dimensions = [flat.shape[1], flat.shape[2], flat.shape[0]];
    metadata.spacing = flat.spacing.to_array().map(
        aequitas::systems::si::quantities::Length::from_unit::<
            aequitas::systems::si::units::Millimeter,
        >,
    );
    metadata.origin = flat.origin.to_array().map(
        aequitas::systems::si::quantities::Length::from_unit::<
            aequitas::systems::si::units::Millimeter,
        >,
    );
    let direction = flat.direction.to_row_major();
    metadata.direction = flat.direction.to_column_major();
    let mut volume = loaded_volume_from_scalar_data(
        Arc::new(flat.data),
        flat.shape,
        metadata.spacing_mm(),
        metadata.origin_mm(),
        direction,
        metadata,
        acquired_planes,
    )?;
    volume.padding = flat.padding.into_shared();
    Ok(volume)
}

/// Build a colour [`LoadedVolume`] from the substrate-free flat RGB core.
///
/// `flat` is the interleaved-RGB `f32` buffer produced by
/// [`ritk_io::load_color_volume_flat`], `dims` its `[depth, rows, cols, 3]`
/// shape. Spatial metadata is taken verbatim from `meta`; the direction array
/// is the row-major readout of the column-major direction cosines, matching
/// the physical-axis convention used by the scalar loader.
fn loaded_volume_from_color_flat(
    flat: Vec<f32>,
    dims: [usize; 4],
    meta: ritk_io::DicomReadMetadata,
    source: Option<std::path::PathBuf>,
) -> LoadedVolume {
    let [depth, rows, cols, _channels] = dims;
    let shape = [depth, rows, cols];
    let spacing = meta.spacing_mm();
    let origin = meta.origin_mm();
    // `meta.direction` is column-major; the scalar path and the former
    // `RgbVolume` carrier both surface direction cosines in row-major order,
    // i.e. the transpose of the stored column-major array.
    let d = meta.direction;
    let direction = [d[0], d[3], d[6], d[1], d[4], d[7], d[2], d[5], d[8]];
    let modality = meta.modality;
    let patient_name = meta.patient_name.clone();
    let patient_id = meta.patient_id.clone();
    let study_date = meta.study_date;
    let series_description = meta.series_description.clone();
    let series_time = meta.series_time;
    let patient_weight_kg = meta.patient_weight_kg;
    let injected_dose_bq = meta.radionuclide_total_dose_bq;
    let radionuclide_half_life_s = meta.radionuclide_half_life_s;
    let radiopharmaceutical_start_time = meta.radiopharmaceutical_start_time;
    let decay_correction = meta.decay_correction;
    LoadedVolume {
        data: Arc::new(flat),
        shape,
        channels: 3,
        spacing,
        origin,
        direction,
        metadata: Some(Box::new(meta)),
        acquired_planes: AcquiredPlanes::Unqualified,
        source,
        modality,
        patient_name,
        patient_id,
        study_date,
        series_description,
        series_time,
        patient_weight_kg,
        injected_dose_bq,
        radionuclide_half_life_s,
        radiopharmaceutical_start_time,
        decay_correction,
        padding: ritk_io::StoredPaddingMask::new(depth.saturating_mul(rows).saturating_mul(cols)),
    }
}

/// Load an unambiguous DICOM directory, indexed DICOMDIR, or explicitly selected file.
///
/// A selected file uses the same display partition as the series browser.
/// Revalidate its exact members, series identity and geometry before decoding.
/// Unsupported or ambiguous inputs return the provider error without a color-probe fallback.
///
/// # Errors
/// Returns scan, decode, or geometry errors from the DICOM provider.
pub fn load_dicom_volume<P: AsRef<Path>>(path: P) -> Result<LoadedVolume> {
    let path = path.as_ref();
    info!("loading DICOM volume");
    let mut volume = if path.is_file() && !super::scan::is_index(path) {
        selection::load_selected_file(path)?
    } else {
        #[cfg(not(target_arch = "wasm32"))]
        let permit = super::pressure::unmeasured()?;
        match ritk_io::scan_dicom_path_with_budget(path, disk_budget()) {
            Ok(series) => load_disk_series(series)?,
            Err(error) => {
                // The standalone fallback will acquire its own permit.
                #[cfg(not(target_arch = "wasm32"))]
                drop(permit);
                standalone_selection(path)
                    .ok_or(error)
                    .context("failed to scan DICOM input")??
            }
        }
    };
    volume.source = Some(path.to_path_buf());
    Ok(volume)
}

/// An ambiguous directory or an authoritative index cannot be replaced
/// with a directly read standalone file.
fn standalone_selection(path: &Path) -> Option<Result<LoadedVolume>> {
    if !path.is_dir() {
        return None;
    }
    let entries =
        ritk_io::DicomStudyCatalog::display_entries_with_budget(path, disk_budget()).ok()?;
    let [entry] = entries.as_slice() else {
        return None;
    };
    entry
        .series_instance_uid()
        .is_empty()
        .then(|| load_volume_from_series_info(entry))
}
