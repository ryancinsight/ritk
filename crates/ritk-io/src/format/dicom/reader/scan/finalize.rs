//! Shared post-processing logic for directory and instance DICOM scans.
//!
//! `finalize_scanned_series` implements the common pipeline after per-slice
//! metadata extraction:
//! geometry assembly and `DicomSeriesInfo` construction.

use aequitas::systems::si::{quantities::Length, units::Millimeter};
use std::path::PathBuf;

use super::super::types::{DicomSeriesInfo, DicomSliceMetadata, SeriesFirstSeen, SeriesGeometry};

use super::geometry::{
    assemble_direction, assemble_origin, check_pixel_spacing_consistency, compute_slice_normal,
    compute_spacing_z, has_common_orientation, sort_slices_spatially,
};
use super::metadata::build_series_object;

/// Shared post-processing logic for both directory and instance scans.
///
/// After the caller has finished extracting per-slice metadata (the phase
/// unique to each scan mode), this function performs:
///
/// - Input is one validated series with consistent image dimensions
/// - Slice normal computation
/// - Slice sorting
/// - Cross-slice IOP consistency guard
/// - Cross-slice PixelSpacing consistency guard
/// - Z-spacing computation
/// - Direction/origin assembly
/// - `build_series_object` call
/// - `assemble_metadata` call
/// - `DicomSeriesInfo` construction
///
/// # Parameters
/// - `slices`: already-parsed slice metadata
/// - `first`: accumulated `SeriesFirstSeen` from the parse phase
/// - `series_path`: path to use in the returned `DicomSeriesInfo`
/// - `sort_tiebreaker`: final comparator for slice sorting (filename vs SOP UID)
pub(in crate::format::dicom::reader) fn finalize_scanned_series(
    mut slices: Vec<DicomSliceMetadata>,

    first: SeriesFirstSeen,
    series_path: PathBuf,
    sort_tiebreaker: fn(&DicomSliceMetadata, &DicomSliceMetadata) -> std::cmp::Ordering,
) -> anyhow::Result<DicomSeriesInfo> {
    // ── Geometry pipeline ──────────────────────────────────────────────

    let maybe_normal = compute_slice_normal(&slices);
    let recovered = if first.modality.as_deref() == Some("MR") {
        super::mr_order::recover(&mut slices)
            .map_err(|e| anyhow::anyhow!("MR images require individual display: {e}"))?
    } else {
        None
    };
    if recovered.is_none() {
        sort_slices_spatially(&mut slices, maybe_normal, sort_tiebreaker);
    }
    // PS3.3 C.8.2.1 defines GantryDetectorTilt as nominal equipment
    // information. A reconstruction can already be tilt-corrected. Keep
    // source orientations (including missing values) intact.
    if slices
        .iter()
        .any(|s| s.gantry_tilt_degrees().is_some_and(|t| t != 0.0))
    {
        tracing::warn!("DICOM gantry tilt reported; using image plane geometry");
    }

    check_pixel_spacing_consistency(&slices);

    let rows = first.rows.unwrap_or(0) as usize;
    let cols = first.cols.unwrap_or(0) as usize;

    // Mixed orientations have no common projection. Discovery retains them
    // for inspection. Enhanced PET concatenations resolve their per-frame
    // positions after dimension selection in the multiframe reader.
    let spatial_slices = if !has_common_orientation(&slices)
        || slices.first().and_then(|s| s.sop_class_uid.as_deref())
            == Some("1.2.840.10008.5.1.4.1.1.130")
    {
        &[][..]
    } else {
        slices.as_slice()
    };
    let spacing_z = match &recovered {
        Some(grid) => Length::from_unit::<Millimeter>(grid.pitch),
        None => compute_spacing_z(spatial_slices, maybe_normal, first.slice_thickness)?,
    };
    let [row_spacing, col_spacing] = first
        .pixel_spacing
        .unwrap_or_else(|| [Length::from_unit::<Millimeter>(1.0); 2]);
    let spacing = [spacing_z, row_spacing, col_spacing];

    let direction = assemble_direction(&slices);
    let origin = recovered.map_or_else(
        || assemble_origin(&slices),
        |g| g.origin.map(Length::from_unit::<Millimeter>),
    );

    let series_object = build_series_object(&series_path, &slices);
    let metadata = super::metadata::assemble_metadata(
        first,
        slices,
        SeriesGeometry {
            rows,
            cols,
            spacing,
            origin,
            direction,
        },
        series_object,
    );
    Ok(DicomSeriesInfo {
        path: series_path,
        num_slices: metadata.slices.len(),
        metadata,
    })
}
