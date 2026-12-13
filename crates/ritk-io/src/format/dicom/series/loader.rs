//! Series loading — `load_dicom_series`, `read_dicom_series`, and the `DicomReader` facade.

use aequitas::systems::si::{quantities::Length, units::Millimeter};
use anyhow::{bail, Context, Result};
use coeus_core::ComputeBackend;
use ritk_core::image::Image;
use ritk_dicom::dataset::DicomFile;
use ritk_dicom::tags;
use ritk_dicom::{
    decode_frame_with, read_file_with_budget, DecodeFrameRequest, NativeBackend, ParseBudget,
    PixelLayout, PixelSignedness,
};
use ritk_image::tensor::Backend;
use ritk_image::tensor::Tensor;
use ritk_image::Image as NativeImage;
use ritk_spatial::{Direction, Point, Spacing, Vector};
use std::path::Path;

use crate::format::dicom::transfer_syntax::TransferSyntaxKind;

use super::catalog::DicomStudyCatalog;
use super::scan::scan_dicom_directory;
use super::types::DicomSeriesInfo;

/// Load a specific DICOM series into a 3D Image.
///
/// Performs rigorous checks for spatial consistency (uniform spacing, orientation).
pub fn load_dicom_series<B: Backend>(
    series: &DicomSeriesInfo,
    device: &B,
) -> Result<Image<f32, B, 3>> {
    let decoded = decode_series(series)?;
    let tensor = Tensor::<f32, B>::from_slice_on(decoded.shape, &decoded.voxels, device)?;

    Image::new(tensor, decoded.origin, decoded.spacing, decoded.direction)
}

/// Load a specific DICOM series into a native Coeus-backed 3D Image.
///
/// Performs the same spatial consistency checks and pixel decode as
/// [`load_dicom_series`], but constructs the image on the Atlas native tensor
/// substrate instead of a Coeus tensor.
pub fn load_native_dicom_series<B: ComputeBackend>(
    series: &DicomSeriesInfo,
    backend: &B,
) -> Result<NativeImage<f32, B, 3>> {
    load_native_dicom_series_mapped(
        series,
        backend,
        &super::SeriesCancellation::new(),
        |_, _| Ok(()),
    )
}

/// Apply an independent, in-place transform to each rescaled plane before assembly.
/// The shape is [rows, columns]. Calls may overlap and run out of spatial order.
/// Use a pure transform. Cancellation or failure discards the partial volume,
/// but cannot roll back external side effects. Running callbacks must return.
///
/// # Errors
/// Returns read, decode, mapping, geometry, cancellation and backend failures.
pub fn load_native_dicom_series_mapped<B: ComputeBackend>(
    series: &DicomSeriesInfo,
    backend: &B,
    token: &super::SeriesCancellation,
    map: impl Fn([usize; 2], &mut [f32]) -> Result<()> + Sync,
) -> Result<NativeImage<f32, B, 3>> {
    let decoded = decode_mapped(series, token, map)?;
    NativeImage::from_flat_on(
        decoded.voxels,
        decoded.shape,
        decoded.origin,
        decoded.spacing,
        decoded.direction,
        backend,
    )
}

struct DecodedDicomSeries {
    voxels: Vec<f32>,
    shape: [usize; 3],
    origin: Point<3>,
    spacing: Spacing<3>,
    direction: Direction<3>,
}

fn decode_series(series: &DicomSeriesInfo) -> Result<DecodedDicomSeries> {
    decode_mapped(series, &super::SeriesCancellation::new(), |_, _| Ok(()))
}

// Retain only geometry and the original plane slot. No Bytes-backed elements.
struct Plane {
    slot: usize,
    shape: [usize; 2],
    position: Option<Point<3>>,
    orientation: Option<Vec<f64>>,
    spacing: Option<[Length; 2]>,
    thickness: Option<Length>,
}

fn decode_plane(obj: &DicomFile) -> Result<(Plane, Vec<f32>)> {
    let rows = element_as_u32(obj, tags::ROWS).context("Missing Rows")? as usize;
    let cols = element_as_u32(obj, tags::COLUMNS).context("Missing Columns")? as usize;
    let area = rows
        .checked_mul(cols)
        .filter(|&n| n > 0)
        .context("Invalid plane size")?;
    let slope = get_scalar(obj, tags::RESCALE_SLOPE).unwrap_or(1.0);
    let intercept = get_scalar(obj, tags::RESCALE_INTERCEPT).unwrap_or(0.0);
    let samples_per_pixel = element_as_u32(obj, tags::SAMPLES_PER_PIXEL).unwrap_or(1) as usize;
    let bits_allocated = element_as_u32(obj, tags::BITS_ALLOCATED).unwrap_or(16) as u16;
    let bits_stored = crate::format::dicom::color_common::sample_precision(obj)?;
    let pixel_representation: PixelSignedness = PixelSignedness::try_from(
        element_as_u32(obj, tags::PIXEL_REPRESENTATION).unwrap_or(0) as u16,
    )
    .unwrap_or(PixelSignedness::Unsigned);
    let transfer_syntax = TransferSyntaxKind::from_uid(obj.meta().transfer_syntax());

    let rescaled = decode_frame_with::<NativeBackend>(
        obj,
        DecodeFrameRequest {
            stored_padding: None,
            frame_index: 0,
            transfer_syntax,
            layout: PixelLayout {
                rows,
                cols,
                samples_per_pixel,
                bits_allocated,
                bits_stored,
                pixel_representation,
                rescale_slope: slope as f32,
                rescale_intercept: intercept as f32,
            },
        },
    )
    .context("Failed to decode pixel data")?
    .pixels;

    if rescaled.len() != area {
        return Err(anyhow::anyhow!(
            "Slice data size mismatch: expected {}, got {}",
            area,
            rescaled.len()
        ));
    }

    Ok((
        Plane {
            slot: 0,
            shape: [rows, cols],
            position: get_position(obj),
            orientation: get_scalar_vec(obj, tags::IMAGE_ORIENTATION_PATIENT),
            spacing: get_scalar_vec(obj, tags::PIXEL_SPACING)
                .and_then(|v| Some([*v.first()?, *v.get(1)?].map(Length::from_unit::<Millimeter>))),
            thickness: get_scalar(obj, tags::SLICE_THICKNESS).map(Length::from_unit::<Millimeter>),
        },
        rescaled,
    ))
}

fn decode_mapped(
    series: &DicomSeriesInfo,
    token: &super::SeriesCancellation,
    map: impl Fn([usize; 2], &mut [f32]) -> Result<()> + Sync,
) -> Result<DecodedDicomSeries> {
    let depth = series.file_paths.len();
    if depth == 0 {
        bail!("Series {} has no files", series.series_instance_uid);
    }
    let mut slices: Vec<Plane> = Vec::with_capacity(depth);
    let mut flattened = Vec::new();
    super::stream::run(
        &series.file_paths,
        token,
        |path| {
            read_file_with_budget(path, &ParseBudget::DEFAULT).context("Failed to open DICOM file")
        },
        |bytes| {
            let (plane, mut pixels) =
                decode_plane(&DicomFile::parse(bytes.into(), &ParseBudget::DEFAULT)?)?;
            super::stream::check(token)?;
            map(plane.shape, &mut pixels)?;
            Ok((plane, pixels))
        },
        |index, (mut plane, pixels)| {
            if let Some(first) = slices.first() {
                anyhow::ensure!(
                    first.shape == plane.shape,
                    "Inconsistent DICOM plane dimensions"
                );
            } else {
                flattened.try_reserve_exact(
                    depth
                        .checked_mul(pixels.len())
                        .context("Volume size overflow")?,
                )?;
            }
            plane.slot = index;
            slices.push(plane);
            flattened.extend_from_slice(&pixels);
            Ok(())
        },
    )?;
    // 2. Determine Orientation from the first slice
    let first_obj = &slices[0];
    let orientation = first_obj
        .orientation
        .as_deref()
        .context("Missing ImageOrientationPatient in first slice")?;

    if orientation.len() != 6 {
        bail!(
            "Invalid ImageOrientationPatient length: {}",
            orientation.len()
        );
    }

    // PS3.3 C.7.6.2: IOP = [first-row direction cosine, first-column direction
    // cosine] = [increasing-column-index direction, increasing-row-index
    // direction]. RITK tensor axes are `[depth, row, col]`, so column 0 is the
    // slice normal (`col_dir × row_dir`), column 1 is the row axis, column 2 is
    // the column axis — the same mapping `reader::assemble_direction` uses.
    let col_dir = Vector::new([orientation[0], orientation[1], orientation[2]]);
    let row_dir = Vector::new([orientation[3], orientation[4], orientation[5]]);

    // Normalize to ensure valid direction cosines
    let col_dir = col_dir
        .normalized()
        .context("Invalid zero-length ImageOrientationPatient row direction")?;
    let row_dir = row_dir
        .normalized()
        .context("Invalid zero-length ImageOrientationPatient column direction")?;

    let slice_dir = col_dir
        .cross(&row_dir)
        .normalized()
        .context("Invalid parallel ImageOrientationPatient directions")?;

    // 3. Sort slices by projection onto normal vector
    slices.sort_by(|a, b| {
        let pos_a = a.position.unwrap_or(Point::origin());
        let pos_b = b.position.unwrap_or(Point::origin());

        let dist_a = Vector::new(pos_a.to_array()).dot(&slice_dir);
        let dist_b = Vector::new(pos_b.to_array()).dot(&slice_dir);

        dist_a
            .partial_cmp(&dist_b)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    // 4. Validate Spatial Consistency & Calculate Spacing
    let first_obj = &slices[0];
    let rows = first_obj.shape[0];
    let cols = first_obj.shape[1];
    let pixel_spacing = first_obj.spacing.context("Missing PixelSpacing")?;
    let d_row = pixel_spacing[0].in_unit::<Millimeter>(); // PixelSpacing[0] = spacing between rows
    let d_col = pixel_spacing[1].in_unit::<Millimeter>(); // PixelSpacing[1] = spacing between columns

    let origin_pos = first_obj.position.context("Missing ImagePositionPatient")?;

    let dz = if slices.len() > 1 {
        // Calculate average spacing and check variance
        let mut sum_spacing = 0.0;
        let mut min_spacing = f64::MAX;
        let mut max_spacing = f64::MIN;

        for i in 0..slices.len() - 1 {
            super::stream::check(token)?;
            let p1 = slices[i]
                .position
                .context("Missing ImagePositionPatient in DICOM series")?;
            let p2 = slices[i + 1]
                .position
                .context("Missing ImagePositionPatient in DICOM series")?;
            let diff = p2 - p1;
            let spacing = diff.dot(&slice_dir);
            crate::format::dicom::reader::geometry::validate_plane_gap(spacing, i)?; // Projected distance

            sum_spacing += spacing;
            if spacing < min_spacing {
                min_spacing = spacing;
            }
            if spacing > max_spacing {
                max_spacing = spacing;
            }

            // Validate orientation consistency
            let current_orient = slices[i + 1].orientation.as_deref().unwrap_or_default();
            if current_orient.len() == 6 {
                let cx = Vector::new([current_orient[0], current_orient[1], current_orient[2]])
                    .normalized()
                    .context("Invalid zero-length ImageOrientationPatient row direction")?;
                let cy = Vector::new([current_orient[3], current_orient[4], current_orient[5]])
                    .normalized()
                    .context("Invalid zero-length ImageOrientationPatient column direction")?;
                if (cx - col_dir).norm() > 1e-3 || (cy - row_dir).norm() > 1e-3 {
                    bail!("Inconsistent ImageOrientationPatient in series");
                }
            }
        }

        let avg_spacing = sum_spacing / (slices.len() - 1) as f64;

        // Strict tolerance check (e.g., 1%)
        if (max_spacing - min_spacing) > 0.01 * avg_spacing {
            bail!(
                "Non-uniform slice spacing detected: min={}, max={}, avg={}",
                min_spacing,
                max_spacing,
                avg_spacing
            );
        }

        avg_spacing
    } else {
        first_obj
            .thickness
            .map_or(1.0, |l| l.in_unit::<Millimeter>())
    };

    // 5. Build Spatial Metadata
    //
    // RITK tensor data is `[depth, row, col]` with axis 0 slowest-varying, so
    // `Spacing<3>` is ordered `[Δdepth, Δrow, Δcol]` (`docs/architecture.md`)
    // and the direction columns are `[slice_normal, row, col]` — matching every
    // other RITK codec and `reader::assemble_direction`. The depth axis carries
    // the slice spacing and `PixelSpacing` is `[Δrow, Δcol]`.
    let spacing = Spacing::try_new([dz, d_row, d_col]).context("Invalid DICOM spacing")?;
    let origin = Point::new(origin_pos.to_array());
    let direction = Direction::from_columns([slice_dir, row_dir, col_dir]);

    // Stable spatial sort above defines a permutation from input to output.
    // Each swap puts at least one complete plane into its final slot.
    let mut destination = vec![0; depth];
    for (rank, plane) in slices.iter().enumerate() {
        destination[plane.slot] = rank;
    }
    let area = rows * cols;
    for i in 0..depth {
        while destination[i] != i {
            super::stream::check(token)?;
            let j = destination[i];
            let (lo, hi) = (i.min(j) * area, i.max(j) * area);
            let (left, right) = flattened.split_at_mut(hi);
            left[lo..lo + area].swap_with_slice(&mut right[..area]);
            destination.swap(i, j);
        }
    }
    super::stream::check(token)?;
    Ok(DecodedDicomSeries {
        voxels: flattened,
        shape: [depth, rows, cols],
        origin,
        spacing,
        direction,
    })
}

/// Convenience function to read a single series from a directory.
/// If multiple series exist, it errors out to avoid ambiguity.
pub fn read_dicom_series<B: Backend, P: AsRef<Path>>(
    path: P,
    device: &B,
) -> Result<Image<f32, B, 3>> {
    let path_ref = path.as_ref().to_path_buf();

    let series_list = scan_dicom_directory(&path_ref)?;
    if series_list.is_empty() {
        bail!("No DICOM series found in {:?}", path_ref);
    }
    if series_list.len() > 1 {
        bail!(
            "Multiple DICOM series found in {:?}. Use scan_dicom_directory to select one.",
            path_ref
        );
    }

    load_dicom_series(&series_list[0], device)
}

/// Convenience function to read a single series into a native Coeus-backed image.
///
/// If multiple series exist, it errors out to avoid ambiguity.
pub fn read_native_dicom_series<B: ComputeBackend, P: AsRef<Path>>(
    path: P,
    backend: &B,
) -> Result<NativeImage<f32, B, 3>> {
    let path_ref = path.as_ref().to_path_buf();

    let series_list = scan_dicom_directory(&path_ref)?;
    if series_list.is_empty() {
        bail!("No DICOM series found in {:?}", path_ref);
    }
    if series_list.len() > 1 {
        bail!(
            "Multiple DICOM series found in {:?}. Use scan_dicom_directory to select one.",
            path_ref
        );
    }

    load_native_dicom_series(&series_list[0], backend)
}

/// Read one DICOM series selected by its `SeriesInstanceUID`.
///
/// The directory is scanned as a file set and the requested UID must match
/// exactly one discovered image series before any pixels are decoded. This is
/// the explicit-selection counterpart to [`read_native_dicom_series`], which
/// accepts only an unambiguous directory.
///
/// # Errors
///
/// Returns an error when `series_instance_uid` is empty, `path` is not a
/// directory, the UID is absent, or the selected series cannot be decoded.
pub fn read_native_dicom_series_with_uid<B: ComputeBackend, P: AsRef<Path>>(
    path: P,
    series_instance_uid: &str,
    backend: &B,
) -> Result<NativeImage<f32, B, 3>> {
    let path = path.as_ref();
    if !path.is_dir() {
        bail!(
            "explicit SeriesInstanceUID selection requires a DICOM directory: {}",
            path.display()
        );
    }
    DicomStudyCatalog::scan(path)?
        .load(series_instance_uid, backend)
        .map(|(image, _metadata)| image)
}

// --- Helpers ---

fn element_as_u32(obj: &DicomFile, tag: ritk_dicom::dataset::DicomTag) -> Option<u32> {
    obj.element(tag).ok()?.to_num::<u32>().ok()
}

fn get_scalar(obj: &DicomFile, tag: ritk_dicom::dataset::DicomTag) -> Option<f64> {
    obj.element(tag).ok()?.to_num::<f64>().ok()
}

fn get_scalar_vec(obj: &DicomFile, tag: ritk_dicom::dataset::DicomTag) -> Option<Vec<f64>> {
    obj.element(tag).ok()?.to_numbers::<f64>().ok()
}

fn get_position(obj: &DicomFile) -> Option<Point<3>> {
    let v = get_scalar_vec(obj, tags::IMAGE_POSITION_PATIENT)?;
    if v.len() == 3 {
        Some(Point::new([v[0], v[1], v[2]]))
    } else {
        None
    }
}

use crate::domain::ImageReader;

/// DIP boundary executing strict `ImageReader` invariants over standard DICOM datasets.
pub struct DicomReader<B: Backend> {
    device: B,
}

impl<B: Backend> DicomReader<B> {
    pub fn new(device: B) -> Self {
        Self { device }
    }
}

impl<B: Backend> ImageReader<Image<f32, B, 3>> for DicomReader<B> {
    fn read<P: AsRef<Path>>(&self, path: P) -> std::io::Result<Image<f32, B, 3>> {
        read_dicom_series(path, &self.device).map_err(|e| std::io::Error::other(e.to_string()))
    }
}

#[cfg(test)]
mod tests;
