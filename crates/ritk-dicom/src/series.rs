//! Registered geometry and scalar decoding for classic single-frame MR and CT series.
//! DICOM PS3.3 C.7.6.2. Patient-space ordering does not depend on filenames or Instance Number.
use crate::{
    dataset::DicomFile, decode_frame_with, pixel::StoredPaddingRange, tags::*, DecodeFrameRequest,
    DicomAttributeRead, DicomTag, NativeBackend, ParseBudget, PixelLayout, PixelSignedness,
    TransferSyntaxKind,
};
use anyhow::{ensure, Context, Result};
use std::{
    collections::HashSet,
    path::{Path, PathBuf},
};

const FRAME: DicomTag = DicomTag::new(0x0020, 0x0052);
const FRAMES: DicomTag = DicomTag::new(0x0028, 0x0008);
const SERIES_NUMBER: DicomTag = DicomTag::new(0x0020, 0x0011);
const ANATOMICAL_ORIENTATION: DicomTag = DicomTag::new(0x0010, 0x2210);

/// Metadata suitable for a series picker. Do not expose patient identifiers in diagnostics.
#[derive(Clone, PartialEq, Eq)]
pub struct SeriesKey {
    pub study: String,
    pub series: String,
    pub modality: String,
    pub number: String,
    pub description: String,
    frame: String,
    patient: String,
}

fn text(file: &DicomFile, tag: DicomTag) -> Result<String> {
    Ok(match file.get(tag) {
        Some(e) => e.to_str()?.trim_matches([' ', '\0']).to_owned(),
        None => String::new(),
    })
}

impl SeriesKey {
    fn from_file(file: &DicomFile) -> Result<Self> {
        let key = Self {
            study: text(file, STUDY_INSTANCE_UID)?,
            series: text(file, SERIES_INSTANCE_UID)?,
            modality: text(file, MODALITY)?,
            number: text(file, SERIES_NUMBER)?,
            description: text(file, SERIES_DESCRIPTION)?,
            frame: text(file, FRAME)?,
            patient: text(file, PATIENT_ID)?,
        };
        ensure!(
            !key.series.is_empty() && !key.study.is_empty(),
            "Missing study or series UID"
        );
        Ok(key)
    }

    /// Read one Part 10 header under the same input and nesting limits as the decoder.
    pub fn inspect(path: &Path) -> Result<Self> {
        Self::from_file(&DicomFile::open_with_budget(path, &ParseBudget::DEFAULT)?)
    }
}

struct Slice {
    path: PathBuf,
    sop: String,
    position: [f64; 3],
    orientation: [f64; 6],
    spacing: [f64; 2],
    layout: PixelLayout,
}

fn decimals<const N: usize>(file: &DicomFile, tag: DicomTag) -> Result<[f64; N]> {
    let v = file
        .optional_decimal_vec(tag, "Image plane")?
        .context("Missing image plane geometry")?;
    ensure!(
        v.len() == N && v.iter().all(|n| n.is_finite()),
        "Invalid image plane geometry"
    );
    Ok(std::array::from_fn(|i| v[i]))
}

fn read_slice(path: &Path, key: &SeriesKey) -> Result<(Slice, DicomFile)> {
    let f = DicomFile::open_with_budget(path, &ParseBudget::DEFAULT)?;
    ensure!(
        SeriesKey::from_file(&f)? == *key,
        "Series has mixed patient, study, frame or modality"
    );
    let sop = text(&f, SOP_INSTANCE_UID)?;
    ensure!(
        !sop.is_empty() && !key.frame.is_empty(),
        "Missing instance or frame-of-reference UID"
    );
    let class = text(&f, SOP_CLASS_UID)?;
    ensure!(
        matches!(
            (key.modality.as_str(), class.as_str()),
            ("MR", "1.2.840.10008.5.1.4.1.1.4") | ("CT", "1.2.840.10008.5.1.4.1.1.2")
        ),
        "Expected classic MR or CT Image Storage"
    );
    ensure!(
        matches!(text(&f, FRAMES)?.as_str(), "" | "1")
            && matches!(text(&f, ANATOMICAL_ORIENTATION)?.as_str(), "" | "BIPED"),
        "Unsupported multi-frame or non-biped series"
    );
    ensure!(
        text(&f, PHOTOMETRIC_INTERPRETATION)? == "MONOCHROME2"
            && f.required_unsigned(SAMPLES_PER_PIXEL, "SamplesPerPixel")? == 1,
        "Expected scalar MONOCHROME2"
    );
    let slope = f.optional_decimal(RESCALE_SLOPE, "RescaleSlope")?;
    let intercept = f.optional_decimal(RESCALE_INTERCEPT, "RescaleIntercept")?;
    ensure!(
        slope.is_some() == intercept.is_some() && (key.modality != "CT" || slope.is_some()),
        "Missing modality rescale"
    );
    ensure!(
        f.get(DicomTag::new(0x0028, 0x3000)).is_none(),
        "Modality LUT sequences are not supported"
    );
    let layout = PixelLayout {
        rows: usize::from(f.required_unsigned(ROWS, "Rows")?),
        cols: usize::from(f.required_unsigned(COLUMNS, "Columns")?),
        samples_per_pixel: 1,
        bits_allocated: f.required_unsigned(BITS_ALLOCATED, "BitsAllocated")?,
        bits_stored: f.required_unsigned(BITS_STORED, "BitsStored")?,
        pixel_representation: match f
            .required_unsigned(PIXEL_REPRESENTATION, "PixelRepresentation")?
        {
            0 => PixelSignedness::Unsigned,
            1 => PixelSignedness::Signed,
            _ => anyhow::bail!("Invalid pixel representation"),
        },
        rescale_slope: slope.unwrap_or(1.) as f32,
        rescale_intercept: intercept.unwrap_or(0.) as f32,
    };
    layout.validate_rescale_parameters()?;
    ensure!(
        layout.rows >= 2
            && layout.cols >= 2
            && layout.pixels_per_frame()? <= 16_777_216
            && matches!(layout.bits_allocated, 8 | 16),
        "Unsupported image dimensions or bit depth"
    );
    let slice = Slice {
        path: path.to_owned(),
        sop,
        layout,
        position: decimals(&f, IMAGE_POSITION_PATIENT)?,
        orientation: decimals(&f, IMAGE_ORIENTATION_PATIENT)?,
        spacing: decimals(&f, PIXEL_SPACING)?,
    };
    Ok((slice, f))
}

/// Calibrated values stored in `[column,row,slice]` order, last dimension contiguous.
pub struct ScalarSeries {
    pub dims: [usize; 3],
    pub affine_ras: [[f64; 4]; 4],
    pub samples: Vec<f32>,
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Decode a single coherent stack. Nonuniform spacing, duplicate locations,
/// gantry shear, changing axes and missing internal slices are rejected.
pub fn read_series(key: &SeriesKey, paths: &[PathBuf], max_samples: usize) -> Result<ScalarSeries> {
    ensure!(
        (2..=16384).contains(&paths.len()),
        "Choose one 3D series with at least two slices"
    );
    let mut slices = Vec::with_capacity(paths.len());
    let mut ids = HashSet::new();
    for p in paths {
        let (s, _) = read_slice(p, key)?;
        ensure!(
            ids.insert(s.sop.clone()),
            "Duplicate SOP instance in series"
        );
        slices.push(s);
    }
    let [a, b, c, d, e, f] = slices[0].orientation;
    let u = [a, b, c];
    let v = [d, e, f];
    let n = [b * f - c * e, c * d - a * f, a * e - b * d];
    ensure!(
        (dot(u, u) - 1.).abs() < 1e-4 && (dot(v, v) - 1.).abs() < 1e-4 && dot(u, v).abs() < 1e-4,
        "Invalid direction cosines"
    );
    slices.sort_by(|a, b| dot(a.position, n).total_cmp(&dot(b.position, n)));
    let first = &slices[0];
    let [dy, dx] = first.spacing;
    let nz = slices.len();
    let dz = (dot(slices[nz - 1].position, n) - dot(first.position, n)) / (nz - 1) as f64;
    ensure!(
        [dx, dy, dz].iter().all(|x| x.is_finite() && *x > 0.),
        "Invalid slice or pixel spacing"
    );
    let [nx, ny] = [first.layout.cols, first.layout.rows];
    let count = nx
        .checked_mul(ny)
        .and_then(|m| m.checked_mul(nz))
        .context("Series size overflow")?;
    ensure!(count <= max_samples, "Series exceeds voxel budget");
    for (k, s) in slices.iter().enumerate() {
        ensure!(
            s.layout.cols == nx
                && s.layout.rows == ny
                && s.orientation
                    .iter()
                    .zip(first.orientation)
                    .all(|(a, b)| (a - b).abs() < 1e-5)
                && s.spacing
                    .iter()
                    .zip(first.spacing)
                    .all(|(a, b)| (a - b).abs() < 1e-5),
            "Mixed dimensions, orientation or pixel spacing"
        );
        ensure!(
            (0..3).all(
                |i| (s.position[i] - first.position[i] - k as f64 * dz * n[i]).abs()
                    < 0.05_f64.min(dz * 0.2)
            ),
            "Irregular slice spacing, duplicate location or tilted stack"
        );
    }
    let mut affine_ras = [[0.; 4]; 4];
    for i in 0..3 {
        let sign = if i == 2 { 1. } else { -1. };
        affine_ras[i] = [
            u[i] * dx * sign,
            v[i] * dy * sign,
            n[i] * dz * sign,
            first.position[i] * sign,
        ];
    }
    affine_ras[3][3] = 1.;
    // This reader returns no padding mask, so it marks stored pixel padding
    // (PS3.3 C.7.5.1.1.2) by substitution, as it always has: the modality's
    // air value, the opt-in padding fill of the ritk-io decoders (#1570).
    let air = crate::modality_air(Some(&key.modality));
    let mut samples = vec![0.; count];
    for (k, s) in slices.iter().enumerate() {
        let (actual, file) = read_slice(&s.path, key)?;
        ensure!(
            actual.sop == s.sop
                && actual.position == s.position
                && actual.orientation == s.orientation
                && actual.spacing == s.spacing
                && actual.layout == s.layout,
            "Instance changed during import"
        );
        let syntax = TransferSyntaxKind::from_uid(file.transfer_syntax_uid());
        ensure!(syntax.is_lossless(), "Lossy or unsupported transfer syntax");
        let padding = StoredPaddingRange::from_dataset(
            &file,
            s.layout.pixel_representation,
            s.layout.bits_stored,
        )?;
        let frame = decode_frame_with::<NativeBackend>(
            &file,
            DecodeFrameRequest {
                frame_index: 0,
                layout: s.layout,
                transfer_syntax: syntax,
                stored_padding: padding,
            },
        )?;
        ensure!(
            frame.pixels.len() == nx * ny,
            "Unexpected decoded frame length"
        );
        for (i, value) in frame.pixels.into_iter().enumerate() {
            ensure!(value.is_finite(), "Non-finite calibrated pixel");
            samples[((i % nx) * ny + i / nx) * nz + k] =
                if frame.padding.is_padding(i) == Some(true) {
                    air
                } else {
                    value
                };
        }
    }
    Ok(ScalarSeries {
        dims: [nx, ny, nz],
        affine_ras,
        samples,
    })
}

#[cfg(test)]
#[path = "series_tests.rs"]
mod tests;
