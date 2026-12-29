//! Typed metadata records produced by the DICOM series reader.
//!
//! This module defines the per-slice and per-series metadata structs, the
//! patient position enum, and associated helpers. These types carry no I/O
//! logic — they are the typed output of the read path.

use aequitas::systems::si::{
    quantities::{Activity, Angle, Length, Mass, Time},
    units::{Becquerel, Degree, Millimeter},
};
use arrayvec::ArrayString;
use std::collections::HashMap;
use std::fmt;
use std::path::PathBuf;

use super::super::value_units::{DicomModalityValue, DicomValueUnit, SuvNormalization};
use crate::format::dicom::object_model::DicomPreservationSet;
use ritk_dicom::PixelSignedness;

use super::pet_calibration::{ClassicPetCalibration, SeriesPetCalibration};

/// Per-slice DICOM metadata extracted during series loading.
#[derive(Debug, Clone, PartialEq)]
pub struct DicomSliceMetadata {
    pub path: PathBuf,
    pub preservation: DicomPreservationSet,
    pub sop_instance_uid: Option<ArrayString<64>>,
    pub instance_number: Option<i32>,
    pub slice_location: Option<Length>,
    /// Image position in patient coordinates (x, y, z).
    pub image_position_patient: Option<[Length; 3]>,
    /// Image orientation patient as two direction cosines.
    pub image_orientation_patient: Option<[f64; 6]>,
    /// Pixel spacing (row, column).
    pub pixel_spacing: Option<[Length; 2]>,
    pub slice_thickness: Option<Length>,
    pub rescale_slope: f32,
    pub rescale_intercept: f32,
    pub sop_class_uid: Option<ArrayString<64>>,
    pub transfer_syntax_uid: Option<ArrayString<64>>,
    pub private_tags: HashMap<String, String>,
    /// PixelRepresentation (0028,0103): unsigned or signed two's complement.
    pub pixel_representation: PixelSignedness,
    /// At least one monochrome JPEG 2000 frame contradicts Pixel Representation.
    /// The decoder follows each codestream. The source declaration is unchanged.
    pub jpeg2000_sign_conflict: bool,
    /// Enhanced MR selection, preserving the original frame indices.
    pub mr_stack: Option<std::sync::Arc<super::super::MrStack>>,
    /// BitsAllocated (0028,0100). Defaults to 16 when absent.
    pub bits_allocated: u16,
    /// Required BitsStored (0028,0101) value from the source instance.
    pub bits_stored: u16,
    /// Output unit of the rescale transform.
    pub value_unit: DicomValueUnit,
    /// First VOI center in the modality output units.
    pub window_center: Option<DicomModalityValue>,
    /// First positive VOI width in the modality output units.
    pub window_width: Option<DicomModalityValue>,
    /// GantryDetectorTilt (0018,1120).
    pub gantry_tilt: Option<Angle>,
    pub patient_position: Option<PatientPosition>,
    /// Validated Part 10 decode bytes, including reconstructed framing around
    /// unchanged native dataset bytes when recovery was required.
    /// See `preservation.source_framing` for the original framing provenance.
    /// Filesystem, dropped-byte, and SCP scans populate this field so decoding
    /// never substitutes a file changed after metadata validation. Manually
    /// constructed descriptors may omit it to request path-based decoding.
    pub part10_bytes: Option<Vec<u8>>,
    /// Inclusive padding range for this source instance, before modality calibration.
    pub stored_padding: Option<ritk_dicom::pixel::StoredPaddingRange>,
    /// Exact native values for direct probing of wide integer and IEEE image data.
    pub exact_pixels: Option<ritk_dicom::NativeScalarPixels>,
    /// Decoded stored graphic overlay planes (60xx) carried by this instance,
    /// in group order. Empty when the instance stores no overlay plane.
    pub overlay_planes: Vec<crate::format::overlay::OverlayPlane>,
}

impl DicomSliceMetadata {
    /// Interpret the affine transform's offset in the declared modality unit.
    #[must_use]
    pub fn rescale_offset(&self) -> DicomModalityValue {
        self.value_unit.sample(f64::from(self.rescale_intercept))
    }

    /// Return the ISO patient coordinates in DICOM wire units.
    #[must_use]
    pub fn image_position_mm(&self) -> Option<[f64; 3]> {
        self.image_position_patient
            .map(|position| position.map(|length| length.in_unit::<Millimeter>()))
    }

    /// Return in-plane pixel spacing in DICOM wire units.
    #[must_use]
    pub fn pixel_spacing_mm(&self) -> Option<[f64; 2]> {
        self.pixel_spacing
            .map(|spacing| spacing.map(|length| length.in_unit::<Millimeter>()))
    }

    /// Return the gantry tilt in DICOM wire units.
    #[must_use]
    pub fn gantry_tilt_degrees(&self) -> Option<f64> {
        self.gantry_tilt.map(|angle| angle.in_unit::<Degree>())
    }
}

impl Default for DicomSliceMetadata {
    fn default() -> Self {
        Self {
            path: PathBuf::new(),
            preservation: DicomPreservationSet::new(),
            sop_instance_uid: None,
            instance_number: None,
            slice_location: None,
            image_position_patient: None,
            image_orientation_patient: None,
            pixel_spacing: None,
            slice_thickness: None,
            rescale_slope: 1.0,
            rescale_intercept: 0.0,
            sop_class_uid: None,
            transfer_syntax_uid: None,
            private_tags: HashMap::new(),
            pixel_representation: PixelSignedness::Unsigned,
            bits_allocated: 16,
            bits_stored: 16,
            value_unit: DicomValueUnit::default(),
            window_center: None,
            window_width: None,
            gantry_tilt: None,
            patient_position: None,
            part10_bytes: None,
            stored_padding: None,
            exact_pixels: None,
            jpeg2000_sign_conflict: false,
            mr_stack: None,
            overlay_planes: Vec::new(),
        }
    }
}

/// Patient setup code from DICOM tag (0018,5100).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum PatientPosition {
    HeadFirstSupine,
    HeadFirstProne,
    FeetFirstSupine,
    FeetFirstProne,
    HeadFirstDecubitusRight,
    HeadFirstDecubitusLeft,
    FeetFirstDecubitusRight,
    FeetFirstDecubitusLeft,
    Unknown(ArrayString<4>),
}

impl PatientPosition {
    /// Alias for [`from_code`](Self::from_code) matching the DICOM naming convention.
    pub fn from_dicom_code(code: &str) -> Self {
        Self::from_code(code)
    }

    pub fn from_code(code: &str) -> Self {
        let normalized = code.trim().to_uppercase();
        match normalized.as_str() {
            "HFS" => Self::HeadFirstSupine,
            "HFP" => Self::HeadFirstProne,
            "FFS" => Self::FeetFirstSupine,
            "FFP" => Self::FeetFirstProne,
            "HFDR" => Self::HeadFirstDecubitusRight,
            "HFDL" => Self::HeadFirstDecubitusLeft,
            "FFDR" => Self::FeetFirstDecubitusRight,
            "FFDL" => Self::FeetFirstDecubitusLeft,
            _ if normalized.is_empty() => Self::Unknown(ArrayString::new()),
            _ => {
                let mut arr = ArrayString::<4>::new();
                for ch in normalized.chars() {
                    if arr.try_push(ch).is_err() {
                        break;
                    }
                }
                Self::Unknown(arr)
            }
        }
    }

    pub fn code(&self) -> &str {
        match self {
            Self::HeadFirstSupine => "HFS",
            Self::HeadFirstProne => "HFP",
            Self::FeetFirstSupine => "FFS",
            Self::FeetFirstProne => "FFP",
            Self::HeadFirstDecubitusRight => "HFDR",
            Self::HeadFirstDecubitusLeft => "HFDL",
            Self::FeetFirstDecubitusRight => "FFDR",
            Self::FeetFirstDecubitusLeft => "FFDL",
            Self::Unknown(code) => code.as_str(),
        }
    }

    pub fn label(&self) -> &'static str {
        match self {
            Self::HeadFirstSupine => "Head First Supine",
            Self::HeadFirstProne => "Head First Prone",
            Self::FeetFirstSupine => "Feet First Supine",
            Self::FeetFirstProne => "Feet First Prone",
            Self::HeadFirstDecubitusRight => "Head First Decubitus Right",
            Self::HeadFirstDecubitusLeft => "Head First Decubitus Left",
            Self::FeetFirstDecubitusRight => "Feet First Decubitus Right",
            Self::FeetFirstDecubitusLeft => "Feet First Decubitus Left",
            Self::Unknown(_) => "Unknown",
        }
    }
}

impl fmt::Display for PatientPosition {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.code())
    }
}

pub(super) fn parse_patient_position(code: &str) -> Option<PatientPosition> {
    let trimmed = code.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(PatientPosition::from_code(trimmed))
    }
}

/// Radionuclide activity, measured in decays per second.
#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(transparent)]
pub struct Radioactivity(Activity);

impl Radioactivity {
    /// Create a finite, positive activity from a value expressed in becquerels.
    #[must_use]
    pub fn from_becquerels(value: f64) -> Option<Self> {
        Self::from_activity(Activity::from_unit::<Becquerel>(value))
    }

    /// Accept a finite, positive radionuclide activity.
    #[must_use]
    pub fn from_activity(value: Activity) -> Option<Self> {
        (value.as_base().is_finite() && *value.as_base() > 0.0).then_some(Self(value))
    }

    /// Return the activity in becquerels.
    #[must_use]
    pub fn becquerels(self) -> f64 {
        self.0.in_unit::<Becquerel>()
    }
}

/// Series-level DICOM metadata.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct DicomReadMetadata {
    pub series_instance_uid: Option<ArrayString<64>>,
    pub study_instance_uid: Option<ArrayString<64>>,
    pub frame_of_reference_uid: Option<ArrayString<64>>,
    pub series_description: Option<String>,
    pub modality: Option<ArrayString<16>>,
    pub patient_id: Option<String>,
    pub patient_name: Option<String>,
    pub study_date: Option<ArrayString<8>>,
    pub series_date: Option<ArrayString<8>>,
    pub series_time: Option<ArrayString<16>>,
    /// Image dimensions `\[rows, cols, slices\]`.
    ///
    /// This is **not** the RITK tensor shape order (`[depth, row, col]`); it is
    /// this metadata field's own long-standing order, and every consumer
    /// (`reader/loader.rs`, `color/mod.rs`) reads it as `[rows, cols, depth]`.
    pub dimensions: [usize; 3],
    /// Physical spacing in RITK tensor-axis order `\[Δdepth, Δrow, Δcol\]`.
    pub spacing: [Length; 3],
    /// Patient-space position in XYZ order.
    pub origin: [Length; 3],
    /// Direction cosines stored column-major in `[depth, row, col]` order
    /// (column 0 = slice normal, column 1 = row-axis, column 2 = column-axis);
    /// consumed by `Direction::from_column_major`.
    pub direction: [f64; 9],
    pub bits_allocated: Option<u16>,
    pub bits_stored: Option<u16>,
    pub high_bit: Option<u16>,
    pub photometric_interpretation: Option<ArrayString<16>>,
    /// Output-plane mapping into classic instances or spatially ordered Enhanced CT frames.
    /// In an unresampled classic series the output order is the acquired order.
    pub slice_sources: Option<Vec<crate::SliceSource>>,
    /// Display label for one selected acquisition in a split classic MR series.
    /// Derived from varying stack attributes and never written into source tags.
    pub classic_mr_group: Option<String>,
    pub slices: Vec<DicomSliceMetadata>,
    pub private_tags: HashMap<String, String>,
    /// Quantity-mapped Enhanced PET samples aligned with the decoded viewer volume.
    pub enhanced_pet_suv: Option<crate::BodyWeightSuvVolume>,
    /// Shared temporal and gated volume selection, when loaded as a volume set.
    pub enhanced_pet_selection: Option<crate::EnhancedPetSelection>,
    /// Uniform, source-qualified normalization for classic PET activity data.
    pub classic_pet_calibration: Option<ClassicPetCalibration>,
    pub preservation: DicomPreservationSet,
    /// (0010,1030) Patient Weight \[kg\].
    pub patient_weight_kg: Option<Mass>,
    /// (0054,1102) Decay Correction: "NONE", "START", or "ADMIN".
    pub decay_correction: Option<ArrayString<16>>,
    /// Whether classic PET pixel values are encoded as activity concentration in Bq/mL.
    pub pet_pixels_in_bq_per_ml: bool,
    /// (0054,0016)\[0\]/(0018,1074) Radionuclide Total Dose \[Bq\].
    pub radionuclide_total_dose_bq: Option<Radioactivity>,
    /// (0054,0016)\[0\]/(0018,1072) Radiopharmaceutical Start Time.
    pub radiopharmaceutical_start_time: Option<ArrayString<16>>,
    /// (0054,0016)\[0\]/(0018,1075) Radionuclide Half Life \[s\].
    pub radionuclide_half_life_s: Option<Time>,
}

impl DicomReadMetadata {
    /// Whether all source instances carry already normalized body-weight SUV.
    #[must_use]
    pub fn pixels_are_body_weight_suv(&self) -> bool {
        !self.slices.is_empty()
            && self.slices.iter().all(|slice| {
                slice.value_unit == DicomValueUnit::StandardizedUptake(SuvNormalization::BodyWeight)
            })
    }

    /// Voxel spacing in millimetres at image and display boundaries.
    #[must_use]
    pub fn spacing_mm(&self) -> [f64; 3] {
        self.spacing.map(|length| length.in_unit::<Millimeter>())
    }

    /// Patient-space origin in millimetres at image and display boundaries.
    #[must_use]
    pub fn origin_mm(&self) -> [f64; 3] {
        self.origin.map(|length| length.in_unit::<Millimeter>())
    }
}

/// Simplified DICOM series descriptor returned from directory scan.
#[derive(Debug, Clone, PartialEq)]
pub struct DicomSeriesInfo {
    pub path: std::path::PathBuf,
    pub num_slices: usize,
    pub metadata: DicomReadMetadata,
}

/// Accumulator for first-seen series-level fields during multi-file scanning.
#[derive(Default)]
pub(super) struct SeriesFirstSeen {
    /// A missing ID on the first image is a fact to check on later images.
    pub patient_checked: bool,
    pub rows: Option<u32>,
    pub cols: Option<u32>,
    pub pixel_spacing: Option<[Length; 2]>,
    pub slice_thickness: Option<Length>,
    pub series_instance_uid: Option<ArrayString<64>>,
    pub study_instance_uid: Option<ArrayString<64>>,
    pub series_description: Option<String>,
    pub modality: Option<ArrayString<16>>,
    pub patient_id: Option<String>,
    pub patient_name: Option<String>,
    pub study_date: Option<ArrayString<8>>,
    pub series_date: Option<ArrayString<8>>,
    pub series_time: Option<ArrayString<16>>,
    pub frame_of_reference_uid: Option<ArrayString<64>>,
    pub bits_allocated: Option<u16>,
    pub bits_stored: Option<u16>,
    pub high_bit: Option<u16>,
    pub photometric_interpretation: Option<ArrayString<16>>,
    pub transfer_syntax_uid: Option<ArrayString<64>>,
    pub patient_weight_kg: Option<Mass>,
    pub decay_correction: Option<ArrayString<16>>,
    /// Whether classic PET pixel values are encoded as activity concentration in Bq/mL.
    pub pet_pixels_in_bq_per_ml: Option<bool>,
    pub(super) classic_pet_calibration: SeriesPetCalibration,
    pub radionuclide_total_dose_bq: Option<Radioactivity>,
    pub radiopharmaceutical_start_time: Option<ArrayString<16>>,
    pub radionuclide_half_life_s: Option<Time>,
}

/// Spatial geometry of a reconstructed DICOM series.
#[derive(Debug, Clone, Copy)]
pub(super) struct SeriesGeometry {
    /// Number of pixel rows per slice.
    pub rows: usize,
    /// Number of pixel columns per slice.
    pub cols: usize,
    /// Voxel spacing in RITK tensor-axis order `[depth, row, col]`.
    pub spacing: [Length; 3],
    /// Image position of the first slice in patient coordinate order `[x, y, z]`.
    pub origin: [Length; 3],
    /// 3×3 direction cosines stored column-major in `[depth, row, col]` order
    /// (column 0 = slice normal, column 1 = row-axis direction, column 2 =
    /// column-axis direction); consumed by `Direction::from_column_major`.
    pub direction: [f64; 9],
}

/// Construct an `ArrayString<N>` from a string literal, panicking with a
/// descriptive message if the literal exceeds capacity.
///
/// Replaces the `ArrayString::from(LITERAL).expect("infallible: validated precondition")` pattern for string
/// literals that are known by construction to fit.
///
/// # Example
/// ```ignore
/// let val: ArrayString<64> = literal_arraystring("1.2.840.10008.1.1");
/// ```
#[inline]
#[track_caller]
pub fn literal_arraystring<const N: usize>(s: &'static str) -> ArrayString<N> {
    ArrayString::from(s).unwrap_or_else(|_| {
        panic!(
            "literal \"{}\" ({} bytes) exceeds ArrayString<{}> capacity",
            s,
            s.len(),
            N
        )
    })
}

/// Truncate a string to fit `ArrayString<N>`, emitting a warning if truncation occurs.
///
/// This is the DRY helper for the `ArrayString::from(s).unwrap_or_else(|_| ...)` pattern
/// used when converting DICOM VR fields that may exceed their maximum length.
pub(crate) fn truncate_arraystring<const N: usize>(s: &str) -> ArrayString<N> {
    let mut end = N.min(s.len());
    while !s.is_char_boundary(end) {
        // Zero is always a character boundary, so this cannot underflow.
        end -= 1;
    }
    if end < s.len() {
        tracing::warn!(
            capacity_bytes = N,
            input_bytes = s.len(),
            "DICOM text exceeds fixed capacity; truncating at a UTF-8 boundary"
        );
    }
    let truncated = &s[..end];
    ArrayString::from(truncated).expect("truncated string fits ArrayString by construction")
}

/// Convert a DICOM UID string to `Option<ArrayString<64>>`.
///
/// DICOM UIDs are formally limited to 64 characters per the standard.
/// If a UID exceeds this length (non-conformant), a warning is emitted
/// and the value is truncated to 64 chars.
pub(crate) fn uid_to_arraystring(s: &str) -> Option<ArrayString<64>> {
    Some(truncate_arraystring::<64>(s))
}

/// Convert a CS (Code String) value to `ArrayString<16>`.
///
/// DICOM CS values are limited to 16 characters per the standard.
/// If a value exceeds this length (non-conformant), a warning is emitted
/// and the value is truncated to 16 chars.
pub(crate) fn cs_to_arraystring(s: &str) -> ArrayString<16> {
    truncate_arraystring::<16>(s)
}

/// Convert a DA (Date) value to `ArrayString<8>`.
///
/// DICOM DA values are exactly 8 characters (YYYYMMDD) per the standard.
/// If a value exceeds this length (non-conformant), a warning is emitted
/// and the value is truncated to 8 chars.
pub(crate) fn da_to_arraystring(s: &str) -> ArrayString<8> {
    truncate_arraystring::<8>(s)
}

/// Convert a TM (Time) value to `ArrayString<16>`.
///
/// DICOM TM values are limited to 16 characters per the standard.
/// If a value exceeds this length (non-conformant), a warning is emitted
/// and the value is truncated to 16 chars.
pub(crate) fn tm_to_arraystring(s: &str) -> ArrayString<16> {
    truncate_arraystring::<16>(s)
}
