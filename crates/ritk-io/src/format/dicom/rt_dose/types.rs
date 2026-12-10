//! Domain types for RT Dose Storage.

use arrayvec::ArrayString;

/// SOP Class UID for RT Dose Storage.
pub const RT_DOSE_SOP_CLASS_UID: &str = "1.2.840.10008.5.1.4.1.1.481.2";

/// DoseType (3004,0004) — DICOM PS3.3 C.8.8.3 Enumerated Values.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RtDoseType {
    /// Physical dose.
    Physical,
    /// Effective dose.
    Effective,
    /// Error (difference between calculated and delivered dose).
    Error,
    /// Non-standard value.
    Other(ArrayString<16>),
}

impl RtDoseType {
    /// Parse from the DICOM CS string representation.
    pub fn from_dicom_str(s: &str) -> Self {
        match s.trim() {
            "PHYSICAL" => Self::Physical,
            "EFFECTIVE" => Self::Effective,
            "ERROR" => Self::Error,
            other => Self::Other(ArrayString::<16>::try_from(other).unwrap_or_default()),
        }
    }

    /// Return the canonical DICOM CS string for this type.
    pub fn as_dicom_str(&self) -> &str {
        match self {
            Self::Physical => "PHYSICAL",
            Self::Effective => "EFFECTIVE",
            Self::Error => "ERROR",
            Self::Other(s) => s.as_str(),
        }
    }
}

/// DoseSummationType (3004,000A) — DICOM PS3.3 C.8.8.3 Enumerated Values.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RtDoseSummationType {
    /// Dose summed over entire planned treatment.
    Plan,
    /// Dose summed over multiple plans.
    MultiplePlan,
    /// Dose summed over all fractions.
    Fraction,
    /// Dose for a beam.
    Beam,
    /// Dose for a brachytherapy channel.
    Brachy,
    /// Dose for a fraction of a session.
    FractionSession,
    /// Dose for a beam session.
    BeamSession,
    /// Dose for a brachytherapy session.
    BrachySession,
    /// Dose for a control point.
    ControlPoint,
    /// Dose record.
    Record,
    /// Non-standard value.
    Other(ArrayString<16>),
}

impl RtDoseSummationType {
    /// Parse from the DICOM CS string representation.
    pub fn from_dicom_str(s: &str) -> Self {
        match s.trim() {
            "PLAN" => Self::Plan,
            "MULTI_PLAN" => Self::MultiplePlan,
            "FRACTION" => Self::Fraction,
            "BEAM" => Self::Beam,
            "BRACHY" => Self::Brachy,
            "FRACTION_SESSION" => Self::FractionSession,
            "BEAM_SESSION" => Self::BeamSession,
            "BRACHY_SESSION" => Self::BrachySession,
            "CONTROL_POINT" => Self::ControlPoint,
            "RECORD" => Self::Record,
            other => Self::Other(ArrayString::<16>::try_from(other).unwrap_or_default()),
        }
    }

    /// Return the canonical DICOM CS string for this type.
    pub fn as_dicom_str(&self) -> &str {
        match self {
            Self::Plan => "PLAN",
            Self::MultiplePlan => "MULTI_PLAN",
            Self::Fraction => "FRACTION",
            Self::Beam => "BEAM",
            Self::Brachy => "BRACHY",
            Self::FractionSession => "FRACTION_SESSION",
            Self::BeamSession => "BEAM_SESSION",
            Self::BrachySession => "BRACHY_SESSION",
            Self::ControlPoint => "CONTROL_POINT",
            Self::Record => "RECORD",
            Self::Other(s) => s.as_str(),
        }
    }
}

/// In-memory representation of an RT Dose grid.
///
/// # Invariants
/// - `dose_gy.len() == n_frames * rows * cols`
/// - `frame_offsets.len() == n_frames`
/// - `dose_gy[frame * rows * cols + row * cols + col]`
///   = `raw_pixel * dose_grid_scaling`, where `raw_pixel` is the stored 16- or
///   32-bit sample (signed only for ERROR dose).
/// - Values are absolute dose in Gy: the reader refuses any Dose Units
///   (3004,0002) other than `GY`.
#[derive(Debug, Clone)]
pub struct RtDoseGrid {
    /// Grid rows (0028,0010).
    pub rows: usize,
    /// Grid columns (0028,0011).
    pub cols: usize,
    /// Number of dose planes (0028,0008); defaults to 1 when absent.
    pub n_frames: usize,
    /// DoseType (3004,0004): PHYSICAL, EFFECTIVE, or ERROR.
    pub dose_type: RtDoseType,
    /// DoseSummationType (3004,000A): PLAN, BEAM, FRACTION, CONTROL_POINT, etc.
    pub dose_summation_type: RtDoseSummationType,
    /// DoseGridScaling (3004,000E): factor converting raw pixel values to Gy.
    pub dose_grid_scaling: f64,
    /// Offset per frame (mm) along the row × column normal, relative to
    /// `image_position` (GridFrameOffsetVector (3004,000C), option a).
    /// Length == n_frames. The reader converts absolute option (b) vectors to
    /// this convention, refuses a multi-frame dose without the vector, and
    /// uses `[0.0]` for a single-frame dose without it.
    pub frame_offsets: Vec<f64>,
    /// Dose values in Gy per voxel. Length = n_frames * rows * cols.
    /// Flat index: frame * rows * cols + row * cols + col.
    pub dose_gy: Vec<f64>,
    /// ImagePositionPatient (0020,0032) — origin of the dose grid in mm.
    pub image_position: Option<[f64; 3]>,
    /// ImageOrientationPatient (0020,0037) — 6-component direction cosines.
    pub image_orientation: Option<[f64; 6]>,
    /// PixelSpacing (0028,0030) — [row_spacing, col_spacing] in mm.
    pub pixel_spacing: Option<[f64; 2]>,
    /// Referenced RT Plan SOPInstanceUID from ReferencedRTPlanSequence (300C,0002).
    pub referenced_rt_plan_sop_instance_uid: Option<ArrayString<64>>,
}
