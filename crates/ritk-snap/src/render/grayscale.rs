//! DICOM grayscale presentation semantics.
//!
//! This module is the single implementation of window/level mapping and the
//! presentation metadata that surrounds it. Pixel decoding and modality
//! rescale happen at the RITK IO boundary; this layer maps the resulting
//! modality values to display samples.

mod opening;
pub(crate) use opening::opening_window;

use std::sync::Arc;
use thiserror::Error;

use crate::{AcquiredPlanes, LoadedVolume};
use iris::color::{ColorMap, NamedColorMap, Normalized};
use ritk_io::{
    DicomObjectModel, DicomReadMetadata, DicomSliceMetadata, DicomTag, DicomValue, PixelSignedness,
    VoiLut, VoiLutError,
};

/// Finite window width. Zero and negative widths make the display mapping undefined.
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
pub struct PositiveF32(f32);

impl PositiveF32 {
    /// Admit a finite value strictly greater than zero.
    #[must_use]
    pub const fn try_new(value: f32) -> Option<Self> {
        if value.is_finite() && value > 0.0 {
            Some(Self(value))
        } else {
            None
        }
    }

    /// The stored width.
    #[must_use]
    pub const fn get(self) -> f32 {
        self.0
    }
}

/// File or display window. Centre and width are different quantities, so a
/// positional pair cannot stand in for this struct.
///
/// The state and file-window API use a named pair:
/// ```compile_fail,E0308
/// use ritk_snap::render::FileWindow;
/// let (width, center) = FileWindow::try_new(40.0, 400.0).expect("valid file window");
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FileWindow {
    /// Window centre in the modality's stored display units.
    pub center: f32,
    /// Positive window width; the DICOM LINEAR source requires at least one.
    pub width: PositiveF32,
}

impl FileWindow {
    /// Build a window whose width is finite and at least one.
    #[must_use]
    pub const fn try_new(center: f32, width: f32) -> Option<Self> {
        if width < 1.0 {
            return None;
        }
        Self::try_display(center, width)
    }

    /// Build a display window, including calibrated widths below one.
    #[must_use]
    pub const fn try_display(center: f32, width: f32) -> Option<Self> {
        if !center.is_finite() {
            return None;
        }
        match PositiveF32::try_new(width) {
            Some(width) => Some(Self { center, width }),
            None => None,
        }
    }

    /// Centre and width at a renderer that takes [`WindowLevel`].
    #[must_use]
    pub fn window_level(self) -> WindowLevel {
        WindowLevel::new(f64::from(self.center), f64::from(self.width.get()))
    }
}

/// Read the source W/L on an acquired depth plane: the plane's own instance
/// for a classic series, or the object's top-level window for every frame of
/// a multi-frame object (PS3.3 C.11.2). A reformat, interpolation or unknown
/// association has no qualified file preset.
pub(crate) fn file_window_for_plane(
    volume: &LoadedVolume,
    axis: usize,
    index: usize,
) -> Option<FileWindow> {
    let (metadata, slice) = qualified_window_source(volume, axis, index)?;
    slice_file_window(slice, || {
        match resolve_object_function(&slice.preservation.object).ok()? {
            Some(function) => Some(function),
            None => resolve_object_function(&metadata.preservation.object).ok()?,
        }
    })
}

/// Read the VOI LUT Function (0028,1056) declared for an acquired depth
/// plane: the plane's own declaration, else the shared (series) object's.
/// A reformat, interpolation or unknown association has no qualified
/// declaration, so the caller keeps the volume function.
pub(crate) fn voi_function_for_plane(
    volume: &LoadedVolume,
    axis: usize,
    index: usize,
) -> Option<VoiLutFunction> {
    let (metadata, slice) = qualified_window_source(volume, axis, index)?;
    match resolve_object_function(&slice.preservation.object).ok()? {
        Some(function) => Some(function),
        None => resolve_object_function(&metadata.preservation.object).ok()?,
    }
}

/// Resolve the metadata carrying the authored window, without guessing a
/// source for reformatted or interpolated planes.
pub(crate) fn qualified_window_source(
    volume: &LoadedVolume,
    axis: usize,
    index: usize,
) -> Option<(&DicomReadMetadata, &DicomSliceMetadata)> {
    if axis != 0 || index >= volume.shape[0] {
        return None;
    }
    let metadata = volume.metadata.as_deref()?;
    let slices = &metadata.slices;
    let slice = match volume.acquired_planes {
        AcquiredPlanes::SourceInstances if slices.len() == volume.shape[0] => slices.get(index)?,
        AcquiredPlanes::ObjectFrames if slices.len() == 1 => slices.first()?,
        _ => return None,
    };
    Some((metadata, slice))
}

fn slice_file_window(
    slice: &DicomSliceMetadata,
    subunit_function: impl FnOnce() -> Option<VoiLutFunction>,
) -> Option<FileWindow> {
    let center = slice.window_center.as_ref()?.dicom_value();
    let width = slice.window_width.as_ref()?.dicom_value();
    // Check LINEAR's minimum before narrowing so a subunit source value
    // cannot round up to 1. LINEAR_EXACT and SIGMOID permit all positive widths.
    if width < 1.0
        && !matches!(
            subunit_function(),
            Some(VoiLutFunction::LinearExact | VoiLutFunction::Sigmoid)
        )
    {
        return None;
    }
    FileWindow::try_display(
        <f32 as eunomia::FloatElement>::from_f64(center),
        <f32 as eunomia::FloatElement>::from_f64(width),
    )
}

const VOI_LUT_FUNCTION_TAG: DicomTag = DicomTag::new(0x0028, 0x1056);
const VOI_LUT_SEQUENCE_TAG: DicomTag = DicomTag::new(0x0028, 0x3010);
const LUT_DESCRIPTOR_TAG: DicomTag = DicomTag::new(0x0028, 0x3002);
const LUT_DATA_TAG: DicomTag = DicomTag::new(0x0028, 0x3006);

/// A slice's VOI transform: a window, or an acquired plane's table (PS3.3 C.11.2).
#[derive(Debug, Clone, Copy)]
pub(crate) enum SliceVoi<'a> {
    /// Window centre and width with the presentation's VOI LUT Function.
    Window(WindowLevel),
    /// The first VOI LUT Sequence item of the displayed plane.
    Table(&'a VoiLut),
}

/// Read the table that presents an acquired plane with no usable file window.
/// A plane with a usable window, a reformat, or an unreadable table has none.
pub(crate) fn file_voi_lut_for_plane(
    volume: &LoadedVolume,
    axis: usize,
    index: usize,
) -> Option<VoiLut> {
    if file_window_for_plane(volume, axis, index).is_some() {
        return None;
    }
    let (metadata, slice) = qualified_window_source(volume, axis, index)?;
    plane_voi_lut(metadata, slice)?.ok()
}

/// Decode each acquired axis-0 plane's table once. Neighbouring planes with
/// equal tables share one allocation.
pub(crate) fn acquired_voi_luts(volume: &LoadedVolume) -> Vec<Option<Arc<VoiLut>>> {
    let mut tables: Vec<Option<Arc<VoiLut>>> = Vec::with_capacity(volume.shape[0]);
    for index in 0..volume.shape[0] {
        let table = file_voi_lut_for_plane(volume, 0, index).map(|table| match tables.last() {
            Some(Some(previous)) if **previous == table => Arc::clone(previous),
            _ => Arc::new(table),
        });
        tables.push(table);
    }
    tables
}

/// At load, check that each acquired plane without a usable window has a readable table.
pub(crate) fn validate_voi_luts(volume: &LoadedVolume) -> Result<(), VoiLutError> {
    for index in 0..volume.shape[0] {
        if file_window_for_plane(volume, 0, index).is_some() {
            continue;
        }
        if let Some((metadata, slice)) = qualified_window_source(volume, 0, index) {
            plane_voi_lut(metadata, slice).transpose()?;
        }
    }
    Ok(())
}

fn plane_voi_lut(
    metadata: &DicomReadMetadata,
    slice: &DicomSliceMetadata,
) -> Option<Result<VoiLut, VoiLutError>> {
    // Modality values are signed when stored samples are or rescale can go negative.
    let signed = slice.pixel_representation == PixelSignedness::Signed
        || slice.rescale_intercept < 0.0
        || slice.rescale_slope < 0.0;
    let read = |object: &DicomObjectModel| {
        let node = object.get(VOI_LUT_SEQUENCE_TAG)?;
        Some(match &node.value {
            DicomValue::Sequence(items) => items
                .first()
                .ok_or(VoiLutError::Unreadable("VOI LUT Sequence"))
                .and_then(|item| item.voi_lut(signed)),
            _ => Err(VoiLutError::Unreadable("VOI LUT Sequence")),
        })
    };
    read(&slice.preservation.object).or_else(|| read(&metadata.preservation.object))
}

/// Whether the first VOI LUT Sequence item carries a descriptor and data.
fn has_voi_table(object: &DicomObjectModel) -> bool {
    object.get(VOI_LUT_SEQUENCE_TAG).is_some_and(|node| {
        matches!(&node.value, DicomValue::Sequence(items) if items.first().is_some_and(|item| {
            item.get(LUT_DESCRIPTOR_TAG).is_some() && item.get(LUT_DATA_TAG).is_some()
        }))
    })
}

/// DICOM VOI LUT Function values admitted by the viewer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VoiLutFunction {
    /// DICOM default windowing function.
    Linear,
    /// Windowing function with exact centre and width boundaries.
    LinearExact,
    /// Logistic sigmoid windowing function.
    Sigmoid,
}

impl VoiLutFunction {
    /// Return the compact discriminant used by the GPU presentation uniform.
    #[cfg(any(windows, test))]
    pub(crate) const fn gpu_code(self) -> u32 {
        match self {
            Self::Linear => 0,
            Self::LinearExact => 1,
            Self::Sigmoid => 2,
        }
    }

    fn parse(value: &str) -> Result<Self, GrayscalePresentationError> {
        let normalized = value.trim().to_ascii_uppercase();
        match normalized.as_str() {
            "LINEAR" => Ok(Self::Linear),
            "LINEAR_EXACT" => Ok(Self::LinearExact),
            "SIGMOID" => Ok(Self::Sigmoid),
            _ => Err(GrayscalePresentationError::UnsupportedVoiFunction {
                value: value.trim().to_owned(),
            }),
        }
    }
}

/// Failure while resolving DICOM grayscale presentation metadata.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum GrayscalePresentationError {
    /// A scalar image declares a photometric interpretation outside the two
    /// monochrome forms handled by the viewer.
    #[error(
        "unsupported scalar DICOM photometric interpretation {value:?}; expected MONOCHROME1 or MONOCHROME2"
    )]
    UnsupportedPhotometric {
        /// Declared DICOM Photometric Interpretation value.
        value: String,
    },
    /// The object declares a VOI LUT Function outside the admitted set.
    #[error(
        "unsupported DICOM VOI LUT Function {value:?}; accepted values are LINEAR, LINEAR_EXACT, and SIGMOID"
    )]
    UnsupportedVoiFunction {
        /// Declared DICOM VOI LUT Function value.
        value: String,
    },
    /// A slice without a usable window declares a VOI LUT Sequence whose
    /// first item has no LUT Descriptor or LUT Data.
    #[error("DICOM VOI LUT Sequence has no usable window and no LUT Descriptor and LUT Data")]
    UnsupportedVoiLutSequence,
    /// Retained for source compatibility with callers matching this error.
    /// Mixed valid functions are now resolved per acquired plane.
    #[error("DICOM VOI LUT Function differs across slices")]
    InconsistentVoiFunction,
}

/// Window centre and width used for display mapping.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WindowLevel {
    /// Display window centre — the midpoint of the visible intensity range.
    pub center: f64,
    /// Display window width — the span of the visible intensity range.
    pub width: f64,
}

impl WindowLevel {
    /// Construct a window/level pair without changing the supplied values.
    pub const fn new(center: f64, width: f64) -> Self {
        Self { center, width }
    }

    /// Apply the DICOM default `LINEAR` function to one modality value.
    ///
    /// The default function follows DICOM PS3.3 C.11.2.1.2: the lower and
    /// upper thresholds are `c - 0.5 - (w - 1) / 2` and
    /// `c - 0.5 + (w - 1) / 2`; the upper threshold is exclusive. Widths
    /// below one are display-only and use exact continuous boundaries.
    #[inline]
    pub fn apply(&self, value: f64) -> u8 {
        self.apply_with_function(value, VoiLutFunction::Linear)
    }

    /// Apply DICOM `LINEAR_EXACT` to one modality value.
    #[inline]
    pub fn apply_linear_exact(&self, value: f64) -> u8 {
        self.apply_with_function(value, VoiLutFunction::LinearExact)
    }

    /// Apply one admitted DICOM VOI LUT Function to one modality value.
    #[inline]
    pub fn apply_with_function(&self, value: f64, function: VoiLutFunction) -> u8 {
        if value.is_nan() {
            return 0;
        }
        let (function, width) = self.display_mapping(function);
        let normalized = match function {
            VoiLutFunction::Linear => linear(value, self.center, width),
            VoiLutFunction::LinearExact => linear_exact(value, self.center, width),
            VoiLutFunction::Sigmoid => sigmoid(value, self.center, width),
        };
        // All branches return a finite value in [0, 1]. Keeping the clamp at
        // this boundary also protects the narrowing conversion from arithmetic
        // round-off at a threshold.
        let scaled = (normalized.clamp(0.0, 1.0) * 255.0).round();
        #[expect(clippy::cast_possible_truncation, reason = "normalized display byte")]
        let byte = scaled as u8;
        byte
    }

    /// DICOM PS3.3 C.11.2.1.2 permits LINEAR only for w >= 1. File
    /// admission already excludes smaller LINEAR widths. Consequently any
    /// positive subunit width reaching default LINEAR here is a display
    /// interval. C.11.2.1.3.2 maps c +/- w/2 exactly to black and white.
    /// Keep w = 1 as the DICOM step and preserve explicit SIGMOID.
    #[inline]
    fn display_mapping(self, function: VoiLutFunction) -> (VoiLutFunction, f64) {
        if !self.width.is_finite() || self.width <= 0.0 {
            return (function, 1.0);
        }
        if function == VoiLutFunction::Linear && self.width < 1.0 {
            (VoiLutFunction::LinearExact, self.width)
        } else {
            (function, self.width)
        }
    }

    /// Apply the DICOM default function to every scalar sample.
    pub fn apply_slice(&self, pixels: &[f32]) -> Vec<u8> {
        pixels
            .iter()
            .map(|&pixel| self.apply(f64::from(pixel)))
            .collect()
    }
}

fn linear(value: f64, center: f64, width: f64) -> f64 {
    let lower = center - 0.5 - (width - 1.0) * 0.5;
    let upper = center - 0.5 + (width - 1.0) * 0.5;
    if value <= lower {
        0.0
    } else if value > upper {
        1.0
    } else {
        ((value - (center - 0.5)) / (width - 1.0) + 0.5).clamp(0.0, 1.0)
    }
}

fn linear_exact(value: f64, center: f64, width: f64) -> f64 {
    // Form the delta first: absolute endpoints can round back to the
    // centre when the width is small relative to its magnitude.
    ((value - center) / width + 0.5).clamp(0.0, 1.0)
}

fn sigmoid(value: f64, center: f64, width: f64) -> f64 {
    // This is DICOM's 4× logistic slope. `exp` maps infinities to the correct
    // limiting display value, so no input-dependent branch or panic is needed.
    1.0 / (1.0 + (4.0 * (center - value) / width).exp())
}

/// Resolved presentation metadata for one scalar volume.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GrayscalePresentation {
    /// Function used to map modality values into display samples.
    pub voi_function: VoiLutFunction,
    /// Whether the mapped display sample is inverted for MONOCHROME1.
    pub invert: bool,
}

impl GrayscalePresentation {
    /// Resolve monochrome and VOI metadata from a loaded volume.
    ///
    /// A non-DICOM volume has no metadata and therefore uses the DICOM
    /// defaults `MONOCHROME2` and `LINEAR`. DICOM metadata is validated
    /// across every admitted slice; the display function selected here is
    /// the volume default, and an acquired plane with its own declaration
    /// overrides it per plane (see `for_plane`).
    pub fn for_volume(volume: &LoadedVolume) -> Result<Self, GrayscalePresentationError> {
        let Some(metadata) = volume.metadata.as_deref() else {
            return Ok(Self::default());
        };
        Self::from_metadata(metadata)
    }

    /// Resolve presentation metadata from a DICOM metadata record.
    pub fn from_metadata(metadata: &DicomReadMetadata) -> Result<Self, GrayscalePresentationError> {
        let photometric = metadata
            .photometric_interpretation
            .as_deref()
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .unwrap_or("MONOCHROME2");
        let invert = match photometric.to_ascii_uppercase().as_str() {
            "MONOCHROME1" => true,
            "MONOCHROME2" => false,
            value => {
                return Err(GrayscalePresentationError::UnsupportedPhotometric {
                    value: value.to_owned(),
                });
            }
        };

        let series_object = &metadata.preservation.object;
        let series_has_lut = has_voi_lut(series_object);
        if series_has_lut && metadata.slices.is_empty() {
            return Err(GrayscalePresentationError::UnsupportedVoiLutSequence);
        }
        // Only explicit VOI LUT Function (0028,1056) declarations take part
        // in resolution: a slice that declares nothing has made no
        // declaration, so it cannot conflict with another slice's declared
        // function (ritk #1282). Declarations are validated, but slices are
        // no longer required to agree — each acquired plane is presented
        // with its own declared function (see `for_plane`). The volume
        // function resolved here is the default for planes that declare
        // nothing and for whole-volume consumers: the shared (series)
        // declaration when one exists, else the single distinct slice
        // declaration, else the DICOM default Linear when the slice
        // declarations genuinely disagree.
        let mut slice_function = None;
        let mut mixed = false;
        for slice in &metadata.slices {
            let object = &slice.preservation.object;
            let declared = resolve_object_function(object)?;
            let has_table = has_voi_table(object)
                || (!has_voi_lut(object) && series_has_lut && has_voi_table(series_object));
            if (series_has_lut || has_voi_lut(object))
                && slice_file_window(slice, || declared).is_none()
                && !has_table
            {
                return Err(GrayscalePresentationError::UnsupportedVoiLutSequence);
            }
            if let Some(function) = declared {
                match slice_function {
                    None => slice_function = Some(function),
                    Some(previous) if previous != function => mixed = true,
                    _ => {}
                }
            }
        }

        // A manually assembled or multi-frame metadata record may carry the
        // transform on the series preservation object rather than a slice.
        let series_function = resolve_object_function(series_object)?;
        let voi_function = match series_function {
            Some(function) => function,
            None if mixed => VoiLutFunction::Linear,
            None => slice_function.unwrap_or(VoiLutFunction::Linear),
        };
        Ok(Self {
            voi_function,
            invert,
        })
    }

    /// This presentation as applied to one acquired plane: the plane's own
    /// declared VOI LUT Function (0028,1056) when it has a qualified
    /// source, resolved exactly like its file window; the volume function
    /// for reformats, other axes, and planes that declare nothing
    /// (ritk #1282).
    pub(crate) fn for_plane(self, volume: &LoadedVolume, axis: usize, index: usize) -> Self {
        match voi_function_for_plane(volume, axis, index) {
            Some(function) => Self {
                voi_function: function,
                ..self
            },
            None => self,
        }
    }

    /// Map a modality value through the selected window and presentation.
    #[inline]
    pub fn apply(self, window: WindowLevel, value: f64) -> u8 {
        let mapped = window.apply_with_function(value, self.voi_function);
        if self.invert {
            255_u8.saturating_sub(mapped)
        } else {
            mapped
        }
    }

    /// Map a modality value through an authored VOI LUT and presentation.
    #[inline]
    pub(crate) fn apply_table(self, table: &VoiLut, value: f64) -> u8 {
        let scaled = (table.normalized(value).clamp(0.0, 1.0) * 255.0).round();
        #[expect(clippy::cast_possible_truncation, reason = "normalized display byte")]
        let mapped = scaled as u8;
        if self.invert {
            255_u8.saturating_sub(mapped)
        } else {
            mapped
        }
    }

    /// Map a modality value through the slice's window or table.
    #[inline]
    pub(crate) fn apply_voi(self, voi: SliceVoi<'_>, value: f64) -> u8 {
        match voi {
            SliceVoi::Window(window) => self.apply(window, value),
            SliceVoi::Table(table) => self.apply_table(table, value),
        }
    }

    /// Resolve the width and function together before uploading either
    /// uniform. The shaders already implement the exact transfer function.
    #[cfg(any(windows, test))]
    pub(crate) fn gpu_mapping(self, window: WindowLevel) -> (f32, u32) {
        let (voi_function, width) = window.display_mapping(self.voi_function);
        let mapped = Self {
            voi_function,
            ..self
        };
        (
            <f32 as eunomia::FloatElement>::from_f64(width),
            mapped.gpu_code(),
        )
    }

    /// Return the compact presentation bitfield used by the GPU uniform.
    #[cfg(any(windows, test))]
    pub(crate) const fn gpu_code(self) -> u32 {
        self.voi_function.gpu_code() | if self.invert { 4 } else { 0 }
    }
}

/// Map one modality sample through RITK grayscale presentation and colormap.
///
/// This host-neutral operation is shared by native and browser projection
/// surfaces so scalar slab statistics cannot drift between presentation hosts.
pub(crate) fn map_scalar_value(
    value: f32,
    presentation: GrayscalePresentation,
    window_level: WindowLevel,
    colormap: NamedColorMap,
) -> [u8; 4] {
    map_display_value(f64::from(value), presentation, window_level, colormap)
}

pub(crate) fn map_display_value(
    value: f64,
    presentation: GrayscalePresentation,
    window_level: WindowLevel,
    colormap: NamedColorMap,
) -> [u8; 4] {
    let norm = Normalized::from_u8(presentation.apply(window_level, value));
    let [red, green, blue, _] = colormap.sample(norm).to_rgba8();
    [red, green, blue, 255]
}

impl Default for GrayscalePresentation {
    fn default() -> Self {
        Self {
            voi_function: VoiLutFunction::Linear,
            invert: false,
        }
    }
}

fn has_voi_lut(object: &DicomObjectModel) -> bool {
    object.get(VOI_LUT_SEQUENCE_TAG).is_some()
}

pub(crate) fn has_alternative_voi_lut(metadata: &DicomReadMetadata) -> bool {
    has_voi_lut(&metadata.preservation.object)
        || metadata
            .slices
            .iter()
            .any(|slice| has_voi_lut(&slice.preservation.object))
}

fn resolve_object_function(
    object: &DicomObjectModel,
) -> Result<Option<VoiLutFunction>, GrayscalePresentationError> {
    let Some(node) = object.get(VOI_LUT_FUNCTION_TAG) else {
        return Ok(None);
    };
    let Some(value) = node.value.as_text() else {
        return Err(GrayscalePresentationError::UnsupportedVoiFunction {
            value: "non-text value".to_owned(),
        });
    };
    if value.contains('\\') {
        return Err(GrayscalePresentationError::UnsupportedVoiFunction {
            value: value.trim().to_owned(),
        });
    }
    VoiLutFunction::parse(value).map(Some)
}

#[cfg(test)]
#[path = "tests_grayscale.rs"]
mod tests;
