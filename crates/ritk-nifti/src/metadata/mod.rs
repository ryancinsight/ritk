//! The NIfTI header fields an image does not carry, for load-process-save
//! pipelines that must write them back.
//!
//! [`NiftiMetadata`] is what the image readers return beside the voxels and
//! what the metadata-aware writers take; the crate's one header model holds
//! the same field types for parsing and encoding, so read and write share one
//! definition of each field.

mod acquisition;
mod annotations;
mod build;
mod extension;
mod text;
mod units;

#[cfg(test)]
mod tests;

pub use annotations::{
    NiftiAnnotations, NiftiDimInfo, NiftiIntent, NiftiSliceOrder, NiftiSliceTiming,
};
pub(crate) use build::{build_header, GeometryReading, GridGeometry, HeaderShape};
pub use extension::NiftiExtension;
pub(crate) use extension::{
    encode_extensions, extension_region_len, parse_extensions, parse_shared_extensions,
    EXTENDER_LEN,
};
pub use text::{NiftiText, NiftiTextError};
pub use units::{NiftiSpatialUnit, NiftiTemporalUnit, NiftiUnits};

use crate::header::{HeaderVersion, NiftiHeader};
use crate::NiftiVersion;
use aequitas::systems::si::quantities::Time;

/// `NIFTI_XFORM_SCANNER_ANAT`, the transform code ITK's `NiftiImageIO` writes
/// for both forms of a new image.
const XFORM_SCANNER_ANAT: i32 = 1;
/// `NIFTI_UNITS_MM`.
pub(crate) const UNITS_MM: i32 = 2;

/// Header fields beside the voxels and the grid geometry.
///
/// Read one with [`crate::read_nifti_with_metadata`],
/// [`crate::read_nifti_series_with_metadata`] or [`crate::NiftiDocument::metadata`],
/// and write it back with [`crate::write_nifti_with_metadata`],
/// [`crate::write_nifti_series_with_metadata`] or
/// [`crate::NiftiDocument::from_stored_series_with_metadata`].
///
/// The grid's origin, spacing and direction come from the image being written.
/// When they are the geometry this metadata was read with and the transform
/// codes are unchanged, the qform, sform, `pixdim[0..=3]` and spatial unit are
/// written exactly as read, as NiBabel keeps an unchanged affine's header.
/// Otherwise both forms are rebuilt from the image in millimetres: the sform
/// exactly, and the qform by `nifti_mat44_to_quatern` when the grid is rigid
/// (code `0` when it is sheared).
#[derive(Debug, PartialEq)]
#[non_exhaustive]
pub struct NiftiMetadata {
    /// Header version to write.
    pub version: NiftiVersion,
    /// Intent, text, display range, acquisition axes and slice timing.
    pub annotations: NiftiAnnotations,
    /// `xyzt_units`. The spatial bits are set from the written geometry; the
    /// temporal and any other bits are written as given.
    pub units: NiftiUnits,
    /// `qform_code` (`NIFTI_XFORM_*`).
    pub qform_code: i32,
    /// `sform_code` (`NIFTI_XFORM_*`).
    pub sform_code: i32,
    /// `pixdim[4..=7]`: the steps of the non-spatial axes, such as the
    /// repetition time on a time axis.
    pub non_spatial_pixdim: [f64; 4],
    /// Header extensions, written in order after the header.
    pub extensions: Vec<NiftiExtension>,
    /// The header this metadata was read from, for verbatim spatial forms,
    /// reserved bytes and the original rank.
    source: Option<Box<NiftiHeader>>,
}

impl Clone for NiftiMetadata {
    fn clone(&self) -> Self {
        self.clone_with_extensions(self.extensions.clone())
    }
}

impl Default for NiftiMetadata {
    /// Metadata for a new NIfTI-1 image: millimetres, both forms
    /// `NIFTI_XFORM_SCANNER_ANAT` as ITK writes them, unit non-spatial steps.
    fn default() -> Self {
        Self {
            version: NiftiVersion::One,
            annotations: NiftiAnnotations::default(),
            units: NiftiUnits(UNITS_MM),
            qform_code: XFORM_SCANNER_ANAT,
            sform_code: XFORM_SCANNER_ANAT,
            non_spatial_pixdim: [1.0; 4],
            extensions: Vec::new(),
            source: None,
        }
    }
}

impl NiftiMetadata {
    fn clone_with_extensions(&self, extensions: Vec<NiftiExtension>) -> Self {
        Self {
            version: self.version,
            annotations: self.annotations,
            units: self.units,
            qform_code: self.qform_code,
            sform_code: self.sform_code,
            non_spatial_pixdim: self.non_spatial_pixdim,
            extensions,
            source: self.source.clone(),
        }
    }

    pub(crate) fn clone_shared(&self) -> Self {
        self.clone_with_extensions(
            self.extensions
                .iter()
                .map(NiftiExtension::clone_shared)
                .collect(),
        )
    }

    /// Default metadata written as `version`.
    #[must_use]
    pub fn for_version(version: NiftiVersion) -> Self {
        Self {
            version,
            ..Self::default()
        }
    }

    /// The `dim` array of the header this metadata was read from: the rank
    /// in `dim[0]`, then the extents of up to seven axes.
    #[must_use]
    pub fn source_dimensions(&self) -> Option<[usize; 8]> {
        self.source.as_ref().map(|source| source.dim)
    }

    /// `slice_duration` as a time, when the temporal unit is one.
    #[must_use]
    pub fn slice_duration(&self) -> Option<Time> {
        self.units.time(self.annotations.slice_timing.duration)
    }

    /// `toffset` as a time, when the temporal unit is one.
    #[must_use]
    pub fn time_offset(&self) -> Option<Time> {
        self.units.time(self.annotations.toffset)
    }

    /// `pixdim[4]`, the step of the fourth axis, as a time (the repetition
    /// time of a functional series), when the temporal unit is one.
    #[must_use]
    pub fn time_step(&self) -> Option<Time> {
        self.units.time(self.non_spatial_pixdim[0])
    }

    pub(crate) fn source(&self) -> Option<&NiftiHeader> {
        self.source.as_deref()
    }
}

impl NiftiHeader {
    /// The metadata of this header, which becomes its source.
    pub(crate) fn into_metadata(mut self) -> NiftiMetadata {
        let extensions = std::mem::take(&mut self.extensions);
        NiftiMetadata {
            version: self.version.into(),
            annotations: self.annotations,
            units: NiftiUnits(self.xyzt_units),
            qform_code: self.qform_code,
            sform_code: self.sform_code,
            non_spatial_pixdim: [
                self.pixdim[4],
                self.pixdim[5],
                self.pixdim[6],
                self.pixdim[7],
            ],
            extensions,
            source: Some(Box::new(self)),
        }
    }
}

impl From<HeaderVersion> for NiftiVersion {
    fn from(version: HeaderVersion) -> Self {
        match version {
            HeaderVersion::One => Self::One,
            HeaderVersion::Two => Self::Two,
        }
    }
}

impl From<NiftiVersion> for HeaderVersion {
    fn from(version: NiftiVersion) -> Self {
        match version {
            NiftiVersion::One => Self::One,
            NiftiVersion::Two => Self::Two,
        }
    }
}
