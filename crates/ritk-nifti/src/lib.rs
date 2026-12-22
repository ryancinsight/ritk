#![doc = include_str!("../README.md")]

mod document;
mod header;
mod metadata;
mod pair;
mod reader;
mod shape;
mod spatial;
mod stored_read;
mod stored_series;
mod typed;
mod writer;

pub use document::{
    transcode_nifti_document, NiftiDocument, NiftiDocumentError, NiftiDocumentHeader, NiftiVersion,
    SpatialFormRelation,
};
pub use metadata::{
    NiftiAnnotations, NiftiDimInfo, NiftiExtension, NiftiIntent, NiftiMetadata, NiftiSliceOrder,
    NiftiSliceTiming, NiftiSpatialUnit, NiftiTemporalUnit, NiftiText, NiftiTextError, NiftiUnits,
};
pub use reader::{
    read_nifti, read_nifti_from_bytes, read_nifti_labels, read_nifti_series,
    read_nifti_series_from_bytes, read_nifti_series_with_metadata, read_nifti_with_metadata,
    NiftiRankError,
};
pub use stored_read::NiftiStoredReadError;
pub use stored_series::{NiftiStoredSeriesError, NiftiStoredSeriesRejection};
pub use typed::{NiftiReader, NiftiWriter};
pub use writer::{
    write_nifti, write_nifti2, write_nifti2_labels, write_nifti2_series, write_nifti_labels,
    write_nifti_series, write_nifti_series_with_metadata, write_nifti_with_metadata,
};

#[cfg(test)]
mod tests;

#[cfg(test)]
mod test_fixture;
