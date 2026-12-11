//! Deferred volume requests preserve discovery identity until verified decode.
use crate::LoadedVolume;

use anyhow::Result;
use ritk_io::DicomSeriesInfo;

use std::sync::Arc;

#[derive(Debug, Clone)]
pub(crate) enum VolumeInput {
    Series(Arc<DicomSeriesInfo>),
}

impl VolumeInput {
    pub(crate) fn load(&self) -> Result<LoadedVolume> {
        match self {
            Self::Series(info) => crate::dicom::loader::load_volume_from_series_info(info),
        }
    }
}
