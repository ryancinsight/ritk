//! Byte-payload entry points for DICOM multi-frame loading.

use std::path::Path;

use anyhow::{Context, Result};
use ritk_dicom::dataset::DicomFile;
use ritk_dicom::{parse_bytes_with_budget, NativeBackend};

use super::reader::{
    load_multiframe_flat_from_object, read_multiframe_info_from_object, MultiFrameVolume,
};
use super::types::MultiFrameInfo;
use crate::format::dicom::reader::DicomReadBudget;

/// Read multi-frame metadata from a named Part 10 byte payload.
///
/// `name` is a diagnostic identity supplied by the caller; it is never opened
/// as a filesystem path. The same parser budget used by RITK's scanner bounds
/// materialization before DICOM metadata is inspected.
pub fn read_multiframe_info_from_bytes(
    name: impl AsRef<Path>,
    bytes: &[u8],
) -> Result<MultiFrameInfo> {
    read_multiframe_info_from_bytes_with_budget(name, bytes, &DicomReadBudget::DEFAULT)
}

/// Read multi-frame metadata from bytes under an explicit parser budget.
pub fn read_multiframe_info_from_bytes_with_budget(
    name: impl AsRef<Path>,
    bytes: &[u8],
    budget: &DicomReadBudget,
) -> Result<MultiFrameInfo> {
    let name = name.as_ref();
    let obj = crate::format::dicom::classic::parse_source(bytes, &budget.parser())
        .with_context(|| format!("failed to parse DICOM multiframe bytes {:?}", name))?;
    read_multiframe_info_from_object(name, &obj)
}

/// Decode a named Part 10 byte payload into a substrate-free multi-frame
/// volume without writing it to disk.
pub fn load_dicom_multiframe_flat_from_bytes(
    name: impl AsRef<Path>,
    bytes: &[u8],
) -> Result<MultiFrameVolume> {
    load_dicom_multiframe_flat_from_bytes_with_budget(name, bytes, &DicomReadBudget::DEFAULT)
}

/// Decode a named Part 10 byte payload under an explicit DICOM read budget.
pub fn load_dicom_multiframe_flat_from_bytes_with_budget(
    name: impl AsRef<Path>,
    bytes: &[u8],
    budget: &DicomReadBudget,
) -> Result<MultiFrameVolume> {
    let name = name.as_ref();
    let obj: DicomFile = parse_bytes_with_budget::<NativeBackend>(bytes, &budget.parser())
        .with_context(|| format!("failed to parse DICOM multiframe bytes {:?}", name))?;
    load_multiframe_flat_from_object(name, &obj, budget, &crate::CtStackPolicy::default())
}

/// Decode an already admitted scalar Part 10 member by transferring its storage.
/// The parser may share primitive values with that allocation until decode ends.
///
/// # Errors
/// Rejects oversized input, invalid framing and unsupported or excessive volumes.
pub fn load_dicom_multiframe_flat_from_owned_with_budget(
    name: &Path,
    bytes: Vec<u8>,
    budget: &DicomReadBudget,
) -> Result<MultiFrameVolume> {
    budget.checked_instances(1)?;
    budget.checked_retained_bytes(bytes.len())?;
    let obj = DicomFile::parse(bytes.into(), &budget.parser())
        .with_context(|| format!("failed to parse DICOM multiframe bytes {name:?}"))?;
    load_multiframe_flat_from_object(name, &obj, budget, &crate::CtStackPolicy::default())
}

/// One immutable Part 10 parse for routing an owned series member.
/// Consuming this value either returns the original storage or decodes the
/// object under the same budget. No path lookup or cross-import cache is used.
pub struct InspectedDicomMember<'a> {
    name: &'a Path,
    bytes: bytes::Bytes,
    object: Result<DicomFile>,
    budget: DicomReadBudget,
    frames: usize,
    channels: usize,
}

impl<'a> InspectedDicomMember<'a> {
    /// Validate routing metadata without expanding per-frame geometry.
    ///
    /// # Errors
    /// Rejects oversized inputs, invalid headers and ambiguous frame axes.
    pub fn inspect(name: &'a Path, bytes: Vec<u8>, budget: &DicomReadBudget) -> Result<Self> {
        budget.checked_instances(1)?;
        budget.checked_retained_bytes(bytes.len())?;
        let bytes = bytes::Bytes::from(bytes);
        let (object, info) = match DicomFile::parse(bytes.clone(), &budget.parser()) {
            Ok(obj) => {
                let info = super::reader::inspect_multiframe_header(name, &obj)?;
                (Ok(obj), info)
            }
            Err(error) => {
                // Classic metadata inspection permits a narrowly scoped AS
                // repair. Keep the strict failure for scalar multi-frame decode.
                let Some(obj) =
                    crate::format::dicom::classic::omit_invalid_age(&bytes, &budget.parser())
                else {
                    return Err(error);
                };
                (
                    Err(error),
                    super::reader::inspect_multiframe_header(name, &obj)?,
                )
            }
        };
        Ok(Self {
            name,
            bytes,
            object,
            budget: *budget,
            frames: info.n_frames,
            channels: info.samples_per_pixel,
        })
    }

    /// Frame count used for routing, including the single-frame default.
    #[must_use]
    pub fn frames(&self) -> usize {
        self.frames
    }

    /// Declared sample count per pixel.
    #[must_use]
    pub fn samples_per_pixel(&self) -> usize {
        self.channels
    }

    /// Release all parser references before reclaiming the input allocation.
    #[must_use]
    pub fn into_bytes(self) -> Vec<u8> {
        drop(self.object);
        self.bytes.into()
    }

    /// Decode and return the original source-order frame transforms alongside
    /// the spatially ordered volume. Resampled planes have no exact source.
    ///
    /// # Errors
    /// Returns strict parser, spatial qualification, budget and decoder errors.
    pub fn decode_scalar(self) -> Result<(MultiFrameVolume, MultiFrameInfo)> {
        let obj = self.object?;
        drop(self.bytes);
        let (volume, source) = super::reader::load_with_source_info(
            self.name,
            &obj,
            &self.budget,
            &crate::CtStackPolicy::default(),
        )?;
        // The dedicated PET reader may assemble multiple phases and does
        // not return a single frame source.
        let info = match source {
            Some(info) => info,
            None => read_multiframe_info_from_object(self.name, &obj)?,
        };
        Ok((volume, info))
    }
}
