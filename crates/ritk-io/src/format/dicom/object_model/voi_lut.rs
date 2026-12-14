//! Read VOI LUT Sequence (0028,3010) items as [`VoiLut`] tables.

use ritk_dicom::pixel::{LUT_DATA_TAG, LUT_DESCRIPTOR_TAG};
use ritk_dicom::{VoiLut, VoiLutData, VoiLutError};

use super::types::{DicomSequenceItem, DicomValue};

fn numbers(value: &DicomValue) -> Option<Vec<i64>> {
    match value {
        DicomValue::Text(text) => text
            .split('\\')
            .map(|v| v.trim_matches([' ', '\0']).parse().ok())
            .collect(),
        DicomValue::U16(v) => Some(vec![i64::from(*v)]),
        DicomValue::I32(v) => Some(vec![i64::from(*v)]),
        DicomValue::Bytes(bytes) if bytes.len() % 2 == 0 => Some(
            bytes
                .chunks_exact(2)
                .map(|w| i64::from(u16::from_le_bytes([w[0], w[1]])))
                .collect(),
        ),
        _ => None,
    }
}

impl DicomSequenceItem {
    /// Read this VOI LUT Sequence item's table.
    ///
    /// `signed_input` is true when Pixel Representation is 1. The descriptor
    /// may be text or little-endian words; LUT Data may be decoded US values
    /// or a little-endian OW payload.
    pub fn voi_lut(&self, signed_input: bool) -> Result<VoiLut, VoiLutError> {
        let descriptor = self
            .get(LUT_DESCRIPTOR_TAG)
            .and_then(|node| numbers(&node.value))
            .ok_or(VoiLutError::Unreadable("LUT Descriptor"))?;
        let data = self
            .get(LUT_DATA_TAG)
            .ok_or(VoiLutError::Unreadable("LUT Data"))?;
        match &data.value {
            DicomValue::Bytes(bytes) => {
                VoiLut::new(&descriptor, signed_input, VoiLutData::Bytes(bytes))
            }
            value => {
                let words: Vec<u16> = numbers(value)
                    .and_then(|values| values.into_iter().map(|v| u16::try_from(v).ok()).collect())
                    .ok_or(VoiLutError::Unreadable("LUT Data"))?;
                VoiLut::new(&descriptor, signed_input, VoiLutData::Words(&words))
            }
        }
    }
}
