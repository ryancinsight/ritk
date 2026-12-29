//! Editing occurs inside admission and readback, before any samples are written.
use super::{ControlFlow, MaskRect, Result};

/// A single borrowed raster. Do not persist it or recognized strings in logs.
#[derive(Clone, Copy)]
pub struct MaskFrame<'a> {
    /// Row-major, unsigned intensity order. RGB uses the strongest primary.
    pub samples: &'a [u16],
    /// Samples per row.
    pub width: usize,
    /// Whether the lowest stored intensity represents white.
    pub inverse: bool,
    /// DICOM modality of this instance.
    pub modality: &'a str,
    /// Whether the source explicitly flags burned-in annotation.
    pub flagged: bool,
    /// Zero-based position in this export, across all retained frames.
    pub index: usize,
}

/// Choose replacement regions on the original frame before any mutation.
pub trait TextMaskEditor {
    /// Return approved regions or break to cancel the transaction.
    ///
    /// # Errors
    /// Return an error if detection or review cannot be completed.
    fn select(
        &mut self,
        frame: MaskFrame<'_>,
        proposals: Vec<MaskRect>,
    ) -> Result<ControlFlow<(), Vec<MaskRect>>>;
}

/// General text masking accepts every geometric candidate regardless of content.
pub(in crate::format::dicom::anonymize) struct AllLines;

impl TextMaskEditor for AllLines {
    fn select(
        &mut self,
        _: MaskFrame<'_>,
        proposals: Vec<MaskRect>,
    ) -> Result<ControlFlow<(), Vec<MaskRect>>> {
        Ok(ControlFlow::Continue(proposals))
    }
}
