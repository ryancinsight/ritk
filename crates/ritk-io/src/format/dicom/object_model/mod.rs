//! Recursive DICOM object model.
//!
//! This module defines a lossless, typed representation for DICOM metadata
//! elements that can be preserved across series-oriented read/write passes.
//! It is intentionally conservative: it models scalar values, byte payloads,
//! nested sequences, and unknown elements without attempting to reinterpret
//! vendor-specific semantics.
//!
//! ## Invariants
//!
//! - A node's tag uniquely identifies the element within its container.
//! - Sequence items preserve ordering.
//! - Raw byte payloads remain byte-for-byte stable when round-tripped.
//!
//! ## Module hierarchy
//!
//! ```text
//! object_model/
//! ├── types.rs        — DicomValue, DicomSequenceItem, DicomObjectNode (co-located: mutual recursion)
//! ├── model.rs        — DicomObjectModel
//! ├── preservation.rs — DicomPreservedElement, DicomRetentionLoss, DicomPreservationSet
//! └── voi_lut.rs      — VOI LUT Sequence items as tables
//! ```

mod model;
mod preservation;
mod types;
mod voi_lut;

pub use model::DicomObjectModel;
pub use preservation::{
    DicomPreservationSet, DicomPreservedElement, DicomRetentionLoss, DicomRetentionReason,
    DicomSourceFraming,
};
pub use ritk_dicom::{is_private_tag, DicomTag, VoiLut, VoiLutError};
pub use types::{DicomElementClass, DicomObjectNode, DicomSequenceItem, DicomValue};

#[cfg(test)]
mod tests;
