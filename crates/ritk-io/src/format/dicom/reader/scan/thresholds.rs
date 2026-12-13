//! Threshold constants used during DICOM series post-processing.
//!
//! Shared by directory, instance, and Part-10 byte scan paths.

/// Maximum component-wise PixelSpacing deviation before emitting a consistency warning.
pub(crate) const PIXEL_SPACING_CONSISTENCY_THRESHOLD: f64 = 1e-4;
