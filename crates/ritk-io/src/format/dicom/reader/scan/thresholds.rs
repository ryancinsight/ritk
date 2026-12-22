//! Threshold constants used during DICOM series post-processing.
//!
//! Shared by directory, instance, and Part-10 byte scan paths.

/// Maximum component-wise PixelSpacing deviation before emitting a consistency
/// warning: the reader's one DS-rounding tolerance, shared with CT gantry-tilt
/// rectification (#1569).
pub(crate) use super::super::geometry::PIXEL_SPACING_CONSISTENCY_THRESHOLD;
