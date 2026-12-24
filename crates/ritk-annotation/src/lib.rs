//! ITK-SNAP workflow annotation primitives.
//!
//! Provides the data structures for interactive segmentation workflows:
//! label tables, dense label images, seed/contour annotations, undo/redo history,
//! and overlay composition state.
//!
//! # Module Structure
//! - [`color`]: `RgbaBytes` and `RgbaLinear` — RGBA color newtypes.
//! - [`label_table`]: `LabelTable` and `LabelEntry` — display properties per label.
//! - [`label_image`]: `LabelImage` — dense 3-D volume of integer label IDs.
//! - [`annotation_state`]: `AnnotationState` — seed points, contours, polylines.
//! - [`undo_redo`]: `UndoRedoStack<S>` — generic command-pattern undo/redo history.
//! - [`overlay`]: `OverlayState` — composite image/contour/mask overlay layers.
//! - [`error`]: `AnnotationError` — typed errors for annotation operations.
//! - [`palette`]: default name and color for a label ID without a table entry.

pub mod annotation_state;
pub mod color;
pub mod error;
pub mod label_image;
pub mod label_table;
pub mod overlay;
pub mod palette;
pub mod types;
pub mod undo_redo;

pub use annotation_state::{AnnotationState, PointAnnotation};
pub use color::{RgbaBytes, RgbaLinear};
pub use error::AnnotationError;
pub use label_image::LabelImage;

/// Former name of [`LabelImage`], kept for one minor release (#1611).
///
/// `LabelMap` now names ITK's sparse object model in `ritk-segmentation`.
#[deprecated(
    since = "0.9.1",
    note = "renamed to `LabelImage`; ITK's sparse `LabelMap` is `ritk_segmentation::LabelMap` (#1611)"
)]
pub type LabelMap = LabelImage;

/// Former module path of [`label_image`], kept for one minor release (#1611).
#[deprecated(since = "0.9.1", note = "renamed to `label_image` (#1611)")]
pub mod label_map {
    pub use crate::label_image::LabelImage;
    /// Former name of [`LabelImage`], at its pre-#1611 path.
    #[expect(
        deprecated,
        reason = "re-exports the deprecated alias at its old path (#1611)"
    )]
    pub use crate::LabelMap;
}
pub use label_table::{LabelEntry, LabelTable};
pub use overlay::{
    Colormap, ContourOverlay, ImageOverlay, MaskOverlay, Opacity, OverlayState, Visibility,
};
pub use palette::{default_label_color, default_label_name};
pub use types::LabelId;
pub use undo_redo::UndoRedoStack;
