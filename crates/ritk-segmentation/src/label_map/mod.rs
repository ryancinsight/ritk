//! ITK's label map object model: sparse label objects on an image grid.
//!
//! A [`LabelMap`] holds one [`LabelObject`] per label value, each storing its
//! voxels as run-length encoded [`LabelLine`]s, beside a background value and
//! the grid (shape, origin, spacing, direction and coordinate map) of the
//! label image it came from. It follows `itk::LabelMap`
//! (`Modules/Filtering/LabelMap/include/itkLabelMap.h`) and the SimpleITK
//! label-map filters built on it.
//!
//! The dense editor buffer in `ritk-annotation` is a label *image*
//! (`ritk_annotation::LabelImage`), not this model (#1611).

mod object;

pub use object::{LabelLine, LabelObject};
