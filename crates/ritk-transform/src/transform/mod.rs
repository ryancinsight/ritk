//! Transform sub-modules — the concrete transform types moved from ritk-core.
//!
//! Module declarations match the original `ritk-core/src/transform/` layout.

// ── Transform trait (from ritk-core) ─────────────────────────────────────────
pub use ritk_core::transform::{Resampleable, Transform};

// ── Sub-modules ──────────────────────────────────────────────────────────────
pub mod affine;
mod live;
pub use live::{BSplineTransform, DenseBoundary, LiveComposite, TransformBuildError};
pub mod composition;
pub mod displacement_field;

// ── Concrete type re-exports ─────────────────────────────────────────────────

// Affine family
pub use affine::affine::AffineTransform;
pub use affine::rigid::RigidTransform;
pub use affine::scale::ScaleTransform;
pub use affine::translation::TranslationTransform;
pub use affine::versor::VersorRigid3DTransform;

// Composition
pub use composition::chain::ChainedTransform;
pub use composition::io::{CompositeTransform, TransformDescription};
pub use composition::itk::{ItkBlock, ItkTransformFile};
pub use composition::tfm::TfmError;

// Displacement fields
pub use displacement_field::static_::field::{
    StaticDisplacementField, StaticDisplacementFieldTransform,
};
pub use displacement_field::{
    DisplacementField, DisplacementFieldError, DisplacementFieldTransform,
    DisplacementTransformError, ResampleError,
};

pub mod itk;
pub use itk::{ItkComposite, ItkDescription, ItkTransform, TransformStep};
