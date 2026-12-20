//! NIfTI-1 / NIfTI-2 single-file header model, parsing, and encoding.
//!
//! This module owns the [`NiftiHeader`] domain type. The two byte layouts are
//! offset tables in [`layout`], read by one generic parser ([`parse`]) and
//! written by one generic encoder ([`encode`]). The byte-field codec ([`raw`]),
//! field validation ([`validate`]), the qform quaternion ([`qform`]) and
//! `f64`→`f32` narrowing ([`convert`]) live in focused sibling modules.

mod convert;
mod datatype;
mod encode;
mod intensity;
mod lane;
mod layout;
pub(crate) mod pair;
mod parse;
mod qform;
mod raw;
mod types;
mod validate;

#[cfg(test)]
mod fields_tests;
#[cfg(test)]
mod intensity_tests;
#[cfg(test)]
mod qform_tests;
#[cfg(test)]
mod tests;

pub(crate) use datatype::NiftiDatatype;
pub(crate) use lane::NiftiLane;
pub(crate) use qform::qform_from_sform;
pub(crate) use types::*;
pub(crate) use validate::{
    checked_spatial_pixdim, extents, lenient_qfac_from_pixdim, lenient_spatial_pixdim,
    qfac_from_pixdim, MAX_RANK, RANK_SERIES,
};
