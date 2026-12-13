//! Rigid registration of scalar viewer volumes in physical coordinates.
mod estimate;
mod metric;
mod resample;
#[cfg(test)]
mod tests;
mod volume;

pub(crate) use estimate::estimate;
pub(crate) use resample::{resample, run};
pub(crate) use volume::scalar_input;
