//! Multi-frame DICOM reader.
//!
//! Split at the point pixel data becomes necessary: [`header`] answers what an
//! object is from its tags alone, [`volume`] decodes it. The file they came
//! from reached 520 lines when the volume path landed.

mod carriers;
mod concatenation;
pub(super) mod frame_source;
mod header;
mod mr;
pub use mr::{
    load_initial_mr_stack, load_initial_mr_stack_with_budget, load_selected_mr_stack,
    load_selected_mr_stack_with_budget, mr_stacks, mr_stacks_with_budget, MrStack,
};
mod pet;
mod rectify;
mod volume;

pub use carriers::{
    load_dicom_multiframe, load_dicom_multiframe_flat, load_dicom_multiframe_flat_with_policy,
    load_dicom_multiframe_native, MultiFrameVolume,
};
pub(crate) use header::parse_ds_backslash;
pub use header::read_multiframe_info;
pub(super) use header::{inspect_multiframe_header, read_multiframe_info_from_object};
pub use pet::{
    load_enhanced_pet_volumes, load_enhanced_pet_volumes_from_bytes,
    load_enhanced_pet_volumes_from_instances, EnhancedPetSelection, EnhancedPetVolume,
};
pub(super) use volume::{
    ascending_frame_order, load_multiframe_flat_from_object, load_with_source_info,
};
