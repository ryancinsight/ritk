//! Shared Analyze 7.5 and NIfTI-1 fixed-header field offsets.
//!
//! NIfTI-1 extends the 348-byte Analyze 7.5 header. These offsets denote wire
//! positions only: the format-specific readers and writers still own distinct
//! interpretations (for example, Analyze's `funused1` versus NIfTI's
//! `scl_slope`, and Analyze's originator versus NIfTI's spatial forms).
//! Endian reads and writes use `consus_core` in each format adapter.

/// Length of the fixed header, not including an optional NIfTI extender.
pub const LEN: usize = 348;
/// Offset of the i32 header length (`sizeof_hdr`).
pub const SIZEOF_HDR: usize = 0;
/// Offset of the i32 header-key `extents` field.
pub const EXTENTS: usize = 32;
/// Offset of the one-byte header-key `regular` field.
pub const REGULAR: usize = 38;
/// Offset of the eight i16 dimensions.
pub const DIM: usize = 40;
/// Width of one dimension field.
pub const DIM_WIDTH: usize = size_of::<i16>();
/// Offset of the i16 datatype code.
pub const DATATYPE: usize = 70;
/// Offset of the i16 bits-per-voxel field.
pub const BITPIX: usize = 72;
/// Offset of the eight f32 pixel dimensions.
pub const PIXDIM: usize = 76;
/// Width of one pixel dimension field.
pub const PIXDIM_WIDTH: usize = size_of::<f32>();
/// Offset of the f32 voxel data offset.
pub const VOX_OFFSET: usize = 108;
/// Offset of the f32 scale (`funused1` / `scl_slope`).
pub const SCALE: usize = 112;
/// Offset of the fixed-capacity description.
pub const DESCRIP: usize = 148;
/// Length of the description, including any padding.
pub const DESCRIP_LEN: usize = 80;
/// Offset of the final four bytes (magic for NIfTI-1, not Analyze).
pub const NIFTI_MAGIC: usize = LEN - 4;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn common_wire_positions_match_packed_header() {
        // Wire offsets reconstructed from the packed header_key and
        // image_dimension sections, then the description in data_history.
        let header_key = 4 + 10 + 18 + 4 + 2 + 1 + 1;
        let dim_block = 8 * DIM_WIDTH;
        let before_pixdim = dim_block + 14 + 2 + 2 + 2;
        let before_descrip = 8 * PIXDIM_WIDTH + 8 * size_of::<f32>() + 8;
        assert_eq!(header_key, DIM);
        assert_eq!(DIM + before_pixdim, PIXDIM);
        assert_eq!(PIXDIM + 8 * PIXDIM_WIDTH, VOX_OFFSET);
        assert_eq!(VOX_OFFSET + size_of::<f32>(), SCALE);
        assert_eq!(PIXDIM + before_descrip, DESCRIP);
        assert_eq!(DESCRIP + DESCRIP_LEN, 228);
        assert_eq!(NIFTI_MAGIC + 4, LEN);
    }
}
