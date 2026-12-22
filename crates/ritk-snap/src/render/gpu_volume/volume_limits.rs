//! GPU volume-buffer size validation.

use std::mem::size_of;

/// Return the voxel count and byte size required for a scalar volume buffer.
pub(super) fn volume_storage_size(shape: [usize; 3]) -> Option<(usize, u64)> {
    let voxel_count = shape.into_iter().try_fold(1usize, usize::checked_mul)?;
    let byte_count = u64::try_from(voxel_count)
        .ok()?
        .checked_mul(u64::try_from(size_of::<f32>()).ok()?)?;
    Some((voxel_count, byte_count))
}

/// Return whether a scalar volume fits the projection shaders and device limits.
pub(super) fn volume_fits_device(shape: [usize; 3], limits: &wgpu::Limits) -> bool {
    let Some((voxel_count, byte_count)) = volume_storage_size(shape) else {
        return false;
    };
    // Both projection shaders use u32 indexing and 8 x 8 workgroups.
    // A thin volume can fit the storage limits but exceed dispatch limits.
    let max_groups = limits.max_compute_workgroups_per_dimension as usize;
    voxel_count != 0
        && u32::try_from(voxel_count).is_ok()
        && shape[1].div_ceil(8) <= max_groups
        && shape[2].div_ceil(8) <= max_groups
        && byte_count <= limits.max_buffer_size
        && byte_count <= limits.max_storage_buffer_binding_size
}

#[cfg(test)]
mod tests {
    use super::{volume_fits_device, volume_storage_size};

    #[test]
    fn volume_storage_size_matches_public_ct_dimensions() {
        assert_eq!(
            volume_storage_size([409, 512, 512]),
            Some((107_216_896, 428_867_584))
        );
    }

    #[test]
    fn volume_storage_size_rejects_overflow() {
        assert_eq!(volume_storage_size([usize::MAX, 2, 2]), None);
    }

    #[test]
    fn volume_fits_device_rejects_empty_and_excessive_dispatch() {
        let limits = wgpu::Limits {
            max_compute_workgroups_per_dimension: 2,
            ..wgpu::Limits::default()
        };
        assert!(volume_fits_device([1, 16, 16], &limits));
        assert!(!volume_fits_device([1, 17, 1], &limits));
        assert!(!volume_fits_device([1, 1, 17], &limits));
        for shape in [[0, 1, 1], [1, 0, 1], [1, 1, 0]] {
            assert!(!volume_fits_device(shape, &limits));
        }
    }

    #[test]
    fn volume_fits_device_rejects_storage_limit() {
        let limits = wgpu::Limits::default();
        assert!(!volume_fits_device([409, 512, 512], &limits));
        assert!(volume_fits_device([8, 8, 8], &limits));
    }
}
