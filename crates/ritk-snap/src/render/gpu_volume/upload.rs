//! Scalar-volume upload and device-limit handling.

use std::sync::{Arc, Weak};

use wgpu::util::DeviceExt as _;

use crate::LoadedVolume;

use super::volume_limits::{volume_fits_device, volume_storage_size};
use super::{GpuRenderResultRef, GpuVolumeRenderer};

// The weak handle reserves only the Arc allocation after the last owner
// drops. It also forces Arc::make_mut to detach before modifying voxels.
fn same_storage(cached: &Weak<Vec<f32>>, data: &Arc<Vec<f32>>) -> bool {
    std::ptr::eq(cached.as_ptr(), Arc::as_ptr(data))
}

impl GpuVolumeRenderer {
    /// Release cached voxel and projection buffers while retaining the GPU pipelines.
    ///
    /// Call on subject closure or when GPU projection is no longer needed.
    /// In-flight work is abandoned without waiting; submitted resources may
    /// remain alive in the driver until the queue finishes.
    pub fn clear_volume(&mut self) {
        self.mip_pending = None;
        self.mip_last = None;
        self.mip_last_request = None;
        self.mip_cache = None;
        self.vr_pending = None;
        self.vr_last = None;
        self.vr_last_request = None;
        self.vr_cache = None;
        self.vol_buffer = None;
        self.vol_size = None;
        self.vol_data = Weak::new();
    }

    // An unsupported request cannot use cached subject resources. Drop them
    // before falling back, including when only presentation metadata changed.
    pub(super) fn reject_volume(&mut self) -> GpuRenderResultRef<'static> {
        self.clear_volume();
        GpuRenderResultRef::Unsupported
    }

    /// Upload `volume` to a GPU storage buffer if the volume has changed since
    /// the last call.
    ///
    /// Change detection uses the weak `Arc` identity of `volume.data` and the
    /// shape dimensions. If both are identical to the cached values, the
    /// upload is skipped.
    ///
    /// # Zero-copy single-channel path
    ///
    /// When `volume.channels == 1` the raw `Arc<Vec<f32>>` slice is cast
    /// directly to bytes without any CPU extraction loop.
    ///
    /// # Multi-channel path
    ///
    /// When `volume.channels > 1` the first channel is extracted in parallel
    /// using moirai's `map_collect_index_with` (Adaptive policy) before
    /// uploading.
    ///
    /// Returns `false` when the device cannot bind the complete scalar volume;
    /// callers then use the CPU renderer rather than reaching a wgpu validation
    /// panic during buffer creation.
    pub(super) fn ensure_volume_uploaded(&mut self, volume: &LoadedVolume) -> bool {
        if same_storage(&self.vol_data, &volume.data) && self.vol_size == Some(volume.shape) {
            return true;
        }

        // Drop the previous study before allocating or rejecting its replacement.
        self.clear_volume();

        let [depth, rows, cols] = volume.shape;
        let ch = volume.channels as usize;
        let Some((n_voxels, byte_count)) = volume_storage_size(volume.shape) else {
            tracing::error!(?volume.shape, "volume dimensions overflow GPU buffer size");
            return false;
        };
        let limits = self.ctx.device.limits();
        if !volume_fits_device(volume.shape, &limits) {
            tracing::warn!(
                ?volume.shape,
                bytes = byte_count,
                max_buffer_size = limits.max_buffer_size,
                max_storage_buffer_binding_size = limits.max_storage_buffer_binding_size,
                "volume exceeds GPU storage-buffer limits; using CPU renderer"
            );
            return false;
        }
        let raw = &*volume.data;

        // Zero-copy path for single-channel volumes: the data is already in
        // [depth, rows, cols] row-major order — no extraction needed.
        let extracted: Option<Vec<f32>> = if ch == 1 && raw.len() >= n_voxels {
            None
        } else {
            // Multi-channel: extract first channel in parallel with moirai
            // (`map_collect_index_with`, Adaptive policy).
            // Voxel at linear index `lin` has first-channel value at raw[lin * ch].
            Some(moirai::map_collect_index_with::<moirai::Adaptive, _, _>(
                n_voxels,
                |lin| *raw.get(lin * ch).unwrap_or(&0.0),
            ))
        };

        let slice: &[f32] = match extracted.as_deref() {
            Some(s) => s,
            None => &raw[..n_voxels],
        };

        let buf = self
            .ctx
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("gpu_vol_data"),
                contents: eunomia::layout::cast_slice(slice),
                usage: wgpu::BufferUsages::STORAGE,
            });

        self.vol_buffer = Some(buf);
        self.vol_size = Some(volume.shape);
        self.vol_data = Arc::downgrade(&volume.data);

        tracing::debug!(
            depth,
            rows,
            cols,
            ch,
            bytes = byte_count,
            "Volume uploaded to GPU"
        );
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registered_gpu_storage_identity_tracks_replacement_and_mutation() {
        let mut data = Arc::new(vec![1.0]);
        let cached = Arc::downgrade(&data);
        assert!(same_storage(&cached, &data));
        assert!(same_storage(&cached, &Arc::clone(&data)));
        assert!(!same_storage(&cached, &Arc::new(vec![1.0])));
        Arc::make_mut(&mut data)[0] = 2.0;
        assert!(!same_storage(&cached, &data));
        assert!(cached.upgrade().is_none());
        let current = Arc::downgrade(&data);
        drop(data);
        assert!(current.upgrade().is_none());
    }
}
