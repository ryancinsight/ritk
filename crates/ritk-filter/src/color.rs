//! Per-component filtering for multi-component (RGB/vector) volumes.
//!
//! ITK's vector-image filters that support multi-component pixels apply the
//! corresponding scalar filter **independently to each component** (verified
//! bit-exact against `sitk.Median` on a `VectorFloat32` image). This module
//! provides the adaptor that realises that contract: it deinterleaves a
//! [`ColorVolume`] into its `C` scalar component buffers, wraps each as a scalar
//! [`Image`], applies the caller's scalar filter, and re-interleaves the
//! results — so the entire scalar filter library is reusable on color images
//! with no per-filter reimplementation.

use anyhow::Result;
use coeus_core::ComputeBackend;
use ritk_image::{ColorVolume, Image};
use ritk_tensor_ops::native::extract_image_vec;

/// Apply a scalar 3-D image filter independently to each component of `vol`,
/// matching ITK's per-component vector-image filtering.
///
/// The closure receives a scalar [`Image`] view of one component (carrying the
/// volume's spatial metadata) and returns the filtered scalar image of the same
/// spatial shape. Component order and the `[depth, rows, cols, channel]` layout
/// are preserved.
///
/// # Errors
/// Propagates the recombination error from
/// [`ColorVolume::from_component_buffers`] (e.g. if a filter changed the spatial
/// shape, which per-component filters must not do).
pub fn map_color_components<B, const C: usize, F>(
    vol: &ColorVolume<f32, B, C>,
    mut f: F,
    backend: &B,
) -> Result<ColorVolume<f32, B, C>>
where
    B: ComputeBackend + Default,
    B::DeviceBuffer<f32>: coeus_core::CpuAddressableStorage<f32>,
    F: FnMut(&Image<f32, B, 3>) -> Image<f32, B, 3>,
{
    let spatial = vol.spatial_shape();
    let (origin, spacing, direction) = (*vol.origin(), *vol.spacing(), *vol.direction());

    let bufs = vol.into_component_buffers()?;
    let mut out_bufs: Vec<Vec<f32>> = Vec::with_capacity(C);
    for buf in bufs {
        let img = vol.scalar_like_on(buf, backend)?;
        let result = f(&img);
        anyhow::ensure!(
            result.shape() == spatial
                && result.coordinate_map() == vol.coordinate_map()
                && result.origin() == vol.origin()
                && result.spacing() == vol.spacing()
                && result.direction() == vol.direction(),
            "component filter changed the spatial grid"
        );
        let (rvals, _) = extract_image_vec(&result)?;
        out_bufs.push(rvals);
    }
    ColorVolume::from_component_buffers(&out_bufs, spatial, origin, spacing, direction, backend)?
        .with_coordinate_map(vol.coordinate_map().clone())
}

#[cfg(test)]
mod grid_tests {
    use super::*;
    use crate::colormap::{
        Colormap, LabelMapContourOverlayFilter, LabelOverlayFilter, LabelToRGBFilter,
        ScalarToRGBColormapFilter,
    };
    use crate::edge::{GradientImageFilter, GradientRecursiveGaussianImageFilter};
    use coeus_core::SequentialBackend;
    use ritk_spatial::{CoordinateMap, CurvilinearArray, Direction, Point, Spacing};

    #[test]
    fn beam_grid_physical_points_and_pixels() -> Result<()> {
        let b = SequentialBackend;
        let shape = [8, 33, 64];
        let n = 8 * 33 * 64;
        let geometry = CurvilinearArray::centred(
            ritk_spatial::length_millimetres(0.0005),
            ritk_spatial::length_millimetres(0.06),
            ritk_spatial::angle_radians(1.5_f64.to_radians()),
            33,
        )
        .expect("valid fan");
        let values: Vec<f32> = (0..n)
            .map(|i| f32::from(u8::try_from(i % 64).expect("sample")))
            .collect();
        let src = Image::from_flat_on(
            values,
            shape,
            Point::new([0.012, 0.0, 0.0]),
            Spacing::new([0.001, 0.002, 0.0005]),
            Direction::identity(),
            &b,
        )?
        .with_coordinate_map(CoordinateMap::CurvilinearArray(geometry))?;
        let labels = Image::from_flat_like_on(
            (0..n)
                .map(|i| {
                    if (24..32).contains(&(i % 64)) {
                        1.0f32
                    } else {
                        0.0
                    }
                })
                .collect(),
            &src,
            &b,
        )?;
        let grey = ScalarToRGBColormapFilter::new(Colormap::Grey).apply(&src, &b)?;
        let overlay = LabelOverlayFilter::new(0.5, 0).apply(&src, &labels, &b)?;
        let gradient = GradientImageFilter::new(false).apply(&src, &b)?;
        let smoothed =
            GradientRecursiveGaussianImageFilter::new(crate::GaussianSigma::new_unchecked(0.001))
                .apply(&src, &b)?;
        let identity = map_color_components(&overlay, Clone::clone, &b)?;
        assert_eq!(identity.data().as_slice(), overlay.data().as_slice());
        assert_eq!(&grey.data().as_slice()[189..192], &[255.0; 3]);
        assert_eq!(&gradient.data().as_slice()[90..93], &[1.0, 0.0, 0.0]);
        assert_ne!(overlay.data().as_slice()[90], overlay.data().as_slice()[91]);
        let wrong = labels
            .clone()
            .with_coordinate_map(CoordinateMap::Cartesian)?;
        assert!(LabelOverlayFilter::new(0.5, 0)
            .apply(&src, &wrong, &b)
            .is_err());
        for volume in [
            grey,
            LabelToRGBFilter::new(0).apply(&labels, &b)?,
            overlay,
            LabelMapContourOverlayFilter::new(0.5, 0).apply(&src, &labels, &b)?,
            gradient,
            smoothed,
            identity,
        ] {
            assert!(volume.data().as_slice().iter().all(|v| v.is_finite()));
            assert_eq!(volume.coordinate_map(), src.coordinate_map());
            assert_eq!(volume.spatial_shape(), shape);
            for z in 0..8 {
                for beam in 0..33 {
                    for sample in 0..64 {
                        let index =
                            ritk_spatial::ContinuousIndex::<3, ritk_spatial::TensorOrder>::new([
                                f64::from(z),
                                f64::from(beam),
                                f64::from(sample),
                            ]);
                        let p = volume.continuous_index_to_physical_point(&index);
                        let theta = (f64::from(beam) - 16.0) * 1.5_f64.to_radians();
                        let r = 0.06 + 0.0005 * f64::from(sample);
                        let expected = [
                            0.012 + 0.001 * f64::from(z),
                            r * theta.cos(),
                            r * theta.sin(),
                        ];
                        assert_eq!(p, src.continuous_index_to_physical_point(&index));
                        for a in 0..3 {
                            assert!((p[a] - expected[a]).abs() < 1e-12);
                        }
                    }
                }
            }
            let index = ritk_spatial::ContinuousIndex::<3, ritk_spatial::TensorOrder>::new([
                3.0, 13.5, 31.25,
            ]);
            let recovered = volume.physical_point_to_continuous_index(
                &volume.continuous_index_to_physical_point(&index),
            )?;
            for a in 0..3 {
                assert!((recovered[a] - index[a]).abs() < 1e-9);
            }
        }
        Ok(())
    }
}
