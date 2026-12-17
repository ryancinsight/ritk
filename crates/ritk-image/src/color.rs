//! Multi-component image volumes with physical metadata.
//!
//! `ColorVolume<f32, B, C>` stores C interleaved samples per voxel in a rank-4
//! tensor with shape `[depth, rows, cols, C]`. Spatial metadata remains 3-D.

use std::fmt;

use anyhow::{bail, Context, Result};
use coeus_core::{ComputeBackend, Scalar};
use coeus_tensor::Tensor;

use crate::{transform::point::GridRef, Image};
use ritk_spatial::{ContinuousIndex, CoordinateMap, Direction, Point, Spacing, TensorOrder};

/// 3-D multi-component image volume.
///
/// `C` is the compile-time channel count. The tensor axis order is
/// `[depth, rows, cols, channel]`, so each voxel owns exactly `C` component
/// samples and spatial metadata remains independent of component layout.
#[derive(Clone)]
pub struct ColorVolume<T, B, const C: usize>
where
    T: Scalar,
    B: ComputeBackend,
{
    data: Tensor<T, B>,
    origin: Point<3>,
    spacing: Spacing<3>,
    direction: Direction<3>,
    map: CoordinateMap,
}

impl<T, B, const C: usize> fmt::Debug for ColorVolume<T, B, C>
where
    T: Scalar,
    B: ComputeBackend,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ColorVolume")
            .field("shape", &self.data.shape())
            .field("origin", &self.origin)
            .field("spacing", &self.spacing)
            .field("direction", &self.direction)
            .field("map", &self.map)
            .finish()
    }
}

/// RGB color volume with interleaved channels.
pub type RgbVolume<T, B> = ColorVolume<T, B, 3>;

impl<T, B, const C: usize> ColorVolume<T, B, C>
where
    T: Scalar,
    B: ComputeBackend,
{
    /// Construct a color volume from interleaved flat component storage.
    ///
    /// # Errors
    ///
    /// Returns an error for zero channels, shape-product overflow, or a data
    /// length that differs from `depth * rows * columns * C`.
    pub fn from_flat_on(
        data: Vec<T>,
        spatial_shape: [usize; 3],
        origin: Point<3>,
        spacing: Spacing<3>,
        direction: Direction<3>,
        backend: &B,
    ) -> Result<Self> {
        if C == 0 {
            bail!("color volume channel count must be positive");
        }
        let expected = spatial_shape
            .into_iter()
            .chain([C])
            .try_fold(1usize, |product, dimension| product.checked_mul(dimension))
            .context("color volume shape product overflows usize")?;
        if data.len() != expected {
            bail!(
                "color volume data length {} does not match spatial shape {spatial_shape:?} with {C} channels ({expected})",
                data.len()
            );
        }
        let [depth, rows, columns] = spatial_shape;
        Self::try_new(
            Tensor::from_slice_on([depth, rows, columns, C], &data, backend)?,
            origin,
            spacing,
            direction,
        )
    }

    /// Construct a color volume after verifying the channel axis.
    pub fn try_new(
        data: Tensor<T, B>,
        origin: Point<3>,
        spacing: Spacing<3>,
        direction: Direction<3>,
    ) -> Result<Self> {
        if C == 0 {
            bail!("ColorVolume channel count C must be positive");
        }
        let shape = data.shape();
        if shape.len() != 4 {
            bail!(
                "ColorVolume requires rank-4 tensor, got rank {}",
                shape.len()
            );
        }
        if shape[3] != C {
            bail!(
                "ColorVolume channel axis mismatch: tensor has {}, type requires {}",
                shape[3],
                C
            );
        }
        Ok(Self {
            data,
            origin,
            spacing,
            direction,
            map: CoordinateMap::Cartesian,
        })
    }

    /// Build interleaved channels on a scalar grid, independent of its storage backend.
    pub fn from_flat_like_on<U: Scalar>(
        data: Vec<T>,
        src: &Image<U, impl ComputeBackend, 3>,
        backend: &B,
    ) -> Result<Self> {
        Self::from_flat_on(
            data,
            src.shape(),
            *src.origin(),
            *src.spacing(),
            *src.direction(),
            backend,
        )?
        .with_coordinate_map(src.coordinate_map().clone())
    }

    /// Attach a tensor only when its three spatial axes and channel count match.
    pub fn new_like<U: Scalar>(
        data: Tensor<T, B>,
        src: &Image<U, impl ComputeBackend, 3>,
    ) -> Result<Self> {
        let out = Self::try_new(data, *src.origin(), *src.spacing(), *src.direction())?;
        if out.spatial_shape() != src.shape() {
            bail!("color tensor spatial shape differs from source");
        }
        out.with_coordinate_map(src.coordinate_map().clone())
    }

    /// The channel axis is never part of the spatial map.
    pub fn coordinate_map(&self) -> &CoordinateMap {
        &self.map
    }

    /// Set a map valid for three spatial axes.
    pub fn with_coordinate_map(mut self, map: CoordinateMap) -> Result<Self> {
        map.validate_dimensionality(3)?;
        self.map = map;
        Ok(self)
    }

    fn grid_ref(&self) -> GridRef<'_, 3> {
        GridRef {
            origin: self.origin,
            spacing: self.spacing,
            direction: self.direction,
            map: &self.map,
        }
    }

    /// Map a spatial index without treating channels as coordinates.
    #[must_use]
    pub fn continuous_index_to_physical_point(
        &self,
        index: &ContinuousIndex<3, TensorOrder>,
    ) -> Point<3> {
        self.grid_ref().continuous_index_to_physical_point(index)
    }

    /// Invert the spatial map for an in-domain point.
    ///
    /// The index is tensor-order (shape-axis order), not a physical point.
    pub fn physical_point_to_continuous_index(
        &self,
        point: &Point<3>,
    ) -> Result<ContinuousIndex<3, TensorOrder>> {
        self.grid_ref().physical_point_to_continuous_index(point)
    }

    /// Build one scalar component or reduction on this volume's spatial grid.
    pub fn scalar_like_on<U: Scalar, S: ComputeBackend>(
        &self,
        data: Vec<U>,
        backend: &S,
    ) -> Result<Image<U, S, 3>> {
        Image::from_flat_on(
            data,
            self.spatial_shape(),
            self.origin,
            self.spacing,
            self.direction,
            backend,
        )?
        .with_coordinate_map(self.map.clone())
    }

    /// Get the image data tensor.
    pub fn data(&self) -> &Tensor<T, B> {
        &self.data
    }

    /// Get the full tensor shape `[depth, rows, cols, channel]`.
    pub fn shape(&self) -> [usize; 4] {
        self.data
            .shape()
            .try_into()
            .expect("ColorVolume invariant: rank-4 tensor")
    }

    /// Get the spatial shape `[depth, rows, cols]`.
    pub fn spatial_shape(&self) -> [usize; 3] {
        let [depth, rows, cols, _channels] = self.shape();
        [depth, rows, cols]
    }

    /// Compile-time channel count.
    pub const fn channels(&self) -> usize {
        C
    }

    /// Get the physical origin.
    pub fn origin(&self) -> &Point<3> {
        &self.origin
    }

    /// Get voxel spacing.
    pub fn spacing(&self) -> &Spacing<3> {
        &self.spacing
    }

    /// Get direction cosines.
    pub fn direction(&self) -> &Direction<3> {
        &self.direction
    }

    /// Decompose without losing the acquisition map.
    pub fn into_parts_with_map(
        self,
    ) -> (
        Tensor<T, B>,
        Point<3>,
        Spacing<3>,
        Direction<3>,
        CoordinateMap,
    ) {
        (
            self.data,
            self.origin,
            self.spacing,
            self.direction,
            self.map,
        )
    }

    /// Legacy decomposition omits the coordinate map. Prefer [Self::into_parts_with_map].
    pub fn into_parts(self) -> (Tensor<T, B>, Point<3>, Spacing<3>, Direction<3>) {
        (self.data, self.origin, self.spacing, self.direction)
    }
}

impl<T, B, const C: usize> ColorVolume<T, B, C>
where
    T: Scalar,
    B: ComputeBackend + Default,
    B::DeviceBuffer<T>: coeus_core::CpuAddressableStorage<T>,
{
    /// Provide a `&[T]` view of the volume data to a closure without
    /// allocating a `Vec`.
    ///
    /// # Panics
    /// Panics if the tensor is not contiguous or not CPU-addressable.
    #[inline]
    pub fn with_data_slice<R>(&self, f: impl FnOnce(&[T]) -> R) -> R {
        f(self.data.as_slice())
    }

    /// Return logical row-major host data, borrowing contiguous storage.
    ///
    /// Extraction fails only when the backend cannot materialize host memory.
    pub fn data_cow_on(&self, backend: &B) -> Result<std::borrow::Cow<'_, [T]>> {
        if self.data.is_contiguous() {
            Ok(std::borrow::Cow::Borrowed(self.data.as_slice()))
        } else {
            Ok(std::borrow::Cow::Owned(
                self.data.to_contiguous_on(backend)?.as_slice().to_vec(),
            ))
        }
    }

    /// Deinterleave the volume into `C` scalar component buffers, each of length
    /// `depth·rows·cols` in `[depth, rows, cols]` row-major order.
    ///
    /// The interleaved layout is `[depth, rows, cols, channel]` (channel is the
    /// fastest-varying axis), so component `k`'s buffer is `flat[k], flat[k+C],
    /// flat[k+2C], …`.
    ///
    /// # Errors
    /// Returns `Err` when the backend cannot materialize host memory.
    pub fn into_component_buffers(&self) -> Result<Vec<Vec<T>>>
    where
        T: Clone + Default,
    {
        let [d, r, c, _ch] = self.shape();
        let n = d * r * c;
        let interleaved = self.data.to_vec()?;
        let mut comps: Vec<Vec<T>> = (0..C).map(|_| Vec::with_capacity(n)).collect();
        for (i, v) in interleaved.into_iter().enumerate() {
            comps[i % C].push(v);
        }
        Ok(comps)
    }

    /// Interleave scalar components on a reference image's acquisition grid.
    pub fn from_component_buffers_like_on<U: Scalar>(
        channels: &[Vec<T>],
        src: &Image<U, impl ComputeBackend, 3>,
        backend: &B,
    ) -> Result<Self>
    where
        T: Clone + Default,
    {
        Self::from_component_buffers(
            channels,
            src.shape(),
            *src.origin(),
            *src.spacing(),
            *src.direction(),
            backend,
        )?
        .with_coordinate_map(src.coordinate_map().clone())
    }

    /// Rebuild a color volume from `C` scalar component buffers (each in
    /// `[depth, rows, cols]` row-major order) and the spatial shape + metadata.
    ///
    /// # Errors
    /// Returns `Err` if the number of buffers is not `C`, any buffer length is
    /// not `depth·rows·cols`, or `C == 0`.
    pub fn from_component_buffers(
        channels: &[Vec<T>],
        spatial: [usize; 3],
        origin: Point<3>,
        spacing: Spacing<3>,
        direction: Direction<3>,
        backend: &B,
    ) -> Result<Self>
    where
        T: Clone + Default,
    {
        if channels.len() != C {
            bail!(
                "from_component_buffers: expected {C} channels, got {}",
                channels.len()
            );
        }
        if C == 0 {
            bail!("color volume channel count must be positive");
        }
        let [d, r, c] = spatial;
        let n = d
            .checked_mul(r)
            .and_then(|v| v.checked_mul(c))
            .context("color volume spatial shape overflows usize")?;
        let len = n
            .checked_mul(C)
            .context("color volume channel product overflows usize")?;
        for (k, buf) in channels.iter().enumerate() {
            if buf.len() != n {
                bail!(
                    "from_component_buffers: channel {k} has length {}, expected {n}",
                    buf.len()
                );
            }
        }
        let mut interleaved = vec![T::default(); len];
        for (comp, buf) in channels.iter().enumerate() {
            for (i, v) in buf.iter().enumerate() {
                interleaved[i * C + comp] = *v;
            }
        }
        let tensor = Tensor::<T, B>::from_slice_on([d, r, c, C], &interleaved, backend)?;
        Self::try_new(tensor, origin, spacing, direction)
    }
}

#[cfg(test)]
mod tests {
    #![expect(clippy::unwrap_used, reason = "ratchet RITK-UNWRAP-1")]
    use super::*;
    use coeus_core::SequentialBackend;

    type B = SequentialBackend;

    fn tensor(shape: [usize; 4]) -> Tensor<f32, B> {
        let n = shape.iter().product();
        let data = vec![0.0_f32; n];
        Tensor::<f32, B>::from_slice_on(shape, &data, &B::default()).unwrap()
    }

    #[test]
    fn color_volume_preserves_spatial_metadata_and_shape() {
        let origin = Point::new([1.0, 2.0, 3.0]);
        let spacing = Spacing::new([4.0, 5.0, 6.0]);
        let direction = Direction::identity();

        let volume = RgbVolume::<f32, B>::try_new(tensor([2, 3, 4, 3]), origin, spacing, direction)
            .expect("RGB channel count must be valid");

        assert_eq!(volume.shape(), [2, 3, 4, 3]);
        assert_eq!(volume.spatial_shape(), [2, 3, 4]);
        assert_eq!(volume.channels(), 3);
        assert_eq!(volume.origin(), &origin);
        assert_eq!(volume.spacing(), &spacing);
        assert_eq!(volume.direction(), &direction);
    }

    #[test]
    fn color_volume_rejects_wrong_channel_axis() {
        let err = RgbVolume::<f32, B>::try_new(
            tensor([1, 2, 3, 1]),
            Point::origin(),
            Spacing::uniform(1.0),
            Direction::identity(),
        )
        .unwrap_err();

        assert!(
            err.to_string().contains("channel axis"),
            "expected channel-axis error, got {err:#}"
        );
    }

    #[test]
    fn component_buffers_roundtrip_is_identity() {
        let interleaved: Vec<f32> = vec![
            10.0, 100.0, 200.0, 11.0, 101.0, 201.0, 12.0, 102.0, 202.0, 13.0, 103.0, 203.0,
        ];
        let backend = B::default();
        let vol = RgbVolume::<f32, B>::try_new(
            Tensor::<f32, B>::from_slice_on([1, 2, 2, 3], &interleaved, &backend).unwrap(),
            Point::new([1.0, 2.0, 3.0]),
            Spacing::new([4.0, 5.0, 6.0]),
            Direction::identity(),
        )
        .unwrap();

        let comps = vol.into_component_buffers().unwrap();
        assert_eq!(comps.len(), 3);
        assert_eq!(comps[0], vec![10.0, 11.0, 12.0, 13.0]);
        assert_eq!(comps[1], vec![100.0, 101.0, 102.0, 103.0]);
        assert_eq!(comps[2], vec![200.0, 201.0, 202.0, 203.0]);

        let rebuilt = RgbVolume::<f32, B>::from_component_buffers(
            &comps,
            [1, 2, 2],
            *vol.origin(),
            *vol.spacing(),
            *vol.direction(),
            &backend,
        )
        .unwrap();
        assert_eq!(
            rebuilt.data_cow_on(&B::default()).unwrap().into_owned(),
            interleaved
        );
        assert_eq!(rebuilt.origin(), vol.origin());
        assert_eq!(rebuilt.spacing(), vol.spacing());
    }

    #[test]
    fn from_component_buffers_rejects_wrong_count_and_length() {
        let backend = B::default();
        let two = vec![vec![0.0_f32; 4], vec![0.0; 4]];
        assert!(RgbVolume::<f32, B>::from_component_buffers(
            &two,
            [1, 2, 2],
            Point::origin(),
            Spacing::uniform(1.0),
            Direction::identity(),
            &backend,
        )
        .is_err());
        let bad_len = vec![vec![0.0_f32; 3], vec![0.0; 4], vec![0.0; 4]];
        assert!(RgbVolume::<f32, B>::from_component_buffers(
            &bad_len,
            [1, 2, 2],
            Point::origin(),
            Spacing::uniform(1.0),
            Direction::identity(),
            &backend,
        )
        .is_err());
    }
}

#[cfg(test)]
mod grid_tests {
    use super::*;
    use coeus_core::{MoiraiBackend, SequentialBackend};
    use ritk_spatial::{SliceSeries, SliceTransform};

    #[test]
    fn beam_grid_rejects_overflow_before_interleaving() {
        for shape in [[usize::MAX, 2, 1], [usize::MAX, 1, 1]] {
            let result = RgbVolume::<f32, SequentialBackend>::from_component_buffers(
                &[vec![], vec![], vec![]],
                shape,
                Point::origin(),
                Spacing::uniform(1.0),
                Direction::identity(),
                &SequentialBackend,
            );
            assert!(result
                .expect_err("shape overflow")
                .to_string()
                .contains("overflows"));
        }
    }

    #[test]
    fn beam_grid_cross_backend_and_channel_validation() -> Result<()> {
        let src = crate::test_support::phased_array_image();
        let n = 8 * 5 * 9;
        let scalar = Image::from_flat_like_on(vec![1u8; n], &src, &MoiraiBackend)?;
        let back = Image::new_like(src.data().clone(), &scalar)?;
        assert_eq!(back.coordinate_map(), src.coordinate_map());
        type V = ColorVolume<f32, MoiraiBackend, 2>;
        let vol = V::from_flat_like_on(vec![1.0; 2 * n], &src, &MoiraiBackend)?;
        let i = ContinuousIndex::<3, TensorOrder>::new([3.0, 2.0, 4.0]);
        let p = vol.continuous_index_to_physical_point(&i);
        assert_eq!(p, src.continuous_index_to_physical_point(&i));
        assert!((p[0] - 0.0103).abs() < 1e-12);
        let component = vol.scalar_like_on(vec![2.0f32; n], &SequentialBackend)?;
        assert_eq!(component.coordinate_map(), src.coordinate_map());
        let (tensor, _, _, _, map) = vol.into_parts_with_map();
        assert_eq!(&map, src.coordinate_map());
        assert!(V::new_like(tensor, &src).is_ok());
        let swapped = Tensor::from_slice_on([5, 8, 9, 2], &vec![1.0; 2 * n], &MoiraiBackend)?;
        assert!(V::new_like(swapped, &src).is_err());
        assert!(V::from_flat_like_on(vec![0.0; n], &src, &MoiraiBackend).is_err());
        Ok(())
    }

    #[test]
    fn beam_grid_slice_series_keeps_world_points() -> Result<()> {
        let slices =
            [3.0, 5.5].map(|z| SliceTransform::new(Direction::identity(), [-12.5, 6.0, z]));
        let map =
            CoordinateMap::SliceSeries(SliceSeries::try_new(slices.to_vec()).expect("valid sweep"));
        let src = Image::from_flat_on(
            vec![1.0f32; 12],
            [2, 2, 3],
            Point::origin(),
            Spacing::uniform(1.0),
            Direction::identity(),
            &SequentialBackend,
        )?
        .with_coordinate_map(map)?;
        let rgb = RgbVolume::from_component_buffers_like_on(
            &[vec![1.0f32; 12], vec![2.0; 12], vec![3.0; 12]],
            &src,
            &SequentialBackend,
        )?;
        let p = ContinuousIndex::<3, TensorOrder>::new([1.0, 0.0, 0.0]);
        assert_eq!(
            rgb.continuous_index_to_physical_point(&p),
            Point::new([5.5, 6.0, -12.5])
        );
        assert_eq!(&rgb.data().as_slice()[..3], &[1.0, 2.0, 3.0]);
        Ok(())
    }
}
