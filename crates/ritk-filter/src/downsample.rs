use ritk_core::image::Image;
use ritk_image::tensor::Backend;
use ritk_image::tensor::Tensor;
use ritk_spatial::{InvalidSpacing, Spacing};

/// Adjacent samples or bin centres are k input intervals apart, giving step k·s.
/// Callers supply positive strides. A stride is an integer index in
/// storage and must enter the binary64 coordinate domain for multiplication.
/// As in the original mapping, strides beyond the exact integer range round
/// to the nearest representable factor. Reject overflow before sampling.
pub(super) fn decimated_spacing<const D: usize>(
    mut spacing: Spacing<D>,
    factors: [usize; D],
) -> Result<Spacing<D>, InvalidSpacing> {
    for (axis, factor) in factors.into_iter().enumerate() {
        spacing.try_set(axis, spacing[axis] * factor as f64)?;
    }
    Ok(spacing)
}

/// Downsample filter.
///
/// Reduces the image size by integer factors by keeping every Nth pixel.
/// Updates spacing to reflect the new resolution.
pub struct DownsampleFilter<B: Backend> {
    factors: Vec<usize>,
    _b: std::marker::PhantomData<fn() -> B>,
}

impl<B: Backend> DownsampleFilter<B> {
    /// Create a new downsample filter.
    ///
    /// # Arguments
    /// * `factors` - Downsampling factor for each dimension (must be >= 1).
    pub fn new(factors: Vec<usize>) -> Self {
        Self {
            factors,
            _b: std::marker::PhantomData,
        }
    }

    /// Apply the filter to an image.
    ///
    /// # Panics
    ///
    /// Panics when the image carries a non-Cartesian coordinate map. Decimation
    /// rescales `spacing`, which has no correct analogue in beam space: the
    /// centred-fan convention only survives beam decimation when the factor
    /// divides `lateral_count - 1`, so silently rescaling the geometry would
    /// mis-place every beam. Resampling a beam-space image is a scan-conversion
    /// operation, not a decimation one. Also panics if multiplying by the
    /// stride would produce non-finite spacing.
    pub fn apply<const D: usize>(&self, image: &Image<f32, B, D>) -> Image<f32, B, D> {
        let (data, origin, spacing, direction, map) = image.clone().into_parts();
        assert!(
            map.is_cartesian(),
            "DownsampleFilter requires a Cartesian image; got {map:?}"
        );
        let dims: [usize; D] = data
            .shape()
            .try_into()
            .expect("DownsampleFilter preserves the const-generic image rank");
        let factors: [usize; D] = std::array::from_fn(|axis| {
            self.factors
                .get(axis)
                .copied()
                .unwrap_or(self.factors[0])
                .max(1)
        });
        let spacing =
            decimated_spacing(spacing, factors).expect("DownsampleFilter spacing overflow");
        let output_dims: [usize; D] =
            std::array::from_fn(|axis| dims[axis].div_ceil(factors[axis]));

        let source = data
            .to_vec()
            .expect("filter requires host-accessible tensors");
        let mut source_strides = [1usize; D];
        let mut output_strides = [1usize; D];
        for axis in (0..D.saturating_sub(1)).rev() {
            source_strides[axis] = source_strides[axis + 1] * dims[axis + 1];
            output_strides[axis] = output_strides[axis + 1] * output_dims[axis + 1];
        }
        let output = (0..output_dims.iter().product())
            .map(|linear| {
                let source_index = (0..D)
                    .map(|axis| {
                        let coordinate = (linear / output_strides[axis]) % output_dims[axis];
                        coordinate * factors[axis] * source_strides[axis]
                    })
                    .sum::<usize>();
                source[source_index]
            })
            .collect::<Vec<_>>();

        Image::new(
            Tensor::<f32, B>::from_slice(output_dims, &output)
                .expect("filter requires host-accessible tensors"),
            origin,
            spacing,
            direction,
        )
        .expect("downsampling constructs a tensor with the source image rank")
    }
}

#[cfg(test)]
#[path = "tests_downsample.rs"]
mod tests;
