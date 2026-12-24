//! Rectify classic and Enhanced CT planes in patient space before any depth interpolation.

use super::super::geometry::{same_orientation, same_pixel_spacing};
use super::{
    allocate_decoded_buffer, dot, DicomReadBudget, DicomReadMetadata, Result, StoredPaddingMask,
};
use anyhow::Context;

/// Offsets are in output rows and columns. Each acquired origin is projected
/// independently, so table travel need not be uniform or follow instance order.
pub(in crate::format::dicom) struct Rectification {
    pub size: [usize; 2],
    pub origin: [f64; 3],
    offsets: Vec<[f64; 2]>,
}

#[derive(Clone, Copy)]
pub(in crate::format::dicom) struct Plane {
    pub position: [f64; 3],
    pub orientation: [f64; 6],
    pub spacing: [f64; 2],
}

impl Rectification {
    pub fn plan(meta: &DicomReadMetadata) -> Option<Self> {
        let slices = &meta.slices;
        if slices.len() < 2 || meta.modality.as_deref() != Some("CT") {
            return None;
        }
        Self::from_planes(
            [meta.dimensions[0], meta.dimensions[1]],
            slices.iter().map(|s| {
                Some(Plane {
                    position: s.image_position_mm()?,
                    orientation: s.image_orientation_patient?,
                    spacing: s.pixel_spacing_mm()?,
                })
            }),
        )
    }

    pub fn from_planes(
        mut size: [usize; 2],
        planes: impl Iterator<Item = Option<Plane>> + Clone,
    ) -> Option<Self> {
        let Plane {
            position: mut origin,
            orientation: iop,
            spacing: pitch,
        } = planes.clone().next()??;
        let [a, b, c, d, e, f] = iop;
        let axes = [[d, e, f], [a, b, c]];
        if axes.iter().any(|&v| (dot(v, v) - 1.).abs() > 1e-4)
            || dot(axes[0], axes[1]).abs() > 1e-4
            || !pitch.iter().all(|&v| v.is_finite() && v > 0.)
        {
            return None;
        }
        let mut low = [0_f64; 2];
        let mut high = low;
        let offset = |p: [f64; 3]| {
            let delta = std::array::from_fn(|i| p[i] - origin[i]);
            std::array::from_fn::<_, 2, _>(|i| {
                let x = dot(delta, axes[i]) / pitch[i];
                // Suppress subpixel DS rounding noise at integer shifts.
                if (x - x.round()).abs() < 1e-4 {
                    x.round()
                } else {
                    x
                }
            })
        };
        for plane in planes.clone() {
            let s = plane?;
            // The first slice's basis and pitch are the consensus, as for the
            // volume direction and spacing. Accept the DS rounding the scan
            // accepts (#1569): an exact comparison silently dropped the plan
            // for `0.939693` against `0.9396926`, re-opening #1186.
            if !same_orientation(s.orientation, iop) || !same_pixel_spacing(s.spacing, pitch) {
                return None;
            }
            let shift = offset(s.position);
            for i in 0..2 {
                if !shift[i].is_finite() {
                    return None;
                }
                low[i] = low[i].min(shift[i]);
                high[i] = high[i].max(shift[i]);
            }
        }
        if (0..2).all(|i| high[i] - low[i] < 0.01) {
            return None;
        }
        for i in 0..2 {
            low[i] = low[i].floor();
            size[i] = size[i].checked_add((high[i].ceil() - low[i]) as usize)?;
        }
        let offsets = planes
            .map(|s| {
                let v = offset(s?.position);
                Some([v[0] - low[0], v[1] - low[1]])
            })
            .collect::<Option<Vec<_>>>()?;
        for (j, x) in origin.iter_mut().enumerate() {
            *x += low[0] * pitch[0] * axes[0][j] + low[1] * pitch[1] * axes[1][j];
        }
        Some(Self {
            size,
            origin,
            offsets,
        })
    }

    /// Resample every plane onto the rectified grid. Voxels outside every
    /// plane are marked in the returned mask and take `fill`; voxels whose
    /// bilinear footprint touches stored padding are marked and copy one
    /// padded source sample.
    pub fn apply(
        &self,
        src: &[f32],
        mask: &StoredPaddingMask,
        [rows, cols]: [usize; 2],
        fill: f32,
        budget: &DicomReadBudget,
    ) -> Result<(Vec<f32>, StoredPaddingMask)> {
        let [height, width] = self.size;
        let count = height
            .checked_mul(width)
            .and_then(|n| n.checked_mul(self.offsets.len()))
            .context("CT rectification size overflow")?;
        let mut out = allocate_decoded_buffer(count, budget, "rectified CT")?;
        let mut padding = StoredPaddingMask::new(count);
        for (z, &[dy, dx]) in self.offsets.iter().enumerate() {
            for y in 0..height {
                let sy = y as f64 - dy;
                let y0 = sy as usize;
                let fy = sy.max(0.).min((rows - 1) as f64).fract() as f32;
                // Scanner tilt about the column axis needs one linear
                // blend per row. Avoid per-pixel projection and mask lookups.
                if width == cols
                    && dx == 0.
                    && mask.is_empty()
                    && sy >= -0.5
                    && sy < rows as f64 - 0.5
                {
                    let start = (z * height + y) * width;
                    let row = &mut out[start..start + width];
                    let top = (z * rows + y0) * cols;
                    let first = &src[top..top + cols];
                    if fy == 0. {
                        row.copy_from_slice(first);
                    } else {
                        let second = &src[top + cols..top + 2 * cols];
                        for ((d, &a), &b) in row.iter_mut().zip(first).zip(second) {
                            *d = a + (b - a) * fy;
                        }
                    }
                    continue;
                }
                for x in 0..width {
                    let dest = (z * height + y) * width + x;
                    let sx = x as f64 - dx;
                    if sy < -0.5 || sy >= rows as f64 - 0.5 || sx < -0.5 || sx >= cols as f64 - 0.5
                    {
                        padding.try_mark(dest)?;
                        out[dest] = fill;
                        continue;
                    }
                    let fx = sx.max(0.).min((cols - 1) as f64).fract() as f32;
                    let a = (z * rows + y0) * cols + sx as usize;
                    let b = a + usize::from(fx > 0.);
                    let stride = if fy > 0. { cols } else { 0 };
                    if !mask.is_empty()
                        && let Some(&i) = [a, b, a + stride, b + stride]
                            .iter()
                            .find(|&&i| mask.is_padding(i) == Some(true))
                    {
                        // Keep a real padding sample rather than blend it
                        // with tissue, as z-resampling does.
                        padding.try_mark(dest)?;
                        out[dest] = src[i];
                        continue;
                    }
                    let blend = |k: usize| src[a + k] + (src[b + k] - src[a + k]) * fx;
                    let top = blend(0);
                    out[dest] = top + (blend(stride) - top) * fy;
                }
            }
        }
        Ok((out, padding))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bilinear_translation_tracks_patient_origin_and_excludes_padding() -> Result<()> {
        let planes = [[1., 2., 0.], [0., 2.5, 3.]].map(|position| {
            Some(Plane {
                position,
                spacing: [1., 2.],
                orientation: [1., 0., 0., 0., 1., 0.],
            })
        });
        let plan = Rectification::from_planes([2, 2], planes.into_iter())
            .expect("half pixel translations");
        assert_eq!(plan.origin, [-1., 2., 0.]);
        assert_eq!(plan.size, [3, 3]);
        let pixels = [0., 0., 0., 0., 10., 20., 30., 40.];
        let mut mask = StoredPaddingMask::new(8);
        let (out, valid) = plan.apply(&pixels, &mask, [2, 2], -1000., &DicomReadBudget::DEFAULT)?;
        assert_eq!(out[13], 25.);
        assert_eq!(out[0], -1000.);
        assert_eq!(valid.is_padding(13), Some(false));
        assert_eq!(valid.is_padding(0), Some(true));
        mask.try_mark(7)?;
        let (out, excluded) = plan.apply(&pixels, &mask, [2, 2], 7., &DicomReadBudget::DEFAULT)?;
        assert_eq!(excluded.is_padding(13), Some(true));
        // The padded source sample 7 (40) is copied, not the fill.
        assert_eq!([out[0], out[13]], [7., 40.]);
        Ok(())
    }

    /// 100 planes of a 20° gantry tilt about the row axis with Δz = 2.5 mm:
    /// the table moves along +z while the column axis is tilted, so slice k
    /// sits k·Δz·sin θ along the column axis from slice 0 (#1186). `encode`
    /// gives slice k's IOP column components and PixelSpacing as DS strings.
    fn tilted_stack(encode: impl Fn(usize) -> ([&'static str; 2], &'static str)) -> Vec<Plane> {
        (0..100)
            .map(|k| {
                let ([cy, cz], ps) = encode(k);
                let [cy, cz, ps] = [cy, cz, ps].map(|v| v.parse::<f64>().expect("DS value"));
                Plane {
                    position: [0., 0., 2.5 * k as f64],
                    orientation: [1., 0., 0., 0., cy, cz],
                    spacing: [ps, ps],
                }
            })
            .collect()
    }

    /// #1569: slices whose IOP and PixelSpacing differ only by DS rounding
    /// (6- vs 7-decimal cos/sin 20°, `0.48828125` vs `0.488281`) are the
    /// stack the scan accepts at `IOP_CONSISTENCY_THRESHOLD`, so they must be
    /// rectified exactly like the uniformly encoded stack, not skipped.
    #[test]
    fn ds_rounding_differences_do_not_skip_tilt_rectification() {
        let uniform = tilted_stack(|_| (["0.939693", "-0.34202"], "0.48828125"));
        let mixed = tilted_stack(|k| {
            if k % 2 == 0 {
                (["0.939693", "-0.34202"], "0.48828125")
            } else {
                (["0.9396926", "-0.3420201"], "0.488281")
            }
        });
        let plan = |planes: &[Plane]| {
            Rectification::from_planes([512, 512], planes.iter().copied().map(Some))
        };
        let reference = plan(&uniform).expect("uniform tilted stack is rectified");
        let rounded = plan(&mixed).expect("DS-rounded tilted stack is rectified");
        assert_eq!(rounded.size, reference.size);
        assert_eq!(rounded.origin, reference.origin);
        assert_eq!(rounded.offsets, reference.offsets);
        // Slice 99 moves 99·2.5·sin 20° / 0.48828125 ≈ 173.4 rows against the column axis.
        let last = reference.offsets[99][0] - reference.offsets[0][0];
        assert!(
            (last + 99. * 2.5 * 0.34202 / 0.48828125).abs() < 1e-3,
            "{last}"
        );
    }

    /// A stack the scan rejects as two orientations still gets no plan.
    #[test]
    fn orientation_change_beyond_ds_rounding_skips_rectification() {
        let rotated = tilted_stack(|k| {
            if k == 50 {
                (["0.9390", "-0.3440"], "0.48828125")
            } else {
                (["0.939693", "-0.34202"], "0.48828125")
            }
        });
        assert!(Rectification::from_planes([4, 4], rotated.into_iter().map(Some)).is_none());
        let respaced = tilted_stack(|k| {
            let ps = if k == 50 { "0.4885" } else { "0.48828125" };
            (["0.939693", "-0.34202"], ps)
        });
        assert!(Rectification::from_planes([4, 4], respaced.into_iter().map(Some)).is_none());
        let undefined = tilted_stack(|k| {
            let cy = if k == 50 { "NaN" } else { "0.939693" };
            ([cy, "-0.34202"], "0.48828125")
        });
        assert!(Rectification::from_planes([4, 4], undefined.into_iter().map(Some)).is_none());
    }
}
