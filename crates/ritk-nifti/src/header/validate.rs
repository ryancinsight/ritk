//! Field-validation predicates for NIfTI header parsing and construction.
//!
//! Each predicate names the violated invariant and the offending value in its
//! error, per the project error-handling discipline.

use super::{HeaderAxis, HeaderDims, HeaderVersion, NiftiDatatype};
use anyhow::{anyhow, bail, Context, Result};

pub(super) fn checked_lane<const N: usize>(raw: &[u8]) -> Result<[u8; N]> {
    raw.try_into().map_err(|_| {
        anyhow!(
            "NIfTI voxel lane width mismatch: expected {N}, got {}",
            raw.len()
        )
    })
}

pub(crate) fn qfac_from_pixdim(value: f64) -> Result<f64> {
    if !value.is_finite() {
        bail!("NIfTI pixdim[0] qfac must be finite, got {value}");
    }

    if value == 0.0 || value == 1.0 {
        Ok(1.0)
    } else if value == -1.0 {
        Ok(-1.0)
    } else {
        bail!("NIfTI pixdim[0] qfac must be -1, 0, or 1, got {value}");
    }
}

pub(crate) fn checked_spatial_pixdim(pixdim: [f64; 8]) -> Result<[f64; 3]> {
    let spatial = [pixdim[1], pixdim[2], pixdim[3]];
    for (offset, value) in spatial.iter().enumerate() {
        let index = offset + 1;
        if !value.is_finite() || *value <= 0.0 {
            bail!("NIfTI pixdim[{index}] must be positive and finite, got {value}");
        }
    }

    Ok(spatial)
}

/// Lenient `qfac` matching `nifti1_io.c`: rejects non-finite values, maps
/// negative values to `-1.0`, and maps zero or positive values to `1.0`.
pub(crate) fn lenient_qfac_from_pixdim(value: f64) -> Result<f64> {
    if !value.is_finite() {
        bail!("NIfTI pixdim[0] qfac must be finite, got {value}");
    }
    Ok(if value < 0.0 { -1.0 } else { 1.0 })
}

/// Lenient spatial voxel sizes matching `nifti1_io.c`: rejects non-finite
/// values and substitutes `1.0` for non-positive `pixdim[1..=3]`.
pub(crate) fn lenient_spatial_pixdim(pixdim: [f64; 8]) -> Result<[f64; 3]> {
    let mut spatial = [pixdim[1], pixdim[2], pixdim[3]];
    for (offset, value) in spatial.iter_mut().enumerate() {
        let index = offset + 1;
        if !value.is_finite() {
            bail!("NIfTI pixdim[{index}] must be finite, got {value}");
        }
        if *value <= 0.0 {
            *value = 1.0;
        }
    }
    Ok(spatial)
}

pub(super) fn qform_quaternion_scalar(b: f64, c: f64, d: f64) -> Result<f64> {
    for (name, value) in [("b", b), ("c", c), ("d", d)] {
        if !value.is_finite() {
            bail!("NIfTI qform quaternion {name} must be finite, got {value}");
        }
    }

    let squared_vector_norm = b.mul_add(b, c.mul_add(c, d * d));
    if squared_vector_norm > 1.0 + 1.0e-5 {
        bail!("NIfTI qform quaternion vector norm squared must be <= 1, got {squared_vector_norm}");
    }

    Ok((1.0 - squared_vector_norm).max(0.0).sqrt())
}

/// NIfTI rank of a volume with no acquisition axis.
pub(super) const RANK_VOLUME: usize = 3;

/// NIfTI rank of a series carrying one acquisition axis in `dim[4]`.
pub(crate) const RANK_SERIES: usize = 4;

/// Build the `dim` array for `volumes` values on a shared spatial grid.
///
/// [`HeaderAxis::Volume`] is rank 3. [`HeaderAxis::Acquisition`] is rank 4 even
/// when it contains one value, preserving the distinction between a volume and
/// a singleton acquisition axis.
pub(super) fn dims_for_version(
    version: HeaderVersion,
    dims: HeaderDims,
    volumes: usize,
    axis: HeaderAxis,
) -> Result<[usize; 8]> {
    if volumes == 0 {
        bail!("NIfTI series requires at least one volume");
    }
    if axis == HeaderAxis::Volume && volumes != 1 {
        bail!("NIfTI volume dimension requires exactly one volume, got {volumes}");
    }

    if matches!(version, HeaderVersion::One) {
        i16::try_from(dims.nx).context("NIfTI-1 nx exceeds i16 header capacity")?;
        i16::try_from(dims.ny).context("NIfTI-1 ny exceeds i16 header capacity")?;
        i16::try_from(dims.nz).context("NIfTI-1 nz exceeds i16 header capacity")?;
        i16::try_from(volumes).context("NIfTI-1 volume count exceeds i16 header capacity")?;
    } else {
        i64::try_from(dims.nx).context("NIfTI-2 nx exceeds i64 header capacity")?;
        i64::try_from(dims.ny).context("NIfTI-2 ny exceeds i64 header capacity")?;
        i64::try_from(dims.nz).context("NIfTI-2 nz exceeds i64 header capacity")?;
        i64::try_from(volumes).context("NIfTI-2 volume count exceeds i64 header capacity")?;
    }

    let rank = match axis {
        HeaderAxis::Volume => RANK_VOLUME,
        HeaderAxis::Acquisition => RANK_SERIES,
    };
    Ok([rank, dims.nx, dims.ny, dims.nz, volumes, 1, 1, 1])
}

/// Largest NIfTI rank: `dim[0]` counts at most seven axes (`nifti1.h`).
pub(crate) const MAX_RANK: usize = 7;

/// Extent of each voxel axis `dim[1..=7]`.
///
/// `nifti1.h` defines `dim[i]` only for `i <= dim[0]`; axes past the rank have
/// extent one whatever the field holds, as in `nifti1_io.c`.
pub(crate) fn extents(dim: [usize; 8]) -> [usize; MAX_RANK] {
    std::array::from_fn(|index| if index < dim[0] { dim[index + 1] } else { 1 })
}

/// Volumes on the spatial grid: the product of the non-spatial extents
/// `dim[4..=7]`, one for a rank of three or less.
///
/// Saturates instead of overflowing; parsed and constructed headers have a
/// voxel count that fits `usize`, checked by [`validate_dims`].
pub(super) fn volume_count(dim: [usize; 8]) -> usize {
    extents(dim)[RANK_SERIES - 1..]
        .iter()
        .fold(1_usize, |count, &extent| count.saturating_mul(extent))
}

/// Validate a parsed `dim` array and convert it to the model.
///
/// Accepts every rank the standard allows, `1..=7`, with a positive extent on
/// each declared axis (`nifti_hdr_looks_good` in `nifti1_io.c`). A field past
/// the rank is unused; a negative one there is read as one, the extent it has.
/// The total voxel count must fit `usize`.
pub(super) fn validate_dims(version: HeaderVersion, raw: [i64; 8]) -> Result<[usize; 8]> {
    let rank = usize::try_from(raw[0])
        .ok()
        .filter(|rank| (1..=MAX_RANK).contains(rank))
        .ok_or_else(|| {
            anyhow!(
                "NIfTI-{} rank dim[0]={} is outside 1..={MAX_RANK}",
                version.number(),
                raw[0]
            )
        })?;
    let mut dim = [0_usize; 8];
    dim[0] = rank;
    for (axis, slot) in dim.iter_mut().enumerate().skip(1) {
        let value = raw[axis];
        *slot = if axis <= rank {
            usize::try_from(value)
                .ok()
                .filter(|&extent| extent > 0)
                .ok_or_else(|| anyhow!("NIfTI dim[{axis}] must be positive, got {value}"))?
        } else {
            usize::try_from(value).unwrap_or(1)
        };
    }
    extents(dim)
        .iter()
        .try_fold(1_usize, |count, &extent| count.checked_mul(extent))
        .ok_or_else(|| anyhow!("NIfTI voxel count overflows usize: dim={dim:?}"))?;
    Ok(dim)
}

pub(super) fn validate_bitpix(datatype: NiftiDatatype, bitpix: i16) -> Result<()> {
    if bitpix != datatype.bitpix() {
        bail!(
            "NIfTI bitpix {bitpix} does not match datatype {}",
            datatype.code()
        );
    }
    Ok(())
}

pub(super) fn validate_vox_offset(version: HeaderVersion, vox_offset: f64) -> Result<usize> {
    let minimum = version.single_file_vox_offset();
    if !vox_offset.is_finite() || vox_offset < minimum as f64 {
        bail!("NIfTI vox_offset must be at least {minimum}, got {vox_offset}");
    }
    if vox_offset.fract() != 0.0 {
        bail!("NIfTI vox_offset must be an integer byte offset, got {vox_offset}");
    }

    usize::try_from(vox_offset as u128)
        .map_err(|_| anyhow!("NIfTI vox_offset does not fit usize, got {vox_offset}"))
}

pub(super) fn validate_i64_vox_offset(version: HeaderVersion, vox_offset: i64) -> Result<usize> {
    let minimum = version.single_file_vox_offset();
    let value = usize::try_from(vox_offset)
        .map_err(|_| anyhow!("NIfTI vox_offset must be non-negative, got {vox_offset}"))?;
    if value < minimum {
        bail!("NIfTI vox_offset must be at least {minimum}, got {vox_offset}");
    }
    Ok(value)
}

#[cfg(test)]
mod tests {
    use super::{checked_spatial_pixdim, qfac_from_pixdim, qform_quaternion_scalar};

    #[test]
    fn checked_spatial_pixdim_rejects_zero() {
        let err = checked_spatial_pixdim([1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0])
            .expect_err("zero NIfTI spacing must be rejected");

        assert!(
            err.to_string().contains("pixdim[2]"),
            "error must name offending pixdim index: {err}"
        );
    }

    #[test]
    fn qfac_accepts_standard_values() {
        assert_eq!(qfac_from_pixdim(0.0).expect("0 qfac maps to +1"), 1.0);
        assert_eq!(qfac_from_pixdim(1.0).expect("+1 qfac is valid"), 1.0);
        assert_eq!(qfac_from_pixdim(-1.0).expect("-1 qfac is valid"), -1.0);
    }

    #[test]
    fn qfac_rejects_non_standard_value() {
        let err = qfac_from_pixdim(2.0).expect_err("non-standard qfac must be rejected");

        assert!(
            err.to_string().contains("qfac"),
            "error must name qfac invariant: {err}"
        );
    }

    #[test]
    fn qform_quaternion_rejects_impossible_norm() {
        let err = qform_quaternion_scalar(1.0, 1.0, 0.0)
            .expect_err("impossible qform quaternion must be rejected");

        assert!(
            err.to_string().contains("norm squared"),
            "error must name quaternion norm invariant: {err}"
        );
    }
}
