//! NIfTI single-file header encoding through the one generic [`Layout`]
//! encoder for both versions. Output is always little-endian.

use super::convert::checked_f64_to_f32;
use super::layout::{put, Layout, Nifti1, Nifti2};
use super::raw::write_field;
use super::types::{HeaderVersion, NiftiHeader};
use crate::metadata::{encode_extensions, extension_region_len, NiftiExtension};
use anyhow::{bail, Context, Result};

impl NiftiHeader {
    /// The fixed header alone (348 or 540 bytes).
    ///
    /// # Panics
    ///
    /// When a field does not fit the version.
    #[cfg(test)]
    pub(crate) fn encode(&self) -> Vec<u8> {
        self.encode_fixed()
            .expect("invariant: header fields are validated before encoding")
    }

    /// Everything before the first sample: the fixed header, the extender
    /// flag, each extension padded to 16 bytes, and zero fill to `vox_offset`.
    pub(crate) fn encode_prefix(&self) -> Result<Vec<u8>> {
        let mut out = self.encode_fixed()?;
        let required = out
            .len()
            .checked_add(extension_region_len(&self.extensions)?)
            .context("NIfTI header and extensions overflow usize")?;
        if self.vox_offset < required {
            bail!(
                "NIfTI vox_offset {} is before the end of the header extensions at {required}",
                self.vox_offset
            );
        }
        out.try_reserve_exact(self.vox_offset - out.len())?;
        encode_extensions(&mut out, &self.extensions)?;
        out.resize(self.vox_offset, 0);
        Ok(out)
    }

    /// Replaces the extensions and moves `vox_offset` to directly after them,
    /// as `nifti1_io.c` and NiBabel do when writing a single file.
    pub(crate) fn set_extensions(&mut self, extensions: Vec<NiftiExtension>) -> Result<()> {
        self.vox_offset = self
            .version
            .header_len()
            .checked_add(extension_region_len(&extensions)?)
            .context("NIfTI header and extensions overflow usize")?;
        self.extensions = extensions;
        Ok(())
    }

    /// The fixed header alone, after checking every field fits the version.
    pub(crate) fn encode_fixed(&self) -> Result<Vec<u8>> {
        self.check_geometry()?;
        match self.version {
            HeaderVersion::One => encode_layout::<Nifti1>(self),
            HeaderVersion::Two => encode_layout::<Nifti2>(self),
        }
    }

    /// Geometry and scaling must be finite, and NIfTI-1's `float` narrowing
    /// must neither collapse a positive voxel size nor a nonzero slope to zero.
    fn check_geometry(&self) -> Result<()> {
        let version = self.version.number();
        let quaternion = [
            self.quatern_b,
            self.quatern_c,
            self.quatern_d,
            self.quatern_x,
            self.quatern_y,
            self.quatern_z,
        ];
        let fields = self.pixdim[..4]
            .iter()
            .map(|&value| ("pixdim", value))
            .chain(quaternion.map(|value| ("qform", value)))
            .chain([("scl_slope", self.scl_slope), ("scl_inter", self.scl_inter)])
            .chain(
                [self.srow_x, self.srow_y, self.srow_z]
                    .into_iter()
                    .flatten()
                    .map(|value| ("srow", value)),
            );
        for (field, value) in fields {
            if !value.is_finite() {
                bail!("NIfTI-{version} {field} must be finite, got {value}");
            }
        }
        if self.version == HeaderVersion::One {
            for (index, &value) in self.pixdim.iter().enumerate().take(4).skip(1) {
                if value > 0.0 && checked_f64_to_f32(value, "pixdim")? <= 0.0 {
                    bail!("NIfTI-1 pixdim[{index}] is not positive after f32 encoding");
                }
            }
            if self.scl_slope != 0.0 && checked_f64_to_f32(self.scl_slope, "scl_slope")? == 0.0 {
                bail!("NIfTI-1 scl_slope underflows to zero and disables scaling");
            }
        }
        Ok(())
    }
}

fn encode_layout<L: Layout>(header: &NiftiHeader) -> Result<Vec<u8>> {
    let mut out = vec![0_u8; L::LEN];
    let sizeof_hdr = i32::try_from(L::LEN).context("NIfTI sizeof_hdr fits int32")?;
    write_field::<i32>(&mut out, 0, sizeof_hdr);
    L::write_magic(&mut out);
    L::write_reserved(&mut out, &header.reserved);

    let annotations = &header.annotations;
    let float = |out: &mut [u8], offset: usize, value: f64, field: &'static str| {
        put::<L::Float, f64>(out, offset, value, field)
    };
    let floats = |out: &mut [u8], offset: usize, values: &[f64], field: &'static str| {
        values.iter().enumerate().try_for_each(|(index, &value)| {
            float(out, offset + index * L::FLOAT_WIDTH, value, field)
        })
    };

    for (index, &value) in header.dim.iter().enumerate() {
        let value = i64::try_from(value).context("NIfTI dim exceeds i64")?;
        put::<L::Int, i64>(&mut out, L::DIM + index * L::INT_WIDTH, value, "dim")?;
    }
    write_field::<i16>(&mut out, L::DATATYPE, header.datatype.code());
    write_field::<i16>(&mut out, L::BITPIX, header.datatype.bitpix());
    out[L::DIM_INFO] = annotations.dim_info.0;
    let intent = &annotations.intent;
    floats(&mut out, L::INTENT_P1, &intent.parameters, "intent_p")?;
    put::<L::Code, i32>(&mut out, L::INTENT_CODE, intent.code, "intent_code")?;
    out[L::INTENT_NAME..L::INTENT_NAME + 16].copy_from_slice(intent.name.as_bytes());
    floats(&mut out, L::PIXDIM, &header.pixdim, "pixdim")?;
    L::write_vox_offset(&mut out, header.vox_offset)?;
    float(&mut out, L::SCL_SLOPE, header.scl_slope, "scl_slope")?;
    float(&mut out, L::SCL_INTER, header.scl_inter, "scl_inter")?;
    let timing = &annotations.slice_timing;
    put::<L::Int, i64>(&mut out, L::SLICE_START, timing.start, "slice_start")?;
    put::<L::Int, i64>(&mut out, L::SLICE_END, timing.end, "slice_end")?;
    put::<L::Small, i32>(&mut out, L::SLICE_CODE, timing.code, "slice_code")?;
    float(
        &mut out,
        L::SLICE_DURATION,
        timing.duration,
        "slice_duration",
    )?;
    put::<L::Small, i32>(&mut out, L::XYZT_UNITS, header.xyzt_units, "xyzt_units")?;
    float(&mut out, L::CAL_MAX, annotations.cal_max, "cal_max")?;
    float(&mut out, L::CAL_MIN, annotations.cal_min, "cal_min")?;
    float(&mut out, L::TOFFSET, annotations.toffset, "toffset")?;
    out[L::DESCRIP..L::DESCRIP + 80].copy_from_slice(annotations.descrip.as_bytes());
    out[L::AUX_FILE..L::AUX_FILE + 24].copy_from_slice(annotations.aux_file.as_bytes());
    put::<L::Code, i32>(&mut out, L::QFORM_CODE, header.qform_code, "qform_code")?;
    put::<L::Code, i32>(&mut out, L::SFORM_CODE, header.sform_code, "sform_code")?;
    let quaternion = [
        header.quatern_b,
        header.quatern_c,
        header.quatern_d,
        header.quatern_x,
        header.quatern_y,
        header.quatern_z,
    ];
    floats(&mut out, L::QUATERN_B, &quaternion, "qform")?;
    let srows = [header.srow_x, header.srow_y, header.srow_z];
    floats(&mut out, L::SROW_X, srows.as_flattened(), "srow")?;
    Ok(out)
}
