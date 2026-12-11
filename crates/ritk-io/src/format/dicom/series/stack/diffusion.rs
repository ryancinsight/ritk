//! Diffusion stack keys follow PS3.6 FD representation and source byte order.
//! Explicit legacy DS attributes remain readable without guessing from bytes.

use anyhow::{bail, Context, Result};
use ritk_dicom::{dataset::VR, TransferSyntaxKind};

const DIFFUSION_MICRO: f64 = 1_000_000.0;

#[derive(Clone, Copy)]
pub(in crate::format::dicom::series) struct DiffusionAttribute<'a> {
    bytes: &'a [u8],
    vr: VR,
    big_endian: bool,
}

impl<'a> DiffusionAttribute<'a> {
    pub(in crate::format::dicom::series) fn new(
        bytes: &'a [u8],
        vr: VR,
        syntax: &TransferSyntaxKind,
    ) -> Self {
        Self {
            bytes,
            vr,
            big_endian: *syntax == TransferSyntaxKind::ExplicitVrBigEndian,
        }
    }
}

pub(super) fn diffusion_scalar(
    attribute: Option<DiffusionAttribute<'_>>,
    name: &str,
) -> Result<Option<i64>> {
    let Some(components) = diffusion_components(attribute, name)? else {
        return Ok(None);
    };
    if components.len() != 1 {
        bail!("DICOM {name} must contain one number");
    }
    Ok(Some(components[0]))
}

pub(super) fn parse_diffusion_direction(
    attribute: Option<DiffusionAttribute<'_>>,
) -> Result<Option<[i64; 3]>> {
    let Some(components) = diffusion_components(attribute, "Diffusion Gradient Orientation")?
    else {
        return Ok(None);
    };
    let [x, y, z] = components.as_slice() else {
        bail!("DICOM Diffusion Gradient Orientation must contain three numbers");
    };
    Ok(Some([*x, *y, *z]))
}

fn diffusion_components(
    attribute: Option<DiffusionAttribute<'_>>,
    name: &str,
) -> Result<Option<Vec<i64>>> {
    let Some(attribute) = attribute.filter(|attribute| !attribute.bytes.is_empty()) else {
        return Ok(None);
    };
    match attribute.vr {
        VR::DS => {
            let text = std::str::from_utf8(attribute.bytes).context("invalid DICOM decimal")?;
            let text = text.trim_end_matches([' ', '\0']);
            if text.is_empty() {
                return Ok(None);
            }
            let mut values = Vec::new();
            for component in text.split('\\') {
                let value = component
                    .trim()
                    .parse::<f64>()
                    .with_context(|| format!("invalid DICOM {name}"))?;
                values.push(scale_finite(value, name)?);
            }
            Ok(Some(values))
        }
        VR::FD => {
            if !attribute.bytes.len().is_multiple_of(8) {
                bail!("DICOM {name} has a partial FD word");
            }
            let mut values = Vec::new();
            for chunk in attribute.bytes.chunks_exact(8) {
                let mut bits = [0_u8; 8];
                bits.copy_from_slice(chunk);
                let value = if attribute.big_endian {
                    f64::from_be_bytes(bits)
                } else {
                    f64::from_le_bytes(bits)
                };
                values.push(scale_finite(value, name)?);
            }
            Ok(Some(values))
        }
        _ => bail!("DICOM {name} has unsupported VR {}", attribute.vr),
    }
}

fn scale_finite(value: f64, name: &str) -> Result<i64> {
    if !value.is_finite() {
        bail!("DICOM {name} is not finite");
    }
    let scaled = (value * DIFFUSION_MICRO).round();
    // The positive endpoint 2^63 is not representable as i64.
    if !scaled.is_finite() || scaled >= -(i64::MIN as f64) || scaled < i64::MIN as f64 {
        bail!("DICOM {name} is out of range");
    }
    Ok(scaled as i64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fd_diffusion_keys_follow_declared_byte_order_and_never_guess_decimal() -> Result<()> {
        for (syntax, bytes) in [
            (
                TransferSyntaxKind::ExplicitVrLittleEndian,
                1000_f64.to_le_bytes(),
            ),
            (
                TransferSyntaxKind::ExplicitVrBigEndian,
                1000_f64.to_be_bytes(),
            ),
        ] {
            assert_eq!(
                diffusion_scalar(Some(DiffusionAttribute::new(&bytes, VR::FD, &syntax)), "b")?,
                Some(1_000_000_000)
            );
        }
        let bytes = [b'1', b'2', b'3', b'4', b'5', b'6', b'7', b'8'];
        let syntax = TransferSyntaxKind::ExplicitVrLittleEndian;
        assert_eq!(
            diffusion_scalar(Some(DiffusionAttribute::new(&bytes, VR::FD, &syntax)), "b")?,
            Some(0)
        );
        assert_eq!(
            diffusion_scalar(Some(DiffusionAttribute::new(&bytes, VR::DS, &syntax)), "b")?,
            Some(12_345_678_000_000)
        );
        Ok(())
    }
}
