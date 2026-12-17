//! Units of DICOM scalar values after the modality transform.

use super::sop_class::{classify_sop_class, SopClassKind};
use aequitas::systems::ct::{HuDifference, StandardHu};
use aequitas::systems::si::{
    quantities::{ActivityConcentration, MassDensity},
    units::{BecquerelPerMilliliter, GramPerCubicCentimeter},
};
use anyhow::{bail, Result};
use arrayvec::ArrayString;
use ritk_dicom::dataset::{Dataset, DicomTag};
use std::{path::Path, sync::Arc};

/// Unit of a decoded scalar DICOM image after rescale.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum DicomValueUnit {
    /// No quantitative unit is declared or established by the storage class.
    #[default]
    Unspecified,
    /// Hounsfield units, a calibrated CT attenuation coordinate with water at 0.
    Hounsfield,
    /// Radionuclide activity concentration in Bq/mL at the DICOM boundary.
    ActivityConcentration,
    /// Mass concentration in mg/mL, numerically equal to kg/m³.
    MassConcentration,
    /// Standardized uptake value in grams per millilitre, with its normalization.
    StandardizedUptake(SuvNormalization),
    /// An explicitly declared DICOM unit without a supported physical mapping.
    Declared(Arc<str>),
}

/// Normalization of a standardized uptake value encoded as mass per volume.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SuvNormalization {
    /// Normalize by body weight.
    BodyWeight,
    /// Another DICOM SUV Type, preserved without relabelling.
    Other(ArrayString<16>),
}

impl DicomValueUnit {
    /// Interpret one value in the decoded image's DICOM units.
    #[must_use]
    pub fn sample(&self, value: f64) -> DicomModalityValue {
        match self {
            Self::Hounsfield => StandardHu::try_from_hu(value).map_or_else(
                || DicomModalityValue::Unmapped {
                    unit: self.clone(),
                    value,
                },
                DicomModalityValue::Hounsfield,
            ),
            Self::ActivityConcentration => {
                DicomModalityValue::ActivityConcentration(ActivityConcentration::from_unit::<
                    BecquerelPerMilliliter,
                >(value))
            }
            Self::MassConcentration => {
                DicomModalityValue::MassConcentration(MassDensity::from_base(value))
            }
            Self::StandardizedUptake(normalization) => DicomModalityValue::StandardizedUptake {
                normalization: *normalization,
                value: MassDensity::from_unit::<GramPerCubicCentimeter>(value),
            },
            Self::Unspecified | Self::Declared(_) => DicomModalityValue::Unmapped {
                unit: self.clone(),
                value,
            },
        }
    }

    /// Interpret a width or difference in decoded modality units.
    #[must_use]
    pub fn interval(&self, value: f64) -> DicomModalityValue {
        if *self == Self::Hounsfield {
            return HuDifference::try_from_hu(value).map_or_else(
                || DicomModalityValue::Unmapped {
                    unit: self.clone(),
                    value,
                },
                DicomModalityValue::HounsfieldDifference,
            );
        }
        self.sample(value)
    }
}

/// A decoded scalar, rescale offset, or window value in its modality units.
#[derive(Debug, Clone, PartialEq)]
pub enum DicomModalityValue {
    /// An absolute coordinate on the standard CT attenuation scale.
    Hounsfield(StandardHu),
    /// A difference or window width on the standard CT attenuation scale.
    HounsfieldDifference(HuDifference),
    /// Radionuclide concentration.
    ActivityConcentration(ActivityConcentration),
    /// Mass per unit volume.
    MassConcentration(MassDensity),
    /// Already normalized PET uptake.
    StandardizedUptake {
        /// Normalization declared by the source.
        normalization: SuvNormalization,
        /// Standardized uptake in mass per volume.
        value: MassDensity,
    },
    /// Scalar with its original unit declaration when available.
    Unmapped {
        /// Unit declaration.
        unit: DicomValueUnit,
        /// Scalar in DICOM units.
        value: f64,
    },
}

impl DicomModalityValue {
    /// Retrieve the scalar in the decoded DICOM image's units.
    #[must_use]
    pub fn dicom_value(&self) -> f64 {
        match self {
            Self::Hounsfield(value) => value.into_hu(),
            Self::HounsfieldDifference(value) => value.into_hu(),
            Self::ActivityConcentration(value) => value.in_unit::<BecquerelPerMilliliter>(),
            Self::MassConcentration(value) => value.into_base(),
            Self::StandardizedUptake { value, .. } => value.in_unit::<GramPerCubicCentimeter>(),
            Self::Unmapped { value, .. } => *value,
        }
    }
}

fn read_text(obj: &Dataset, group: u16, element: u16) -> Option<std::borrow::Cow<'_, str>> {
    obj.element(DicomTag::new(group, element))
        .ok()?
        .to_str()
        .ok()
}

pub(super) fn declared_rescale_unit(obj: &Dataset) -> Option<DicomValueUnit> {
    let text = read_text(obj, 0x0028, 0x1054)?;
    let code = text.trim();
    match code {
        "" => None,
        "US" => Some(DicomValueUnit::Unspecified),
        "HU" => Some(DicomValueUnit::Hounsfield),
        "MGML" => Some(DicomValueUnit::MassConcentration),
        code => Some(DicomValueUnit::Declared(Arc::from(code))),
    }
}

/// Resolve classic PET Units and the CT Image Module's implicit HU condition.
/// An explicit modality transform unit takes precedence over default CT HU.
pub(super) fn resolve_value_unit(obj: &Dataset, class: Option<&str>) -> DicomValueUnit {
    let kind = class.map(classify_sop_class);
    // Derived scalar secondary captures can preserve PET modality samples.
    // Require an explicit, matching transform unit. A PT label alone cannot
    // admit a screenshot or trigger radiopharmaceutical calibration.
    let derived_pet = kind == Some(SopClassKind::SecondaryCaptureImageStorage)
        && read_text(obj, 8, 0x60).is_some_and(|s| s.trim() == "PT")
        && read_text(obj, 8, 8).is_some_and(|s| s.trim() == "DERIVED\\SECONDARY");
    if let Some(units) = read_text(obj, 0x0054, 0x1001)
        && (kind == Some(SopClassKind::PetImageStorage)
            || (derived_pet
                && matches!(units.trim(), "GML" | "BQML")
                && read_text(obj, 0x28, 0x1054).is_some_and(|s| s.trim() == units.trim())))
    {
        return match units.trim() {
            "BQML" => DicomValueUnit::ActivityConcentration,
            // PS3.3 C.8.9.1 supplies BW when GML carries no SUV Type.
            "GML" => match read_text(obj, 0x0054, 0x1006).as_deref().map(str::trim) {
                None | Some("" | "BW") => {
                    DicomValueUnit::StandardizedUptake(SuvNormalization::BodyWeight)
                }
                Some(code) => ArrayString::from(code).map_or(DicomValueUnit::Unspecified, |code| {
                    DicomValueUnit::StandardizedUptake(SuvNormalization::Other(code))
                }),
            },
            "" => DicomValueUnit::Unspecified,
            code => DicomValueUnit::Declared(Arc::from(code)),
        };
    }
    if let Some(unit) = declared_rescale_unit(obj) {
        return unit;
    }
    if kind == Some(SopClassKind::CtImageStorage)
        && read_text(obj, 0x0008, 0x0008).is_some_and(|image_type| {
            let mut values = image_type.split('\\').map(str::trim);
            values.next() == Some("ORIGINAL")
                && values.nth(1).is_some_and(|value| value != "LOCALIZER")
        })
        && read_text(obj, 0x0018, 0x9361).is_none_or(|value| value.trim() == "NO")
    {
        return DicomValueUnit::Hounsfield;
    }
    DicomValueUnit::Unspecified
}

/// Require one decoded value scale across the frames that will form a uniform volume.
/// Equal units permit differing affine calibrations, which are already applied
/// to each frame before interpolation. A missing declaration cannot inherit
/// the meaning of a neighboring frame.
pub(super) fn reconcile_interpolation_units<'a>(
    frames: impl IntoIterator<Item = (&'a DicomValueUnit, &'a Path, usize)>,
) -> Result<()> {
    let mut frames = frames.into_iter();
    let Some((unit, first_path, first_index)) = frames.next() else {
        return Ok(());
    };
    for (candidate, path, index) in frames {
        if candidate != unit {
            bail!(
                "DICOM interpolation requires compatible value units: frame {first_index} in {first_path:?} uses {unit:?}, but frame {index} in {path:?} uses {candidate:?}"
            );
        }
    }
    Ok(())
}
