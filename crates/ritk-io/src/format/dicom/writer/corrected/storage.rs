//! Select one storage class for the entire stack. Never manufacture required
//! acquisition attributes from viewer defaults or from a neighbouring slice.
use super::{CorrectedSeries, DICOM_SOP_CLASS_SECONDARY_CAPTURE};
use crate::format::dicom::sop_class::{classify_sop_class, SopClassKind as Kind};
use crate::DicomSliceMetadata;
use ritk_dicom::dataset::{Dataset, DicomTag as Tag, VR};

mod pet;
#[derive(Clone, Copy)]
pub(super) enum Storage<'a> {
    Ct,
    Pet(&'a [DicomSliceMetadata]),
    Mr { sequence: &'a str, variant: &'a str },
    Capture,
}

fn code(s: &DicomSliceMetadata, element: u16) -> Option<&str> {
    let node = s.preservation.object.get(Tag::new(0x18, element))?;
    (node.vr.as_deref() == Some("CS")).then_some(node.value.as_text()?.trim())
}

impl<'a> Storage<'a> {
    pub(super) fn select(
        series: &'a CorrectedSeries<'_>,
        modality: &str,
        photo: &str,
        units: &str,
    ) -> Self {
        if photo != "MONOCHROME2" || series.source.photometric_interpretation.is_none() {
            return Self::Capture;
        }
        let slices = &series.source.slices;
        if !slices.iter().all(|s| {
            matches!(
                (modality, s.sop_class_uid.as_deref().map(classify_sop_class)),
                (
                    "CT",
                    Some(
                        Kind::CtImageStorage
                            | Kind::EnhancedCtImageStorage
                            | Kind::LegacyConvertedEnhancedCtImageStorage
                    )
                ) | (
                    "MR",
                    Some(
                        Kind::MrImageStorage
                            | Kind::EnhancedMrImageStorage
                            | Kind::LegacyConvertedEnhancedMrImageStorage
                    )
                ) | ("PT", Some(Kind::PetImageStorage))
            )
        }) {
            return Self::Capture;
        }
        if modality == "CT" {
            return Self::Ct;
        }
        if modality == "PT" && pet::eligible(series) {
            return Self::Pet(&series.source.slices);
        }
        if modality != "MR" || units != "US" {
            return Self::Capture;
        }
        let Some((sequence, variant)) = slices
            .first()
            .and_then(|s| code(s, 0x20).zip(code(s, 0x21)))
        else {
            return Self::Capture;
        };
        // PS3.3 C.8.3.1. The sequence and variant are mandatory even on
        // derived images. Classic MR has no standard modality rescale.
        if sequence
            .split('\\')
            .all(|x| matches!(x, "SE" | "IR" | "GR" | "EP" | "RM"))
            && variant.split('\\').all(|x| {
                matches!(
                    x,
                    "SK" | "MTC" | "SS" | "TRSS" | "SP" | "MP" | "OSP" | "NONE"
                )
            })
            && slices
                .iter()
                .all(|s| code(s, 0x20) == Some(sequence) && code(s, 0x21) == Some(variant))
            && series
                .pixels
                .chunks_exact(series.shape[1] * series.shape[2])
                .enumerate()
                .all(|(z, plane)| {
                    let mut padded = false;
                    let mut saturated = false;
                    for (i, &x) in plane.iter().enumerate() {
                        if series.padding.is_padding(z * plane.len() + i) == Some(true) {
                            padded = true;
                        } else if x.fract() != 0. || !(0.0..=65535.0).contains(&x) {
                            return false;
                        } else {
                            saturated |= x == 65535.;
                        }
                    }
                    !(padded && saturated)
                })
        {
            Self::Mr { sequence, variant }
        } else {
            Self::Capture
        }
    }

    pub(super) fn class(self) -> &'static str {
        match self {
            Self::Pet(_) => pet::CLASS,
            Self::Ct => "1.2.840.10008.5.1.4.1.1.2",
            Self::Mr { .. } => "1.2.840.10008.5.1.4.1.1.4",
            Self::Capture => DICOM_SOP_CLASS_SECONDARY_CAPTURE,
        }
    }

    pub(super) fn emit(self, obj: &mut Dataset, z: usize) {
        let kind = match self {
            Self::Pet(slices) => {
                pet::emit(obj, slices, z);
                r"DERIVED\PRIMARY"
            }
            Self::Ct => {
                obj.put_value(Tag::new(0x18, 0x60), VR::DS, "");
                obj.put_value(Tag::new(0x20, 0x12), VR::IS, "");
                r"DERIVED\SECONDARY\AXIAL"
            }
            Self::Mr { sequence, variant } => {
                for (element, vr, value) in [
                    (0x20, VR::CS, sequence),
                    (0x21, VR::CS, variant),
                    (0x22, VR::CS, ""),
                    (0x23, VR::CS, ""),
                    (0x80, VR::DS, ""),
                    (0x81, VR::DS, ""),
                    (0x91, VR::IS, ""),
                ] {
                    obj.put_value(Tag::new(0x18, element), vr, value);
                }
                if sequence.split('\\').any(|s| s == "IR") {
                    obj.put_value(Tag::new(0x18, 0x82), VR::DS, "");
                }
                r"DERIVED\SECONDARY\OTHER"
            }
            Self::Capture => {
                obj.put_value(Tag::new(8, 0x64), VR::CS, "WSD");
                r"DERIVED\SECONDARY"
            }
        };
        if matches!(self, Self::Ct | Self::Mr { .. }) {
            obj.put_value(Tag::new(0x18, 0x5100), VR::CS, "");
        }
        obj.put_value(Tag::new(8, 8), VR::CS, kind);
    }
}
