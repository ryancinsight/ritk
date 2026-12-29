//! Local review never establishes suitability for treatment planning.
//! PS3.3 C.7.6.1.1.5 preserves 01 after decompression. A mixed-mode UID
//! alone cannot justify either a new 01 or an assertion of losslessness.
use super::{CodedExportError as Error, DicomFile, Tag};
use crate::format::dicom::classic::review_encoding;
use ritk_dicom::{dataset::VR, TransferSyntaxKind as Syntax};

const LOSS: Tag = Tag::new(0x28, 0x2110);
const RATIO: Tag = Tag::new(0x28, 0x2112);
const METHOD: Tag = Tag::new(0x28, 0x2114);
const DERIVATION: Tag = Tag::new(8, 0x2111);
const NOTICE: &str = "AsterSlice review only. Prior loss or unverified compression. Do not use for treatment planning.";

pub(in crate::format::dicom::anonymize) fn restricted(file: &DicomFile) -> bool {
    review_encoding(&Syntax::from_uid(file.meta().transfer_syntax()))
        || file
            .get(LOSS)
            .is_some_and(|e| e.vr() != VR::CS || e.to_str().map_or(true, |v| v.trim_end() != "00"))
        || file.get(RATIO).is_some()
        || file.get(METHOD).is_some()
        || marked(file)
}

fn marked(file: &DicomFile) -> bool {
    file.get(DERIVATION)
        .and_then(|e| e.to_str().ok())
        .is_some_and(|v| v.trim_end() == NOTICE)
}

/// Admit only numeric ratios and DICOM defined terms. Do not copy arbitrary
/// user text under the guise of a compression method.
pub(super) fn record(file: &mut DicomFile, irreversible: bool) -> Result<(), Error> {
    for (tag, vr) in [(LOSS, VR::CS), (RATIO, VR::DS), (METHOD, VR::CS)] {
        if let Some(e) = file.get(tag) {
            let value = e.to_str().map_err(|_| Error::Attribute(tag))?;
            let valid = match tag {
                LOSS => matches!(value.trim_end(), "00" | "01"),
                RATIO => value.split('\\').all(|s| {
                    s.len() <= 16
                        && s.trim()
                            .parse::<f64>()
                            .is_ok_and(|r| r.is_finite() && r > 0.)
                }),
                _ => value.split('\\').all(|s| {
                    matches!(
                        s.trim_end(),
                        "ISO_10918_1"
                            | "ISO_14495_1"
                            | "ISO_15444_1"
                            | "ISO_15444_15"
                            | "ISO_18181_1"
                            | "ISO_13818_2"
                            | "ISO_14496_10"
                            | "ISO_23008_2"
                    )
                }),
            };
            if e.vr() != vr || !valid {
                return Err(Error::Attribute(tag));
            }
        }
    }
    if irreversible || file.get(RATIO).is_some() || file.get(METHOD).is_some() {
        file.put_value(LOSS, VR::CS, "01");
    }
    // Never propagate the original free text. Generate this notice again after
    // the confidentiality walk and require it on serialized readback.
    file.put_value(DERIVATION, VR::ST, NOTICE);
    Ok(())
}

pub(super) fn populate(source: &DicomFile, copy: &mut DicomFile) {
    if marked(source) {
        copy.put_value(DERIVATION, VR::ST, NOTICE);
    }
}

pub(super) fn verify(source: &DicomFile, copy: &DicomFile) -> Result<(), Error> {
    if marked(source) != marked(copy)
        || [LOSS, RATIO, METHOD]
            .iter()
            .any(|&tag| source.get(tag) != copy.get(tag))
    {
        return Err(Error::Verification);
    }
    Ok(())
}

pub(super) fn irreversible(
    syntax: &Syntax,
    data: &[u8],
    layout: ritk_dicom::PixelLayout,
) -> Result<bool, Error> {
    use ritk_codecs::jpeg_2000::{HtJ2kProfile, Jpeg2000Profile};
    match syntax {
        Syntax::JpegBaseline | Syntax::JpegExtended => {
            super::transcode::jpeg_process(data, syntax, layout.bits_stored)
                .then_some(true)
                .ok_or(Error::Syntax)
        }
        Syntax::JpegLsLossy => ritk_codecs::jpeg_ls::near_parameter(data)
            .map(|v| v != 0)
            .map_err(|_| Error::Syntax),
        Syntax::Jpeg2000Lossy | Syntax::HtJ2k => {
            let profile = if *syntax == Syntax::HtJ2k {
                Jpeg2000Profile::HighThroughput(HtJ2kProfile::Unrestricted)
            } else {
                Jpeg2000Profile::Part1 {
                    lossless_only: false,
                }
            };
            profile
                .uses_irreversible_coding(data, layout)
                .map_err(|_| Error::Syntax)
        }
        Syntax::JpegXl | Syntax::JpegXlJpegRecompression => {
            super::transcode::jpeg_xl(data, layout, syntax).ok_or(Error::Syntax)
        }
        _ => Err(Error::Syntax),
    }
}
