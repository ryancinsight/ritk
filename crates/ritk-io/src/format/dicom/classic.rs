//! Source-only admission for classic single-frame images. Output verification
//! and the general anonymization profiles always use the strict parser.
use anyhow::Result;
use ritk_dicom::{
    dataset::{DicomFile, DicomTag as Tag, VR},
    parse_bytes_with_budget, scan_part10_attributes, NativeBackend, ParseBudget,
    TransferSyntaxKind as Syntax,
};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Modality {
    Ct,
    Mr,
}

impl Modality {
    pub(super) fn detect(obj: &DicomFile) -> Option<Self> {
        let class = obj.get(Tag::new(8, 0x16))?.to_str().ok()?;
        let mode = obj.get(Tag::new(8, 0x60))?.to_str().ok()?;
        let uid = class.trim_end_matches([' ', '\0']);
        if uid != obj.meta().media_storage_sop_class_uid() {
            return None;
        }
        match (uid, mode.trim_end_matches(' ')) {
            ("1.2.840.10008.5.1.4.1.1.2", "CT") => Some(Self::Ct),
            ("1.2.840.10008.5.1.4.1.1.4", "MR") => Some(Self::Mr),
            _ => None,
        }
    }
}

/// The receiver's five encodings ([`SunriseIiProfile::TRANSFER_SYNTAXES`]).
///
/// [`SunriseIiProfile::TRANSFER_SYNTAXES`]: super::anonymize::SunriseIiProfile::TRANSFER_SYNTAXES
pub(super) fn allowed(syntax: &Syntax) -> bool {
    super::anonymize::SunriseIiProfile::transfer_syntaxes().allows(syntax)
}

/// Lossless-only source encodings outside the receiver's five native choices.
/// Mixed-mode UIDs cannot establish that the source has never been lossy.
pub(super) fn convertible(syntax: &Syntax) -> bool {
    matches!(
        syntax,
        Syntax::ExplicitVrBigEndian
            | Syntax::DeflatedExplicitVrLittleEndian
            | Syntax::EncapsulatedUncompressed
            | Syntax::DeflatedImageFrame
            | Syntax::JpegLosslessNonHierarchical
            | Syntax::Jpeg2000Lossless
            | Syntax::HtJ2kLossless
            | Syntax::HtJ2kLosslessRpcl
            | Syntax::JpegXlLossless
    )
}

/// Additional encodings for non-delivery review. Never emitted by the writer.
pub(super) fn review_encoding(syntax: &Syntax) -> bool {
    matches!(
        syntax,
        Syntax::JpegBaseline
            | Syntax::JpegExtended
            | Syntax::JpegLsLossy
            | Syntax::Jpeg2000Lossy
            | Syntax::HtJ2k
            | Syntax::JpegXl
            | Syntax::JpegXlJpegRecompression
    )
}

pub(super) fn parse_source(data: &[u8], budget: &ParseBudget) -> Result<DicomFile> {
    parse_bytes_with_budget::<NativeBackend>(data, budget)
        .or_else(|error| omit_invalid_age(data, budget).ok_or(error))
}

pub(super) fn parse_owned(data: Vec<u8>, budget: &ParseBudget) -> Result<DicomFile> {
    parse_shared(&data.into(), budget)
}

pub(super) fn parse_shared(bytes: &bytes::Bytes, budget: &ParseBudget) -> Result<DicomFile> {
    DicomFile::parse(bytes.clone(), budget)
        .or_else(|error| omit_invalid_age(bytes, budget).ok_or(error))
}

/// PS3.5 Table 6.2-1 gives AS exactly four ASCII bytes. The bounded scanner
/// validates nesting and rejects duplicate selected tags. For the admitted
/// non-deflated syntaxes it borrows a span of the original file. Both AS
/// headers are eight bytes. Excise just that whole element in a temporary
/// buffer, never a byte pattern inside another value. Reject legacy group
/// lengths that would become stale, then strictly reparse the entire result.
pub(super) fn omit_invalid_age(data: &[u8], budget: &ParseBudget) -> Option<DicomFile> {
    const AGE: Tag = Tag::new(0x0010, 0x1010);
    const LENGTH: Tag = Tag::new(0x0010, 0);
    if data.get(128..132)? != b"DICM" {
        return None;
    }
    let attrs = scan_part10_attributes(data, budget, [AGE, LENGTH]).ok()?;
    let syntax = attrs.transfer_syntax();
    if !(allowed(syntax) || convertible(syntax) || review_encoding(syntax))
        || matches!(syntax, Syntax::DeflatedExplicitVrLittleEndian)
        || attrs.primitive_vr(AGE) != Some(VR::AS)
        || attrs.primitive(LENGTH).ok()?.is_some()
    {
        return None;
    }
    let raw = attrs.primitive(AGE).ok()??;
    if raw.len() != 4 || raw.is_ascii() {
        return None;
    }
    let header = match attrs.transfer_syntax() {
        Syntax::ImplicitVrLittleEndian => b"\x10\x00\x10\x10\x04\x00\x00\x00",
        Syntax::ExplicitVrBigEndian => b"\x00\x10\x10\x10AS\x00\x04",
        _ => b"\x10\x00\x10\x10AS\x04\x00",
    };
    let offset = raw.as_ptr().addr().checked_sub(data.as_ptr().addr())?;
    let start = offset.checked_sub(header.len())?;
    if data.get(start..offset)? != header {
        return None;
    }
    let stripped = [&data[..start], &data[offset + raw.len()..]].concat();
    let file = DicomFile::parse(stripped.into(), budget).ok()?;
    Modality::detect(&file)?;
    file.get(AGE).is_none().then_some(file)
}

/// Some exports leave descriptors for zero overlay frames after removing
/// the separate bitmap. There are exactly zero bits to display. Restrict
/// this to the viewer's temporary dataset, a declared standalone plane
/// (PS3.3 C.9.2), and an *absent* payload. Present but empty/truncated data,
/// missing frame counts and retired embedded overlays take the strict path.
pub(super) fn omit_empty_overlays(obj: &mut DicomFile) {
    for group in crate::format::overlay::overlay_groups() {
        let tag = |element| Tag::new(group, element);
        let Some(frames) = obj.get(tag(0x15)) else {
            continue;
        };
        let declared = |element, value| {
            obj.get(tag(element)).is_some_and(|e| {
                e.vr() == VR::US
                    && e.value().cardinality() == 1
                    && e.to_num::<u16>().ok() == Some(value)
            })
        };
        if frames.vr() != VR::IS
            || !frames.to_str().is_ok_and(|v| v.trim() == "0")
            || obj.get(tag(0x3000)).is_some()
            || !declared(0x100, 1)
            || !declared(0x102, 0)
            || Modality::detect(obj).is_none()
        {
            continue;
        }
        let descriptors: Vec<_> = obj
            .iter()
            .map(|e| e.tag())
            .filter(|t| t.group == group)
            .collect();
        for descriptor in descriptors {
            obj.remove_element(descriptor);
        }
    }
}
