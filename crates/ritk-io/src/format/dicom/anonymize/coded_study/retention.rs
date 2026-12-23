//! Table B. Compare the serialized copy with the admitted source plus any
//! explicitly requested pixel redactions.
//! Matching stored bytes, encoding, bit layout and rescale coefficients imply
//! identical decoded samples and CT values. Reject even a change in padding.
use super::super::{
    anonymize_object, anonymize_with_actions, AnonymizeOptions, AnonymizeResult, TagAction,
};
use super::{
    clock::{StudyClock, DATE, TIME},
    confidentiality, CodedExportError as Error, DicomFile, Tag,
};
use crate::format::dicom::{
    classic::{allowed, Modality},
    identity::uid_is_valid,
};
use ritk_dicom::{
    dataset::{Value, VR},
    DecodeFrameRequest, NativeBackend, ParseBudget, PixelLayout, PixelSignedness,
    TransferSyntaxKind as Syntax,
};
use std::collections::BTreeMap;

const SOP: Tag = Tag::new(0x0008, 0x0018);
const STUDY: Tag = Tag::new(0x0020, 0x000d);
const SERIES: Tag = Tag::new(0x0020, 0x000e);
const PIXELS: Tag = Tag::new(0x7fe0, 0x0010);
const CLASS: Tag = Tag::new(0x0008, 0x0016);

// 22 unchanged data elements + 2 audited clock fields + 3 UID mappings + Patient ID + 4 meta attributes.
const KEEP: [Tag; 22] = [
    Tag::new(0x0008, 0x0005),
    Tag::new(0x0008, 0x0008),
    CLASS,
    Tag::new(0x0008, 0x0060),
    Tag::new(0x0020, 0x0011),
    Tag::new(0x0020, 0x0013),
    Tag::new(0x0020, 0x0032),
    Tag::new(0x0020, 0x0037),
    Tag::new(0x0028, 0x0002),
    Tag::new(0x0028, 0x0004),
    Tag::new(0x0028, 0x0010),
    Tag::new(0x0028, 0x0011),
    Tag::new(0x0028, 0x0030),
    Tag::new(0x0028, 0x0100),
    Tag::new(0x0028, 0x0101),
    Tag::new(0x0028, 0x0102),
    Tag::new(0x0028, 0x0103),
    Tag::new(0x0028, 0x1050),
    Tag::new(0x0028, 0x1051),
    Tag::new(0x0028, 0x1052),
    Tag::new(0x0028, 0x1053),
    PIXELS,
];

fn text(obj: &DicomFile, tag: Tag) -> Result<String, Error> {
    obj.get(tag)
        .and_then(|e| e.to_str().ok())
        .map(|s| s.trim_end_matches([' ', '\0']).to_owned())
        .filter(|s| s.split('\\').any(|v| !v.trim().is_empty()))
        .ok_or(Error::Attribute(tag))
}

fn check_storage(obj: &DicomFile) -> Result<Modality, Error> {
    let meta = obj.meta();
    let modality = Modality::detect(obj).ok_or(Error::Study)?;
    if meta.media_storage_sop_instance_uid() != text(obj, SOP)? {
        return Err(Error::Attribute(Tag::new(0x0002, 0x0003)));
    }
    let lossy = Tag::new(0x0028, 0x2110);
    if !allowed(&Syntax::from_uid(meta.transfer_syntax()))
        || obj.get(lossy).is_some() && text(obj, lossy)? != "00"
        || obj.get(Tag::new(0x0028, 0x2112)).is_some()
        || obj.get(Tag::new(0x0028, 0x2114)).is_some()
    {
        return Err(Error::Syntax);
    }
    for tag in [STUDY, SERIES, SOP] {
        if !uid_is_valid(&text(obj, tag)?) {
            return Err(Error::Attribute(tag));
        }
    }
    Ok(modality)
}

fn validate_pixels(obj: &DicomFile) -> Result<(), Error> {
    let syntax = Syntax::from_uid(obj.meta().transfer_syntax());
    let number = |element| {
        let tag = Tag::new(0x28, element);
        obj.get(tag)
            .filter(|e| e.vr() == VR::US && e.value().cardinality() == 1)
            .and_then(|e| e.to_num::<u16>().ok())
            .ok_or(Error::Attribute(tag))
    };
    let rows = usize::from(number(0x10)?);
    let cols = usize::from(number(0x11)?);
    let bits = number(0x101)?;
    let pixel_representation = PixelSignedness::try_from(number(0x103)?)
        .map_err(|_| Error::Attribute(Tag::new(0x0028, 0x0103)))?;
    let invalid = Error::Attribute(PIXELS);
    if rows == 0
        || cols == 0
        || number(2)? != 1
        || number(0x100)? != 16
        || !(12..=16).contains(&bits)
        || number(0x102)? != bits - 1
        || text(obj, Tag::new(0x0028, 0x0004))? != "MONOCHROME2"
        || obj.get(Tag::new(0x0028, 0x0008)).is_some()
            && text(obj, Tag::new(0x0028, 0x0008))? != "1"
    {
        return Err(invalid);
    }
    let count = rows.checked_mul(cols).ok_or(invalid)?;
    let element = obj.get(PIXELS).ok_or(invalid)?;
    match element.value() {
        Value::Primitive(v)
            if !syntax.is_encapsulated() && Some(v.to_bytes().len()) == count.checked_mul(2) =>
        {
            Ok(())
        }
        Value::PixelSequence(_) if syntax.is_encapsulated() => {
            // Decode once to reject invalid streams. Every signed/unsigned 16-bit
            // value is exact in the backend's binary32 buffer with identity rescale.
            if count > ParseBudget::DEFAULT.max_alloc_bytes / size_of::<f32>() {
                return Err(invalid);
            }
            let request = DecodeFrameRequest {
                frame_index: 0,
                transfer_syntax: syntax,
                stored_padding: None,
                layout: PixelLayout {
                    rows,
                    cols,
                    samples_per_pixel: 1,
                    bits_allocated: 16,
                    bits_stored: bits,
                    pixel_representation,
                    rescale_slope: 1.,
                    rescale_intercept: 0.,
                },
            };
            NativeBackend::decode_frame_into(obj, request, &mut vec![0.; count])
                .map_err(|_| invalid)?;
            Ok(())
        }
        _ => Err(invalid),
    }
}

// Classic MR (PS3.3 C.8.3) does not require CT HU rescale. Preserve
// absent pairs and the default character repertoire without synthesizing
// new tags. KEEP comparison still covers both presence and exact values.
fn check_values(obj: &DicomFile) -> Result<Modality, Error> {
    let modality = check_storage(obj)?;
    if modality == Modality::Mr {
        for first in [0x1050, 0x1052] {
            let a = Tag::new(0x28, first);
            let b = Tag::new(0x28, first + 1);
            if obj.get(a).is_some() != obj.get(b).is_some() {
                return Err(Error::Attribute(if obj.get(a).is_none() { a } else { b }));
            }
        }
    }
    let absent = |tag: Tag| {
        modality == Modality::Mr
            && matches!((tag.group, tag.element), (8, 5) | (0x28, 0x1050..=0x1053))
            && obj.get(tag).is_none()
    };
    for tag in KEEP {
        if tag != PIXELS && !absent(tag) {
            text(obj, tag)?;
        }
    }
    for tag in [Tag::new(0x0020, 0x0011), Tag::new(0x0020, 0x0013)] {
        text(obj, tag)?
            .trim()
            .parse::<i32>()
            .map_err(|_| Error::Attribute(tag))?;
    }
    // Decimal strings are never rewritten or converted to compute the export.
    // Check only VM, finite representation, and required nonzero/positive fields.
    for (tag, vm) in [
        (Tag::new(0x0020, 0x0032), 3),
        (Tag::new(0x0020, 0x0037), 6),
        (Tag::new(0x0028, 0x0030), 2),
        (Tag::new(0x0028, 0x1050), 0),
        (Tag::new(0x0028, 0x1051), 0),
        (Tag::new(0x0028, 0x1052), 1),
        (Tag::new(0x0028, 0x1053), 1),
    ] {
        if absent(tag) {
            continue;
        }
        let value = text(obj, tag)?;
        if vm != 0 && value.split('\\').count() != vm {
            return Err(Error::Attribute(tag));
        }
        for component in value.split('\\') {
            let number = component
                .trim()
                .parse::<f64>()
                .map_err(|_| Error::Attribute(tag))?;
            if !number.is_finite()
                || (matches!(tag.element, 0x30 | 0x1051) && number <= 0.)
                || (tag.element == 0x1053 && number == 0.)
            {
                return Err(Error::Attribute(tag));
            }
        }
    }
    validate_pixels(obj)?;
    Ok(modality)
}

#[derive(Default)]
pub(crate) struct Audit {
    pub(super) clock: StudyClock,
    modality: Option<Modality>,
    identity: Option<[Option<String>; 6]>,
    series: BTreeMap<String, String>,
    study: Option<String>,
    actions: Option<Vec<(Tag, TagAction)>>,
}

impl Audit {
    fn admit(&mut self, obj: &DicomFile) -> Result<(), Error> {
        let modality = check_values(obj)?;
        self.clock.inspect(obj)?;
        if *self.modality.get_or_insert(modality) != modality {
            return Err(Error::Study);
        }
        let mut identity: [Option<String>; 6] = Default::default();
        for (slot, tag) in identity.iter_mut().zip([
            STUDY,
            DATE,
            TIME,
            Tag::new(0x0010, 0x0010),
            Tag::new(0x0010, 0x0020),
            Tag::new(0x0010, 0x0021),
        ]) {
            *slot = obj
                .get(tag)
                .map(|e| e.to_str().map(|s| s.trim().to_owned()))
                .transpose()
                .map_err(|_| Error::Attribute(tag))?
                .filter(|s| !s.is_empty());
        }
        let first = self.identity.get_or_insert_with(|| identity.clone());
        if first[1..3] != identity[1..3] {
            return Err(Error::Clock);
        }
        if first != &identity {
            return Err(Error::Study);
        }
        Ok(())
    }

    pub(in crate::format::dicom::anonymize) fn compare(
        &mut self,
        source: &DicomFile,
        copy: &DicomFile,
        code: &str,
    ) -> Result<(), Error> {
        check_storage(copy)?;
        self.clock.verify(source, copy)?;
        confidentiality::verify(copy, code, true)?;
        if source.meta().transfer_syntax() != copy.meta().transfer_syntax() {
            return Err(Error::Syntax);
        }
        for tag in KEEP {
            if source.get(tag) != copy.get(tag) {
                return Err(Error::Attribute(tag));
            }
        }
        for tag in [STUDY, SERIES, SOP] {
            if text(source, tag)? == text(copy, tag)? {
                return Err(Error::Attribute(tag));
            }
        }
        let study = text(copy, STUDY)?;
        if self.study.get_or_insert_with(|| study.clone()) != &study {
            return Err(Error::Study);
        }
        let before = text(source, SERIES)?;
        let after = text(copy, SERIES)?;
        if self
            .series
            .iter()
            .any(|(src, dst)| (*src == before) != (*dst == after))
        {
            return Err(Error::Study);
        }
        self.series.insert(before, after);
        Ok(())
    }
}

/// Keep the parsed input only through the matching file's readback. Its
/// bulk payload shares immutable storage with the working dataset.
pub(in crate::format::dicom::anonymize) fn rewrite(
    mut source: DicomFile,
    options: &AnonymizeOptions,
    mut audit: Option<&mut Audit>,
    prepare: impl FnOnce(&mut DicomFile) -> Result<(), super::StudyAnonymizeError>,
) -> anyhow::Result<(DicomFile, AnonymizeResult, Option<DicomFile>)> {
    // Admission always sees the unmodified input. Freeze the expected pixels
    // before the metadata walk so the full readback comparison still applies.
    if let Some(ref mut audit) = audit {
        audit.admit(&source)?;
    }
    prepare(&mut source)?;
    let Some(audit) = audit else {
        let (file, changes) = anonymize_object(source, options)?;
        return Ok((file, changes, None));
    };
    // Construct the sorted per-export policy once. Table A overrides
    // Enhanced, including tags it would otherwise leave empty or retain.
    let actions = audit.actions.get_or_insert_with(|| {
        let mut policy: BTreeMap<_, _> = options.profile.tag_actions().into_iter().collect();
        for &tag in confidentiality::REMOVE {
            policy.insert(tag, TagAction::Remove);
        }
        policy.into_iter().collect()
    });
    // Exempt only the top-level clock. Nested timestamps still follow Enhanced.
    let mut working = source.clone();
    for tag in [DATE, TIME] {
        working.remove_element(tag);
    }
    let (mut copy, changes) = anonymize_with_actions(working, options, actions)?;
    audit.clock.populate(&source, &mut copy)?;
    confidentiality::populate(&mut copy, &options.patient_id);
    Ok((copy, changes, Some(source)))
}
