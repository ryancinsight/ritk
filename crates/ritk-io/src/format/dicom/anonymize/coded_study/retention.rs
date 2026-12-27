//! Table B. Compare the serialized copy with the verified native words or
//! original payload, including any explicitly requested pixel redactions.
//! Matching stored bytes, encoding, bit layout and rescale coefficients imply
//! identical decoded samples and CT values. Reject even a change in padding.
use super::super::pixel::PIXEL_DATA as PIXELS;
use super::super::verify::{check_retention, RetentionPolicy, UidConsistency, VerifyIssue};
use super::super::{
    anonymize_object, anonymize_with_actions, AnonymizeOptions, AnonymizeResult, SubjectId,
    SunriseIiProfile,
};
use super::{
    clock::{StudyClock, DATE, TIME},
    confidentiality, review, CodedExportError as Error, DicomFile, Tag,
};
use crate::format::dicom::{
    classic::{allowed, convertible, review_encoding, Modality},
    identity::uid_is_valid,
};
use ritk_dicom::{
    dataset::{Value, VR},
    tags::{SERIES_INSTANCE_UID as SERIES, SOP_INSTANCE_UID as SOP, STUDY_INSTANCE_UID as STUDY},
    DecodeFrameRequest, ParseBudget, PixelLayout, PixelSignedness, TransferSyntaxKind as Syntax,
};

// Table B: 22 unchanged data elements + 2 audited clock fields + 3 UID
// mappings + Patient ID + 4 meta attributes.
const KEEP: [Tag; 22] = SunriseIiProfile::TABLE_B_VERBATIM;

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
    let syntax = Syntax::from_uid(meta.transfer_syntax());
    if !(allowed(&syntax) || convertible(&syntax) || review_encoding(&syntax)) {
        return Err(Error::Syntax);
    }
    for tag in [STUDY, SERIES, SOP] {
        if !uid_is_valid(&text(obj, tag)?) {
            return Err(Error::Attribute(tag));
        }
    }
    Ok(modality)
}

fn pixel_request(obj: &DicomFile, review: bool) -> Result<DecodeFrameRequest, Error> {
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
    let allocated = number(0x100)?;
    let bits = number(0x101)?;
    let pixel_representation = PixelSignedness::try_from(number(0x103)?)
        .map_err(|_| Error::Attribute(Tag::new(0x0028, 0x0103)))?;
    let invalid = Error::Attribute(PIXELS);
    if rows == 0
        || cols == 0
        || number(2)? != 1
        || !(allocated == 16 && (12..=16).contains(&bits) || review && allocated == 8 && bits == 8)
        || number(0x102)? != bits - 1
        || text(obj, Tag::new(0x0028, 0x0004))? != "MONOCHROME2"
        || obj.get(Tag::new(0x0028, 0x0008)).is_some()
            && text(obj, Tag::new(0x0028, 0x0008))? != "1"
    {
        return Err(invalid);
    }
    let count = rows.checked_mul(cols).ok_or(invalid)?;
    if count > ParseBudget::DEFAULT.max_alloc_bytes / size_of::<f32>() {
        return Err(invalid);
    }
    let element = obj.get(PIXELS).ok_or(invalid)?;
    match element.value() {
        Value::Primitive(v)
            if !syntax.is_encapsulated()
                && (element.vr() == VR::OW || allocated == 8 && element.vr() == VR::OB)
                && Some(v.to_bytes().len())
                    == count
                        .checked_mul(usize::from(allocated / 8))
                        .map(|n| n.next_multiple_of(2)) => {}
        Value::PixelSequence(_) if syntax.is_encapsulated() => {}
        _ => return Err(invalid),
    }
    Ok(DecodeFrameRequest {
        frame_index: 0,
        transfer_syntax: syntax,
        stored_padding: None,
        layout: PixelLayout {
            rows,
            cols,
            samples_per_pixel: 1,
            bits_allocated: allocated,
            bits_stored: bits,
            pixel_representation,
            rescale_slope: 1.,
            rescale_intercept: 0.,
        },
    })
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
    Ok(modality)
}

pub(crate) struct Audit {
    id: SubjectId,
    pub(super) clock: StudyClock,
    pub(super) converted: usize,
    pub(super) review_only: usize,
    local_review: bool,
    modality: Option<Modality>,
    identity: Option<[Option<String>; 6]>,
    uids: UidConsistency,
    study: Option<String>,
}

impl Audit {
    /// A fresh audit for one export of `id`.
    pub(super) fn new(id: SubjectId, local_review: bool) -> Self {
        Self {
            id,
            clock: StudyClock::default(),
            converted: 0,
            review_only: 0,
            local_review,
            modality: None,
            identity: None,
            uids: UidConsistency::default(),
            study: None,
        }
    }

    fn admit(&mut self, obj: &mut DicomFile) -> Result<(), Error> {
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
        let restricted = review::restricted(obj);
        if restricted && !self.local_review {
            return Err(Error::Syntax);
        }
        let request = pixel_request(obj, restricted)?;
        if super::transcode::prepare(obj, request, restricted)? {
            self.converted += 1;
        }
        self.review_only += usize::from(restricted);
        Ok(())
    }

    pub(in crate::format::dicom::anonymize) fn compare(
        &mut self,
        source: &DicomFile,
        copy: &DicomFile,
    ) -> Result<(), Error> {
        check_storage(copy)?;
        review::verify(source, copy)?;
        self.clock.verify(source, copy)?;
        confidentiality::verify(copy, self.id)?;
        if !allowed(&Syntax::from_uid(copy.meta().transfer_syntax()))
            || source.meta().transfer_syntax() != copy.meta().transfer_syntax()
        {
            return Err(Error::Syntax);
        }
        let policy = RetentionPolicy {
            unchanged: &KEEP,
            replaced: &SunriseIiProfile::REPLACED_UIDS,
            ..RetentionPolicy::default()
        };
        match check_retention(source, copy, &policy).first() {
            Some(
                VerifyIssue::RetainedValueChanged { tag } | VerifyIssue::ValueNotReplaced { tag },
            ) => return Err(Error::Attribute(*tag)),
            Some(_) => return Err(Error::Verification),
            None => {}
        }
        let study = text(copy, STUDY)?;
        if self.study.get_or_insert_with(|| study.clone()) != &study {
            return Err(Error::Study);
        }
        self.uids.observe(source, copy).map_err(|_| Error::Study)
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
        audit.admit(&mut source)?;
    }
    prepare(&mut source)?;
    let Some(audit) = audit else {
        let (file, changes) = anonymize_object(source, options)?;
        return Ok((file, changes, None));
    };
    // Table A overrides Enhanced, including tags it would otherwise leave
    // empty or retain; the sorted list is built once per process.
    let actions = SunriseIiProfile::tag_actions();
    // Exempt only the top-level clock. Nested timestamps still follow Enhanced.
    let mut working = source.clone();
    for tag in [DATE, TIME] {
        working.remove_element(tag);
    }
    let (mut copy, changes) = anonymize_with_actions(working, options, actions)?;
    audit.clock.populate(&source, &mut copy)?;
    review::populate(&source, &mut copy);
    SunriseIiProfile::populate(&mut copy, audit.id);
    Ok((copy, changes, Some(source)))
}
