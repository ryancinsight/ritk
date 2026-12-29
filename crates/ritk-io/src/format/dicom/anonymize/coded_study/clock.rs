//! PS3.3 C.7.2.1 defines the study clock as two Type 2 attributes. Only
//! missing or empty values qualify for local compatibility defaults.
//! Record modification in the Part 10 dataset (C.12.1) and report exactly
//! which fields were supplied. A literal midnight by itself proves nothing.
use super::super::SunriseIiProfile;
use super::{CodedExportError as Error, DicomFile, Tag};
use crate::format::dicom::repair::value::{date_is_valid, time_is_valid};
use ritk_dicom::dataset::VR;

pub(super) const DATE: Tag = SunriseIiProfile::STUDY_CLOCK[0];
pub(super) const TIME: Tag = SunriseIiProfile::STUDY_CLOCK[1];
const MODIFIED: Tag = Tag::new(0x28, 0x303);
const FIELDS: [(Tag, VR, &str); 2] = [(DATE, VR::DA, "19000101"), (TIME, VR::TM, "000000")];

/// Provenance of a coded export. Review this before any use involving time.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StudyClock {
    /// The original study date was unavailable throughout the selection.
    pub date_filled: bool,
    /// The original study time was unavailable throughout the selection.
    pub time_filled: bool,
    /// At least one source reported earlier temporal modification or removal.
    pub previously_changed: bool,
}

fn missing(file: &DicomFile, tag: Tag, vr: VR) -> Result<bool, Error> {
    let Some(e) = file.get(tag) else {
        return Ok(true);
    };
    if e.vr() != vr {
        return Err(Error::Attribute(tag));
    }
    let value = e.to_str().map_err(|_| Error::Attribute(tag))?;
    let value = value.trim_end_matches(' ');
    if value.is_empty() {
        return Ok(true);
    }
    let valid = if tag == DATE {
        date_is_valid(value) && !value.starts_with("0000")
    } else {
        time_is_valid(value)
    };
    if !valid {
        return Err(Error::Attribute(tag));
    }
    Ok(false)
}

impl StudyClock {
    pub(super) fn inspect(&mut self, file: &DicomFile) -> Result<(), Error> {
        // The admission key separately compares both raw source fields. A
        // missing value and a real value equal to its default cannot mix.
        self.date_filled = missing(file, DATE, VR::DA)?;
        self.time_filled = missing(file, TIME, VR::TM)?;
        if let Some(e) = file.get(MODIFIED) {
            if e.vr() != VR::CS {
                return Err(Error::Attribute(MODIFIED));
            }
            let marker = e.to_str().map_err(|_| Error::Attribute(MODIFIED))?;
            match marker.trim_end_matches(' ') {
                "MODIFIED" | "REMOVED" => self.previously_changed = true,
                "UNMODIFIED" => {}
                _ => return Err(Error::Attribute(MODIFIED)),
            }
        }
        Ok(())
    }

    fn filled(self, tag: Tag) -> bool {
        if tag == DATE {
            self.date_filled
        } else {
            self.time_filled
        }
    }

    pub(super) fn populate(self, source: &DicomFile, copy: &mut DicomFile) -> anyhow::Result<()> {
        for (tag, vr, value) in FIELDS {
            if self.filled(tag) {
                copy.put_value(tag, vr, value);
            } else {
                copy.put(source.element(tag)?.clone());
            }
        }
        if self.date_filled || self.time_filled {
            copy.put_value(MODIFIED, VR::CS, "MODIFIED");
        } else if exact(source, MODIFIED, VR::CS, "UNMODIFIED") {
            // Enhanced clears other timestamps. Do not inherit a claim that
            // every source time survived the new export.
            copy.remove_element(MODIFIED);
        }
        Ok(())
    }

    pub(super) fn verify(self, source: &DicomFile, copy: &DicomFile) -> Result<(), Error> {
        for (tag, vr, value) in FIELDS {
            if self.filled(tag) {
                if !missing(source, tag, vr)? || !exact(copy, tag, vr, value) {
                    return Err(Error::Attribute(tag));
                }
            } else if source.get(tag) != copy.get(tag) || missing(copy, tag, vr)? {
                return Err(Error::Attribute(tag));
            }
        }
        if self.date_filled || self.time_filled {
            if !exact(copy, MODIFIED, VR::CS, "MODIFIED") {
                return Err(Error::Attribute(MODIFIED));
            }
        } else if exact(source, MODIFIED, VR::CS, "UNMODIFIED") {
            if copy.get(MODIFIED).is_some() {
                return Err(Error::Attribute(MODIFIED));
            }
        } else if source.get(MODIFIED) != copy.get(MODIFIED) {
            return Err(Error::Attribute(MODIFIED));
        }
        Ok(())
    }
}

fn exact(file: &DicomFile, tag: Tag, vr: VR, expected: &str) -> bool {
    file.get(tag)
        .is_some_and(|e| e.vr() == vr && e.to_str().is_ok_and(|s| s.as_ref() == expected))
}
