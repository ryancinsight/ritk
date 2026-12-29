//! Operator-assigned subject identifiers for coded exports.
//!
//! A trial or registry protocol commonly replaces the patient's identity with
//! one site-assigned code and asks for the same code in several attributes:
//! the SUNRISE-II request v1.0 §6.1, for example, puts one subject code in both
//! Patient's Name (0010,0010) and Patient ID (0010,0020). PS3.15 Annex E leaves
//! the replacement value to the profile (actions D and Z), so the engine takes
//! the format as configuration: a [`SubjectIdPattern`] validates an entry once
//! and yields a [`SubjectId`] that the export writes to every target attribute.
//!
//! # Invariants
//! - A pattern must compile on its own and match the whole entry; it is
//!   anchored on both ends.
//! - Pattern classes are ASCII: `\d` means `[0-9]`, never another script's digits.
//! - Every [`SubjectId`] is 1–64 printable ASCII characters without a
//!   backslash (the PS3.5 §6.4 value delimiter), caret or equals sign (PN
//!   component and group delimiters, PS3.5 §6.2.1) or edge spaces, so the same
//!   bytes are one valid value of both LO and PN and read back unchanged.
//! - No error, `Debug` or log output contains an entered or stored identifier.

use ritk_dicom::dataset::{Dataset, DicomTag, VR};

/// Patient's Name (0010,0010) and Patient ID (0010,0020), the usual pair a
/// coded export writes one subject identifier to.
pub const PATIENT_NAME_AND_ID: [(DicomTag, VR); 2] = [
    (DicomTag::new(0x0010, 0x0010), VR::PN),
    (DicomTag::new(0x0010, 0x0020), VR::LO),
];

/// LO holds at most 64 characters and a PN component group 64 (PS3.5 Table 6.2-1).
const MAX_LEN: usize = 64;

/// Why a pattern or an entered subject identifier was refused.
///
/// The messages name the rule only, never the entered text.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum SubjectIdError {
    /// The configured pattern is not a valid regular expression.
    #[error("subject identifier pattern is not a valid regular expression")]
    Pattern,
    /// The entry does not match the configured pattern.
    #[error("subject identifier does not match the configured format")]
    Format,
    /// The entry cannot be one value of both LO and PN.
    #[error(
        "subject identifier must be 1-64 printable ASCII characters without \\ ^ = or edge spaces"
    )]
    Representation,
}

/// A configured subject-identifier format, matched against the whole entry.
#[derive(Clone)]
pub struct SubjectIdPattern {
    source: String,
    regex: regex::bytes::Regex,
}

impl std::fmt::Debug for SubjectIdPattern {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // The pattern is configuration, not an identifier.
        f.debug_tuple("SubjectIdPattern")
            .field(&self.source)
            .finish()
    }
}

impl SubjectIdPattern {
    /// Compile `pattern` as an anchored, ASCII-only regular expression.
    ///
    /// `pattern` must compile on its own before it is anchored: wrapped in
    /// `^(?:...)$`, an unbalanced pattern such as `S2)|(.*` would close the
    /// group early and leave an unanchored alternative that accepts any entry.
    ///
    /// # Errors
    /// [`SubjectIdError::Pattern`] when `pattern` does not compile.
    pub fn new(pattern: &str) -> Result<Self, SubjectIdError> {
        let build = |source: &str| {
            regex::bytes::RegexBuilder::new(source)
                .unicode(false)
                .build()
                .map_err(|_| SubjectIdError::Pattern)
        };
        build(pattern)?;
        let regex = build(&format!("^(?:{pattern})$"))?;
        Ok(Self {
            source: pattern.to_owned(),
            regex,
        })
    }

    /// The pattern as configured.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.source
    }

    /// Validate an operator entry. The entry is taken verbatim: nothing is
    /// trimmed, case-folded or padded.
    ///
    /// # Errors
    /// [`SubjectIdError::Representation`] for an entry that is not one valid
    /// LO and PN value, otherwise [`SubjectIdError::Format`] when the pattern
    /// does not match it.
    pub fn validate(&self, entry: &str) -> Result<SubjectId, SubjectIdError> {
        let id = SubjectId::new(entry)?;
        // The anchors already force a whole-entry match; the span check keeps
        // that true whatever the pattern contains.
        let bytes = id.as_bytes();
        if self
            .regex
            .find(bytes)
            .is_some_and(|found| found.range() == (0..bytes.len()))
        {
            Ok(id)
        } else {
            Err(SubjectIdError::Format)
        }
    }
}

/// A validated subject identifier, held inline so a profile carrying it stays `Copy`.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct SubjectId {
    bytes: [u8; MAX_LEN],
    len: u8,
}

impl std::fmt::Debug for SubjectId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("SubjectId(..)")
    }
}

impl SubjectId {
    fn new(entry: &str) -> Result<Self, SubjectIdError> {
        let raw = entry.as_bytes();
        let valid = (1..=MAX_LEN).contains(&raw.len())
            && raw
                .iter()
                .all(|b| (0x20..0x7f).contains(b) && !matches!(b, b'\\' | b'^' | b'='))
            && raw.first() != Some(&b' ')
            && raw.last() != Some(&b' ');
        if !valid {
            return Err(SubjectIdError::Representation);
        }
        let mut bytes = [0; MAX_LEN];
        bytes[..raw.len()].copy_from_slice(raw);
        let len = u8::try_from(raw.len()).map_err(|_| SubjectIdError::Representation)?;
        Ok(Self { bytes, len })
    }

    fn as_bytes(&self) -> &[u8] {
        &self.bytes[..usize::from(self.len)]
    }

    /// The identifier text. Callers must not log it.
    #[must_use]
    pub fn as_str(&self) -> &str {
        // Construction admits printable ASCII only.
        std::str::from_utf8(self.as_bytes()).unwrap_or_default()
    }

    /// Write the identifier to every target in `dataset`, adding absent
    /// targets, with the target's VR.
    pub fn write_to(&self, dataset: &mut Dataset, targets: &[(DicomTag, VR)]) {
        for &(tag, vr) in targets {
            dataset.put_value(tag, vr, self.as_str());
        }
    }

    /// The first target in `dataset` that does not hold exactly this
    /// identifier with the target's VR, or `None` when all do.
    #[must_use]
    pub fn first_mismatch(
        &self,
        dataset: &Dataset,
        targets: &[(DicomTag, VR)],
    ) -> Option<DicomTag> {
        targets.iter().find_map(|&(tag, vr)| {
            let held = dataset.get(tag).is_some_and(|element| {
                element.vr() == vr
                    && element
                        .to_str()
                        .is_ok_and(|text| text.trim_end_matches([' ', '\0']) == self.as_str())
            });
            (!held).then_some(tag)
        })
    }
}

#[cfg(test)]
#[path = "tests_subject_id.rs"]
mod tests;
