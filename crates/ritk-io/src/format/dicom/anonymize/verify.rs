//! Export-time DICOM metadata integrity verification.
//!
//! # Why this exists
//!
//! The standard failure mode in PACS de-identification pipelines is not the
//! anonymization step itself — it is silent export corruption: a file whose
//! metadata no longer matches its content, a study where one slice retained a
//! real PatientName while the rest were anonymized, a series whose
//! StudyInstanceUID diverges between instances, or a re-written object that no
//! longer parses as a conformant Part 10 file. These defects ship to the
//! destination PACS undetected and are expensive to recall.
//!
//! This module provides the export gate: after anonymization writes a file (or
//! a directory tree), run [`verify_dicom_file`] / [`verify_dicom_directory`] to
//! assert that the exported metadata is present, internally consistent, and
//! free of the values the caller prohibits, and that the file re-parses
//! cleanly.
//!
//! # Checks performed
//!
//! 1. **Part 10 re-parse** — the exported file must open and parse as a valid
//!    DICOM object (catches truncated or structurally corrupt writes).
//! 2. **UID referential integrity** — StudyInstanceUID, SeriesInstanceUID and
//!    SOPInstanceUID must all be present, non-empty, DICOM-conformant, and
//!    identical across every file in the same series (except SOPInstanceUID,
//!    which must be unique per instance). A missing or mutated Study/Series
//!    UID breaks study reassembly at the destination. FrameOfReferenceUID is
//!    checked for conformance where present and never required: the verifier
//!    does not resolve the object's IOD, and an object without a spatial
//!    frame carries none. When the data set has a non-empty SOPInstanceUID,
//!    the file meta Media Storage SOP Instance UID must equal it, and the
//!    Media Storage SOP Class UID must equal a non-empty SOPClassUID
//!    (PS3.10 Table 7.1-1).
//! 3. **Prohibited values** — no entry of
//!    [`VerifyOptions::prohibited_values`] may occur in a data set, nested
//!    sequence items included. The gate takes no anonymization profile: it
//!    does not check that the tags a profile targets are absent or replaced,
//!    and it finds only the values the caller lists.
//! 4. **Geometry coherence** — an object holding Float Pixel Data
//!    (7FE0,0008), Double Float Pixel Data (7FE0,0009) or Pixel Data
//!    (7FE0,0010) must carry non-zero Rows/Columns/BitsAllocated and, when
//!    SamplesPerPixel is present, a non-zero number there, and native
//!    payloads must contain all declared frames. Packed binary samples share
//!    bytes across frame boundaries. Length checks include OF and OD payloads
//!    and account for native YBR 4:2:2 subsampling. Compressed fragment lengths
//!    do not describe the decoded raster. An object holding none of the
//!    three elements (a structured report, a key object selection, a
//!    presentation state) is not checked.
//! 5. **Cross-file consistency** — in directory mode, all files must share one
//!    StudyInstanceUID and one SeriesInstanceUID (for a single-series export),
//!    and SOPInstanceUIDs must be unique.
//!
//! # Protocol checks
//!
//! A receiving protocol can add source-to-copy checks as data:
//! [`check_retention`] for attributes that must stay populated or verbatim,
//! [`TransferSyntaxPolicy`] for the encodings the receiver reads,
//! [`UidConsistency`] for a batch-wide UID mapping and [`check_tag_actions`]
//! for a profile's Remove and Empty actions at every depth. Their issues name
//! tags or transfer syntax UIDs, never attribute values.
//!
//! # Usage
//!
//! ```no_run
//! use ritk_io::format::dicom::anonymize::verify::{ensure_dicom_file_clean, VerifyOptions};
//!
//! # fn main() -> anyhow::Result<()> {
//! ensure_dicom_file_clean("anonymized/slice_0001.dcm", &VerifyOptions::default())?;
//! # Ok(())
//! # }
//! ```

use anyhow::{anyhow, bail, Result};
use ritk_dicom::dataset::DicomFile;
use ritk_dicom::dataset::DicomTag;
use std::collections::HashSet;
use std::path::{Path, PathBuf};

mod geometry;
pub(super) mod instance_set;
mod leak_scan;
mod retention;

use geometry::check_geometry;
pub use instance_set::verify_dicom_instances;
use leak_scan::scan_prohibited_values;
pub use retention::{
    check_retention, check_tag_actions, RetentionPolicy, TransferSyntaxPolicy, UidConsistency,
};

/// A single verification finding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VerifyIssue {
    /// The exported file could not be re-parsed as a DICOM Part 10 object.
    ParseFailure(String),
    /// A required UID is missing or empty.
    MissingUid { tag: String },
    /// A UID value is present but not DICOM-conformant.
    InvalidUid { tag: String, value: String },
    /// A UID differs from the value it must repeat: the series-level
    /// expectation (study/series/FoR), or the data set's SOPInstanceUID for
    /// the file meta Media Storage SOP Instance UID.
    UidMismatch {
        tag: String,
        expected: String,
        found: String,
    },
    /// SOPInstanceUID is duplicated across the export set.
    DuplicateSopInstanceUid { value: String },
    /// A tag targeted by a profile still holds a value that is not its
    /// replacement. No check of this module reports it: the gate takes no
    /// profile.
    ResidualIdentifier { tag: String, value: String },
    /// A patient-identifying raw value survived anonymization.
    PatientLeak { tag: DicomTag },
    /// Rows/Columns/BitsAllocated missing or inconsistent with pixel data length.
    GeometryMismatch { tag: DicomTag, detail: String },
    /// A protocol-required attribute is absent or empty ([`RetentionPolicy`]).
    RequiredAttributeMissing { tag: DicomTag },
    /// An attribute a protocol keeps verbatim differs from the source
    /// ([`RetentionPolicy::unchanged`]).
    RetainedValueChanged { tag: DicomTag },
    /// A profile action did not take effect: a Remove tag or private element
    /// is present, or an Empty tag holds a value ([`check_tag_actions`]).
    ActionNotApplied {
        tag: DicomTag,
        action: super::TagAction,
    },
    /// The file's transfer syntax is outside the receiver's allowlist
    /// ([`TransferSyntaxPolicy`]).
    TransferSyntaxNotAllowed { uid: String },
    /// One source Study or Series Instance UID maps to two exported UIDs, or
    /// two source UIDs to one ([`UidConsistency`]).
    UidMappingInconsistent { tag: DicomTag },
}

impl std::fmt::Display for VerifyIssue {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ParseFailure(_) => f.write_str("DICOM parse failure"),
            Self::MissingUid { tag } => write!(f, "missing required UID tag {tag}"),
            Self::InvalidUid { tag, .. } => write!(f, "invalid UID at {tag}"),
            Self::UidMismatch { tag, .. } => write!(f, "UID mismatch at {tag}"),
            Self::DuplicateSopInstanceUid { .. } => f.write_str("duplicate SOPInstanceUID"),
            Self::ResidualIdentifier { tag, .. } => write!(f, "residual identifier at {tag}"),
            Self::PatientLeak { tag } => write!(f, "PatientLeak at {tag}"),
            Self::GeometryMismatch { tag, .. } => write!(f, "pixel geometry mismatch at {tag}"),
            Self::RequiredAttributeMissing { tag } => write!(f, "required attribute {tag} missing"),
            Self::RetainedValueChanged { tag } => write!(f, "retained attribute {tag} changed"),
            Self::ActionNotApplied { tag, action } => {
                write!(f, "{action:?} action not applied at {tag}")
            }
            Self::TransferSyntaxNotAllowed { uid } => {
                write!(f, "transfer syntax {uid} not allowed")
            }
            Self::UidMappingInconsistent { tag } => {
                write!(f, "inconsistent UID mapping at {tag}")
            }
        }
    }
}

/// Options controlling verification strictness.
#[derive(Debug, Clone)]
pub struct VerifyOptions {
    /// Whether Study, Series and SOP Instance UIDs must be present on every file.
    /// Defaults to `true`.
    pub require_uids: bool,
    /// Whether UIDs must match the DICOM UID charset (`^[0-9.]+$`, no leading
    /// zeros per component). Defaults to `true`.
    pub validate_uid_format: bool,
    /// Whether the geometry coherence check of the module documentation
    /// runs. Defaults to `true`.
    pub validate_pixel_geometry: bool,
    /// Raw patient-identifying values that must not survive anonymization
    /// (e.g. `["Doe^John", "PAT001"]`), scanned for in every data set, nested
    /// sequence items included.
    ///
    /// In free text (AE, CS, LO, LT, PN, SH, ST, UC, UT) and in byte
    /// payloads (OB, OW, OF, UN, read as lossy UTF-8 text) a value is
    /// leaked when it occurs with no letter or digit directly before or
    /// after it: a patient ID of `7` is found in `ward 7` and not in `17`,
    /// and `PAT001` is not found in `PAT001A`. In UI, DA, DT and UR
    /// elements a value is leaked when it equals one of the element's
    /// values. Numeric elements are not read, and neither are the pixel
    /// data elements (7FE0,0008)–(7FE0,0010), whose bytes are the image
    /// itself. Empty entries are ignored.
    pub prohibited_values: Vec<String>,
}

impl Default for VerifyOptions {
    fn default() -> Self {
        Self {
            require_uids: true,
            validate_uid_format: true,
            validate_pixel_geometry: true,
            prohibited_values: Vec::new(),
        }
    }
}

/// Detailed verification report for a single file. Paths, UIDs and parse details
/// may identify a patient. Use the ensure functions for loggable diagnostics.
#[derive(Debug, Clone, Default)]
pub struct FileVerifyReport {
    /// Absolute or as-given path of the verified file.
    pub path: PathBuf,
    /// Observed UIDs (tag → value).
    pub uids: Vec<(String, String)>,
    /// All issues found; empty means the file passed the export gate.
    pub issues: Vec<VerifyIssue>,
}

impl FileVerifyReport {
    /// True when the file passed all configured checks.
    #[must_use]
    pub fn is_clean(&self) -> bool {
        self.issues.is_empty()
    }
}

/// Detailed directory report containing identifier-bearing file reports and UIDs.
#[derive(Debug, Clone, Default)]
pub struct DirectoryVerifyReport {
    /// Number of files verified.
    pub file_count: usize,
    /// Number of files with zero issues.
    pub clean_count: usize,
    /// Number of files with at least one issue.
    pub failing_count: usize,
    /// Per-file reports (only files with issues are retained when `report_all`
    /// is false).
    pub files: Vec<FileVerifyReport>,
    /// Series-level UID set observed across the directory.
    pub series_uids: HashSet<String>,
}

impl DirectoryVerifyReport {
    /// True when every verified file passed.
    #[must_use]
    pub fn is_clean(&self) -> bool {
        self.failing_count == 0
    }
}

// ─── UID helpers ───────────────────────────────────────────────────────────────

fn tag_uid(obj: &DicomFile, tag: DicomTag) -> Option<String> {
    obj.element(tag)
        .ok()
        .and_then(|e| e.to_str().ok().map(|s| s.into_owned()))
        .map(|s| s.trim_end_matches('\0').to_owned())
        .filter(|s| !s.is_empty())
}

use super::super::identity::uid_is_valid;

// ─── Per-file verification ─────────────────────────────────────────────────────

/// Verify a single exported DICOM file against the export gate.
///
/// # Errors
/// Returns an error only when the file cannot be opened or parsed at all;
/// structural and consistency problems are reported as [`VerifyIssue`] entries
/// in the returned report, not as errors, so a caller can collect every defect
/// in one pass.
pub fn verify_dicom_file(
    path: impl AsRef<Path>,
    options: &VerifyOptions,
) -> Result<FileVerifyReport> {
    let path = path.as_ref();

    let obj: DicomFile = match ritk_dicom::dataset::DicomFile::open(path) {
        Ok(o) => o,
        Err(e) => {
            return Ok(FileVerifyReport {
                path: path.to_owned(),
                issues: vec![VerifyIssue::ParseFailure(e.to_string())],
                ..Default::default()
            });
        }
    };

    Ok(verify_object(&obj, path, options))
}

pub(super) fn verify_object(
    obj: &DicomFile,
    path: &Path,
    options: &VerifyOptions,
) -> FileVerifyReport {
    let mut report = FileVerifyReport {
        path: path.to_owned(),
        ..Default::default()
    };
    // ── 1. UID presence + format ──────────────────────────────────────────
    for (name, tag) in [
        ("StudyInstanceUID", DicomTag::new(0x0020, 0x000D)),
        ("SeriesInstanceUID", DicomTag::new(0x0020, 0x000E)),
        ("SOPInstanceUID", DicomTag::new(0x0008, 0x0018)),
    ] {
        let value = tag_uid(obj, tag);
        if options.require_uids {
            match &value {
                Some(v) => {
                    report.uids.push((name.to_owned(), v.clone()));
                    if options.validate_uid_format && !uid_is_valid(v) {
                        report.issues.push(VerifyIssue::InvalidUid {
                            tag: name.to_owned(),
                            value: v.clone(),
                        });
                    }
                }
                None => report.issues.push(VerifyIssue::MissingUid {
                    tag: name.to_owned(),
                }),
            }
        } else if let Some(v) = value {
            report.uids.push((name.to_owned(), v));
        }
    }
    // Never required: the verifier does not resolve the IOD, and an object
    // without a spatial frame carries no Frame of Reference UID.
    if let Some(v) = tag_uid(obj, DicomTag::new(0x0020, 0x0052)) {
        if options.validate_uid_format && !uid_is_valid(&v) {
            report.issues.push(VerifyIssue::InvalidUid {
                tag: "FrameOfReferenceUID".to_owned(),
                value: v.clone(),
            });
        }
        report.uids.push(("FrameOfReferenceUID".to_owned(), v));
    }
    report
        .issues
        .extend(super::file_meta::media_storage_uid_issue(obj));
    report
        .issues
        .extend(super::file_meta::media_storage_class_issue(obj));

    // ── 2. Geometry coherence ─────────────────────────────────────────────
    if options.validate_pixel_geometry {
        check_geometry(obj, &mut report);
    }

    // ── 3. Prohibited-value leak scan ─────────────────────────────────────
    if !options.prohibited_values.is_empty() {
        scan_prohibited_values(obj, &options.prohibited_values, &mut report);
    }

    report
}

// ─── Cross-file verification (directory) ──────────────────────────────────────

/// Check one UID observation against the accumulating series/study/SOP state.
///
/// Returns the defect to report, or `None` when the observation is consistent.
/// `series_uid`/`study_uid` record the first-seen value and are compared on
/// subsequent observations; `sop_seen` tracks uniqueness.
fn check_cross_file_uid(
    name: &str,
    value: &str,
    series_uid: &mut Option<String>,
    study_uid: &mut Option<String>,
    sop_seen: &mut HashSet<String>,
) -> Option<VerifyIssue> {
    match name {
        "SeriesInstanceUID" => match series_uid {
            None => {
                *series_uid = Some(value.to_owned());
                None
            }
            Some(expected) if expected == value => None,
            Some(expected) => Some(VerifyIssue::UidMismatch {
                tag: "SeriesInstanceUID".to_owned(),
                expected: expected.clone(),
                found: value.to_owned(),
            }),
        },
        "StudyInstanceUID" => match study_uid {
            None => {
                *study_uid = Some(value.to_owned());
                None
            }
            Some(expected) if expected == value => None,
            Some(expected) => Some(VerifyIssue::UidMismatch {
                tag: "StudyInstanceUID".to_owned(),
                expected: expected.clone(),
                found: value.to_owned(),
            }),
        },
        "SOPInstanceUID" => {
            if sop_seen.insert(value.to_owned()) {
                None
            } else {
                Some(VerifyIssue::DuplicateSopInstanceUid {
                    value: value.to_owned(),
                })
            }
        }
        _ => None,
    }
}

/// Verify every DICOM file under `dir` and enforce cross-file consistency.
///
/// This is the export gate for a full anonymized series: it asserts a single
/// StudyInstanceUID and SeriesInstanceUID across the set, unique
/// SOPInstanceUIDs, and collects per-file issues.
///
/// # Errors
/// Returns an error when `dir` cannot be read; per-file problems are reported
/// as [`VerifyIssue`] entries, not errors.
pub fn verify_dicom_directory(
    dir: impl AsRef<Path>,
    options: &VerifyOptions,
) -> Result<DirectoryVerifyReport> {
    let mut report = DirectoryVerifyReport::default();
    visit_verified_files(dir.as_ref(), options, |_, file_report| {
        report.file_count += 1;

        report.series_uids.extend(
            file_report
                .uids
                .iter()
                .filter(|(n, _)| n == "SeriesInstanceUID")
                .map(|(_, v)| v.clone()),
        );

        if !file_report.issues.is_empty() {
            report.failing_count += 1;
            report.files.push(file_report);
        } else {
            report.clean_count += 1;
        }
        Ok(())
    })?;
    Ok(report)
}

fn visit_verified_files(
    dir: &Path,
    options: &VerifyOptions,
    mut visit: impl FnMut(usize, FileVerifyReport) -> Result<()>,
) -> Result<()> {
    let entries = super::directory::ordered_files(dir)
        .map_err(|_| anyhow!("Failed to read verification directory"))?;

    let mut series_uid: Option<String> = None;
    let mut study_uid: Option<String> = None;
    let mut sop_seen: HashSet<String> = HashSet::new();

    for (index, entry) in entries.into_iter().enumerate() {
        let mut file_report = verify_dicom_file(&entry, options)?;

        // Cross-file UID consistency. A diverged Study/Series UID or a
        // duplicated SOPInstanceUID joins the file's own issues, so the file
        // counts as failing. The search stops at the file's first defect: one
        // file reports one cross-file issue.
        let defect = file_report.uids.iter().find_map(|(name, value)| {
            check_cross_file_uid(name, value, &mut series_uid, &mut study_uid, &mut sop_seen)
        });
        file_report.issues.extend(defect);

        visit(index + 1, file_report)?;
    }
    Ok(())
}

/// Verify a file, failing hard when any issue is found.
///
/// Convenience wrapper for scripts and CI gates where a single defect must
/// abort the export.
///
/// # Errors
/// Returns an error naming the first issue when the file is not clean.
pub fn ensure_dicom_file_clean(path: impl AsRef<Path>, options: &VerifyOptions) -> Result<()> {
    let report = verify_dicom_file(path, options)?;
    if let Some(issue) = report.issues.first() {
        bail!("export verification failed: {issue}");
    }
    Ok(())
}

/// Verify a directory, failing hard when any issue is found.
///
/// # Errors
/// Returns an error when any verified file has an issue.
pub fn ensure_dicom_directory_clean(dir: impl AsRef<Path>, options: &VerifyOptions) -> Result<()> {
    visit_verified_files(dir.as_ref(), options, |ordinal, file| {
        if let Some(issue) = file.issues.first() {
            bail!("directory export verification failed for output file {ordinal}: {issue}");
        }
        Ok(())
    })
}
