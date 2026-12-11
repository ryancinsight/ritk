//! Admit study-repair sources with a single bounded read and shared source bytes.

use ritk_dicom::dataset::{Dataset, DicomFile, EncodedDicomBytes};
use ritk_dicom::{read_file_with_budget, ParseBudget};
use std::path::Path;

use super::{NativeRecoveryError, StudyRepairError, StudyRepairInput};
use crate::format::dicom::export_source::{classify_part10, has_part10_prefix_bytes, Source};
use crate::format::dicom::repair::protection::contains_integrity_information;
use crate::format::dicom::repair::{recover_native_dataset_bytes, NativeDatasetRecovery};

pub(super) enum RepairInstance {
    Part10(Box<DicomFile>),
    Native(NativeDatasetRecovery),
}

impl RepairInstance {
    pub(super) const fn is_native(&self) -> bool {
        matches!(self, Self::Native(_))
    }

    pub(super) fn dataset_mut(&mut self) -> &mut Dataset {
        match self {
            Self::Part10(file) => file,
            Self::Native(native) => native.dataset_mut(),
        }
    }

    pub(super) fn into_file(self) -> Result<DicomFile, NativeRecoveryError> {
        match self {
            Self::Part10(file) => Ok(*file),
            Self::Native(native) => native.into_part10(),
        }
    }
}

pub(super) enum RepairSource {
    Instance(RepairInstance),
    /// The exact admitted source, deliberately not re-encoded or verified.
    Protected {
        bytes: EncodedDicomBytes,
        native: bool,
    },
    Index,
    NotDicom,
}

fn classified(
    source: Source,
    path: &Path,
    input: EncodedDicomBytes,
) -> Result<RepairSource, StudyRepairError> {
    match source {
        Source::Instance(file) => {
            if contains_integrity_information(&file) {
                Ok(RepairSource::Protected {
                    bytes: input,
                    native: false,
                })
            } else {
                Ok(RepairSource::Instance(RepairInstance::Part10(file)))
            }
        }
        Source::Index => Ok(RepairSource::Index),
        Source::NotDicom => Ok(RepairSource::NotDicom),
        Source::Unreadable(source) => Err(StudyRepairError::Unreadable {
            path: path.to_path_buf(),
            source,
        }),
    }
}

fn dicom_suffix(path: &Path) -> bool {
    path.extension()
        .and_then(std::ffi::OsStr::to_str)
        .is_some_and(|suffix| {
            suffix.eq_ignore_ascii_case("dcm")
                || suffix.eq_ignore_ascii_case("dicom")
                || suffix.eq_ignore_ascii_case("ima")
        })
}

pub(super) fn read(
    path: &Path,
    relative: &Path,
    policy: StudyRepairInput,
    selected: bool,
) -> Result<RepairSource, StudyRepairError> {
    let budget = ParseBudget::DEFAULT;
    let input =
        read_file_with_budget(path, &budget).map_err(|source| StudyRepairError::Unreadable {
            path: path.to_path_buf(),
            source,
        })?;
    let input = EncodedDicomBytes::from(input);
    if has_part10_prefix_bytes(&input) {
        // Never fall back to syntax detection for a malformed framed file.
        let object = DicomFile::parse(input.clone(), &budget)
            .map(classify_part10)
            .unwrap_or_else(Source::Unreadable);
        return classified(object, path, input);
    }
    if policy == StudyRepairInput::Part10Only {
        return Ok(RepairSource::NotDicom);
    }

    match recover_native_dataset_bytes(input.clone(), None, &budget) {
        Ok(native) if contains_integrity_information(native.dataset()) => {
            Ok(RepairSource::Protected {
                bytes: input,
                native: true,
            })
        }
        Ok(native) => Ok(RepairSource::Instance(RepairInstance::Native(native))),
        Err(NativeRecoveryError::NoNativeEncoding) if !selected && !dicom_suffix(path) => {
            Ok(RepairSource::NotDicom)
        }
        Err(source) => Err(StudyRepairError::NativeRecovery {
            relative_path: relative.to_path_buf(),
            source,
        }),
    }
}
