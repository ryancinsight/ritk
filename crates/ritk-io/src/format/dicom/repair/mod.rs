//! Repair of encoding defects that stop conformant readers from using a
//! data set.
//!
//! [`repair_values`] rewrites date, time and UID values that are spelled
//! outside their value representation's grammar but still denote one value:
//! the ACR-NEMA date `YYYY.MM.DD`, recoverable TM spellings (including
//! `HH:MM:SS.frac`), and UIDs with surrounding spaces or leading zeros in a component (PS3.5 Table 6.2-1
//! and section 9.1). A value with no known rewrite is left byte for byte as it
//! is; nothing is guessed, removed or invented. Values the element holds as
//! parsed dates or times, rather than text, are conformant by construction
//! and are not read.

mod data_set;
mod location;
mod native;
mod protection;
mod study;
pub(super) mod value;

pub use data_set::{
    repair_values, repair_values_with_locations, repair_values_with_report, RepairError,
    RepairSummary, RepairValueReport, UnresolvedRepairCounts,
};
pub use location::{RepairLocation, RepairSequenceItem};
pub(crate) use native::detect_native_syntax;
use native::recover_native_dataset_bytes;
pub use native::{recover_native_dataset, NativeDatasetRecovery, NativeRecoveryError};
pub use study::{
    repair_dicom_study, repair_dicom_study_with_input, repair_dicom_study_with_locations,
    StudyRepairError, StudyRepairInput, StudyRepairReport,
};
