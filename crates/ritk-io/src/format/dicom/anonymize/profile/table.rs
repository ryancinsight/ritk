//! PS3.15 Annex E Table E.1-1 rows as a static, tag-sorted table.
//!
//! # Source
//! Each row carries the tag, the Basic Profile action code and the attribute
//! name of a row of PS3.15 Table E.1-1 (current edition), the value
//! representation that PS3.6 Table 6-1 registers for the tag, and a trailing
//! `K` where the Retain Longitudinal Temporal Information with Full Dates
//! Option column (PS3.15 E.3.6.1) keeps the attribute. The option column is
//! taken from the machine-readable Table E.1-1 of the innolitics
//! dicom-standard project (`standard/confidentiality_profile_attributes.json`,
//! key `rtnLongFullDatesOpt`, 657 rows), which also matches every Basic code
//! here. The rows are those the hand-maintained lists in `profile.rs` did not
//! act on (issues #1362, #1363 and #1364); the attributes those lists already
//! cover stay there until the whole table, with all its option columns, is
//! generated from the standard (#1365).
//!
//! # Action codes (PS3.15 E.1.1)
//! X removes, Z empties or replaces with a dummy, D replaces with a non-empty
//! dummy of the same VR and U replaces a UID consistently. A combined code
//! takes its first action unless the IOD needs a later one for conformance:
//! the note to Table E.1-1 chooses by the attribute's type in the IOD (X/Z,
//! X/D, X/Z/D: Type 2 needs Z, Type 1 needs D; Z/D: Type 1 needs D). The
//! profiles do not know the IOD, so they take the action that discloses
//! nothing and conforms for the most types:
//! - X/Z and X/Z/D resolve to Z. A zero-length value is as private as a
//!   removal and keeps a Type 2 attribute, such as Acquisition Context
//!   Sequence (0040,0555) in the enhanced IODs, present as its module
//!   requires.
//! - X/D resolves to X. Z is not among its actions, and D would put an
//!   invented value into every copy that carries the attribute.
//! - Z/D resolves to Z.
//!
//! X/Z/U* allows the contained instance UIDs to be replaced instead; the
//! profiles keep such a sequence, and the walk into its items remaps the
//! Referenced SOP Instance UID (0008,1155) they hold wherever UIDs are
//! replaced, so the references stay resolvable.

use ritk_dicom::dataset::{DicomTag, VR};

use super::TagAction;

/// Basic Profile action code of a Table E.1-1 row (PS3.15 E.1.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::format::dicom::anonymize) enum BasicCode {
    /// Remove.
    X,
    /// Zero-length value or dummy.
    Z,
    /// Non-zero-length dummy value consistent with the VR.
    D,
    /// Consistent UID replacement.
    U,
    /// X unless Z is required for IOD conformance.
    XOrZ,
    /// X unless D is required for IOD conformance.
    XOrD,
    /// Z unless D is required for IOD conformance.
    ZOrD,
    /// X unless Z or D is required for IOD conformance.
    XOrZOrD,
    /// X unless Z, or replacing contained instance UIDs, is required.
    XOrZOrUStar,
}

impl BasicCode {
    /// The action a profile takes for this code.
    ///
    /// `replaces_uids` is false only for the UID-retaining Basic profile,
    /// which keeps U-coded UIDs as the Retain UIDs Option does (PS3.15
    /// E.3.9).
    pub(in crate::format::dicom::anonymize) const fn action(
        self,
        replaces_uids: bool,
    ) -> TagAction {
        match self {
            Self::X | Self::XOrD => TagAction::Remove,
            Self::Z | Self::XOrZ | Self::ZOrD | Self::XOrZOrD => TagAction::Empty,
            Self::D => TagAction::Dummy,
            Self::U if replaces_uids => TagAction::ReplaceUid,
            Self::U | Self::XOrZOrUStar => TagAction::Keep,
        }
    }
}

/// The Table E.1-1 options a profile applies to the rows (PS3.15 E.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::format::dicom::anonymize) struct RowOptions {
    /// Retain UIDs Option (PS3.15 E.3.9): U rows keep their UIDs.
    pub(in crate::format::dicom::anonymize) retain_uids: bool,
    /// Retain Longitudinal Temporal Information with Full Dates Option
    /// (PS3.15 E.3.6.1): rows the option marks K keep their dates and times.
    pub(in crate::format::dicom::anonymize) retain_full_dates: bool,
}

/// One Table E.1-1 row with an exact tag.
#[derive(Debug, Clone, Copy)]
pub(in crate::format::dicom::anonymize) struct TableRow {
    /// The attribute's tag.
    pub(in crate::format::dicom::anonymize) tag: DicomTag,
    /// The Basic Profile action code.
    pub(in crate::format::dicom::anonymize) code: BasicCode,
    /// The value representation registered in PS3.6.
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "the per-row conformance tests build values of it")
    )]
    pub(in crate::format::dicom::anonymize) vr: VR,
    /// The attribute name as Table E.1-1 gives it.
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "the per-row conformance tests report rows by it")
    )]
    pub(in crate::format::dicom::anonymize) name: &'static str,
    /// Whether the Retain Longitudinal Temporal Information with Full Dates
    /// Option keeps the attribute (K in its Table E.1-1 column).
    pub(in crate::format::dicom::anonymize) keeps_full_dates: bool,
}

impl TableRow {
    /// The action a profile applying `options` takes for this row.
    ///
    /// An option's K replaces the Basic code (PS3.15 E.3): a profile that
    /// retains full dates keeps the dates and times it marks, so that, for
    /// example, Radiopharmaceutical Start DateTime (0018,1078) and Decay
    /// Correction DateTime (0018,9701) still give a PET copy its SUV.
    pub(in crate::format::dicom::anonymize) const fn action(
        &self,
        options: RowOptions,
    ) -> TagAction {
        if options.retain_full_dates && self.keeps_full_dates {
            TagAction::Keep
        } else {
            self.code.action(!options.retain_uids)
        }
    }
}

/// One Table E.1-1 row whose tag has `x` wildcards.
#[derive(Debug, Clone, Copy)]
struct PatternRow {
    /// Fixed group bits.
    group: u16,
    /// Mask of the group bits the row fixes.
    group_mask: u16,
    /// Fixed element bits.
    element: u16,
    /// Mask of the element bits the row fixes.
    element_mask: u16,
    /// The Basic Profile action code.
    code: BasicCode,
}

impl PatternRow {
    const fn matches(&self, tag: DicomTag) -> bool {
        tag.group & self.group_mask == self.group && tag.element & self.element_mask == self.element
    }
}

/// The wildcard rows: Curve Data (50xx,xxxx), Overlay Data (60xx,3000) and
/// Overlay Comments (60xx,4000), all X.
const PATTERN_ROWS: [PatternRow; 3] = [
    PatternRow {
        group: 0x5000,
        group_mask: 0xFF00,
        element: 0x0000,
        element_mask: 0x0000,
        code: BasicCode::X,
    },
    PatternRow {
        group: 0x6000,
        group_mask: 0xFF00,
        element: 0x3000,
        element_mask: 0xFFFF,
        code: BasicCode::X,
    },
    PatternRow {
        group: 0x6000,
        group_mask: 0xFF00,
        element: 0x4000,
        element_mask: 0xFFFF,
        code: BasicCode::X,
    },
];

/// Whether a wildcard row removes `tag` in every profile.
pub(in crate::format::dicom::anonymize) fn pattern_removes(tag: DicomTag) -> bool {
    PATTERN_ROWS
        .iter()
        .any(|row| row.matches(tag) && matches!(row.code.action(true), TagAction::Remove))
}

/// Build `&[TableRow]` from `(group, element, code, VR, name)` tuples, each
/// ending in `, K` where the Retain Longitudinal Temporal Information with
/// Full Dates Option keeps the attribute.
macro_rules! table_rows {
    (@full_dates) => { false };
    (@full_dates K) => { true };
    ($((
        $group:literal,
        $element:literal,
        $code:ident,
        $vr:ident,
        $name:literal
        $(, $full_dates:ident)?
    )),* $(,)?) => {
        &[$(super::TableRow {
            tag: ritk_dicom::dataset::DicomTag::new($group, $element),
            code: super::BasicCode::$code,
            vr: ritk_dicom::dataset::VR::$vr,
            name: $name,
            keeps_full_dates: table_rows!(@full_dates $($full_dates)?),
        }),*]
    };
}

mod rows_high;
mod rows_low;

/// Every exact-tag row, in ascending tag order.
pub(in crate::format::dicom::anonymize) fn rows() -> impl Iterator<Item = &'static TableRow> {
    rows_low::ROWS.iter().chain(rows_high::ROWS)
}
