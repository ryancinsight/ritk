//! Compatibility viewing never creates a series identity.

use super::fixtures::{instance, SERIES};
use crate::format::dicom::{DicomReadBudget, StandaloneCt};
use crate::DicomStudyCatalog;

#[test]
fn standalone_ct_is_budgeted_and_never_groups_malformed_uids() {
    let directory = tempfile::tempdir().expect("test directory");
    let root = directory.path();
    let mut frames = Vec::new();
    for number in [1, 2] {
        let mut bytes = instance(Some(SERIES), number, 17);
        assert!(!StandaloneCt::is_candidate(&bytes));
        let start = bytes
            .windows(SERIES.len())
            .position(|s| s == SERIES.as_bytes())
            .expect("UID");
        bytes[start] = b'X';
        assert!(StandaloneCt::is_candidate(&bytes));
        let path = root.join(format!("{number}.dcm"));
        std::fs::write(&path, &bytes).expect("test frame");
        frames.push(path);
    }
    assert!(DicomStudyCatalog::scan(root).is_err());
    let rows = DicomStudyCatalog::display_entries(root).expect("viewer catalog");
    assert_eq!(rows.len(), 2);
    for row in &rows {
        assert!(row.series_instance_uid.is_empty());
        assert_eq!(row.file_paths.len(), 1);
    }
    assert_ne!(rows[0].file_paths, rows[1].file_paths);

    let parser = DicomReadBudget::DEFAULT.parser();
    let budget = DicomReadBudget::try_new(parser, 65536, 15).expect("budget");
    assert!(StandaloneCt::open(&frames[0], budget).is_err());
    let budget = DicomReadBudget::try_new(parser, 65536, 16).expect("budget");
    let result = StandaloneCt::open(&frames[0], budget)
        .expect("isolated frame")
        .decode()
        .expect("decode");
    assert!(result.metadata.series_instance_uid.is_none());
    assert_eq!(result.shape, [1, 2, 2]);
    assert_eq!(result.volume.as_slice(), &[17.0; 4]);
}

#[test]
fn viewer_skips_unnamed_prefix_matches_that_are_not_dicom() {
    let directory = tempfile::tempdir().expect("test directory");
    let root = directory.path();
    std::fs::write(root.join("good.dcm"), instance(Some(SERIES), 1, 17)).expect("good frame");
    // (0008,0005) "ISO_IR 100", implicit little endian, with no SOP identity.
    let mut stray = vec![0x08, 0x00, 0x05, 0x00, 10, 0, 0, 0];
    stray.extend_from_slice(b"ISO_IR 100");
    std::fs::write(root.join("notes"), &stray).expect("stray file");

    let rows = DicomStudyCatalog::display_entries(root).expect("viewer catalog");
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].series_instance_uid.as_str(), SERIES);

    std::fs::rename(root.join("notes"), root.join("notes.dcm")).expect("rename");
    assert!(DicomStudyCatalog::display_entries(root).is_err());
}
