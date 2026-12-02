//! In-memory DICOM catalog admission and ownership regressions.

use super::super::super::scan::scan_dicom_part10_bytes;
use super::fixtures::{instance, OTHER, SERIES};

#[test]
fn mixed_byte_batches_reject_both_ties_and_majorities() {
    let first = instance(Some(SERIES), 1, 11);
    let second = instance(Some(SERIES), 2, 13);
    let other = instance(Some(OTHER), 3, 17);
    for files in [
        vec![("first", first.as_slice()), ("other", other.as_slice())],
        vec![
            ("first", first.as_slice()),
            ("second", second.as_slice()),
            ("other", other.as_slice()),
        ],
    ] {
        let catalog = crate::scan_dicom_part10_catalog(&files).expect("discover both series");
        assert_eq!(catalog.len(), 2);
        for (uid, expected) in [(SERIES, files.len() - 1), (OTHER, 1)] {
            let scan = catalog
                .iter()
                .find(|s| s.metadata.series_instance_uid.as_deref() == Some(uid))
                .expect("group by UID");
            assert_eq!(scan.metadata.slices.len(), expected);
            for slice in &scan.metadata.slices {
                let (_, bytes) = files
                    .iter()
                    .find(|(name, _)| slice.path == std::path::Path::new(name))
                    .expect("selected instance name");
                assert_eq!(slice.part10_bytes.as_deref(), Some(*bytes));
            }
        }
        let error = scan_dicom_part10_bytes(&files).expect_err("explicit identity required");
        assert!(error.to_string().contains("ambiguous"));
    }
}

#[test]
fn owned_part10_catalog_preserves_buffers_and_series_order() {
    let first = instance(Some(SERIES), 1, 11);
    let second = instance(Some(SERIES), 2, 13);
    let other = instance(Some(OTHER), 3, 17);
    let index = [0_u8];
    let files = [
        ("nested/second", second.as_slice()),
        ("DICOMDIR", index.as_slice()),
        ("other", other.as_slice()),
        ("nested/first", first.as_slice()),
    ];
    let expected = crate::scan_dicom_part10_catalog(&files).expect("borrowed catalog");
    let owned = files.map(|(name, bytes)| (name.to_owned(), Box::<[u8]>::from(bytes)));
    let original_addresses = owned
        .each_ref()
        .map(|(name, bytes)| (std::path::PathBuf::from(name), bytes.as_ptr()));
    let actual = crate::scan_owned_dicom_part10_catalog(owned).expect("owned catalog");
    assert_eq!(actual.len(), 2);
    assert_eq!(actual.len(), expected.len());
    for (actual, expected) in actual.into_iter().zip(expected) {
        assert_eq!(
            actual.metadata.series_instance_uid,
            expected.metadata.series_instance_uid
        );
        assert_eq!(actual.metadata.slices.len(), expected.metadata.slices.len());
        for (actual, expected) in actual.metadata.slices.iter().zip(&expected.metadata.slices) {
            assert_eq!(actual.path, expected.path);
            assert_eq!(actual.sop_instance_uid, expected.sop_instance_uid);
            assert_eq!(actual.part10_bytes, expected.part10_bytes);
            let (_, address) = original_addresses
                .iter()
                .find(|(path, _)| *path == actual.path)
                .expect("original payload allocation");
            assert_eq!(
                actual
                    .part10_bytes
                    .as_deref()
                    .expect("retained bytes")
                    .as_ptr(),
                *address
            );
        }
        let decode = |series| {
            crate::decode_dicom_series(series, &crate::DicomReadBudget::DEFAULT)
                .expect("catalog selection decodes")
        };
        let actual = decode(actual);
        let expected = decode(expected);
        assert_eq!(actual.shape, expected.shape);
        assert_eq!(actual.volume, expected.volume);
    }
}

#[test]
fn missing_invalid_and_malformed_batch_members_never_disappear() {
    let valid = instance(Some(SERIES), 1, 11);
    for invalid in [
        instance(None, 2, 13),
        instance(Some(""), 2, 13),
        instance(Some("2.25.A"), 2, 13),
        instance(Some("2.025.1"), 2, 13),
    ] {
        let error = scan_dicom_part10_bytes(&[("valid", &valid), ("invalid", &invalid)])
            .expect_err("invalid identity");
        assert!(format!("{error:#}").contains("SeriesInstanceUID"));
    }
    let error = scan_dicom_part10_bytes(&[("valid", &valid), ("broken", &[0, 1, 2])])
        .expect_err("malformed member");
    assert!(format!("{error:#}").contains("failed to parse DICOM byte payload"));
}
