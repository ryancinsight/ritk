//! Embedded media indexes and non-spatial captures.
use super::super::super::scan::{scan_dicom_files, scan_dicom_path};
use super::fixtures::{instance, SERIES};
use crate::DicomStudyCatalog;

#[test]
fn embedded_directory_index_and_coincident_ct_are_browsable() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    super::fixtures::index(&root.join("DIRFILE"), &["ONE", "TWO"]);
    std::fs::write(root.join("ONE"), instance(Some(SERIES), 1, 17))?;
    std::fs::write(
        root.join("TWO"),
        super::fixtures::image_instance(
            Some(SERIES),
            2,
            19,
            "1.2.840.10008.5.1.4.1.1.2",
            "CT",
            [10, 20, 2],
            None,
        ),
    )?;
    let catalog = DicomStudyCatalog::scan(root)?;
    assert_eq!(catalog.series().len(), 2);
    for entry in catalog.series() {
        assert!(entry
            .stack_qualifier()
            .expect("label")
            .contains("same-position"));
        assert_eq!(scan_dicom_files(&entry.file_paths)?.num_slices, 1);
    }
    std::fs::write(root.join("TWO"), instance(Some(SERIES), 2, 19))?;
    assert_eq!(scan_dicom_path(root)?.num_slices, 2);
    assert_eq!(
        DicomStudyCatalog::scan(root)?
            .select(SERIES)?
            .instance_count(),
        2
    );
    Ok(())
}
