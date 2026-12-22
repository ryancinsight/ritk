//! Shared classic MR catalog boundaries for disk and browser payloads.
use super::fixtures::{image_instance, SERIES};
use crate::{scan_dicom_import_catalog_owned, scan_dicom_path, DicomStudyCatalog};
use anyhow::Result;
use ritk_dicom::{
    dataset::{DicomFile, VR},
    DicomTag, ParseBudget,
};

fn frame(id: u16, z: u16, te: &str, kind: &str) -> Result<Vec<u8>> {
    let source = image_instance(
        Some(SERIES),
        id,
        id,
        "1.2.840.10008.5.1.4.1.1.4",
        "MR",
        [0, 0, z],
        None,
    );
    let mut object = DicomFile::parse(source.into(), &ParseBudget::DEFAULT)?;
    object.put_value(DicomTag::new(0x18, 0x81), VR::DS, te.to_owned());
    object.put_value(
        DicomTag::new(8, 8),
        VR::CS,
        format!("ORIGINAL\\PRIMARY\\{kind}"),
    );
    let mut bytes = Vec::new();
    object.write_all(&mut bytes)?;
    Ok(bytes)
}

#[test]
fn matching_mr_contrasts_keep_their_planes_in_all_catalogs() -> Result<()> {
    for (other, labels) in [
        (("30", "M"), ["TE 10 ms", "TE 30 ms"]),
        (("10", "P"), ["magnitude", "phase"]),
    ] {
        let dir = tempfile::tempdir()?;
        let mut owned = Vec::new();
        for (i, (te, kind)) in [("10", "M"), other].into_iter().enumerate() {
            for z in (0..3).rev() {
                let id = 3 * u16::try_from(i)? + z + 1;
                let bytes = frame(id, z * 2, if id == 1 { "10.00" } else { te }, kind)?;
                std::fs::write(dir.path().join(format!("IM{id}")), &bytes)?;
                owned.push(("IM".to_owned(), bytes.into_boxed_slice()));
            }
        }
        let catalog = DicomStudyCatalog::scan(dir.path())?;
        let mut found = catalog
            .series()
            .iter()
            .filter_map(|s| s.stack_qualifier())
            .collect::<Vec<_>>();
        found.sort();
        assert_eq!(found, labels);
        let dropped = scan_dicom_import_catalog_owned(owned)?;
        assert_eq!(dropped.len(), 2);
        for (i, scan) in dropped.iter().enumerate() {
            let disk = scan_dicom_path(dir.path().join(format!("IM{}", i * 3 + 1)))?;
            assert_eq!(scan.metadata.classic_mr_group.as_deref(), Some(labels[i]));
            assert_eq!(
                scan.metadata.classic_mr_group,
                disk.metadata.classic_mr_group
            );
            assert_eq!(
                scan.metadata.clone_without_part10_bytes().classic_mr_group,
                scan.metadata.classic_mr_group
            );
            assert_eq!(scan.num_slices, 3);
            assert_eq!(disk.num_slices, 3);
            for (j, (a, b)) in disk
                .metadata
                .slices
                .iter()
                .zip(&scan.metadata.slices)
                .enumerate()
            {
                assert_eq!(a.sop_instance_uid, b.sop_instance_uid);
                assert_eq!(a.instance_number, Some(i32::try_from(i * 3 + j + 1)?));
                assert_eq!(a.part10_bytes, b.part10_bytes);
            }
        }
    }
    Ok(())
}

#[test]
fn mr_contrast_requires_complete_repeated_coverage() -> Result<()> {
    for (z, te) in [(6, "30"), (2, ""), (2, "NaN")] {
        let dir = tempfile::tempdir()?;
        for (id, z, echo) in [(1, 0, "10"), (2, 2, "10"), (3, 0, "30"), (4, z, te)] {
            std::fs::write(dir.path().join(format!("IM{id}")), frame(id, z, echo, "M")?)?;
        }
        assert_eq!(DicomStudyCatalog::scan(dir.path())?.series().len(), 1);
    }
    Ok(())
}

#[test]
fn infer_only_complete_mr_repeats_with_consistent_numbering() -> Result<()> {
    for (ids, count) in [
        ([1, 2, 76, 77], 2),
        ([50, 250, 51, 251], 2),
        ([1, 2, 76, 78], 1),
    ] {
        let dir = tempfile::tempdir()?;
        for (id, z) in ids.into_iter().zip([0, 2, 0, 2]) {
            std::fs::write(dir.path().join(format!("IM{id}")), frame(id, z, "10", "M")?)?;
        }
        let catalog = DicomStudyCatalog::scan(dir.path())?;
        assert_eq!(catalog.series().len(), count);
        if count == 2 {
            for series in catalog.series() {
                assert!(series
                    .stack_qualifier()
                    .is_some_and(|s| s.contains("verify grouping")));
                let selected = scan_dicom_path(&series.file_paths[0])?;
                let numbers = selected
                    .metadata
                    .slices
                    .iter()
                    .filter_map(|s| s.instance_number)
                    .collect::<Vec<_>>();
                let expected = ids.map(i32::from);
                assert!(expected.chunks_exact(2).any(|pair| pair == numbers));
            }
        }
    }
    Ok(())
}
