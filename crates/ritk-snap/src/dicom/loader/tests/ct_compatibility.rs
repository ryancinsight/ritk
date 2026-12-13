//! Public CT regression corpus at neurolabusc/dcm_qa_ct, revision 8209e86.
//! Set DCM_QA_CT to the checkout root. No downloads during normal tests.

use super::super::{load_volume_from_path, load_volume_from_series_info, scan_folder_for_series};
use anyhow::{Context, Result};
use ritk_io::format::dicom::StandaloneCt;
use std::path::PathBuf;

#[test]
#[ignore = "requires DCM_QA_CT"]
fn downloadable_ct_geometry() -> Result<()> {
    let root = PathBuf::from(std::env::var_os("DCM_QA_CT").context("set DCM_QA_CT")?).join("In");
    let phantom = load_volume_from_path(
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../test_data/3_head_ct_mridir/DICOM"),
    )?;
    assert_eq!(phantom.shape, [409, 512, 512]);
    assert!(phantom
        .metadata
        .as_ref()
        .context("phantom metadata")?
        .slice_sources
        .is_none());
    drop(phantom);
    for (path, shape) in [
        ("GE", [37, 611, 512]),
        ("Philips/S21610/S2010", [54, 600, 512]),
        ("Philips/S21610/S3010", [58, 612, 512]),
        ("Philips/S21570/S2010", [28, 512, 512]),
        ("Philips/S21570/S2020", [140, 512, 512]),
        ("Philips/S21570/S2030", [140, 512, 512]),
        ("Philips/S21570/S1000", [1, 256, 512]),
        ("Philips/S21610/S1000", [1, 256, 512]),
    ] {
        let tree = scan_folder_for_series(root.join(path))?;
        assert_eq!(tree.iter_series().count(), 1, "{path}");
        let v = load_volume_from_series_info(
            &tree.iter_series().next().context("CT stack")?.acquisition,
        )?;
        assert_eq!(v.shape, shape, "{path}");
        assert_eq!(
            v.load_status(String::new()).contains("tilt corrected"),
            shape[1] > 512
        );
        assert!(v.data.iter().any(|&sample| sample != 0.));
    }
    for (path, count) in [
        ("Synthetic/overlay_4d", 2),
        ("Philips/S21570/S4010", 6),
        ("Philips/S21610/S4010", 5),
    ] {
        let tree = scan_folder_for_series(root.join(path))?;
        assert_eq!(tree.iter_series().count(), count, "{path}");
        for entry in tree.iter_series() {
            assert_eq!(
                load_volume_from_series_info(&entry.acquisition)?.shape[0],
                1
            );
        }
    }
    for case in std::fs::read_dir(root.join("Synthetic"))? {
        let path = case?.path();
        let name = path
            .file_name()
            .and_then(|s| s.to_str())
            .context("synthetic name")?;
        if name == "overlay_4d" {
            continue;
        }
        let v = load_volume_from_path(&path)?;
        if name.starts_with("unequal") {
            assert_eq!(v.shape, [8, 4, 4]);
            assert_eq!(
                v.reconstructed_slice_label(0, 1),
                Some("Interpolated slice")
            );
        } else if name.ends_with("_0") {
            assert_eq!(v.shape, [3, 4, 4]);
            assert_eq!(v.spacing, [2., 1., 1.]);
        } else {
            let depth = if name.contains("nospacing") || name.contains("enhanced") {
                3
            } else {
                4
            };
            assert_eq!(v.shape, [depth, depth + 3, 4], "{name}");
            assert!((v.spacing[0] - 2. * 20_f64.to_radians().cos()).abs() < 1e-8);
            assert_eq!(
                v.reconstructed_slice_label(0, 0),
                Some("Tilt-corrected slice")
            );
            assert!(v.exact_stored_value([0, 0, 0]).is_none());
            for z in 0..depth {
                let k = if name.contains("ffs") {
                    depth - 1 - z
                } else {
                    z
                };
                let index = (z * v.shape[1] + 3) * 4 + 1;
                assert_eq!(v.padding.is_padding(index), Some(false), "{name} {z}");
                assert_eq!(v.data[index], (100 + k) as f32, "{name} {z}");
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires GDCM_DATA pointing to GDCMData 9b38ac7"]
fn gdcm_standalone_ct() -> Result<()> {
    let root = PathBuf::from(std::env::var_os("GDCM_DATA").context("set GDCM_DATA")?);
    let folder = tempfile::tempdir()?;
    for (name, warning, sum) in [
        ("CT-MONO2-8-abdo.dcm", "Invalid series UID", 13856308.),
        ("CT-MONO2-12-lomb-an2.acr", "ACR-NEMA 2.0", -805697.),
    ] {
        let bytes = std::fs::read(root.join(name))?;
        assert!(StandaloneCt::is_candidate(&bytes), "{name}");
        let path = folder.path().join(name);
        std::fs::write(&path, &bytes)?;
        let dropped = super::super::load_volume_from_bytes(name, &bytes)?;
        assert_eq!(dropped.shape, [1, 512, 512]);
        assert_eq!(
            dropped.data.iter().copied().map(f64::from).sum::<f64>(),
            sum
        );
        assert!(dropped.load_status(String::new()).contains(warning));
        assert_eq!(load_volume_from_path(&path)?.data, dropped.data);
        assert_eq!(
            super::super::load_volume_from_dicom_instance(&path)?.data,
            dropped.data
        );
        assert_eq!(std::fs::read(&path)?, bytes);
    }
    let tree = scan_folder_for_series(folder.path())?;
    assert_eq!(tree.total_series(), 2);
    for entry in tree.iter_series() {
        let volume = load_volume_from_series_info(&entry.acquisition)?;
        assert_eq!(volume.shape, [1, 512, 512]);
        assert!(volume
            .metadata
            .context("CT metadata")?
            .series_instance_uid
            .is_none());
    }
    Ok(())
}

#[test]
fn standalone_ct_does_not_group_invalid_series_ids() -> Result<()> {
    use super::fixtures::{write_study, SAMPLES, SERIES_UID};
    let root = tempfile::tempdir()?;
    let original = write_study(root.path(), "CT", SERIES_UID, &SAMPLES)?;
    let single = tempfile::tempdir()?;
    let mut files = Vec::new();
    for (name, mut bytes) in original {
        let expected = super::super::load_volume_from_bytes(&name, &bytes)?;
        assert!(!StandaloneCt::is_candidate(&bytes));
        let start = bytes
            .windows(4)
            .position(|w| w == [0x20, 0, 0x0e, 0])
            .context("series UID tag")?
            + 8;
        assert_eq!(
            &bytes[start..start + SERIES_UID.len()],
            SERIES_UID.as_bytes()
        );
        bytes[start] = b'X';
        assert!(StandaloneCt::is_candidate(&bytes));
        assert!(ritk_io::scan_dicom_part10_bytes(&[(&name, &bytes)]).is_err());
        let path = single.path().join(&name);
        std::fs::write(&path, &bytes)?;
        let v = load_volume_from_path(&path)?;
        assert_eq!(v.data, expected.data);
        assert!(v.load_status(String::new()).contains("Invalid series UID"));
        assert!(v
            .metadata
            .context("CT metadata")?
            .series_instance_uid
            .is_none());
        files.push((name, bytes));
    }
    let borrowed = files
        .iter()
        .map(|(name, data)| (name.clone(), data.as_slice()))
        .collect::<Vec<_>>();
    assert!(super::super::load_dicom_series_from_named_bytes(&borrowed).is_err());
    assert!(load_volume_from_path(single.path()).is_err());
    let tree = scan_folder_for_series(single.path())?;
    assert_eq!(tree.total_series(), 3);
    for entry in tree.iter_series() {
        assert_eq!(entry.acquisition.instance_count(), 1);
        assert_eq!(
            load_volume_from_series_info(&entry.acquisition)?.shape[0],
            1
        );
    }
    assert!(tree.find_by_uid("").is_none());
    std::fs::write(single.path().join("DICOMDIR"), b"invalid index")?;
    assert!(load_volume_from_path(single.path().join(&files[0].0)).is_err());
    Ok(())
}
