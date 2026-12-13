//! Public CT regression corpus at neurolabusc/dcm_qa_ct, revision 8209e86.
//! Set DCM_QA_CT to the checkout root. No downloads during normal tests.

use super::super::{load_volume_from_path, load_volume_from_series_info, scan_folder_for_series};
use anyhow::{Context, Result};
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
