//! Reference planes from pydicom stored pixels, projected IPP and per-image
//! rescale. FNV-1a covers the three concatenated center planes as f32 LE.
use super::super::{load_volume_from_series_info, scan_folder_for_series};
use anyhow::Result;
use std::path::{Path, PathBuf};

fn check(path: &Path, expected: &[u64], warning: &str) -> Result<()> {
    let tree = scan_folder_for_series(path)?;
    assert_eq!(tree.total_series(), expected.len());
    let mut actual = Vec::new();
    for entry in tree.iter_series() {
        let v = load_volume_from_series_info(&entry.acquisition)?;
        assert!(v.load_status(String::new()).contains(warning));
        let mut hash = 0xcbf2_9ce4_8422_2325_u64;
        for (axis, size) in v.shape.into_iter().enumerate() {
            let (plane, _, _) = v.extract_slice(axis, size / 2);
            for byte in plane.iter().flat_map(|x| x.to_le_bytes()) {
                hash = (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
            }
        }
        actual.push(hash);
    }
    actual.sort_unstable();
    let mut reference = expected.to_vec();
    reference.sort_unstable();
    assert_eq!(actual, reference);
    Ok(())
}

#[test]
#[ignore = "DICOM2NIFTI_DATA points at icometrix/dicom2nifti tests/data d68253e"]
fn repeated_grids_and_sw_phase() -> Result<()> {
    let root = PathBuf::from(std::env::var("DICOM2NIFTI_DATA")?);
    for suffix in ["", "_implicit"] {
        let run = |name: &str, hashes: &[u64]| {
            check(
                &root.join(format!("{name}/001{suffix}")),
                hashes,
                "inferred repeat",
            )
        };
        // These fixtures have distinct pixel payloads across encodings.
        if suffix == "_implicit" {
            run("ge/fmri", &[0xb2dd_08c5_c7af_7435, 0xdecd_7817_acfb_e5cb])?;
            run("ge/dti", &[0x6ead_f0d2_f74b_8f5b, 0x6096_60de_ee5e_b96c])?;
            run(
                "philips/fmri",
                &[
                    0x67fc_f554_b2fd_dfc2,
                    0x9e01_43e7_361d_487f,
                    0x5e99_f00d_a74c_5e3c,
                    0x4e83_6de4_3700_1c37,
                ],
            )?;
            continue;
        }
        run("ge/fmri", &[0x4481_575f_2530_88f0, 0x35a3_0cc9_8bb1_aef1])?;
        run("ge/dti", &[0x288e_090d_d869_517d, 0x92e0_0907_d90b_91e9])?;
        run(
            "philips/fmri",
            &[
                0x6a1f_e725_78ec_0372,
                0xc367_1707_c88a_08e2,
                0x451c_23b6_3a50_55ed,
                0x47f5_c5c7_10c7_7c18,
            ],
        )?;
    }
    check(
        &root.join("philips/anatomical/002"),
        &[0xd59d_27f2_0add_e4d9, 0x3d04_1ba4_3891_4225],
        "Split MR",
    )
}

#[test]
#[ignore = "MAGDEBURG_MR points to dcm_qa_philips In/Magdeburg_2014/fmri 1a851fb"]
fn single_frame_temporal_identifiers() -> Result<()> {
    check(
        Path::new(&std::env::var("MAGDEBURG_MR")?),
        &[
            0xa338_ef57_a66d_70f7,
            0x7422_bc18_2a37_892e,
            0x7f71_a11a_a3d6_889c,
        ],
        "Split MR",
    )
}

#[test]
#[ignore = "QIN_PET points to the extracted QIN-HEADNECK-01-0139-PET archive"]
fn whole_body_without_injection_date() -> Result<()> {
    check(
        Path::new(&std::env::var("QIN_PET")?),
        &[0xb9c4_c9d1_2103_262d],
        "SUVbw calibration unavailable",
    )
}
