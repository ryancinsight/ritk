//! Cross-check viewer selections, thumbnails and the three central planes.
//! Reference hashes cover concatenated depth/row/column slices as f32 LE.
use super::*;

fn verify(root: &Path, shape: [usize; 3], hashes: [u64; 2], objects: usize) -> Result<()> {
    let tree = crate::dicom::loader::scan_folder_for_series(root)?;
    let mut browser = SeriesBrowser::from_tree(&tree, None)?;
    assert_eq!(browser.choices.len(), 2);
    let study = browser.choices[0].study_uid.as_deref().expect("study");
    assert_eq!(browser.study_choices(study).count(), objects);
    for (index, expected) in hashes.into_iter().enumerate() {
        assert!(browser.thumbnail(index).is_some());
        let info = &browser.choices[index].acquisition;
        let active = SeriesBrowser::from_tree_keeping(&tree, Some(info))?;
        assert_eq!(active.active_index, index);
        let volume = crate::dicom::loader::load_volume_from_series_info(info)?;
        assert_eq!(volume.shape, shape);
        assert!(volume.measurement_slice_spacing().is_some());
        assert!(volume.measurement_pixel_spacing().is_some());
        let mut hash = 0xcbf29ce484222325_u64;
        for (axis, length) in shape.into_iter().enumerate() {
            let (plane, _, _) = volume.extract_slice(axis, length / 2);
            for byte in plane.iter().flat_map(|n| n.to_le_bytes()) {
                hash = (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3);
            }
        }
        assert_eq!(hash, expected);
    }
    Ok(())
}

#[test]
#[ignore = "set DCM_QA_ENH to neurolabusc/dcm_qa_enh checkout 5b42d0a"]
fn enhanced_mr_public_viewer() -> Result<()> {
    // pydicom frames partitioned by dimension tuple, ordered by projected position.
    let input = PathBuf::from(std::env::var("DCM_QA_ENH")?).join("In/Philips/IM_0006_T1.dcm");
    let dir = tempdir()?;
    std::fs::copy(input, dir.path().join("mr.dcm"))?;
    verify(
        dir.path(),
        [32, 256, 256],
        [0xa3403bcb83693939, 0xdf72c08c2580b6d5],
        1,
    )
}

#[test]
#[ignore = "set DCM_QA_ORIENTATION to neurolabusc/dcm_qa In/Orientation/sag at 8215e3e"]
fn mosaic_mr_public_viewer() -> Result<()> {
    // NIfTI reference, axes transposed into ZYX and row order reversed.
    let dir = PathBuf::from(std::env::var("DCM_QA_ORIENTATION")?).join("sagdesc35");
    verify(
        &dir,
        [35, 64, 64],
        [0x0a9a532bf978f4c0, 0x9b04305db5cccafd],
        2,
    )
}
