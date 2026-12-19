//! Public API bridge for the independent nibabel oracle.
use anyhow::{ensure, Context, Result};
use coeus_core::SequentialBackend;
use ritk_nifti::{
    read_nifti, read_nifti_labels, write_nifti, write_nifti2, write_nifti2_labels,
    write_nifti_labels, NiftiDocument, NiftiVersion,
};
use std::fs;
use std::path::Path;
use std::process::Command;

fn oracle(stage: &str, root: &Path) -> Result<()> {
    let status = Command::new("python3")
        .arg("tests/oracle.py")
        .arg(stage)
        .arg(root)
        .status()?;
    ensure!(status.success(), "nibabel {stage} failed");
    Ok(())
}

#[test]
#[ignore = "requires pinned numpy and nibabel in the interoperability job"]
fn nibabel_round_trip() -> Result<()> {
    let temp = tempfile::tempdir()?;
    oracle("generate", temp.path())?;
    let cases = fs::read_to_string(temp.path().join("cases"))?;
    for name in cases.lines() {
        check_case(&temp.path().join(name)).with_context(|| name.to_owned())?;
    }
    oracle("verify", temp.path())
}

fn check_case(dir: &Path) -> Result<()> {
    let path = dir.join("in.nii.gz");
    if dir.join("invalid").exists() {
        ensure!(read_nifti(&path, &SequentialBackend).is_err());
        return Ok(());
    }
    let image = read_nifti(&path, &SequentialBackend)?;
    let doc = NiftiDocument::read(&path)?;
    let h = doc.header();
    let output = dir.join("image.nii");
    match h.version {
        NiftiVersion::One => write_nifti(output, &image, &SequentialBackend)?,
        NiftiVersion::Two => write_nifti2(output, &image, &SequentialBackend)?,
    }
    if dir.join("repair").exists() {
        ensure!(doc.to_stored_series().is_err());
        return Ok(());
    }
    fs::write(
        dir.join("header"),
        format!(
            "{:?} {:?} {} {} {} {} {} {} {} {}",
            h.dimensions,
            h.pixel_dimensions,
            h.datatype_code,
            h.bits_per_sample,
            h.voxel_offset,
            h.qform_code,
            h.sform_code,
            h.xyzt_units,
            h.scl_slope,
            h.scl_inter
        ),
    )?;
    doc.write(dir.join("copy.nii"))?;
    let series = doc.to_stored_series()?;
    NiftiDocument::from_stored_series("nifti", &series, h.version, [])?
        .write(dir.join("stored.nii"))?;
    if h.datatype_code == 768 {
        let (labels, shape) = read_nifti_labels(&path)?;
        let output = dir.join("labels.nii");
        let identity = [1., 0., 0., 0., 1., 0., 0., 0., 1.];
        match h.version {
            NiftiVersion::One => {
                write_nifti_labels(output, &labels, shape, [0.; 3], [1.; 3], identity)?;
            }
            NiftiVersion::Two => {
                write_nifti2_labels(output, &labels, shape, [0.; 3], [1.; 3], identity)?;
            }
        }
    } else if matches!(h.datatype_code, 256 | 1024 | 1280 | 64) {
        ensure!(read_nifti_labels(&path).is_err());
    }
    Ok(())
}
