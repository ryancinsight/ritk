//! Public API bridge for the independent nibabel oracle.
use anyhow::{ensure, Context, Result};
use coeus_core::SequentialBackend;
use ritk_nifti::{
    read_nifti, read_nifti_labels, write_nifti, write_nifti2, write_nifti2_labels,
    write_nifti_labels, NiftiDocument, NiftiStoredReadError, NiftiVersion,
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
    let root = temp.path();
    oracle("generate", root)?;
    let cases = fs::read_to_string(root.join("cases"))?;
    for name in cases.lines() {
        check_case(&root.join(name)).with_context(|| name.to_owned())?;
    }
    let series = ritk_nifti::read_nifti_series(root.join("example.nii.gz"), &SequentialBackend)?;
    ritk_nifti::write_nifti_series(root.join("series.nii"), &series, &SequentialBackend)?;
    let v1 = ritk_nifti::read_nifti_series(root.join("example1.img"), &SequentialBackend)?;
    ritk_nifti::write_nifti_series(root.join("series1.hdr"), &v1, &SequentialBackend)?;
    let v2 = ritk_nifti::read_nifti_series(root.join("example2.hdr"), &SequentialBackend)?;
    ritk_nifti::write_nifti2_series(root.join("series2.img.gz"), &v2, &SequentialBackend)?;
    oracle("verify", root)
}

fn check_case(dir: &Path) -> Result<()> {
    let marker = dir.join("pair");
    let (path, suffix) = if marker.exists() {
        let suffix = fs::read_to_string(&marker)?;
        (dir.join(format!("in{suffix}")), suffix)
    } else {
        (dir.join("in.nii.gz"), ".nii".to_owned())
    };
    let destination = |name: &str| dir.join(format!("{name}{suffix}"));
    if dir.join("invalid").exists() {
        let error = read_nifti(&path, &SequentialBackend)
            .err()
            .context("accepted invalid calibration")?;
        ensure!(error.is::<ritk_image_io::CalibrationError>());
        ensure!(matches!(
            NiftiDocument::read(&path)?.to_stored_series(),
            Err(NiftiStoredReadError::Calibration(_))
        ));
        return Ok(());
    }
    let image = read_nifti(&path, &SequentialBackend)?;
    // Inspect the reader directly so inverse writer errors cannot cancel.
    ensure!(image.shape() == [2, 3, 4]);
    let mut grid = Vec::new();
    for row in 0..3 {
        grid.push(image.origin()[row]);
        for col in 0..3 {
            grid.push(image.direction()[(row, col)] * image.spacing()[col]);
        }
    }
    fs::write(dir.join("grid"), format!("{grid:?}"))?;
    let pixels = image.data_slice().context("expected contiguous image")?;
    fs::write(
        dir.join("pixels"),
        pixels
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>(),
    )?;
    let doc = NiftiDocument::read(&path)?;
    let h = doc.header();
    let output = destination("image");
    match h.version {
        NiftiVersion::One => write_nifti(output, &image, &SequentialBackend)?,
        NiftiVersion::Two => write_nifti2(output, &image, &SequentialBackend)?,
    }
    if dir.join("repair").exists() {
        ensure!(matches!(
            doc.to_stored_series(),
            Err(NiftiStoredReadError::Spatial(_))
        ));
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
    doc.write(destination("copy"))?;
    let (image_with_fields, metadata) =
        ritk_nifti::read_nifti_with_metadata(&path, &SequentialBackend)?;
    ritk_nifti::write_nifti_with_metadata(
        destination("meta"),
        &image_with_fields,
        &metadata,
        &SequentialBackend,
    )?;
    let mut edited = metadata;
    edited.annotations.descrip = ritk_nifti::NiftiText::new("edited by RITK")?;
    edited.extensions.remove(0);
    edited.extensions.push(ritk_nifti::NiftiExtension::new(
        6,
        b"edited by ritk, independent payload".to_vec(),
    ));
    ritk_nifti::write_nifti_with_metadata(
        destination("edited"),
        &image_with_fields,
        &edited,
        &SequentialBackend,
    )?;
    if marker.exists() {
        let seed = NiftiDocument::read(destination("image"))?;
        let hdr = dir.join("mixed.hdr.gz");
        let img = dir.join("mixed.img");
        seed.write_pair(&hdr, &img)?;
        doc.replace_pair(&hdr, &img)?;
        ensure!(NiftiDocument::read(&img)? == doc);
    }
    let series = doc.to_stored_series()?;
    let stored = NiftiDocument::from_stored_series("nifti", &series, h.version, [])?;
    stored.write(destination("stored"))?;
    if h.datatype_code == 768 {
        let (labels, shape) = read_nifti_labels(&path)?;
        let output = destination("labels");
        ensure!(shape == [2, 3, 4]);
        let origin = std::array::from_fn(|i| image.origin()[i] as f32);
        let spacing = std::array::from_fn(|i| image.spacing()[i] as f32);
        let direction = std::array::from_fn(|i| image.direction()[(i / 3, i % 3)] as f32);
        match h.version {
            NiftiVersion::One => {
                write_nifti_labels(output, &labels, shape, origin, spacing, direction)?;
            }
            NiftiVersion::Two => {
                write_nifti2_labels(output, &labels, shape, origin, spacing, direction)?;
            }
        }
    } else if matches!(h.datatype_code, 256 | 1024 | 1280 | 64) {
        let error = read_nifti_labels(&path).expect_err("unsupported label type");
        ensure!(format!("{error:#}").contains("label convenience reader does not support"));
    }
    Ok(())
}
