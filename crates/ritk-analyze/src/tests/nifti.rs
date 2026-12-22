use super::{analyze_header, read_analyze, Result, SequentialBackend, DT_FLOAT};
use tempfile::tempdir;

#[test]
fn analyze_reader_identifies_paired_nifti_header() -> Result<()> {
    let directory = tempdir()?;
    let mut header = analyze_header(DT_FLOAT, 32, [1, 1, 1]);
    header[344..348].copy_from_slice(b"ni1\0");

    for (name, extension_indicator) in [("exact", false), ("extended", true)] {
        let path = directory.path().join(format!("paired-nifti-{name}.hdr"));
        let mut paired_header = header.to_vec();
        if extension_indicator {
            paired_header.extend_from_slice(&[0; 4]);
        }
        std::fs::write(&path, paired_header)?;
        std::fs::write(path.with_extension("img"), 1.0_f32.to_le_bytes())?;

        let error = read_analyze(&path, &SequentialBackend)
            .expect_err("paired NIfTI must not be decoded as Analyze 7.5")
            .to_string();
        assert!(
            error.contains("paired NIfTI-1") && error.contains("ritk_nifti::read_nifti"),
            "unexpected error for {name} paired header: {error}"
        );
    }

    let path = directory.path().join("paired-two.hdr");
    let mut two = [0_u8; 540];
    two[..4].copy_from_slice(&540_i32.to_be_bytes());
    two[4..12].copy_from_slice(b"ni2\0\r\n\x1a\n");
    std::fs::write(&path, two)?;
    let error = read_analyze(&path, &SequentialBackend)
        .expect_err("paired NIfTI-2 must be routed to the NIfTI reader")
        .to_string();
    assert!(error.contains("paired NIfTI-2") && error.contains("ritk_nifti::read_nifti"));
    Ok(())
}
