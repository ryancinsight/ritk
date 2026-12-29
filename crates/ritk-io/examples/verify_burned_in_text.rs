//! Run the pinned Microsoft Presidio DICOM evaluation set locally.
//! See docs/manual/development.md for acquisition and coordinate conventions.
use anyhow::{ensure, Context, Result};
use ritk_dicom::dataset::{DicomFile, DicomTag};
use ritk_io::format::dicom::anonymize::{
    anonymize_dicom_selection_with_text_masking, AnonymizationProfile, AnonymizeOptions,
};
use sha2::{Digest, Sha256};
use std::{
    io::Write,
    ops::ControlFlow,
    path::{Path, PathBuf},
};

const INPUTS: [&str; 4] = [
    "1645958309240d9347eae7336fbf1a137f50ebdab4513fbf2490fe0369b257d0",
    "dfee2e58ee6908634a8db12f86f58a7b479a77035e336b7a3875d7c9060bd7b1",
    "341522720629bb7ba188dd6df3a0e9f5ba3392cc43502f5454c0c62d6eadaa20",
    "deb349191f6bc1f089b8eec7eb93eaaf4cdf30e046b6f6c89c8567242867f353",
];
const KEY: &str = "ba00061aff1292813fea79718aec5c3618455398fc4c84fa5b35bfec17189eaf";
const PADDING: usize = 25;

fn checked(path: &Path, hash: &str) -> Result<Vec<u8>> {
    let bytes = std::fs::read(path)?;
    ensure!(
        format!("{:x}", Sha256::digest(&bytes)) == hash,
        "unexpected evaluation file"
    );
    Ok(bytes)
}

fn annotations(labels: &[serde_json::Value], width: usize, area: usize) -> Result<Vec<bool>> {
    let mut required = vec![false; area];
    for label in labels {
        let number = |k: &str| -> Result<usize> {
            Ok(usize::try_from(
                label[k].as_u64().context("missing coordinate")?,
            )?)
        };
        let x = number("left")?.checked_sub(PADDING).context("bad x")?;
        let y = number("top")?.checked_sub(PADDING).context("bad y")?;
        let (w, h) = (number("width")?, number("height")?);
        ensure!(w > 0 && h > 0 && x + w <= width && y + h <= area / width);
        for row in y..y + h {
            required[row * width + x..row * width + x + w].fill(true);
        }
    }
    Ok(required)
}

fn main() -> Result<()> {
    let root = PathBuf::from(
        std::env::args_os()
            .nth(1)
            .context("supply the Presidio sample_data directory")?,
    );
    let key: serde_json::Value =
        serde_json::from_slice(&checked(&root.join("ground_truth.json"), KEY)?)?;
    let tag = DicomTag::new(0x7fe0, 0x10);
    // Original stored endpoints derived independently from these four fixed
    // files: inverted 10-bit CR, 14-bit DX, signed 16-bit CT, 12-bit DX.
    let black = [1023, 0, 0x8000_u16, 0];
    let mut count = 0;
    for (i, hash) in INPUTS.iter().enumerate() {
        let name = format!("{i}_ORIGINAL.dcm");
        let input = root.join(&name);
        let labels = key[format!("sample_data/{name}")]
            .as_array()
            .context("missing boxes")?;
        let source = DicomFile::parse(
            checked(&input, hash)?.into(),
            &ritk_dicom::ParseBudget::DEFAULT,
        )?;
        let width = usize::from(source.element(ritk_dicom::tags::COLUMNS)?.to_num::<u16>()?);
        let original = source.element(tag)?.to_bytes()?;
        let area = original.len() / 2;
        let required = annotations(labels, width, area)?;
        let out = tempfile::tempdir()?;
        let options = AnonymizeOptions::with_fresh_salt(AnonymizationProfile::BasicReplaceUids)?;
        let (written, masked) = anonymize_dicom_selection_with_text_masking(
            &root,
            &[&input],
            out.path(),
            &options,
            |_| ControlFlow::Continue(()),
        )?;
        ensure!(written.instances_written == 1 && masked.frames == 1 && masked.regions > 0);
        let copy = DicomFile::open(out.path().join("000001.dcm"))?;
        let after = copy.element(tag)?.to_bytes()?;
        ensure!(original.len() == after.len());
        let mut outside = 0;
        let mut changed = 0;
        for (idx, (a, b)) in original
            .chunks_exact(2)
            .zip(after.chunks_exact(2))
            .enumerate()
        {
            if required[idx] || a != b {
                ensure!(
                    b == black[i].to_le_bytes(),
                    "unexpected pixel in case {i} at {idx}"
                );
            }
            if a != b {
                changed += 1;
                outside += usize::from(!required[idx]);
            }
            let (x, y) = (idx % width, idx / width);
            if (width / 4..3 * width / 4).contains(&x)
                && (area / width / 4..3 * (area / width) / 4).contains(&y)
            {
                ensure!(a == b, "central control changed in case {i}");
            }
        }
        ensure!(changed > outside, "no change inside ground truth");
        count += labels.len();
        writeln!(std::io::stdout(),"Case {i} | {} boxes covered | {changed}/{area} changed | {outside} changes outside boxes",labels.len())?;
    }
    ensure!(count == 19, "incomplete ground truth");
    Ok(())
}
