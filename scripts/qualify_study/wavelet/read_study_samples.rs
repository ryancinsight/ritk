//! Reference reader for the signed, single-frame MRI-DIR verification fixtures.
//! Only open compressed sources. Do not call the anonymizer or the DICOM writer.
use anyhow::{ensure, Context, Result};
use ritk_dicom::{
    dataset::DicomFile, DecodeFrameRequest, NativeBackend, PixelDecodeBackend, PixelLayout,
    PixelSignedness, TransferSyntaxKind,
};
use std::{env, fs, path::PathBuf};
use tracing::info_span;

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
        .with_writer(std::io::stderr)
        .init();
    let arrange = info_span!("arrange").entered();
    let mut args = env::args_os().skip(1);
    let source = args.next().context("source folder")?;
    let output = PathBuf::from(args.next().context("reference folder")?);
    ensure!(args.next().is_none(), "unexpected argument");
    fs::create_dir(&output)?;
    // The Python reader checks the source layout on every file. Neither
    // apply modality rescale nor replace padding when comparing stored codes.
    let layout = PixelLayout {
        rows: 512,
        cols: 512,
        samples_per_pixel: 1,
        bits_allocated: 16,
        bits_stored: 16,
        pixel_representation: PixelSignedness::Signed,
        rescale_slope: 1.,
        rescale_intercept: 0.,
    };
    drop(arrange);
    for entry in fs::read_dir(source)? {
        let entry = entry?;
        let act = info_span!("act", file = ?entry.file_name()).entered();
        let file = DicomFile::open(entry.path())?;
        let syntax = TransferSyntaxKind::from_uid(file.meta().transfer_syntax());
        ensure!(
            matches!(
                syntax,
                TransferSyntaxKind::Jpeg2000Lossless
                    | TransferSyntaxKind::Jpeg2000Lossy
                    | TransferSyntaxKind::JpegLsLossy
            ),
            "unexpected compression"
        );
        let decoded = NativeBackend::decode_frame(
            &file,
            DecodeFrameRequest {
                frame_index: 0,
                transfer_syntax: syntax,
                stored_padding: None,
                layout,
            },
        )?;
        drop(act);
        let _check = info_span!("assert", file = ?entry.file_name()).entered();
        ensure!(decoded.pixels.len() == 512 * 512, "incomplete frame");
        // Preserve the entire native decoder result. The separate verifier
        // compares it directly with signed integer words read by pydicom.
        let bytes: Vec<_> = decoded
            .pixels
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        fs::write(output.join(entry.file_name()), bytes)?;
    }
    Ok(())
}
