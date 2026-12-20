//! Same binary source is built at #1679 and at the candidate on one runner.
use anyhow::Result;
use ritk_core::alloc_probe::{allocations_during, peak_bytes_during, PeakTrackingAllocator};
use ritk_nifti::NiftiDocument;
use std::hint::black_box;
use std::io::Write;
use std::time::Instant;

#[global_allocator]
static ALLOCATOR: PeakTrackingAllocator = PeakTrackingAllocator;

const SAMPLES: usize = 128 * 128 * 64 * 4;
const LARGE: usize = 32 * 1024 * 1024;
const MANY: usize = 16_384;

fn fixture(blocks: usize, block_size: usize) -> Vec<u8> {
    let offset = 544 + blocks * block_size;
    let mut bytes = vec![0; offset + SAMPLES];
    bytes[..4].copy_from_slice(&540_i32.to_le_bytes());
    bytes[4..12].copy_from_slice(b"n+2\0\r\n\x1a\n");
    bytes[12..14].copy_from_slice(&16_i16.to_le_bytes());
    bytes[14..16].copy_from_slice(&32_i16.to_le_bytes());
    for (i, dim) in [3_i64, 128, 128, 64, 1, 1, 1, 1].into_iter().enumerate() {
        bytes[16 + i * 8..24 + i * 8].copy_from_slice(&dim.to_le_bytes());
        bytes[104 + i * 8..112 + i * 8].copy_from_slice(&1_f64.to_le_bytes());
    }
    bytes[168..176].copy_from_slice(&(offset as i64).to_le_bytes());
    bytes[176..184].copy_from_slice(&1_f64.to_le_bytes());
    bytes[500..504].copy_from_slice(&2_i32.to_le_bytes());
    bytes[540] = u8::from(blocks != 0);
    for block in bytes[544..offset].chunks_exact_mut(block_size.max(1)) {
        block[..4].copy_from_slice(&(block_size as i32).to_le_bytes());
        block[4..8].copy_from_slice(&4242_i32.to_le_bytes());
        block[8..].fill(0x5a);
    }
    bytes
}

fn measured<T>(body: impl FnOnce() -> T) -> (T, usize, usize) {
    let (_, idle) = peak_bytes_during(|| ());
    let ((value, allocations), peak) = peak_bytes_during(|| allocations_during(body));
    (value, peak.saturating_sub(idle), allocations)
}

#[test]
#[ignore = "run on a dedicated release benchmark process"]
fn extension_memory() -> Result<()> {
    let mode = std::env::var("NIFTI_EXTENSION_MODE")?;
    let (blocks, block_size) = match mode.as_str() {
        "none" => (0, 16),
        "large" => (1, LARGE),
        "many" => (MANY, 32),
        _ => anyhow::bail!("unknown extension workload {mode}"),
    };
    let input = fixture(blocks, block_size);
    let construct = || NiftiDocument::from_bytes(black_box(&input));
    // Warm allocator and parser before measurements.
    black_box(construct()?);
    let (doc, document_peak, document_allocs) = measured(construct);
    let doc = doc?;
    assert_eq!(doc.uncompressed_bytes(), input);
    assert_eq!(doc.metadata().extensions.len(), blocks);

    let (clone, clone_peak, clone_allocs) = measured(|| black_box(doc.clone()));
    assert_eq!(clone.uncompressed_bytes(), input);
    drop(clone);
    let (metadata, metadata_peak, metadata_allocs) = measured(|| black_box(doc.metadata().clone()));
    assert_eq!(metadata.extensions.len(), blocks);
    drop(metadata);

    let dir = tempfile::tempdir()?;
    let hdr = dir.path().join("extension.hdr");
    let img = dir.path().join("extension.img");
    let (written, pair_peak, pair_allocs) = measured(|| doc.write_pair(&hdr, &img));
    written?;
    // Verify exact normalized framing and sample bytes outside measurement.
    let read_back = NiftiDocument::read(hdr)?;
    assert_eq!(read_back.uncompressed_bytes(), input);
    drop(read_back);

    let mut times = [0_u128; 5];
    for time in &mut times {
        let start = Instant::now();
        for _ in 0..8 {
            black_box(construct()?);
        }
        *time = start.elapsed().as_nanos() / 8;
    }
    times.sort_unstable();
    writeln!(
        std::io::stdout().lock(),
        "EXTENSION_MEMORY {mode} {} {document_peak} {document_allocs} \
         {clone_peak} {clone_allocs} {metadata_peak} {metadata_allocs} \
         {pair_peak} {pair_allocs} {}",
        input.len(),
        times[2],
    )?;
    Ok(())
}
