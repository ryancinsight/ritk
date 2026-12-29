//! Keep this as the only test in its binary. The heap counters are process-wide.
use anyhow::Result;
use coeus_core::SequentialBackend;
use ritk_core::alloc_probe::{allocations_during, peak_bytes_during, PeakTrackingAllocator};
use ritk_nifti::read_nifti_from_bytes;
use std::hint::black_box;
use std::io::Write;

#[global_allocator]
static ALLOCATOR: PeakTrackingAllocator = PeakTrackingAllocator;

const VOXELS: usize = 128 * 128 * 128;

fn measure(input: &[u8], expected: f32) -> Result<(usize, usize)> {
    let read = || read_nifti_from_bytes(black_box(input), &SequentialBackend);
    drop(read()?);
    let (_, idle) = peak_bytes_during(|| ());
    let ((image, count), peak) = peak_bytes_during(|| allocations_during(read));
    let image = image?;
    let pixels = image.data_slice().expect("host volume");
    assert_eq!(pixels.len(), VOXELS);
    assert_eq!(pixels[VOXELS - 1], expected);
    Ok((count, peak.checked_sub(idle).expect("live heap baseline")))
}

#[test]
fn calibration_has_no_extra_volume_or_per_sample_allocations() -> Result<()> {
    for (code, width) in [
        (2_i16, 1_usize),
        (256, 1),
        (4, 2),
        (512, 2),
        (8, 4),
        (768, 4),
        (16, 4),
        (1024, 8),
        (1280, 8),
        (64, 8),
    ] {
        // Keep the independent NIfTI-2 geometry, omit extensions, and
        // replace the payload with a volume of zeros of the given type.
        let mut input = vec![0; 544 + width * VOXELS];
        input[..540].copy_from_slice(&include_bytes!("fixtures/nibabel/nifti2-le.nii")[..540]);
        input[12..14].copy_from_slice(&code.to_le_bytes());
        input[14..16].copy_from_slice(&((8 * width) as i16).to_le_bytes());
        for dim in input[24..48].chunks_exact_mut(8) {
            dim.copy_from_slice(&128_i64.to_le_bytes());
        }
        input[168..176].copy_from_slice(&544_i64.to_le_bytes());
        input[176..184].copy_from_slice(&1_f64.to_le_bytes());
        input[184..192].copy_from_slice(&0_f64.to_le_bytes());
        let identity = measure(&input, 0.0)?;
        input[184..192].copy_from_slice(&(-1024_f64).to_le_bytes());
        let calibrated = measure(&input, -1024.0)?;
        writeln!(std::io::stdout().lock(), "datatype={code} (allocations, peak bytes) identity={identity:?} calibrated={calibrated:?}")?;
        assert!(calibrated.0 <= identity.0, "extra allocations for {code}");
        // One f32 result plus 64 KiB for fixed reader and backend metadata.
        assert!(
            calibrated.1 <= VOXELS * size_of::<f32>() + 65536,
            "peak for {code}"
        );
    }
    Ok(())
}
