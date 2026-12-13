//! Explicit VR little endian, independent of the RITK writer and decoder.
use super::super::decode_series;
use crate::format::dicom::scan_dicom_directory;

fn element(out: &mut Vec<u8>, tag: (u16, u16), vr: &[u8; 2], data: &[u8]) {
    out.extend(tag.0.to_le_bytes());
    out.extend(tag.1.to_le_bytes());
    out.extend(vr);
    let size = data.len().next_multiple_of(2);
    if matches!(vr, b"OW" | b"OB") {
        out.extend([0, 0]);
        out.extend(u32::try_from(size).expect("fixture length").to_le_bytes());
    } else {
        out.extend(u16::try_from(size).expect("short element").to_le_bytes());
    }
    out.extend(data);
    if size != data.len() {
        out.push(if vr == b"UI" { 0 } else { b' ' });
    }
}

fn raw(z: usize, i: usize) -> i16 {
    i16::try_from((z * 97 + i * 7) % 4096).expect("12 bits") - 2048
}

fn plane(z: usize, rows: u16, cols: u16) -> Vec<u8> {
    let mut out = vec![0; 128];
    out.extend(b"DICM");
    let mut meta = Vec::new();
    let sop = b"1.2.840.10008.5.1.4.1.1.2";
    let uid = format!("2.25.100.{z}");
    element(&mut meta, (2, 1), b"OB", &[0, 1]);
    element(&mut meta, (2, 2), b"UI", sop);
    element(&mut meta, (2, 3), b"UI", uid.as_bytes());
    element(&mut meta, (2, 16), b"UI", b"1.2.840.10008.1.2.1");
    element(&mut meta, (2, 18), b"UI", b"2.25.999");
    element(
        &mut out,
        (2, 0),
        b"UL",
        &u32::try_from(meta.len()).expect("metadata").to_le_bytes(),
    );
    out.extend(meta);
    element(&mut out, (8, 22), b"UI", sop);
    element(&mut out, (8, 24), b"UI", uid.as_bytes());
    element(&mut out, (8, 96), b"CS", b"CT");
    element(&mut out, (32, 13), b"UI", b"2.25.11");
    element(&mut out, (32, 14), b"UI", b"2.25.12");
    element(
        &mut out,
        (32, 50),
        b"DS",
        format!("7\\-3\\{}", 5 + 2 * z).as_bytes(),
    );
    element(&mut out, (32, 55), b"DS", br"1\0\0\0\1\0");
    element(&mut out, (40, 2), b"US", &1u16.to_le_bytes());
    element(&mut out, (40, 4), b"CS", b"MONOCHROME2");
    for (id, val) in [(16, rows), (17, cols)] {
        element(&mut out, (40, id), b"US", &val.to_le_bytes());
    }
    element(&mut out, (40, 48), b"DS", br"0.75\0.5");
    for (id, val) in [(256, 16u16), (257, 16), (258, 15), (259, 1)] {
        element(&mut out, (40, id), b"US", &val.to_le_bytes());
    }
    element(&mut out, (40, 0x1052), b"DS", b"-17");
    element(
        &mut out,
        (40, 0x1053),
        b"DS",
        if z.is_multiple_of(2) { b"0.5" } else { b"2" },
    );
    let bytes: Vec<_> = (0..usize::from(rows) * usize::from(cols))
        .flat_map(|i| raw(z, i).to_le_bytes())
        .collect();
    element(&mut out, (0x7fe0, 16), b"OW", &bytes);
    out
}

#[test]
fn reversed_files_preserve_pixels_and_patient_axes() {
    let dir = tempfile::tempdir().expect("fixture");
    for z in 0..64 {
        std::fs::write(dir.path().join(format!("{z:03}.dcm")), plane(z, 3, 5)).expect("write");
    }
    let mut catalog = scan_dicom_directory(dir.path()).expect("scan");
    assert_eq!(catalog.len(), 1);
    let mut series = catalog.pop().expect("CT");
    series.file_paths.sort();
    series.file_paths.reverse();
    let v = decode_series(&series).expect("decode");
    assert_eq!(v.shape, [64, 3, 5]);
    assert_eq!(v.origin.to_array(), [7., -3., 5.]);
    assert_eq!(v.spacing.to_array(), [2., 0.75, 0.5]);
    for i in 0..3 {
        for j in 0..3 {
            assert_eq!(v.direction[(i, j)], if i + j == 2 { 1. } else { 0. });
        }
    }
    assert_eq!(v.voxels.len(), 64 * 15);
    for (n, x) in v.voxels.iter().enumerate() {
        let z = n / 15;
        let expected =
            f32::from(raw(z, n % 15)) * if z.is_multiple_of(2) { 0.5 } else { 2.0 } - 17.0;
        assert_eq!(x.to_bits(), expected.to_bits(), "voxel {n}");
    }
}

#[test]
fn mapped_cycle_matches_batch_clahe_and_honors_stop_and_failure() {
    use crate::format::dicom::{
        load_native_dicom_series, load_native_dicom_series_mapped, SeriesCancellation,
    };
    use coeus_core::SequentialBackend;
    use ritk_filter::intensity::ClaheFilter;
    let dir = tempfile::tempdir().expect("fixture");
    for z in 0..7 {
        std::fs::write(dir.path().join(format!("{z}.dcm")), plane(z, 11, 17)).expect("write");
    }
    let mut series = scan_dicom_directory(dir.path())
        .expect("scan")
        .pop()
        .expect("series");
    series.file_paths.sort();
    series.file_paths.rotate_left(3);
    let plain = load_native_dicom_series(&series, &SequentialBackend).expect("plain");
    let filter = ClaheFilter::new([2, 3], 4., 32);
    let batch = filter
        .apply_native(&plain, &SequentialBackend)
        .expect("batch");
    let fused = load_native_dicom_series_mapped(
        &series,
        &SequentialBackend,
        &SeriesCancellation::new(),
        |dims, p| filter.apply_plane(dims, p),
    )
    .expect("fused");
    assert!(batch
        .data_slice()
        .expect("batch")
        .iter()
        .map(|x| x.to_bits())
        .eq(fused
            .data_slice()
            .expect("fused")
            .iter()
            .map(|x| x.to_bits())));
    for (rank, slice) in plain
        .data_slice()
        .expect("host")
        .chunks_exact(187)
        .enumerate()
    {
        assert_eq!(
            slice[0],
            f32::from(raw(rank, 0)) * if rank % 2 == 0 { 0.5 } else { 2. } - 17.
        );
    }
    for size in [7, 1] {
        series.file_paths.truncate(size);
        let stop = SeriesCancellation::new();
        let result = load_native_dicom_series_mapped(&series, &SequentialBackend, &stop, |_, _| {
            stop.cancel();
            Ok(())
        });
        assert!(result.is_err());
        let result = load_native_dicom_series_mapped(&series, &SequentialBackend, &stop, |_, _| {
            panic!("pre-cancelled")
        });
        assert!(result.is_err());
        let token = SeriesCancellation::new();
        let failure =
            load_native_dicom_series_mapped(&series, &SequentialBackend, &token, |_, _| {
                anyhow::bail!("mapper failed")
            });
        assert_eq!(
            failure.err().expect("failure").root_cause().to_string(),
            "mapper failed"
        );
        assert!(token.is_cancelled());
    }
}

// PS3.5 Annex G. Encode one literal per row, most significant segment first.
// The fixture is deliberately independent of the production RLE encoder.
#[test]
fn rle_signed_planes_keep_bit_patterns_and_calibration() {
    let dir = tempfile::tempdir().expect("fixture");
    for z in 0..8 {
        let mut file = plane(z, 3, 5);
        let uid = b"1.2.840.10008.1.2.1";
        let start = file
            .windows(uid.len())
            .position(|w| w == uid)
            .expect("explicit VR UID");
        file[start + uid.len() - 1] = b'5';
        file.truncate(file.len() - 30 - 12);
        file.extend([0xe0, 0x7f, 0x10, 0, b'O', b'B', 0, 0, 255, 255, 255, 255]);
        file.extend([0xfe, 0xff, 0, 0xe0, 0, 0, 0, 0]); // Empty basic offset table
        file.extend([0xfe, 0xff, 0, 0xe0, 100, 0, 0, 0]);
        let mut header = [0u8; 64];
        header[0] = 2;
        header[4] = 64;
        header[8] = 82;
        file.extend(header);
        for byte in [1, 0] {
            for y in 0..3 {
                file.push(4);
                for x in 0..5 {
                    file.push(raw(z, 5 * y + x).to_le_bytes()[byte]);
                }
            }
        }
        file.extend([0xfe, 0xff, 0xdd, 0xe0, 0, 0, 0, 0]);
        std::fs::write(dir.path().join(format!("{z}.dcm")), file).expect("write");
    }
    let series = scan_dicom_directory(dir.path())
        .expect("scan")
        .pop()
        .expect("RLE series");
    let v = decode_series(&series).expect("RLE decode");
    assert_eq!(v.voxels.len(), 8 * 15);
    for (n, x) in v.voxels.iter().enumerate() {
        let z = n / 15;
        let slope = if z.is_multiple_of(2) { 0.5 } else { 2.0 };
        assert_eq!(
            x.to_bits(),
            (f32::from(raw(z, n % 15)) * slope - 17.).to_bits()
        );
    }
}
