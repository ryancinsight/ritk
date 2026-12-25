use super::{HeaderAxis, HeaderDims, HeaderSpatial, HeaderVersion, NiftiDatatype, NiftiHeader};
use coeus_core::SequentialBackend;
use ritk_image_io::LinearCalibration;
use std::fs;
use tempfile::tempdir;

fn header_for(
    version: HeaderVersion,
    datatype: NiftiDatatype,
    nx: usize,
    scl_slope: f64,
    scl_inter: f64,
) -> NiftiHeader {
    let spatial = HeaderSpatial {
        pixdim: [1.0; 8],
        srow_x: [1.0, 0.0, 0.0, 0.0],
        srow_y: [0.0, 1.0, 0.0, 0.0],
        srow_z: [0.0, 0.0, 1.0, 0.0],
    };
    let dims = HeaderDims { nx, ny: 1, nz: 1 };
    let mut header =
        NiftiHeader::new_with_version(version, dims, 1, HeaderAxis::Volume, datatype, spatial)
            .expect("valid test header");
    header.scl_slope = scl_slope;
    header.scl_inter = scl_inter;
    header
}

fn read_back(header: &NiftiHeader, payload: &[u8]) -> Vec<f32> {
    let mut bytes = header.encode();
    bytes.resize(header.vox_offset, 0);
    bytes.extend_from_slice(payload);
    let dir = tempdir().expect("temporary directory");
    let path = dir.path().join("sample.nii");
    fs::write(&path, bytes).expect("fixture writes");
    crate::read_nifti(&path, &SequentialBackend)
        .expect("read_nifti decodes supported datatype")
        .data_slice()
        .expect("host pixels")
        .to_vec()
}

fn le<const N: usize, const M: usize>(vals: [[u8; N]; M]) -> Vec<u8> {
    vals.into_iter().flatten().collect()
}

#[test]
fn added_types_decode_unscaled_in_header_and_read_nifti() {
    let i8_b = le([i8::MIN, -1, 0, i8::MAX].map(i8::to_le_bytes));
    let i64_b = le([i64::MIN, -7, 0, (1_i64 << 24) + 1].map(i64::to_le_bytes));
    let u64_b = le([0_u64, 42, 1_u64 << 32, u64::MAX].map(u64::to_le_bytes));
    let f64_b = le([-0.0_f64, 1.5, -2.25, f64::NAN].map(f64::to_le_bytes));
    let cases: &[(NiftiDatatype, &[u8], &[f32])] = &[
        (NiftiDatatype::Int8, &i8_b, &[-128.0, -1.0, 0.0, 127.0]),
        (
            NiftiDatatype::Int64,
            &i64_b,
            &[i64::MIN as f32, -7.0, 0.0, 16_777_216.0],
        ),
        (
            NiftiDatatype::Uint64,
            &u64_b,
            &[0.0, 42.0, (1_u64 << 32) as f32, u64::MAX as f32],
        ),
    ];
    for &(dt, payload, expected) in cases {
        for v in [HeaderVersion::One, HeaderVersion::Two] {
            let hdr = header_for(v, dt, expected.len(), 0.0, 0.0);
            let direct = hdr.decode_intensities(payload, None).expect("decode");
            assert_eq!(direct, expected);
            assert_eq!(read_back(&hdr, payload), expected);
        }
    }
    for v in [HeaderVersion::One, HeaderVersion::Two] {
        let hdr = header_for(v, NiftiDatatype::Float64, 4, 0.0, 0.0);
        let direct = hdr.decode_intensities(&f64_b, None).expect("decode f64");
        for got in [direct, read_back(&hdr, &f64_b)] {
            assert_eq!(got[0].to_bits(), (-0.0_f32).to_bits());
            assert_eq!(&got[1..3], &[1.5, -2.25]);
            assert!(got[3].is_nan());
        }
    }
}

#[test]
fn calibrated_64bit_and_i8_types_use_fused_f64_path() {
    let base = 1_i64 << 40;
    let i64_b = le([base + 7, base - 5].map(i64::to_le_bytes));
    let cal = LinearCalibration::new(1.0, -(base as f64)).expect("finite calibration");
    let i64_hdr = header_for(
        HeaderVersion::Two,
        NiftiDatatype::Int64,
        2,
        1.0,
        -(base as f64),
    );
    let direct = i64_hdr
        .decode_intensities(&i64_b, Some(cal))
        .expect("calibrated i64");
    assert_eq!(direct, vec![7.0, -5.0]);
    assert_eq!(read_back(&i64_hdr, &i64_b), vec![7.0, -5.0]);

    let ubase = 1_u64 << 40;
    let u64_b = le([ubase + 9, ubase + 1].map(u64::to_le_bytes));
    let u64_hdr = header_for(
        HeaderVersion::One,
        NiftiDatatype::Uint64,
        2,
        0.5,
        -((1_u64 << 39) as f64),
    );
    assert_eq!(read_back(&u64_hdr, &u64_b), vec![4.5, 0.5]);

    let f64_b = le([ubase as f64 + 3.25, ubase as f64 - 1.5].map(f64::to_le_bytes));
    let f64_hdr = header_for(
        HeaderVersion::Two,
        NiftiDatatype::Float64,
        2,
        2.0,
        -((1_u64 << 41) as f64),
    );
    assert_eq!(read_back(&f64_hdr, &f64_b), vec![6.5, -3.0]);

    let i8_b = le([-128_i8, 0, 127].map(i8::to_le_bytes));
    let i8_hdr = header_for(HeaderVersion::One, NiftiDatatype::Int8, 3, 0.5, 10.0);
    assert_eq!(read_back(&i8_hdr, &i8_b), vec![-54.0, 10.0, 73.5]);
}

#[test]
fn unscaled_f32_retains_signed_zero_and_nan_payload_bits() {
    use consus_core::ByteOrder;
    let bits = [0x8000_0000_u32, 0x7fc0_1234, 0x0000_0001, 0xff80_0000];
    let mut hdr = header_for(
        HeaderVersion::One,
        NiftiDatatype::Float32,
        bits.len(),
        0.0,
        0.0,
    );
    for (order, payload) in [
        (ByteOrder::LittleEndian, bits.map(u32::to_le_bytes)),
        (ByteOrder::BigEndian, bits.map(u32::to_be_bytes)),
    ] {
        hdr.endian = order;
        let got = hdr
            .decode_intensities(payload.as_flattened(), None)
            .expect("f32 decode");
        assert_eq!(got.into_iter().map(f32::to_bits).collect::<Vec<_>>(), bits);
    }
}

// This oracle deliberately bypasses NiftiLane and both dispatch decisions.
// Direct casts matter for unscaled 64-bit integers near an f32 midpoint.
fn reference_le(datatype: NiftiDatatype, bytes: &[u8], scale: Option<LinearCalibration>) -> u32 {
    macro_rules! sample {
        ($ty:ty) => {{
            let value = <$ty>::from_le_bytes(bytes.try_into().expect("one sample"));
            match scale {
                Some(c) => c.slope().mul_add(value as f64, c.intercept()) as f32,
                None => value as f32,
            }
        }};
    }
    let value = match datatype {
        NiftiDatatype::Uint8 => sample!(u8),
        NiftiDatatype::Int8 => sample!(i8),
        NiftiDatatype::Uint16 => sample!(u16),
        NiftiDatatype::Int16 => sample!(i16),
        NiftiDatatype::Int32 => sample!(i32),
        NiftiDatatype::Uint32 => sample!(u32),
        NiftiDatatype::Int64 => sample!(i64),
        NiftiDatatype::Uint64 => sample!(u64),
        NiftiDatatype::Float32 => sample!(f32),
        NiftiDatatype::Float64 => sample!(f64),
    };
    value.to_bits()
}

#[test]
fn byte_order_dispatch_decodes_each_datatype_identically() {
    use consus_core::ByteOrder;
    let datatypes = [
        NiftiDatatype::Uint8,
        NiftiDatatype::Int8,
        NiftiDatatype::Uint16,
        NiftiDatatype::Int16,
        NiftiDatatype::Int32,
        NiftiDatatype::Uint32,
        NiftiDatatype::Int64,
        NiftiDatatype::Uint64,
        NiftiDatatype::Float32,
        NiftiDatatype::Float64,
    ];
    for datatype in datatypes {
        let width = datatype.byte_width();
        let little: Vec<u8> = (0..257 * width).map(|i| (i * 37 + 11) as u8).collect();
        let big: Vec<u8> = little
            .chunks_exact(width)
            .flat_map(|lane| lane.iter().rev().copied())
            .collect();
        for calibration in [
            None,
            Some(LinearCalibration::new(-0.5, 8.0).expect("finite")),
            Some(LinearCalibration::new(1.0, -1024.0).expect("CT intercept")),
        ] {
            let expected: Vec<_> = little
                .chunks_exact(width)
                .map(|lane| reference_le(datatype, lane, calibration))
                .collect();
            for (order, payload) in [
                (ByteOrder::LittleEndian, &little),
                (ByteOrder::BigEndian, &big),
            ] {
                for n in [1, 3, 4, 7, 8, 15, 16, 31, 32, 37, 257] {
                    let mut header = header_for(HeaderVersion::One, datatype, n, 0.0, 0.0);
                    header.endian = order;
                    let got = header
                        .decode_intensities(&payload[..n * width], calibration)
                        .expect("decode");
                    let bits: Vec<_> = got.into_iter().map(f32::to_bits).collect();
                    assert_eq!(
                        bits,
                        &expected[..n],
                        "{datatype:?} {order:?} {calibration:?} n={n}"
                    );
                }
            }
        }
    }
}

#[test]
fn fused_binary64_cancellation_survives_vector_body_and_tail() {
    use consus_core::ByteOrder;
    // (1 - 2^-27)(1 + 2^-27) - 1 = -2^-54. A separately rounded
    // product is 1, and rounding either operand to f32 also loses the residual.
    let delta = 2_f64.powi(-27);
    let value = 1.0 + delta;
    let mut header = header_for(
        HeaderVersion::Two,
        NiftiDatatype::Float64,
        257,
        1.0 - delta,
        -1.0,
    );
    let scale = header.linear_calibration().expect("valid calibration");
    for (order, lane) in [
        (ByteOrder::LittleEndian, value.to_le_bytes()),
        (ByteOrder::BigEndian, value.to_be_bytes()),
    ] {
        header.endian = order;
        let got = header
            .decode_intensities(&lane.repeat(257), scale)
            .expect("decode");
        assert_eq!(got, vec![-2_f32.powi(-54); 257]);
    }
}

#[test]
fn unscaled_integer_rounds_directly_but_calibration_rounds_via_binary64() {
    // Just above a binary32 midpoint, the low bit is lost on entry to f64.
    let base = 1_u64 << 60;
    let value = base + (1 << 36) + 1;
    let bytes = value.to_le_bytes().repeat(37);
    for datatype in [NiftiDatatype::Int64, NiftiDatatype::Uint64] {
        let header = header_for(HeaderVersion::Two, datatype, 37, 1.0, -(base as f64));
        let plain = header.decode_intensities(&bytes, None).expect("unscaled");
        assert_eq!(plain, vec![f32::from_bits((base as f32).to_bits() + 1); 37]);
        let scaled = header
            .decode_intensities(&bytes, header.linear_calibration().expect("valid"))
            .expect("scaled");
        assert_eq!(scaled, vec![2_f32.powi(36); 37]);
    }
}
