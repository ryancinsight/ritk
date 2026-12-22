use super::{VoiLut, VoiLutData, VoiLutError};

#[test]
fn test_lookup_clamps_below_and_above_the_table() {
    let lut =
        VoiLut::new(&[3, -10, 16], true, VoiLutData::Words(&[100, 200, 300])).expect("valid table");
    assert_eq!(lut.lookup(-11.0), 100);
    assert_eq!(lut.lookup(-10.0), 100);
    assert_eq!(lut.lookup(-8.5), 200);
    assert_eq!(lut.lookup(-8.0), 300);
    assert_eq!(lut.lookup(1e9), 300);
    assert_eq!(lut.lookup(f64::NAN), 100);
}

#[test]
fn test_signed_first_mapped_value_encoded_as_us() {
    let lut =
        VoiLut::new(&[2, 64_512, 12], true, VoiLutData::Words(&[0, 4095])).expect("valid table");
    assert_eq!(lut.first_mapped(), -1024);
    assert_eq!(lut.normalized(-1023.0), 1.0);
    let unsigned =
        VoiLut::new(&[2, 64_512, 12], false, VoiLutData::Words(&[0, 4095])).expect("valid table");
    assert_eq!(unsigned.first_mapped(), 64_512);
}

#[test]
fn test_zero_entry_count_means_65536() {
    let data = vec![7_u16; 65_536];
    let lut = VoiLut::new(&[0, 0, 16], false, VoiLutData::Words(&data)).expect("valid table");
    assert_eq!(lut.entries().len(), 65_536);
}

#[test]
fn test_ow_bytes_are_little_endian_words() {
    let lut = VoiLut::new(
        &[2, 0, 16],
        false,
        VoiLutData::Bytes(&[0x34, 0x12, 0xFF, 0xFF]),
    )
    .expect("valid table");
    assert_eq!(lut.entries(), &[0x1234, 0xFFFF]);
    assert_eq!(lut.normalized(1.0), 1.0);
}

#[test]
fn test_eight_bit_entries_packed_or_one_per_word() {
    let packed =
        VoiLut::new(&[4, 0, 8], false, VoiLutData::Bytes(&[1, 2, 3, 255])).expect("valid table");
    assert_eq!(packed.entries(), &[1, 2, 3, 255]);
    let words =
        VoiLut::new(&[2, 0, 8], false, VoiLutData::Bytes(&[9, 0, 255, 0])).expect("valid table");
    assert_eq!(words.entries(), &[9, 255]);
    assert_eq!(words.normalized(1.0), 1.0);
}

#[test]
fn test_invalid_descriptors_and_short_data_are_rejected() {
    let data = VoiLutData::Words(&[1, 2]);
    assert_eq!(
        VoiLut::new(&[2, 0], false, data),
        Err(VoiLutError::DescriptorLength(2))
    );
    assert_eq!(
        VoiLut::new(&[2, 0, 7], false, data),
        Err(VoiLutError::BitsPerEntry(7))
    );
    assert_eq!(
        VoiLut::new(&[70_000, 0, 16], false, data),
        Err(VoiLutError::EntryCount(70_000))
    );
    assert_eq!(
        VoiLut::new(&[2, -40_000, 16], true, data),
        Err(VoiLutError::FirstMapped(-40_000))
    );
    assert_eq!(
        VoiLut::new(&[3, 0, 16], false, data),
        Err(VoiLutError::ShortData {
            expected: 3,
            found: 2
        })
    );
}

#[test]
fn test_ss_decoded_entry_count_is_unsigned() {
    let data = vec![0_u16; 40_000];
    let lut = VoiLut::new(&[-25_536, -1024, 16], true, VoiLutData::Words(&data))
        .expect("SS-decoded descriptor");
    assert_eq!(lut.entries().len(), 40_000);
    assert_eq!(lut.first_mapped(), -1024);
}

#[test]
fn test_entries_wider_than_declared_bits_widen_the_scale() {
    let lut = VoiLut::new(&[2, 0, 12], false, VoiLutData::Words(&[0, 65_535]))
        .expect("16-bit entries under a 12-bit descriptor");
    assert_eq!(lut.bits(), 16);
    assert_eq!(lut.normalized(1.0), 1.0);
}

#[test]
fn test_short_eight_bit_words_are_not_read_as_packed_bytes() {
    assert_eq!(
        VoiLut::new(&[4, 0, 8], false, VoiLutData::Bytes(&[1, 0, 2, 0, 3, 0])),
        Err(VoiLutError::ShortData {
            expected: 4,
            found: 3
        })
    );
}
