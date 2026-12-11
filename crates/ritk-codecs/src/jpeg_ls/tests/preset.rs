//! LSE preset-parameter conformance (#1229).
//!
//! The fixtures were produced by an independent minimal ISO 14495-1 lossless
//! encoder (Python, validated against CharLS for default streams) that honours
//! the LSE MAXVAL, T1..T3 and RESET fields. Each encodes the same 12×16 8-bit
//! image; a decoder that ignores a preset field desynchronises.

use super::*;

const ROWS: usize = 12;
const COLS: usize = 16;

#[rustfmt::skip]
const IMAGE: [u8; ROWS * COLS] = [8,10,13,21,22,27,33,28,20,16,12,19,27,18,18,24,193,199,192,191,197,193,190,186,190,185,194,193,193,193,195,196,0,9,15,21,25,27,24,33,32,27,34,28,35,37,30,21,199,190,183,183,192,191,197,5,11,13,12,12,8,8,6,1,9,0,7,7,7,7,7,7,7,7,7,7,195,1,4,197,1,197,7,7,7,7,7,7,7,7,7,7,24,16,11,12,4,4,6,13,17,14,17,19,12,4,7,5,7,4,199,192,198,4,2,0,1,10,8,10,9,11,10,13,14,17,26,19,1,0,197,192,183,181,187,179,177,186,195,190,181,184,175,171,0,7,199,2,3,196,3,10,10,18,20,28,37,38,34,27,1,195,0,8,3,4,195,189,187,194,3,6,8,9,1,199,9,7,2,197,1,192,1,8,9,8,13,14,14,11,10,15];

/// No LSE segment: all preset parameters default.
const NO_LSE: &str = "ffd8fff7000b08000c001001011100ffda00080101000000000ff8b4a518a114d6959e0000031820b54ed41f01ac0a98000005f6e711290210a82310287000001700a2e0d05000000bf3f8240544304211b025111d24000001870000017c50000017708000002e800019fa00000d480850000018d60000017ce33aae0a0ddc066000001787be800000bdb8560c5986884a2000000d258000002e98000005d542c60c124b045968005706e000002fd0000005f8000005f0f28cf0d4a13000000c30bc214000005f9eefe1800030a2c94024100000061a2000000c2800000c0800000c10000f6a09968c3138ffd9";

/// LSE with RESET = 4 (MAXVAL and T1..T3 zero, i.e. default).
const LSE_RESET_4: &str = "ffd8fff7000b08000c001001011100fff8000d0100ff0000000000000004ffda00080101000000000ff8b4a51830861452b1c00000630416a9da83e0358153000000bedce2252042150462050e000002e0145c1a0a0000017e7f0480a88608423604a223a480000030e000002f8a000002ee10000005d000033f400001a9010a0000031ac000002f9c6712c0041bb80cc000002f0f7d0000017b70ac18b30d10944000001a4b0000005d3000000baa858c18249608b2d000ae0dc000005fa000000bf000000be1e519e1a94260000018617842800000bf3dff43000061459280482000000c3440000018500000181000001820001ed4132d186270ffd9";

/// LSE with T1 = 5 and T2 = T3 = 0 (each zero field defaults individually).
const LSE_T1_ONLY: &str = "ffd8fff7000b08000c001001011100fff8000d0100ff0005000000000040ffda00080101000000000ff8b4a518a114d6959e0000031820b4476a0f80d6054c000002faa711378318a82310387000001700a7812100000017e6f0480b04304211b024888e92000000c3800000be2800000bb84000001740000cfd000006a4062800000c6b000000be719d570506ce033000000bc3c000005e8000005edc2b062cc3412c4000001a4b0000005d3000000baabe306749a634b5002b8370000017e8000002fc000002f879461f2811d8000006185fe2800000bf3ddfc200006157380090400000186880000030a000002fe00000304000002f8068221ab0c4e0ffd9";

/// LSE with MAXVAL = 200 (RANGE, LIMIT and A_init follow MAXVAL, not P).
const LSE_MAXVAL_200: &str = "ffd8fff7000b08000c001001011100fff8000d0100c80000000000000040ffda00080101000000000ff8b4328c50866b4acf01c416a9da83e035815304f062252042150462050fc28b8341415ec1202a11838042c0944474900c3a98239dfa00020085008c3f19d570183770198ef78ce15831661b0944000763e2285e0c124b04596800570dc2c0a39e519e1a940580b42142b5fc31c5164ac0805c02020292d410ad186200ffd9";
fn hex(stream: &str) -> Vec<u8> {
    (0..stream.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&stream[i..i + 2], 16).expect("fixture is hex"))
        .collect()
}

fn layout() -> PixelLayout {
    PixelLayout {
        rows: ROWS,
        cols: COLS,
        samples_per_pixel: 1,
        bits_allocated: 8,
        bits_stored: 8,
        pixel_representation: crate::PixelSignedness::Unsigned,
        rescale_slope: 1.0,
        rescale_intercept: 0.0,
    }
}

fn assert_decodes_to_image(stream: &str, what: &str) {
    let decoded = decode_jpeg_ls_fragment(&hex(stream), layout())
        .unwrap_or_else(|err| panic!("{what}: decode failed: {err:#}"));
    let expected: Vec<f32> = IMAGE.iter().map(|&v| f32::from(v)).collect();
    assert_eq!(decoded, expected, "{what}: lossless reconstruction");
}

#[test]
fn default_stream_decodes_exactly() {
    // Validates the reference encoder against this decoder on the default path.
    assert_decodes_to_image(NO_LSE, "no LSE");
}

#[test]
fn lse_reset_is_honoured() {
    assert_decodes_to_image(LSE_RESET_4, "LSE RESET = 4");
}

#[test]
fn lse_thresholds_default_per_field() {
    assert_decodes_to_image(LSE_T1_ONLY, "LSE T1 = 5, T2 = T3 = 0");
}

#[test]
fn lse_maxval_drives_coding_parameters() {
    assert_decodes_to_image(LSE_MAXVAL_200, "LSE MAXVAL = 200");
}

#[test]
fn lse_maxval_above_precision_is_rejected() {
    let mut stream = hex(LSE_MAXVAL_200);
    let lse = stream
        .windows(2)
        .position(|w| w == [0xFF, 0xF8])
        .expect("fixture has an LSE segment");
    // MAXVAL field: marker(2) + length(2) + id(1).
    stream[lse + 5..lse + 7].copy_from_slice(&300u16.to_be_bytes());
    let err = decode_jpeg_ls_fragment(&stream, layout()).expect_err("MAXVAL > 2^P - 1");
    assert!(format!("{err:#}").contains("MAXVAL"), "got: {err:#}");
}

#[test]
fn near_is_bounded_by_the_effective_preset_maxval() {
    let mut stream = hex(LSE_MAXVAL_200);
    let lse = stream
        .windows(2)
        .position(|w| w == [0xff, 0xf8])
        .expect("fixture has LSE");
    let sos = stream
        .windows(2)
        .position(|w| w == [0xff, 0xda])
        .expect("fixture has SOS");
    // NEAR=3 fits nominal 8-bit precision but exceeds half the preset MAXVAL=5.
    stream[lse + 5..lse + 7].copy_from_slice(&5_u16.to_be_bytes());
    stream[sos + 7] = 3;
    let error = decode_jpeg_ls_fragment(&stream, layout()).expect_err("invalid preset NEAR");
    assert!(
        format!("{error:#}").contains("effective MAXVAL=5"),
        "{error:#}"
    );
}
