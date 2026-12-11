use super::*;
use crate::attribute::{tags, DicomTag};
use crate::dataset::SmallVec;
use crate::dataset::{DataElement, PrimitiveValue, VR};
use crate::dataset::{Dataset, DicomFile};
use crate::diffusion::extract_diffusion_pair;
use ritk_spatial::Vector;

// ── Test helpers ─────────────────────────────────────────────────────────

/// Build a Siemens CSA2 (`SV10`) blob in the real layout (nibabel
/// `csareader`, dcm2niix): 84-byte tag headers, 16-byte item headers whose
/// second `i32` is the payload length, and one NUL-padded ASCII string per
/// item. Each tag has `n_items = 6`; only the first `vm` carry values.
///
/// `entries` is a list of `(name, vr, values)`; `vm = values.len()`.
fn make_sv10_blob(entries: &[(&str, &str, &[&str])]) -> Vec<u8> {
    const N_ITEMS: usize = 6;
    let n_tags = u32::try_from(entries.len()).expect("test tag count fits in 32 bits");
    let mut blob: Vec<u8> = Vec::new();

    // Magic, 4 unused bytes, tag count, sentinel 77.
    blob.extend_from_slice(b"SV10");
    blob.extend_from_slice(&[4, 3, 2, 1]);
    blob.extend_from_slice(&n_tags.to_le_bytes());
    blob.extend_from_slice(&77u32.to_le_bytes());

    for (name, vr, values) in entries {
        let mut name_bytes = [0u8; 64];
        let name_len = name.len().min(64);
        name_bytes[..name_len].copy_from_slice(&name.as_bytes()[..name_len]);
        blob.extend_from_slice(&name_bytes);
        let vm = i32::try_from(values.len()).expect("test vm fits i32");
        blob.extend_from_slice(&vm.to_le_bytes());
        let mut vr_bytes = [0u8; 4];
        vr_bytes[..vr.len().min(3)].copy_from_slice(&vr.as_bytes()[..vr.len().min(3)]);
        blob.extend_from_slice(&vr_bytes);
        blob.extend_from_slice(&3i32.to_le_bytes()); // syngodt
        blob.extend_from_slice(&i32::try_from(N_ITEMS).expect("fits").to_le_bytes());
        blob.extend_from_slice(&77i32.to_le_bytes()); // xx

        for item in 0..N_ITEMS {
            let payload: Vec<u8> = values
                .get(item)
                .map(|value| {
                    let mut text = value.as_bytes().to_vec();
                    text.push(0);
                    text
                })
                .unwrap_or_default();
            let len = i32::try_from(payload.len()).expect("test payload fits i32");
            for field in [len, len, 77, len] {
                blob.extend_from_slice(&field.to_le_bytes());
            }
            blob.extend_from_slice(&payload);
            let remainder = payload.len() % 4;
            if remainder != 0 {
                blob.extend_from_slice(&vec![0u8; 4 - remainder]);
            }
        }
    }

    blob
}

fn object_with_bytes(tag: DicomTag, bytes: Vec<u8>) -> DicomFile {
    let mut object = Dataset::new();
    object.put(DataElement::new(tag, VR::OB, PrimitiveValue::from(bytes)));
    object
        .with_meta(
            crate::dataset::FileMetaBuilder::new()
                .media_storage_sop_class_uid("1.2.840.10008.5.1.4.1.1.4")
                .media_storage_sop_instance_uid("2.25.300")
                .transfer_syntax("1.2.840.10008.1.2.1"),
        )
        .expect("synthetic DICOM metadata")
}

fn diffusion_elements(weighting: f64, direction: &[f64]) -> Vec<DataElement> {
    vec![
        DataElement::new(
            tags::DIFFUSION_B_VALUE,
            VR::FD,
            PrimitiveValue::from(weighting),
        ),
        DataElement::new(
            tags::DIFFUSION_GRADIENT_DIRECTION,
            VR::FD,
            PrimitiveValue::F64(SmallVec::from_vec(direction.to_vec())),
        ),
    ]
}

fn object_with(elements: Vec<DataElement>) -> DicomFile {
    let mut obj = Dataset::new();
    for element in elements {
        obj.put(element);
    }
    obj.with_meta(
        crate::dataset::FileMetaBuilder::new()
            .media_storage_sop_class_uid("1.2.840.10008.5.1.4.1.1.4")
            .media_storage_sop_instance_uid("2.25.400")
            .transfer_syntax("1.2.840.10008.1.2.1"),
    )
    .expect("synthetic DICOM metadata")
}

// ── CSA binary parser tests ──────────────────────────────────────────────

/// Regression for #1184: real CSA2 items have a 16-byte header and one ASCII
/// string per item (values from nibabel's `csa2_b1000.bin`).
#[test]
fn csa_parser_extracts_b_value_and_direction_from_sv10_blob() {
    let blob = make_sv10_blob(&[
        ("EchoLinePosition", "IS", &["64      "]),
        ("B_value", "IS", &["1000    "]),
        (
            "DiffusionGradientDirection",
            "FD",
            &["0.99997449", "0.00505012", "-0.00505012"],
        ),
    ]);

    let (b, dir) = parse_csa_blob(&blob)
        .expect("valid SV10 blob parses")
        .expect("must extract B_value and direction from valid SV10 blob");
    assert!((b - 1000.0).abs() < 1e-9, "b-value must be 1000, got {b}");
    assert_eq!(dir.to_array(), [0.999_974_49, 0.005_050_12, -0.005_050_12]);
}

#[test]
fn csa_blob_with_b0_and_no_direction_is_valid_b0() {
    let blob = make_sv10_blob(&[("B_value", "IS", &["0       "])]);

    let (b, dir) = parse_csa_blob(&blob)
        .expect("valid SV10 blob parses")
        .expect("a b=0 blob without a direction is still valid");
    assert_eq!(b, 0.0);
    assert_eq!(dir, Vector::new([0.0, 0.0, 0.0]));
}

#[test]
fn csa_parser_returns_none_for_non_diffusion_blob() {
    let blob = make_sv10_blob(&[("SomeOtherKey", "FD", &["42"])]);

    assert!(parse_csa_blob(&blob).expect("valid blob").is_none());
}

#[test]
fn csa_parser_skips_non_sv10_magic() {
    let bad_blob = b"NOTSV10\x00\x00\x00\x00\x01\x00\x00\x00M\x00\x00\x00extra data here";
    assert!(parse_csa_blob(bad_blob)
        .expect("non-SV10 is skipped")
        .is_none());
}

#[test]
fn csa_parser_reports_malformed_values_instead_of_none() {
    let blob = make_sv10_blob(&[("B_value", "IS", &["not-a-number"])]);
    let message = format!(
        "{:#}",
        parse_csa_blob(&blob).expect_err("an unparsable B_value is an error")
    );
    assert!(message.contains("B_value"), "{message}");
}

#[test]
fn csa_parser_rejects_large_count_and_payload_fields() {
    for (field_start, why) in [
        (8, "tags — unreasonable"),
        (16 + 76, "more than the blob can hold"),
        (16 + 84 + 4, "extends past blob end"),
    ] {
        let mut blob = make_sv10_blob(&[("B_value", "IS", &["0"])]);
        blob[field_start..field_start + 4].copy_from_slice(&i32::MAX.to_le_bytes());
        let message = parse_csa_entries(&blob)
            .expect_err("synthetic oversized CSA field must be rejected")
            .to_string();
        assert!(message.contains(why), "{message}");
    }
}

// ── Vendor fallback integration tests ────────────────────────────────────

#[test]
fn vendor_fallback_extracts_from_csa_when_standard_tags_absent() -> anyhow::Result<()> {
    let csa_blob = make_sv10_blob(&[
        ("B_value", "IS", &["1000"]),
        ("DiffusionGradientDirection", "FD", &["0.6", "0.0", "0.8"]),
    ]);

    // Object with ONLY the CSA header — no standard diffusion tags.
    let object = object_with_bytes(crate::diffusion::vendor::SIEMENS_CSA_SERIES, csa_blob);

    // extract_diffusion_pair should fall back to vendor extraction.
    let (b, dir) =
        extract_diffusion_pair(&object)?.expect("vendor fallback must find the CSA data");
    assert!((b - 1000.0).abs() < 1e-9);
    assert!(
        (dir.to_array()[0] - 0.6).abs() < 1e-9
            && dir.to_array()[1].abs() < 1e-9
            && (dir.to_array()[2] - 0.8).abs() < 1e-9,
    );
    Ok(())
}

#[test]
fn standard_tags_take_priority_over_vendor_blocks() -> anyhow::Result<()> {
    // Put standard tags at [1.0, 0.0, 0.0], but vendor CSA at [0.6, 0.0, 0.8].
    let mut elements = diffusion_elements(1_000.0, &[1.0, 0.0, 0.0]);

    // Also add a CSA blob with different values.
    let csa_blob = make_sv10_blob(&[
        ("B_value", "IS", &["500"]),
        ("DiffusionGradientDirection", "FD", &["0.6", "0.0", "0.8"]),
    ]);
    elements.push(DataElement::new(
        crate::diffusion::vendor::SIEMENS_CSA_SERIES,
        VR::OB,
        PrimitiveValue::from(csa_blob),
    ));

    let object = object_with(elements);

    // Standard tags must win.
    let pair = extract_diffusion_pair(&object)?;
    let (b, dir) = pair.expect("the vendor blob carries a b-value and direction");
    assert!((b - 1_000.0).abs() < 1e-9);
    assert_eq!(dir, Vector::new([1.0, 0.0, 0.0]));
    Ok(())
}

#[test]
fn returns_none_when_neither_standard_nor_vendor_metadata_exists() -> anyhow::Result<()> {
    let empty = object_with(vec![]);
    assert_eq!(extract_diffusion_pair(&empty)?, None);
    Ok(())
}
