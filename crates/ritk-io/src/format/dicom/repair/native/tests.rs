use super::*;
use crate::format::dicom::repair::repair_values_with_report;

const CT: &[u8] = b"1.2.840.10008.5.1.4.1.1.2\0";
const INSTANCE: &[u8] = b"2.25.1234600";
const PIXELS: DicomTag = DicomTag::new(0x7fe0, 0x0010);
const POSITION: DicomTag = DicomTag::new(0x0020, 0x0032);

fn word(n: u16, little: bool) -> [u8; 2] {
    if little {
        n.to_le_bytes()
    } else {
        n.to_be_bytes()
    }
}

fn element(tag: DicomTag, vr: &[u8; 2], value: &[u8], syntax: &TransferSyntaxKind) -> Vec<u8> {
    let little = syntax != &TransferSyntaxKind::ExplicitVrBigEndian;
    let mut bytes = Vec::new();
    bytes.extend(word(tag.group, little));
    bytes.extend(word(tag.element, little));
    let implicit = syntax == &TransferSyntaxKind::ImplicitVrLittleEndian;
    let long = vr == b"OW" || vr == b"SQ";
    if !implicit {
        bytes.extend(vr);
        if long {
            bytes.extend([0, 0]);
        }
    }
    if implicit || long {
        let length = u32::try_from(value.len()).expect("fixture length");
        bytes.extend(if little {
            length.to_le_bytes()
        } else {
            length.to_be_bytes()
        });
    } else {
        bytes.extend(word(
            u16::try_from(value.len()).expect("fixture length"),
            little,
        ));
    }
    bytes.extend(value);
    bytes
}

fn fixture(syntax: &TransferSyntaxKind, instance: Option<&[u8]>) -> Vec<u8> {
    let mut data = element(tags::SOP_CLASS_UID, b"UI", CT, syntax);
    if let Some(uid) = instance {
        data.extend(element(tags::SOP_INSTANCE_UID, b"UI", uid, syntax));
    }
    data.extend(element(POSITION, b"DS", b"0\\0\\12.5", syntax));
    let little = syntax != &TransferSyntaxKind::ExplicitVrBigEndian;
    for (tag, value) in [
        (tags::ROWS, 1),
        (tags::COLUMNS, 2),
        (tags::BITS_ALLOCATED, 16),
        (tags::BITS_STORED, 16),
        (DicomTag::new(0x0028, 0x0102), 15),
        (tags::PIXEL_REPRESENTATION, 1),
    ] {
        data.extend(element(tag, b"US", &word(value, little), syntax));
    }
    let pixels = [-5_i16, 257]
        .map(|sample| {
            if little {
                sample.to_le_bytes()
            } else {
                sample.to_be_bytes()
            }
        })
        .concat();
    data.extend(element(PIXELS, b"OW", &pixels, syntax));
    data
}

fn trace() -> tracing::subscriber::DefaultGuard {
    tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_test_writer()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .finish(),
    )
}

#[test]
fn native_recovery_rejects_duplicate_identity_and_incomplete_pixel_words() {
    let _trace = trace();
    for syntax in NATIVE {
        let arrange = tracing::info_span!("arrange", ?syntax).entered();
        let mut duplicate = fixture(&syntax, Some(INSTANCE));
        duplicate.extend(element(tags::SOP_INSTANCE_UID, b"UI", INSTANCE, &syntax));
        let mut truncated = fixture(&syntax, Some(INSTANCE));
        truncated.pop();
        let mut trailing = fixture(&syntax, Some(INSTANCE));
        trailing.push(1);
        drop(arrange);

        for hint in [None, Some(&syntax)] {
            let act = tracing::info_span!("act", ?hint).entered();
            let recover = |input| recover_native_dataset(input, hint, &ParseBudget::DEFAULT);
            let repeated = recover(duplicate.clone());
            let short = recover(truncated.clone());
            let extra = recover(trailing.clone());
            drop(act);
            let _assert = tracing::info_span!("assert").entered();
            assert!(matches!(
                repeated,
                Err(NativeRecoveryError::DuplicateElement(tag)) if tag == tags::SOP_INSTANCE_UID
            ));
            for error in [short, extra] {
                match hint {
                    Some(_) => assert!(matches!(error, Err(NativeRecoveryError::Parse(_)))),
                    None => assert!(matches!(error, Err(NativeRecoveryError::NoNativeEncoding))),
                }
            }
        }
    }
}

#[test]
fn headerless_recovery_detects_each_native_syntax_and_wraps_existing_identities() {
    let _trace = trace();
    let budget = ParseBudget::DEFAULT;
    for syntax in NATIVE {
        let input =
            tracing::info_span!("arrange", ?syntax).in_scope(|| fixture(&syntax, Some(INSTANCE)));
        for hint in [None, Some(&syntax)] {
            let recovered = tracing::info_span!("act", ?hint)
                .in_scope(|| recover_native_dataset(input.clone(), hint, &budget))
                .expect("credible dataset");
            let _assert = tracing::info_span!("assert").entered();
            assert_eq!(recovered.transfer_syntax(), &syntax);
            assert_eq!(
                recovered
                    .dataset()
                    .element(POSITION)
                    .expect("position")
                    .to_numbers::<f64>()
                    .expect("coordinates"),
                [0.0, 0.0, 12.5]
            );
            let file = recovered.into_part10().expect("existing SOP identities");
            let mut bytes = Vec::new();
            file.write_all(&mut bytes).expect("Part 10");
            assert_eq!(&bytes[128..132], b"DICM");
            let reopened = DicomFile::parse(bytes.into(), &budget).expect("reopened");
            assert_eq!(reopened.meta().transfer_syntax(), syntax.uid());
            assert_eq!(
                reopened.meta().media_storage_sop_instance_uid(),
                "2.25.1234600"
            );
            assert_eq!(
                reopened
                    .element(PIXELS)
                    .expect("pixels")
                    .to_bytes()
                    .expect("stored words")
                    .as_ref(),
                &[0xfb, 0xff, 1, 1]
            );
        }
    }
}

#[test]
fn recovery_admits_repairable_uids_but_does_not_publish_invalid_file_meta() {
    let syntax = TransferSyntaxKind::ExplicitVrLittleEndian;
    let budget = ParseBudget::DEFAULT;
    let input = fixture(&syntax, Some(b"2.25.0123\0"));
    let uncorrected = recover_native_dataset(input.clone(), None, &budget).expect("repairable UID");
    assert!(matches!(
        uncorrected.into_part10(),
        Err(NativeRecoveryError::InvalidIdentity(tag)) if tag == tags::SOP_INSTANCE_UID
    ));
    let mut recovered = recover_native_dataset(input, None, &budget).expect("repairable UID");
    let report = repair_values_with_report(recovered.dataset_mut()).expect("shared repair");
    assert_eq!(report.rewritten.uids, 1);
    let file = recovered.into_part10().expect("conformant root identities");
    assert_eq!(file.meta().media_storage_sop_instance_uid(), "2.25.123");
}

#[test]
fn recovery_refuses_missing_identity_invalid_identity_compression_and_truncation() {
    let syntax = TransferSyntaxKind::ExplicitVrLittleEndian;
    let budget = ParseBudget::DEFAULT;
    assert!(matches!(
        recover_native_dataset(fixture(&syntax, None), None, &budget),
        Err(NativeRecoveryError::MissingIdentity(tag)) if tag == tags::SOP_INSTANCE_UID
    ));
    assert!(matches!(
        recover_native_dataset(fixture(&syntax, Some(b"2.25.X")), None, &budget),
        Err(NativeRecoveryError::InvalidIdentity(tag)) if tag == tags::SOP_INSTANCE_UID
    ));
    let mut compressed = fixture(&syntax, Some(INSTANCE));
    // Drop the two stored pixel words and replace the native value length
    // with an undefined-length encapsulated value header.
    compressed.truncate(compressed.len() - 4);
    let len = compressed.len();
    compressed[len - 4..].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(matches!(
        recover_native_dataset(compressed, Some(&syntax), &budget),
        Err(NativeRecoveryError::MissingCompressionSyntax)
    ));

    let mut truncated = fixture(&syntax, Some(INSTANCE));
    truncated.pop();
    assert!(recover_native_dataset(truncated, Some(&syntax), &budget).is_err());
    let input = fixture(&syntax, Some(INSTANCE));
    let limited = ParseBudget::new(input.len() - 1, 100, 8);
    assert!(matches!(
        recover_native_dataset(input, None, &limited),
        Err(NativeRecoveryError::InputBudget)
    ));
    assert!(matches!(
        recover_native_dataset(
            fixture(&syntax, Some(INSTANCE)),
            Some(&TransferSyntaxKind::JpegBaseline),
            &budget
        ),
        Err(NativeRecoveryError::UnsupportedSyntax)
    ));
}

#[test]
fn auto_recovery_refuses_a_wire_stream_with_two_credible_endian_interpretations() {
    // Symmetric short lengths allow both explicit endian scanners to reach
    // the same boundaries. Each sees its own two root UI tags. The excess
    // trailing zero padding is recoverable, but the syntax is not unique.
    let le = TransferSyntaxKind::ExplicitVrLittleEndian;
    let be = TransferSyntaxKind::ExplicitVrBigEndian;
    let mut input = Vec::new();
    for syntax in [&le, &be] {
        for (tag, uid) in [
            (tags::SOP_CLASS_UID, CT),
            (tags::SOP_INSTANCE_UID, INSTANCE),
        ] {
            let mut padded = uid.to_vec();
            padded.resize(0x0202, 0);
            input.extend(element(tag, b"UI", &padded, syntax));
        }
    }
    assert!(matches!(
        recover_native_dataset(input, None, &ParseBudget::DEFAULT),
        Err(NativeRecoveryError::AmbiguousSyntax)
    ));
}

#[test]
fn native_detection_does_not_classify_empty_sidecars_as_missing_identity() {
    let budget = ParseBudget::DEFAULT;
    assert!(matches!(
        recover_native_dataset(Vec::new(), None, &budget),
        Err(NativeRecoveryError::NoNativeEncoding)
    ));
    assert!(matches!(
        recover_native_dataset(
            Vec::new(),
            Some(&TransferSyntaxKind::ExplicitVrLittleEndian),
            &budget
        ),
        Err(NativeRecoveryError::MissingIdentity(tag)) if tag == tags::SOP_CLASS_UID
    ));
    let raw = element(
        DicomTag::new(0x0010, 0x0010),
        b"PN",
        b"Synthetic ",
        &TransferSyntaxKind::ExplicitVrLittleEndian,
    );
    assert!(matches!(
        recover_native_dataset(raw, None, &budget),
        Err(NativeRecoveryError::NoNativeEncoding)
    ));
}
