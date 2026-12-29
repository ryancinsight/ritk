use super::tests_verify::build_object;
use super::{anonymize_dicom_buffers, anonymize_dicom_selection, AnonymizeOptions};
use anyhow::Result;
use ritk_dicom::dataset::{DataElement, Dataset, DicomFile, DicomTag, Sequence, VR};
use ritk_dicom::ParseBudget;
use std::fs;

const IDENTITY: DicomTag = DicomTag::new(0x0012, 0x0062);
const METHOD: DicomTag = DicomTag::new(0x0012, 0x0063);
const CODES: DicomTag = DicomTag::new(0x0012, 0x0064);
const SOP: DicomTag = DicomTag::new(0x0008, 0x0018);
const PIXELS: DicomTag = DicomTag::new(0x7fe0, 0x0010);
const REF_IMAGE: DicomTag = DicomTag::new(0x0008, 0x1140);
const PATIENT_NAME: DicomTag = DicomTag::new(0x0010, 0x0010);
// Independent of the production table. PS3.15 2026e Table E.1-1 marks
// each of these X, including occurrences in retained sequence items.
const DESCRIPTIONS: [(DicomTag, VR); 4] = [
    (DicomTag::new(0x0008, 0x1030), VR::LO),
    (DicomTag::new(0x0008, 0x103E), VR::LO),
    (DicomTag::new(0x0008, 0x2111), VR::ST),
    (DicomTag::new(0x0040, 0x0007), VR::LO),
];
const PATIENT_ID: DicomTag = DicomTag::new(0x0010, 0x0020);
const INSTANCE: &str = "2.25.7890123";
const OLD_METHOD: &str = "SYNTHETIC_SOURCE_METHOD";
const ADDRESS: &[u8] = b"dicom:fixture-site.test:104 ";

fn input(syntax: &str) -> Result<Vec<u8>> {
    let mut object = build_object("2.25.7890121", "2.25.7890122", INSTANCE);
    // A valid source ID can equal an ordinary word in generated method prose.
    object.put_value(PATIENT_ID, VR::LO, "metadata");
    object.put_value(IDENTITY, VR::CS, "YES");
    object.put_value(METHOD, VR::LO, OLD_METHOD);
    let mut nested = Dataset::new();
    object.put_value(PATIENT_NAME, VR::PN, "Fixture^Name");
    nested.put_value(PATIENT_NAME, VR::PN, "Nested^Name");
    for (tag, vr) in DESCRIPTIONS {
        object.put_value(tag, vr, "Synthetic description");
        nested.put_value(tag, vr, "Nested description");
    }
    nested.put_value(METHOD, VR::LO, "NESTED_SOURCE_METHOD");
    object.put(DataElement::new(
        REF_IMAGE,
        VR::SQ,
        Sequence::from(vec![nested]),
    ));
    let mut code = Dataset::new();
    code.put_value(DicomTag::new(0x0008, 0x0100), VR::SH, "113101");
    object.put(DataElement::new(CODES, VR::SQ, Sequence::from(vec![code])));
    object.update_meta(|meta| meta.transfer_syntax = syntax.to_owned());
    let mut bytes = Vec::new();
    object.write_all(&mut bytes)?;
    bytes[..128].fill(0x5a);
    // Insert a Part 10 Source Presentation Address, (0002,0026) UR.
    let size = u32::from_le_bytes(bytes[140..144].try_into()?);
    let mut entry = vec![2, 0, 0x26, 0, b'U', b'R', 0, 0];
    entry.extend(u32::try_from(ADDRESS.len())?.to_le_bytes());
    entry.extend(ADDRESS);
    bytes[140..144].copy_from_slice(&(size + u32::try_from(entry.len())?).to_le_bytes());
    let end = 144 + usize::try_from(size)?;
    bytes.splice(end..end, entry);
    Ok(bytes)
}

#[test]
fn default_basic_exports_do_not_claim_dicom_conformance() -> Result<()> {
    let _trace = tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_test_writer()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .finish(),
    );
    for syntax in ["1.2.840.10008.1.2.1", "1.2.840.10008.1.2"] {
        let _arrange = tracing::info_span!("arrange").entered();
        let opts = AnonymizeOptions::default();
        let source = input(syntax)?;
        let work = tempfile::tempdir()?;
        let root = work.path().join("source");
        fs::create_dir(&root)?;
        let path = root.join("source.dcm");
        let target = work.path().join("export");
        fs::write(&path, &source)?;
        drop(_arrange);

        let _act = tracing::info_span!("act").entered();
        let selected = anonymize_dicom_selection(&root, &[path.as_path()], &target, &opts);
        let buffered = anonymize_dicom_buffers(vec![(&path, &source)], &opts);
        assert!(
            selected.is_ok() && buffered.is_ok(),
            "selected: {selected:?}; buffered verified: {}",
            buffered.is_ok()
        );
        let disk = fs::read(target.join("000001.dcm"))?;
        let browser = buffered?;
        drop(_act);

        let _assert = tracing::info_span!("assert").entered();
        assert_eq!(browser.len(), 1);
        for bytes in [disk, browser[0].1.clone()] {
            assert_eq!(&bytes[..128], &[0; 128]);
            for marker in [ADDRESS, OLD_METHOD.as_bytes(), b"NESTED_SOURCE_METHOD"] {
                assert!(!bytes.windows(marker.len()).any(|window| window == marker));
            }
            let object = DicomFile::parse(bytes.into(), &ParseBudget::DEFAULT)?;
            assert_eq!(object.get(IDENTITY), None);
            assert_eq!(object.get(CODES), None);
            assert_eq!(object.get(METHOD), None);
            assert_eq!(
                object.element(PATIENT_ID)?.to_str()?.trim(),
                opts.patient_id
            );
            assert_eq!(object.element(SOP)?.to_str()?.as_ref(), INSTANCE);
            assert_eq!(object.meta().media_storage_sop_instance_uid(), INSTANCE);
            assert_eq!(object.meta().transfer_syntax(), syntax);
            let reference = object.element(REF_IMAGE)?;
            let ritk_dicom::dataset::Value::Sequence(items) = reference.value() else {
                anyhow::bail!("retained sequence must be readable");
            };
            assert_eq!(items.items().len(), 1);
            for dataset in [&*object, &items.items()[0]] {
                for (tag, _) in DESCRIPTIONS {
                    assert!(dataset.get(tag).is_none(), "retained {tag}");
                }
                // Z permits a VR-compatible dummy (Table E.1-1a).
                let name = dataset.element(PATIENT_NAME)?;
                assert_eq!(name.vr(), VR::PN);
                assert_eq!(name.to_str()?.trim_end(), "ANONYMOUS");
            }
            assert_eq!(
                object.element(PIXELS)?.to_bytes()?.as_ref(),
                [0, 0, 1, 0, 2, 0, 3, 0]
            );
        }
        assert_eq!(fs::read(path)?, source);
    }
    Ok(())
}
