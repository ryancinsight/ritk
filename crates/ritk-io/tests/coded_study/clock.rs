//! Study-level timestamp cases, including a real midnight and a leap date.
use super::*;
use ritk_dicom::ParseBudget;

const DATE: Tag = Tag::new(8, 0x20);
const TIME: Tag = Tag::new(8, 0x30);
const MODIFIED: Tag = Tag::new(0x28, 0x303);

#[test]
fn only_unknown_study_fields_get_marked_defaults_on_every_copy() -> Result<()> {
    let _trace = trace();
    for (date, time, expected_date, expected_time) in [
        (Some("20240229"), None, "20240229", "000000"),
        (Some("20240229"), Some(""), "20240229", "000000"),
        (None, Some("120304.0123"), "19000101", "120304.0123"),
        (None, Some(""), "19000101", "000000"),
        (Some("19000101"), Some("000000"), "19000101", "000000"),
    ] {
        let arrange = tracing::info_span!("arrange", ?date, ?time).entered();
        let profile = CodedStudyProfile::new("S2-99-017")?;
        let src = tempfile::tempdir()?;
        let out = tempfile::tempdir()?;
        let paths = [src.path().join("a"), src.path().join("b")];
        let mut originals = Vec::new();
        for (i, path) in paths.iter().enumerate() {
            let mut obj = phantom(i + 1)?;
            obj.remove_element(MODIFIED);
            for (tag, vr, value) in [(DATE, VR::DA, date), (TIME, VR::TM, time)] {
                obj.remove_element(tag);
                if let Some(s) = value {
                    obj.put_value(tag, vr, s);
                }
            }
            obj.put_value(Tag::new(8, 0x31), VR::TM, "161718");
            obj.put_value(Tag::new(0x18, 0x1042), VR::TM, "091011");
            let data = encode(&obj)?;
            std::fs::write(path, &data)?;
            originals.push(data);
        }
        drop(arrange);
        let act = tracing::info_span!("act").entered();
        let disk = profile.export_selection(src.path(), &[&paths[0], &paths[1]], out.path())?;
        let web =
            profile.export_buffers(vec![(&paths[0], &originals[0]), (&paths[1], &originals[1])])?;
        drop(act);
        let _check = tracing::info_span!("assert").entered();
        assert_eq!(disk.clock, web.clock);
        assert_eq!(disk.clock.date_filled, date.is_none());
        assert_eq!(disk.clock.time_filled, time.is_none_or(str::is_empty));
        assert_eq!(disk.output.instances_written, 2);
        let web = web.output;
        assert_eq!(web.len(), 2);
        for (i, (name, data)) in web.into_iter().enumerate() {
            assert_eq!(std::fs::read(&paths[i])?, originals[i]);
            let original = DicomFile::parse(originals[i].clone().into(), &ParseBudget::DEFAULT)?;
            for copy in [
                DicomFile::open(out.path().join(name))?,
                DicomFile::parse(data.into(), &ParseBudget::DEFAULT)?,
            ] {
                for (tag, vr, expected) in
                    [(DATE, VR::DA, expected_date), (TIME, VR::TM, expected_time)]
                {
                    assert_eq!(copy.element(tag)?.vr(), vr);
                    assert_eq!(copy.element(tag)?.to_str()?, expected);
                }
                if date.is_none() || time.is_none_or(str::is_empty) {
                    assert_eq!(copy.element(MODIFIED)?.to_str()?, "MODIFIED");
                } else {
                    assert!(copy.get(MODIFIED).is_none());
                }
                assert_eq!(
                    copy.get(Tag::new(0x7fe0, 0x10)),
                    original.get(Tag::new(0x7fe0, 0x10))
                );
            }
        }
    }
    Ok(())
}

#[test]
fn a_default_must_never_mask_a_conflict_or_invalid_input() -> Result<()> {
    let _trace = trace();
    for (tag, vr, bad) in [
        (DATE, VR::DA, "00000000"),
        (TIME, VR::TM, "246000"),
        (TIME, VR::TM, "00:00"),
        (TIME, VR::LO, ""),
        (DATE, VR::DA, "19000101"),
        (TIME, VR::TM, "000000"),
    ] {
        let arrange = tracing::info_span!("arrange", ?tag, ?vr, bad).entered();
        let profile = CodedStudyProfile::new("S2-99-017")?;
        let mut image = phantom(1)?;
        image.remove_element(tag);
        let a = encode(&image)?;
        let mut other = phantom(2)?;
        // Only explicit transfer syntax carries the deliberately wrong VR.
        other.update_meta(|meta| meta.transfer_syntax = "1.2.840.10008.1.2.1".into());
        other.put_value(tag, vr, bad);
        let b = encode(&other)?;
        let src = tempfile::tempdir()?;
        let out = tempfile::tempdir()?;
        let p = src.path().join("a");
        let q = src.path().join("b");
        std::fs::write(&p, &a)?;
        std::fs::write(&q, &b)?;
        drop(arrange);
        let act = tracing::info_span!("act").entered();
        let disk = profile.export_selection(src.path(), &[&p, &q], out.path());
        let web = profile.export_buffers(vec![(&p, &a), (&q, &b)]);
        let only = profile.export_buffers(vec![(&q, &b)]);
        drop(act);
        let _check = tracing::info_span!("assert").entered();
        assert!(disk.is_err() && web.is_err());
        assert!(std::fs::read_dir(out.path())?.next().is_none());
        assert_eq!(only.is_ok(), matches!(bad, "19000101" | "000000"));
    }
    Ok(())
}

#[test]
fn clock_provenance_survives_reexport_and_rejects_unknown_markers() -> Result<()> {
    let _trace = trace();
    let profile = CodedStudyProfile::new("S2-99-017")?;
    let path = std::path::Path::new("image.dcm");
    for (vr, marker) in [
        (VR::CS, "MODIFIED"),
        (VR::CS, "REMOVED"),
        (VR::CS, "UNMODIFIED"),
        (VR::CS, "UNKNOWN"),
        (VR::LO, "MODIFIED"),
    ] {
        let arrange = tracing::info_span!("arrange", marker).entered();
        let mut image = phantom(1)?;
        image.update_meta(|meta| meta.transfer_syntax = "1.2.840.10008.1.2.1".into());
        image.put_value(MODIFIED, vr, marker);
        let bytes = encode(&image)?;
        drop(arrange);
        let act = tracing::info_span!("act").entered();
        let result = profile.export_buffers(vec![(path, &bytes)]);
        drop(act);
        let _check = tracing::info_span!("assert").entered();
        if vr != VR::CS || marker == "UNKNOWN" {
            assert_eq!(
                result.expect_err("invalid temporal indicator"),
                CodedExportError::Attribute(MODIFIED)
            );
            continue;
        }
        let export = result?;
        assert_eq!(export.clock.previously_changed, marker != "UNMODIFIED");
        let copy = DicomFile::parse(export.output[0].1.clone().into(), &ParseBudget::DEFAULT)?;
        if marker == "UNMODIFIED" {
            assert!(copy.get(MODIFIED).is_none());
        } else {
            assert_eq!(copy.element(MODIFIED)?.to_str()?, marker);
        }
    }
    Ok(())
}
