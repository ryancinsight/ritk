//! PS3.3 C.7.6.16 distinguishes an invalid declared total from missing members.
use super::{select, trace, write_dynamic_gated_pet_concatenation, write_pet_instance};
use anyhow::{Context, Result};
use ritk_dicom::{
    dataset::{DicomFile, VR},
    DicomTag as Tag,
};

#[test]
fn enhanced_pet_distinguishes_invalid_total_from_missing_members() -> Result<()> {
    let _trace = trace();
    let total = Tag::new(0x20, 0x9163);
    let options = [None, Some(1_u16), Some(0), Some(2), Some(3), Some(u16::MAX)];
    // Each member can independently omit the Type 3 declaration.
    for declared in options.into_iter().flat_map(|a| options.map(|b| [a, b])) {
        let members = tracing::info_span!("arrange", ?declared).in_scope(|| -> Result<_> {
            let dir = tempfile::tempdir()?;
            let [first, second] = write_dynamic_gated_pet_concatenation(dir.path());
            for (path, value) in [&first, &second].into_iter().zip(declared) {
                let mut obj = (*DicomFile::open(path)?).clone();
                obj.remove_element(total);
                if let Some(value) = value {
                    obj.put_value(total, VR::US, value);
                }
                write_pet_instance(&obj, path);
            }
            let mut members = crate::scan_dicom_path(&first)?.metadata.slices;
            members.sort_by_key(|member| member.path != first);
            Ok(members)
        })?;
        for count in [1, 2] {
            let result =
                tracing::info_span!("act", ?declared, count).in_scope(|| select(&members[..count]));
            let _assert = tracing::info_span!("assert", ?declared, count).entered();
            let conflict = declared[..count]
                .iter()
                .flatten()
                .copied()
                .find(|&value| value < 2 || usize::from(value) != count);
            let expected = match conflict {
                Some(value @ 0..=1) => format!(
                    "Enhanced PET In-concatenation Total Number must exceed one, got {value}"
                ),
                Some(value) => format!(
                    "Enhanced PET In-concatenation Total Number declares {value} members, found {count}"
                ),
                None => {
                    let selected = result?;
                    assert_eq!(selected.volumes().len(), 4);
                    // The first encoded member holds the upper plane at z = 7 mm.
                    assert_eq!(selected.volumes()[0].data.as_slice(), &[1., 2.][2 - count..]);
                    continue;
                }
            };
            let error = result.err().context("accepted an invalid concatenation")?;
            assert_eq!(error.to_string(), expected);
        }
    }
    Ok(())
}
