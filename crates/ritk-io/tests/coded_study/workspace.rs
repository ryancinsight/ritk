//! Verification must reopen a whole copy under the same bounded reader.
use super::*;
use ritk_codecs::pixel_layout::StoredPaddingMask;
use ritk_dicom::{dataset::PrimitiveValue, ParseBudget};
use ritk_io::{
    format::dicom::{decode_dicom_series, decode_dicom_series_borrowed},
    scan_dicom_part10_bytes, DicomReadBudget,
};

#[test]
fn direct_stack_owns_one_volume_and_separate_packed_padding_masks() -> Result<()> {
    let _trace = trace();
    for padded in [false, true] {
        let arrange = tracing::info_span!("arrange", padded).entered();
        let mut data = Vec::new();
        for index in 1..=2 {
            let mut image = phantom(index)?;
            image.put_value(Tag::new(0x20, 0x32), VR::DS, format!("0\\0\\{index}"));
            for (element, value) in [(0x10, 2u16), (0x11, 3)] {
                image.put_value(Tag::new(0x28, element), VR::US, PrimitiveValue::from(value));
            }
            if !padded {
                image.remove_element(Tag::new(0x28, 0x120));
            }
            let samples = [-1024i16, 0, 1, 1024, 1025, 1024 + i16::try_from(index)?];
            image.put_value(
                Tag::new(0x7fe0, 0x10),
                VR::OW,
                samples
                    .into_iter()
                    .flat_map(i16::to_le_bytes)
                    .collect::<Vec<_>>(),
            );
            data.push(encode(&image)?);
        }
        let scan = scan_dicom_part10_bytes(&[("a", &data[0]), ("b", &data[1])])?;
        // Two six-sample f32 planes. Each frame mask and the merged
        // mask must independently round its storage up to a whole word.
        let bytes = 12 * size_of::<f32>()
            + 2 * (size_of::<&mut [f32]>() + size_of::<Result<StoredPaddingMask>>())
            + if padded { 3 * size_of::<u64>() } else { 0 };
        let budget =
            |n| DicomReadBudget::try_new(ParseBudget::DEFAULT, data.iter().map(Vec::len).sum(), n);
        let exact = budget(bytes)?;
        let below = budget(bytes - 1)?;
        drop(arrange);
        let act = tracing::info_span!("act").entered();
        let rejected = decode_dicom_series_borrowed(&scan, &below);
        let borrowed = decode_dicom_series_borrowed(&scan, &exact)?;
        let owned = decode_dicom_series(scan, &exact)?;
        drop(act);
        let _check = tracing::info_span!("assert").entered();
        assert!(rejected
            .err()
            .is_some_and(|e| e.to_string().contains("peak decoded workspace")));
        // The padded first sample holds CT air, not its rescaled -2048 (#1570).
        let first = if padded { -1000. } else { -2048. };
        for decoded in [borrowed, owned] {
            assert_eq!(decoded.shape, [2, 2, 3]);
            assert_eq!(
                decoded.volume,
                [first, -1024., -1023., 0., 1., 1., first, -1024., -1023., 0., 1., 2.]
            );
            for i in 0..12 {
                assert_eq!(decoded.padding.is_padding(i), Some(padded && i % 6 == 0));
            }
        }
    }
    Ok(())
}
