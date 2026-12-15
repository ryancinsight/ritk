//! One padded tile, a negative slice normal and damaged CSA header bounds.
use super::*;

#[test]
fn mosaic_unpacks_in_place_and_moves_padding_with_pixels() -> Result<()> {
    let mut sheet: Vec<_> = (0..16).map(|i| i as f32).collect();
    let base = sheet.as_ptr();
    let mut mask = StoredPaddingMask::new(16);
    mask.try_mark(2)?;
    mask.try_mark(15)?;
    let untiled = untile(
        &mut sheet,
        &mask,
        2,
        2,
        2,
        3,
        &ritk_io::DicomReadBudget::DEFAULT,
    )?;
    assert_eq!(sheet.as_ptr(), base);
    assert_eq!(sheet, [0., 1., 4., 5., 2., 3., 6., 7., 8., 9., 12., 13.]);
    for index in 0..12 {
        assert_eq!(untiled.is_padding(index), Some(index == 4));
    }
    assert_eq!(untiled.is_padding(12), None);
    Ok(())
}

fn image_header() -> Vec<u8> {
    let mut header = b"SV10\x04\x03\x02\x01".to_vec();
    header.extend_from_slice(&2u32.to_le_bytes());
    header.extend_from_slice(&77u32.to_le_bytes());
    for (name, values) in [
        ("NumberOfImagesInMosaic", &["3"][..]),
        ("SliceNormalVector", &["0", "0", "-1"][..]),
    ] {
        let mut entry = [0; 84];
        entry[..name.len()].copy_from_slice(name.as_bytes());
        entry[76..80].copy_from_slice(&(values.len() as u32).to_le_bytes());
        header.extend_from_slice(&entry);
        for value in values {
            let mut item = [0; 20];
            item[4..8].copy_from_slice(&4u32.to_le_bytes());
            item[16..16 + value.len()].copy_from_slice(value.as_bytes());
            header.extend_from_slice(&item);
        }
    }
    header
}

#[test]
fn mosaic_requires_a_complete_bounded_csa_header() {
    let mut header = image_header();
    assert_eq!(csa::geometry(&header), Some((3, [0., 0., -1.])));
    for i in 0..header.len() {
        assert!(csa::geometry(&header[..i]).is_none());
    }
    header[104..108].fill(255);
    assert!(csa::geometry(&header).is_none());
}
