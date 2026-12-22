//! A single UID can include a CT localizer or several independently prescribed MPRs.
use super::*;
use ritk_io::{DicomObjectModel, DicomObjectNode, DicomStudyCatalog, DicomTag};

const AXIAL: &str = r"1\0\0\0\1\0";
const CORONAL: &str = r"1\0\0\0\0\1";

fn write_view(
    root: &Path,
    modality: &str,
    index: u8,
    role: &str,
    orientation: &str,
    columns: u16,
) -> Result<()> {
    let mut object = DicomObjectModel::new();
    let sop = if modality == "CT" {
        "1.2.840.10008.5.1.4.1.1.2"
    } else {
        "1.2.840.10008.5.1.4.1.1.4"
    };
    let uid = format!("2.25.77.{index}");
    let image_type = format!(r"DERIVED\PRIMARY\{role}");
    let pos = format!(r"0\0\{index}");
    let number = index.to_string();
    for (g, e, vr, value) in [
        (8, 8, "CS", image_type.as_str()),
        (8, 0x16, "UI", sop),
        (8, 0x18, "UI", &uid),
        (8, 0x60, "CS", modality),
        (0x10, 0x20, "LO", "PHANTOM"),
        (0x20, 0xd, "UI", "2.25.76"),
        (0x20, 0xe, "UI", "2.25.77"),
        (0x20, 0x13, "IS", &number),
        (0x20, 0x32, "DS", &pos),
        (0x20, 0x37, "DS", orientation),
        (0x18, 0x50, "DS", "1"),
        (0x28, 4, "CS", "MONOCHROME2"),
        (0x28, 0x30, "DS", r"1\1"),
    ] {
        object.insert(DicomObjectNode::text(DicomTag::new(g, e), vr, value));
    }
    for (e, v) in [
        (2, 1),
        (0x10, 2),
        (0x11, columns),
        (0x100, 8),
        (0x101, 8),
        (0x102, 7),
        (0x103, 0),
    ] {
        object.insert(DicomObjectNode::with_value(DicomTag::new(0x28, e), "US", v));
    }
    object.insert(DicomObjectNode::bytes(
        DicomTag::new(0x7fe0, 0x10),
        "OB",
        vec![index; 2 * usize::from(columns)],
    ));
    ritk_io::write_dicom_object(&object, &root.join(format!("slice-{index}.dcm")))?;
    Ok(())
}

fn assert_cards(modality: &str, secondary_role: &str, secondary_columns: u16) -> Result<()> {
    let _trace = crate::tests::trace();
    let arrange = info_span!("arrange", modality).entered();
    let root = tempfile::tempdir()?;
    let main_role = if modality == "CT" { "AXIAL" } else { "MPR" };
    write_view(root.path(), modality, 1, main_role, AXIAL, 4)?;
    write_view(root.path(), modality, 3, main_role, AXIAL, 4)?;
    write_view(
        root.path(),
        modality,
        2,
        secondary_role,
        CORONAL,
        secondary_columns,
    )?;
    let (mut v, _old) = session();
    drop(arrange);
    let _act = info_span!("act").entered();
    let mut seen = 0;
    let entries = DicomStudyCatalog::display_entries_with_progress(root.path(), |_, _, _| {
        seen += 1;
        Ok(())
    })?;
    assert_eq!(seen, 3);
    assert_eq!(entries, DicomStudyCatalog::display_entries(root.path())?);
    assert_eq!(
        entries.len(),
        2,
        "one UID, two independently selectable views"
    );
    assert!(DicomStudyCatalog::scan(root.path())?
        .select("2.25.77")
        .is_err());
    let all: Vec<_> = entries
        .iter()
        .flat_map(|e| e.file_paths.iter().cloned())
        .collect();
    assert_eq!(all.len(), 3);
    if modality == "CT" {
        assert!(
            ritk_io::scan_dicom_files(&all).is_err(),
            "mixed widths must still fail exact scan"
        );
    }
    v.begin_study_open_path(root.path().into())?;
    v.wait_for_study_open();
    let _check = info_span!("assert").entered();
    let b = v.series_browser.as_ref().expect("published catalog");
    assert_eq!(b.len(), 2);
    assert!(!b.incomplete);
    assert_eq!(b.choice(0).expect("stack").image_count, 2);
    let second = b.choice(1).expect("other view");
    assert_eq!(second.image_count, 1);
    assert!(second
        .description
        .to_ascii_lowercase()
        .contains(if modality == "CT" { "localizer" } else { "mpr" }));
    let before = &v.app.loaded.as_ref().expect("stack").data;
    assert_eq!(before.as_slice(), [vec![1.; 8], vec![3.; 8]].concat());
    super::super::series_browser::click_series(&mut v, 1);
    assert_eq!(v.primary_series_index, Some(1));
    let image = v.app.loaded.as_ref().expect("other view");
    assert_eq!(image.shape, [1, 2, usize::from(secondary_columns)]);
    assert_eq!(
        image.data.as_slice(),
        vec![2.; 2 * usize::from(secondary_columns)]
    );
    super::super::series_browser::click_series(&mut v, 0);
    assert_eq!(v.primary_series_index, Some(0));
    assert_eq!(
        v.app
            .loaded
            .as_ref()
            .expect("restored main view")
            .data
            .as_slice(),
        [vec![1.; 8], vec![3.; 8]].concat()
    );
    Ok(())
}

#[test]
fn ct_localizer_does_not_block_the_reconstruction() -> Result<()> {
    assert_cards("CT", "LOCALIZER", 2)
}

#[test]
fn mr_reformats_with_distinct_axes_open_independently() -> Result<()> {
    assert_cards("MR", "MPR", 4)
}

#[test]
fn view_orientation_rounding_cannot_bridge_incompatible_planes() -> Result<()> {
    let _trace = crate::tests::trace();
    let arrange = info_span!("arrange").entered();
    let root = tempfile::tempdir()?;
    // The existing reader accepts a maximum axis difference of 10^-4.
    // The middle view agrees with each endpoint. The endpoints disagree.
    for (i, basis) in [
        (1, r"1\0.0001\0\-0.0001\1\0"),
        (2, r"1\0.000100001\0\-0.000100001\1\0"),
        (3, AXIAL),
    ] {
        write_view(root.path(), "MR", i, "MPR", basis, 4)?;
    }
    drop(arrange);
    let entries = info_span!("act").in_scope(|| DicomStudyCatalog::display_entries(root.path()))?;
    let _check = info_span!("assert").entered();
    assert_eq!(entries.len(), 2);
    let file = |i| root.path().join(format!("slice-{i}.dcm"));
    assert_eq!(entries[0].file_paths, [file(1), file(3)]);
    assert_eq!(entries[1].file_paths, [file(2)]);
    Ok(())
}
