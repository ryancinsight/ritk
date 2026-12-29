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
    let spacing = if orientation == CORONAL {
        r"3\1"
    } else {
        r"1\1"
    };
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
        (0x20, 0x52, "UI", "2.25.78"),
        (0x18, 0x50, "DS", "1"),
        (0x28, 4, "CS", "MONOCHROME2"),
        (0x28, 0x30, "DS", spacing),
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

/// The scout is first on disk and has the same matrix and orientation as the
/// axial images. Only Image Type distinguishes its role. The full study keeps
/// both views, whereas a series export from the scout keeps exactly one image.
#[test]
fn ct_localizer_survives_both_anonymization_profiles_and_respects_export_scope() -> Result<()> {
    let _trace = crate::tests::trace();
    let arrange = info_span!("arrange").entered();
    let source = tempfile::tempdir()?;
    let copies = tempfile::tempdir()?;
    write_view(source.path(), "CT", 1, "LOCALIZER", AXIAL, 4)?;
    for index in [2, 3] {
        write_view(source.path(), "CT", index, "AXIAL", AXIAL, 4)?;
    }
    let stack = [vec![2.; 8], vec![3.; 8]].concat();
    let (mut v, _old) = session();
    drop(arrange);

    for profile in [Deidentification::Basic, Deidentification::Strict] {
        let study = copies.path().join(format!("study-{profile:?}"));
        let scout = copies.path().join(format!("scout-{profile:?}"));
        let act = info_span!("act", ?profile).entered();
        v.begin_study_open_path(source.path().into())?;
        v.wait_for_study_open();
        assert_eq!(
            v.app.loaded.as_ref().expect("initial CT").data.as_slice(),
            stack
        );
        v.anonymize_to(&study, AnonymizationScope::Study, profile)?;
        v.apply_window_action(WindowAction::OpenExportedCopy)?;
        drop(act);

        let check = info_span!("assert", ?profile).entered();
        assert_eq!(v.study_root.as_deref(), Some(study.as_path()));
        let b = v.series_browser.as_ref().expect("study catalog");
        assert_eq!(b.len(), 2);
        assert_eq!(b.choice(0).expect("stack").image_count, 2);
        assert_eq!(b.choice(1).expect("scout").image_count, 1);
        let image = v.app.loaded.as_ref().expect("copied CT");
        assert_eq!(image.patient_id.as_deref(), Some("ANON001"));
        assert_eq!(image.data.as_slice(), stack);
        super::super::series_browser::click_series(&mut v, 1);
        assert_eq!(
            v.app.loaded.as_ref().expect("copied scout").data.as_slice(),
            [1.; 8]
        );
        drop(check);

        let act = info_span!("act", ?profile).entered();
        v.begin_study_open_path(source.path().into())?;
        v.wait_for_study_open();
        super::super::series_browser::click_series(&mut v, 1);
        v.anonymize_to(&scout, AnonymizationScope::Series, profile)?;
        v.apply_window_action(WindowAction::OpenExportedCopy)?;
        drop(act);

        let _check = info_span!("assert", ?profile).entered();
        assert_eq!(v.study_root.as_deref(), Some(scout.as_path()));
        let b = v.series_browser.as_ref().expect("scout catalog");
        assert_eq!(b.len(), 1);
        assert_eq!(b.choice(0).expect("scout").image_count, 1);
        let image = v.app.loaded.as_ref().expect("standalone scout");
        assert_eq!(image.patient_id.as_deref(), Some("ANON001"));
        assert_eq!(image.shape, [1, 2, 4]);
        assert_eq!(image.data.as_slice(), [1.; 8]);
    }
    Ok(())
}

/// Two scout orientations and a reconstruction share a UID. The coronal
/// scout has row centers at z = 1 and 4 mm. Axial planes at z = 2 and 3 mm
/// therefore intersect at (1/2 + 1/3)/2 and (1/2 + 2/3)/2 of its raw height.
/// Superior is displayed at the top, so each screen fraction is 1 minus
/// its raw fraction. The slice at z = 2 mm appears below the one at 3 mm.
#[test]
fn ct_scroll_moves_the_reference_line_on_a_same_series_localizer() -> Result<()> {
    use crate::presentation::native_session::layout::screen_coordinate;
    let _trace = crate::tests::trace();
    let arrange = info_span!("arrange").entered();
    let source = tempfile::tempdir()?;
    write_view(source.path(), "CT", 1, "LOCALIZER", CORONAL, 4)?;
    for index in [2, 3] {
        write_view(source.path(), "CT", index, "AXIAL", AXIAL, 4)?;
    }
    write_view(source.path(), "CT", 4, "LOCALIZER", AXIAL, 4)?;
    let (mut v, _old) = session();
    drop(arrange);

    let act = info_span!("act").entered();
    v.begin_study_open_path(source.path().into())?;
    v.wait_for_study_open();
    let b = v.series_browser.as_ref().expect("CT catalog");
    assert_eq!(b.len(), 3);
    assert_eq!(b.choice(0).expect("reconstruction").image_count, 2);
    for i in [1, 2] {
        assert_eq!(b.choice(i).expect("scout").image_count, 1);
    }
    let press = |virtual_key| WindowEvent::KeyDown {
        virtual_key,
        repeated: false,
        modifiers: ModifierState::NONE,
    };
    // Use the same multiple-series picker as the desktop manual.
    v.handle_events(&[press(0x73)])?; // F4
    v.handle_events(&[
        press(0x20), // mark stack
        press(0x28), // move to coronal localizer
        press(0x20), // mark scout
        press(0x0d), // open both
    ])?;
    v.wait_for_series_loads();
    assert_eq!(v.viewports.len(), 2);
    assert_eq!(v.primary_series_index, Some(0));
    assert_eq!(v.active_panel, 0);
    v.refresh_frame()?;
    let scout = &v.compare_panels[0]
        .app
        .loaded
        .as_ref()
        .expect("coronal scout")
        .data;
    assert_eq!(scout.as_slice(), [1.; 8]);
    let rect = v.viewports[1].image;
    let x = screen_coordinate(rect.x + rect.width / 3., "column")?;
    let rows = [
        screen_coordinate(rect.y + rect.height * 7. / 12., "first")?,
        screen_coordinate(rect.y + rect.height * 5. / 12., "second")?,
    ];
    let yellow = metis_platform::Color::rgba(255, 255, 0, 255);
    let marked = |v: &NativeViewerSession| rows.map(|y| v.framebuffer.get_pixel(x, y) == yellow);
    v.handle_events(&[press(0x26)])?;
    let first = (v.app.displayed_plane(0), marked(&v));
    v.handle_events(&[press(0x28)])?;
    drop(act);

    let _check = info_span!("assert").entered();
    assert_eq!(first, (0, [true, false]));
    assert_eq!(v.app.displayed_plane(0), 1);
    assert_eq!(marked(&v), [false, true]);
    assert_eq!(v.compare_panels[0].series_index, Some(1));
    Ok(())
}

#[test]
fn explicit_file_chooses_the_catalog_stack_even_when_grid_sizes_match() -> Result<()> {
    let _trace = crate::tests::trace();
    for (modality, role, main, columns, axes) in [
        ("CT", "LOCALIZER", "AXIAL", 2, CORONAL),
        ("CT", "LOCALIZER", "AXIAL", 4, AXIAL),
        ("MR", "MPR", "MPR", 4, CORONAL),
    ] {
        let root = info_span!("arrange", modality, role, columns).in_scope(|| -> Result<_> {
            let source = tempfile::tempdir()?;
            write_view(source.path(), modality, 1, main, AXIAL, 4)?;
            write_view(source.path(), modality, 2, role, axes, columns)?;
            write_view(source.path(), modality, 3, main, AXIAL, 4)?;
            Ok(source)
        })?;
        for member in [1, 2, 3] {
            let path = root.path().join(format!("slice-{member}.dcm"));
            let volume = info_span!("act", member)
                .in_scope(|| crate::dicom::load_volume_from_path(&path))?;
            let _assert = info_span!("assert", member).entered();
            assert_eq!(volume.source.as_deref(), Some(path.as_path()));
            if member == 2 {
                assert_eq!(volume.shape, [1, 2, usize::from(columns)]);
                assert_eq!(volume.data.as_slice(), vec![2.; 2 * usize::from(columns)]);
            } else {
                assert_eq!(volume.shape, [2, 2, 4]);
                assert_eq!(volume.data.as_slice(), [vec![1.; 8], vec![3.; 8]].concat());
            }
        }
        let error = info_span!("act", selection = "UID").in_scope(|| {
            crate::dicom::load_volume_from_series_uid(root.path(), "2.25.77")
                .expect_err("a shared UID does not identify one stack")
        });
        let _assert = info_span!("assert", selection = "UID").entered();
        assert_eq!(
            error.to_string(),
            "SeriesInstanceUID identifies more than one echo, phase, or acquisition stack"
        );
    }
    Ok(())
}

#[test]
fn explicit_file_cannot_hide_a_grid_error_in_the_same_ordinary_stack() -> Result<()> {
    let _trace = crate::tests::trace();
    let arrange = info_span!("arrange").entered();
    let source = tempfile::tempdir()?;
    write_view(source.path(), "CT", 1, "AXIAL", AXIAL, 4)?;
    write_view(source.path(), "CT", 2, "AXIAL", AXIAL, 2)?;
    drop(arrange);
    let result = info_span!("act")
        .in_scope(|| crate::dicom::load_volume_from_path(source.path().join("slice-1.dcm")));
    let _assert = info_span!("assert").entered();
    let error = result.expect_err("a geometry mismatch cannot be reclassified as a scout");
    assert_eq!(
        error.root_cause().to_string(),
        "inconsistent image dimensions within selected DICOM series"
    );
    Ok(())
}
