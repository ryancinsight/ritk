use super::*;
use crate::{LabelEntry, LabelTable};

#[test]
fn color_is_deterministic_and_varies_by_id() {
    assert_eq!(
        default_label_color(LabelId(1)),
        default_label_color(LabelId(1))
    );
    assert_ne!(
        default_label_color(LabelId(1)),
        default_label_color(LabelId(2))
    );
}

#[test]
fn color_keeps_the_released_dicom_seg_values() {
    // Values written by ritk-io's DICOM-SEG reader before the palette moved.
    assert_eq!(
        default_label_color(LabelId(1)),
        RgbaBytes::new(97, 161, 95, 180)
    );
    assert_eq!(
        default_label_color(LabelId::BACKGROUND),
        RgbaBytes::new(40, 40, 40, 180)
    );
}

#[test]
fn name_uses_the_decimal_id() {
    assert_eq!(default_label_name(LabelId(16_777_217)), "Label 16777217");
}

#[test]
fn placeholder_entry_uses_the_defaults() {
    let entry = LabelEntry::placeholder(LabelId(7));
    assert_eq!(entry.name, "Label 7");
    assert_eq!(entry.color, default_label_color(LabelId(7)));
}

#[test]
fn fill_missing_keeps_supplied_entries_and_skips_background() {
    let mut table = LabelTable::new();
    table
        .add_label(LabelId(7), "Liver", RgbaBytes::new(1, 2, 3, 4))
        .expect("empty table");
    let ids = [0, 2, 7, 2, 9].map(LabelId);
    assert_eq!(table.fill_missing(ids), 2);
    let names: Vec<_> = table.entries().iter().map(|e| e.name.as_str()).collect();
    assert_eq!(names, ["Liver", "Label 2", "Label 9"]);
    assert_eq!(table.fill_missing(ids), 0);
}

#[test]
fn fill_missing_keeps_an_existing_background_entry() {
    let mut table = LabelTable::new();
    table
        .add_label(
            LabelId::BACKGROUND,
            "Background",
            RgbaBytes::new(0, 0, 0, 0),
        )
        .expect("empty table");
    assert_eq!(table.fill_missing([0, 3].map(LabelId)), 1);
    let names: Vec<_> = table.entries().iter().map(|e| e.name.as_str()).collect();
    assert_eq!(names, ["Background", "Label 3"]);
}

#[test]
fn entry_or_placeholder_borrows_a_listed_entry_and_builds_a_missing_one() {
    let mut table = LabelTable::new();
    table
        .add_label(LabelId(7), "Liver", RgbaBytes::new(1, 2, 3, 4))
        .expect("empty table");
    assert!(
        matches!(table.entry_or_placeholder(7), std::borrow::Cow::Borrowed(e) if e.name == "Liver")
    );
    let missing = table.entry_or_placeholder(4);
    assert_eq!(*missing, LabelEntry::placeholder(LabelId(4)));
    assert_eq!(table.entries().len(), 1);
}
