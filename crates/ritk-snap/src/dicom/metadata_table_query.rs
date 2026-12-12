use std::borrow::Cow;

use super::{metadata_rows_matching, MetadataRow, MetadataScope};

fn row<'a>(tag: &'a str, keyword: &'a str, value: &'a str) -> MetadataRow<'a> {
    MetadataRow {
        scope: MetadataScope::Series,
        tag: Cow::Borrowed(tag),
        keyword: Cow::Borrowed(keyword),
        vr: Cow::Borrowed("PN"),
        value: Cow::Borrowed(value),
    }
}

#[test]
fn a_blank_query_keeps_every_row_in_order() {
    let rows = [
        row("0010,0010", "PatientName", "Doe"),
        row("0008,0060", "Modality", "MR"),
    ];
    let matched = metadata_rows_matching(&rows, "  ");
    assert_eq!(matched.len(), 2);
    assert_eq!(matched[0].keyword.as_ref(), "PatientName");
    assert_eq!(matched[1].value.as_ref(), "MR");
}

#[test]
fn the_query_matches_keyword_tag_or_value_and_rejects_the_rest() {
    let rows = [
        row("0010,0010", "PatientName", "Doe"),
        row("0010,0020", "PatientID", "42"),
        row("0008,0060", "Modality", "MR"),
    ];
    let names: Vec<_> = metadata_rows_matching(&rows, "patient")
        .into_iter()
        .map(|row| row.keyword.as_ref())
        .collect();
    assert_eq!(names, ["PatientName", "PatientID"]);
    assert_eq!(
        metadata_rows_matching(&rows, "0010,0020")[0].value.as_ref(),
        "42"
    );
    assert!(metadata_rows_matching(&rows, "ct").is_empty());
}
