//! Public read, revision and corruption checks on an actual previous writer.
#![cfg(any(unix, windows))]

use anyhow::{Context, Result};
use ritk_subject::{Published, Subject};
use std::fs;
use tracing::info_span;

type Doc = Subject<3>;
const PREVIOUS: &[u8] = include_bytes!("data/draft-1.h5");

#[test]
fn sealed_first_draft_reopens_and_only_an_explicit_commit_changes_its_format() -> Result<()> {
    let _trace = tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_test_writer()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .finish(),
    );
    let arrange = info_span!("arrange").entered();
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("generation.h5");
    fs::write(&path, PREVIOUS)?;
    let samples: Vec<_> = (0_i16..30).map(f32::from).collect();
    let limit = PREVIOUS.len();
    drop(arrange);

    let check = |doc: &Doc| -> Result<()> {
        assert_eq!(doc.identity(), "synthetic");
        assert_eq!(doc.image("scan"), Some(("a", samples.as_slice())));
        assert_eq!(
            doc.timepoints().collect::<Vec<_>>(),
            [("tpa", None), ("tpb", None)]
        );
        let shift = doc.mapping("shift").context("missing translation")?;
        assert_eq!(shift.map.map_point([1., 0.25, -3.]), [1.5, -1., 0.]);
        Ok(())
    };
    let original = info_span!("act", draft = 1).in_scope(|| Doc::open_verified(&path, limit))?;
    let verify = info_span!("assert", draft = 1).entered();
    check(&original)?;
    assert!(original.history().is_empty());
    assert!(Doc::open_verified(&path, 1).is_err());
    drop(Doc::amend(&path, limit)?);
    assert_eq!(fs::read(&path)?, PREVIOUS);
    drop(verify);

    let act = info_span!("act", draft = 2).entered();
    let mut edit = Doc::amend(&path, limit)?;
    edit.subject_mut().add_agent("new", "reader")?;
    if let Published::DirectorySyncFailed(error) = edit.commit()? {
        return Err(error.into());
    }
    let current = Doc::open_verified(&path, limit)?;
    drop(act);
    let _check = info_span!("assert", draft = 2).entered();
    check(&current)?;
    assert_eq!(current.agent("new"), Some("reader"));
    let schema = b"ritk-subject-draft-2";
    assert!(fs::read(&path)?.windows(schema.len()).any(|s| s == schema));
    let mut broken = PREVIOUS.to_vec();
    let id = b"synthetic";
    let i = broken
        .windows(id.len())
        .position(|s| s == id)
        .context("missing subject ID")?;
    broken[i] ^= 1;
    fs::write(&path, &broken)?;
    assert!(Doc::open_verified(&path, limit).is_err());
    assert!(Doc::amend(&path, limit).is_err());
    assert_eq!(fs::read(&path)?, broken);
    Ok(())
}
