use super::*;
use std::{fs, num::NonZeroUsize};
use tracing::info_span;

#[test]
fn uneven_lanes_keep_path_order_and_reject_unreadable_members() -> Result<()> {
    let _trace = tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_test_writer()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .finish(),
    );
    let arrange = info_span!("arrange").entered();
    let root = tempfile::tempdir()?;
    let paths: Vec<_> = (0..7).map(|i| root.path().join(format!("IM{i}"))).collect();
    let mut preamble = vec![0; 128];
    preamble.extend_from_slice(b"DICM");
    for path in &paths {
        fs::write(path, &preamble)?;
    }
    fs::write(&paths[3], b"sidecar")?;
    let width = NonZeroUsize::new(3).expect("positive worker count");
    let expected: Vec<_> = paths.iter().filter(|p| **p != paths[3]).cloned().collect();
    drop(arrange);
    for limit in [None, Some(2)] {
        let mut actual = Vec::new();
        let outcome = info_span!("act", ?limit).in_scope(|| {
            visit(paths.clone(), width, |path| {
                actual.push(path);
                anyhow::ensure!(Some(actual.len()) != limit, "stop at visitor");
                Ok(())
            })
        });
        let _check = info_span!("assert").entered();
        if let Some(n) = limit {
            assert_eq!(
                outcome.expect_err("observer stopped").to_string(),
                "stop at visitor"
            );
            assert_eq!(actual, expected[..n]);
        } else {
            outcome?;
            assert_eq!(actual, expected);
        }
    }
    fs::remove_file(&paths[5])?;
    let mut admitted = Vec::new();
    let err = info_span!("act")
        .in_scope(|| {
            visit(paths, width, |path| {
                admitted.push(path);
                Ok(())
            })
        })
        .expect_err("deleted member");
    let _check = info_span!("assert").entered();
    assert_eq!(admitted, expected[..4]);
    assert_eq!(
        err.downcast_ref::<std::io::Error>()
            .map(std::io::Error::kind),
        Some(std::io::ErrorKind::NotFound)
    );
    Ok(())
}
