use super::*;
use std::{
    cell::Cell,
    fs,
    io::{BufRead, BufReader, Write},
    process::{Command, Stdio},
    sync::mpsc,
    time::Duration,
};

type Doc = Subject<3>;
const LIMIT: usize = 1 << 20;
thread_local! { static ARMED: Cell<bool> = const { Cell::new(false) }; }

pub(super) fn arm() {
    ARMED.set(std::env::var_os("RITK_COMMIT_CHILD").is_some());
}
pub(crate) fn pause(point: &str) {
    if ARMED.get() && std::env::var("RITK_STOP").as_deref() == Ok(point) {
        writeln!(std::io::stderr().lock(), "ready {point}").expect("signal parent");
        loop {
            std::thread::park();
        }
    }
}

#[test]
fn child() -> Result<()> {
    let Ok(mode) = std::env::var("RITK_COMMIT_CHILD") else {
        return Ok(());
    };
    let path = "target.h5";
    let _published = match mode.as_str() {
        "create" => Doc::new("new")?.create(path)?,
        "replace" => Doc::new("new")?.replace(path)?,
        "amend" => {
            let mut edit = Doc::amend(path, LIMIT)?;
            edit.subject_mut().add_agent("a", "new")?;
            edit.commit()?
        }
        _ => anyhow::bail!("unknown mode"),
    };
    pause("published");
    anyhow::bail!("missed requested interruption")
}

#[test]
fn kill_at_each_boundary() -> Result<()> {
    for mode in ["create", "replace", "amend"] {
        for point in ["manifest", "finalized", "sealed", "published"] {
            let dir = tempfile::tempdir()?;
            let path = dir.path().join("target.h5");
            let before = if mode == "create" {
                None
            } else {
                let _published = Doc::new("old")?.create(&path)?;
                Some(fs::read(&path)?)
            };
            let mut child = Command::new(std::env::current_exe()?)
                .current_dir(dir.path())
                .args(["--exact", "publication::tests::child", "--nocapture"])
                .stderr(Stdio::piped())
                .env("RITK_COMMIT_CHILD", mode)
                .env("RITK_STOP", point)
                .spawn()?;
            // A child parked inside the encoder signals the exact boundary.
            // The deadline only detects a hung child. Reap it before joining
            // the pipe reader so timeout and early exit cannot leak a child.
            let pipe = child.stderr.take().context("missing child pipe")?;
            let (send, receive) = mpsc::channel();
            let (ready, status) = std::thread::scope(|scope| {
                scope.spawn(move || {
                    let marker = format!("ready {point}");
                    for line in BufReader::new(pipe).lines().map_while(Result::ok) {
                        if line == marker {
                            let _ = send.send(());
                            break;
                        }
                    }
                });
                let ready = receive.recv_timeout(Duration::from_secs(30));
                let _ = child.kill();
                (ready, child.wait())
            });
            let status = status?;
            ready.with_context(|| format!("missed {mode}/{point}, child status {status}"))?;
            assert!(!status.success());
            #[cfg(unix)]
            {
                use std::os::unix::process::ExitStatusExt;
                assert_eq!(status.signal(), Some(9));
            }
            if point == "published" {
                let back = Doc::open_verified(&path, LIMIT)?;
                if mode == "amend" {
                    assert_eq!(back.agent("a"), Some("new"));
                } else {
                    assert_eq!(back.identity(), "new");
                }
            } else if let Some(old) = before {
                assert_eq!(fs::read(&path)?, old);
                assert_eq!(Doc::open_verified(&path, LIMIT)?.identity(), "old");
            } else {
                assert!(!path.try_exists()?);
            }
            std::io::Write::write_fmt(
                &mut std::io::stderr().lock(),
                format_args!("recovered {mode}/{point} {status}\n"),
            )?;
        }
    }
    Ok(())
}

#[test]
fn refuse_damaged_unsealed_stale_or_oversize() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let p = dir.path().join("doc.h5");
    let doc = Doc::new("original")?;
    doc.write(fs::File::create(&p)?)?;
    assert!(Doc::amend(&p, LIMIT).is_err());
    let _published = doc.replace(&p)?;
    let old = fs::read(&p)?;
    assert!(doc.create(&p).is_err());
    assert!(Doc::amend(&p, 1).is_err());
    drop(Doc::amend(&p, LIMIT)?);
    let mut invalid = Doc::amend(&p, LIMIT)?;
    let error = invalid
        .subject_mut()
        .add_agent("large", &"x".repeat(1 << 24))
        .expect_err("reject an oversized manifest before mutation");
    assert_eq!(
        error
            .downcast_ref::<crate::Diagnostic>()
            .context("diagnostic")?
            .code,
        "SUB013"
    );
    assert_eq!(invalid.subject_mut().agent("large"), None);
    assert_eq!(fs::read(&p)?, old);
    // Fault injection retains coverage of a commit-time encoder failure
    // now that an oversized entry cannot be inserted through the public API.
    invalid.subject_mut().meta_bytes += 1;
    assert!(invalid.commit().is_err());
    assert_eq!(fs::read(&p)?, old);
    assert_eq!(fs::read_dir(dir.path())?.count(), 1);
    let stale = Doc::amend(&p, LIMIT)?;
    let mut winner = Doc::amend(&p, LIMIT)?;
    winner.subject_mut().add_agent("a", "first")?;
    let _published = winner.commit()?;
    let good = fs::read(&p)?;
    assert!(stale.commit().is_err());
    assert_eq!(fs::read(&p)?, good);
    let pending = Doc::amend(&p, LIMIT)?;
    let mut bytes = good.clone();
    let i = bytes
        .windows(8)
        .position(|s| s == b"original")
        .context("identity")?;
    bytes[i] ^= 1;
    fs::write(&p, &bytes)?;
    assert!(pending.commit().is_err());
    assert!(Doc::amend(&p, LIMIT).is_err());
    assert_eq!(fs::read(&p)?, bytes);
    let mut bytes = good;
    let offset = slot(View::from_file(&fs::File::open(&p)?))?;
    bytes[usize::try_from(offset)?] ^= 1;
    fs::write(&p, &bytes)?;
    assert!(Doc::open_verified(&p, LIMIT).is_err());
    assert!(Doc::amend(&p, LIMIT).is_err());
    Ok(())
}
