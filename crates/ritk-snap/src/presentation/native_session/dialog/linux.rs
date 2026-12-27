//! Use the system GTK chooser through Zenity on X11 and Wayland.
//! The child inherits the application's display and runs without a shell.

use anyhow::{ensure, Context, Result};
use std::{ffi::OsString, os::unix::ffi::OsStringExt, path::PathBuf, process::Command};

pub(super) enum Selection {
    File,
    Folder,
}

// Zenity defaults to 1 for cancellation. GTK also returns 1 when it cannot
// open the display. Give dialog outcomes private child-only exit codes so
// that a startup failure cannot masquerade as a user declining a selection.
const CANCEL: i32 = 42;
const ESCAPE: i32 = 43;

fn command(selection: Selection) -> Command {
    let mut child = Command::new("zenity");
    child.arg("--file-selection");
    match selection {
        Selection::File => child.arg("--title=AsterSlice - Select a file"),
        Selection::Folder => child.args(["--directory", "--title=AsterSlice - Select a folder"]),
    };
    child
        .env("ZENITY_OK", "0")
        .env("ZENITY_CANCEL", CANCEL.to_string())
        .env("ZENITY_ESC", ESCAPE.to_string())
        .env("ZENITY_ERROR", "44")
        .env("ZENITY_TIMEOUT", "45");
    child
}

#[cfg(target_os = "linux")]
pub(super) fn choose(selection: Selection) -> Result<Option<PathBuf>> {
    run(command(selection))
}

fn run(mut child: Command) -> Result<Option<PathBuf>> {
    let result = child
        .output()
        .context("Start the Linux chooser. Install Zenity and make it available on PATH")?;
    selection(
        result.status.code(),
        result.stdout,
        !result.stderr.is_empty(),
    )
}

fn selection(code: Option<i32>, mut bytes: Vec<u8>, diagnostic: bool) -> Result<Option<PathBuf>> {
    match code {
        Some(CANCEL) if bytes.is_empty() => return Ok(None),
        // Some GtkFileDialog versions route a failed backend through ESC
        // with an error diagnostic, while a normal dismissal has no payload.
        Some(ESCAPE) if bytes.is_empty() && !diagnostic => return Ok(None),
        Some(0) => {}
        _ => {
            anyhow::bail!("Zenity chooser failed. Check the X11 or Wayland display and GTK session")
        }
    }
    // Remove precisely Zenity's final newline. Whitespace, embedded
    // newlines, trailing CR and non-UTF-8 bytes can all belong to the name.
    ensure!(
        bytes.pop() == Some(b'\n') && !bytes.contains(&0),
        "Invalid Zenity path response"
    );
    let path = PathBuf::from(OsString::from_vec(bytes));
    ensure!(path.is_absolute(), "Zenity did not return an absolute path");
    Ok(Some(path))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::ffi::OsStrExt;

    #[test]
    fn chooser_preserves_unix_path_bytes_and_only_removes_the_record_delimiter() -> Result<()> {
        let _trace = crate::tests::trace();
        let path = tracing::info_span!("arrange").in_scope(|| b"/tmp/  a\xff \n\r\n".to_vec());
        let selected = tracing::info_span!("act").in_scope(|| selection(Some(0), path, false))?;
        let _assert = tracing::info_span!("assert").entered();
        assert_eq!(
            selected.context("path missing")?.as_os_str().as_bytes(),
            b"/tmp/  a\xff \n\r"
        );
        assert_eq!(
            selection(Some(0), b"/a\n\n".to_vec(), true)?
                .context("trailing newline")?
                .as_os_str()
                .as_bytes(),
            b"/a\n"
        );
        Ok(())
    }

    #[test]
    fn cancellation_is_distinct_from_failure_and_malformed_output() -> Result<()> {
        let _trace = crate::tests::trace();
        let rejected = tracing::info_span!("arrange").in_scope(|| {
            [
                (None, "", false),
                (Some(1), "", false),
                (Some(1), "", true),
                (Some(44), "", false),
                (Some(45), "", false),
                (Some(ESCAPE), "", true),
                (Some(CANCEL), "/unexpected\n", false),
                (Some(0), "", false),
                (Some(0), "\n", false),
                (Some(0), "/truncated", false),
                (Some(0), "relative\n", false),
                (Some(0), "/x\0y\n", false),
            ]
        });
        let results = tracing::info_span!("act").in_scope(|| {
            rejected.map(|(code, value, diagnostic)| {
                selection(code, value.as_bytes().to_vec(), diagnostic)
            })
        });
        let _assert = tracing::info_span!("assert").entered();
        assert!(results.iter().all(Result::is_err));
        assert_eq!(selection(Some(CANCEL), Vec::new(), true)?, None);
        assert_eq!(selection(Some(ESCAPE), Vec::new(), false)?, None);
        Ok(())
    }

    #[test]
    fn missing_zenity_is_actionable_for_each_selection_kind() -> Result<()> {
        let _trace = crate::tests::trace();
        let empty = tracing::info_span!("arrange").in_scope(tempfile::tempdir)?;
        for (mode, folder) in [(Selection::File, false), (Selection::Folder, true)] {
            let mut child = command(mode);
            assert_eq!(child.get_args().any(|a| a == "--directory"), folder);
            child.env("PATH", empty.path());
            let error = tracing::info_span!("act")
                .in_scope(|| run(child))
                .expect_err("missing chooser");
            let _assert = tracing::info_span!("assert").entered();
            assert_eq!(
                error
                    .downcast_ref::<std::io::Error>()
                    .context("missing I/O cause")?
                    .kind(),
                std::io::ErrorKind::NotFound
            );
            assert!(error.to_string().contains("Install Zenity"));
        }
        Ok(())
    }
}
