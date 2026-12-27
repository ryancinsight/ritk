//! File and folder selection belongs to the interactive host, not the viewer reducer.

use std::path::PathBuf;

#[cfg(any(target_os = "linux", all(test, unix)))]
mod linux;

pub(super) fn pick_folder() -> anyhow::Result<Option<PathBuf>> {
    #[cfg(target_os = "macos")]
    return choose("POSIX path of (choose folder)");
    #[cfg(windows)]
    {
        use metis_platform::native::{pick, DialogSelection};
        Ok(pick(DialogSelection::Folder)?)
    }
    #[cfg(target_os = "linux")]
    return linux::choose(linux::Selection::Folder);
    #[cfg(not(any(windows, target_os = "macos", target_os = "linux")))]
    {
        anyhow::bail!("folder selection requires an interactive host; supply a study path")
    }
}

pub(super) fn pick_file() -> anyhow::Result<Option<PathBuf>> {
    #[cfg(target_os = "macos")]
    return choose("POSIX path of (choose file)");
    #[cfg(windows)]
    {
        use metis_platform::native::{pick, DialogSelection};
        Ok(pick(DialogSelection::File)?)
    }
    #[cfg(target_os = "linux")]
    return linux::choose(linux::Selection::File);
    #[cfg(not(any(windows, target_os = "macos", target_os = "linux")))]
    anyhow::bail!("file selection requires an interactive host")
}

#[cfg(target_os = "macos")]
fn choose(expression: &'static str) -> anyhow::Result<Option<PathBuf>> {
    // A fixed system dialog. Never splice a file name into AppleScript.
    let output = std::process::Command::new("/usr/bin/osascript")
        .args([
            "-e",
            "try",
            "-e",
            expression,
            "-e",
            "on error number -128",
            "-e",
            "return \"\"",
            "-e",
            "end try",
        ])
        .output()?;
    anyhow::ensure!(output.status.success(), "macOS file dialog failed");
    let text = std::str::from_utf8(&output.stdout)?;
    let path = text.strip_suffix('\n').unwrap_or(text);
    Ok((!path.is_empty()).then(|| PathBuf::from(path)))
}

#[cfg(test)]
mod tests;
