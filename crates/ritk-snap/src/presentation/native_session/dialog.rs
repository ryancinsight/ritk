//! Folder selection belongs to the interactive host, not the viewer reducer.

use std::path::PathBuf;

pub(super) fn pick_folder() -> anyhow::Result<Option<PathBuf>> {
    #[cfg(windows)]
    {
        use metis_platform::native::{pick, DialogSelection};
        Ok(pick(DialogSelection::Folder)?)
    }
    #[cfg(not(windows))]
    {
        anyhow::bail!("folder selection requires an interactive host; supply a study path")
    }
}
