use super::*;
pub(super) fn selected_acquisition(
    choices: &[SeriesChoice],
    uid: Option<&str>,
    files: Option<&DicomSeriesInfo>,
) -> Result<usize> {
    if let (Some(uid), Some(files)) = (uid, files) {
        let mut wanted: Vec<&std::ffi::OsStr> = files
            .file_paths
            .iter()
            .map(|path| path.as_os_str())
            .collect();
        wanted.sort_unstable();
        return choices
            .iter()
            .position(|choice| {
                choice.acquisition.series_instance_uid() == uid
                    && choice.acquisition.mr_stack() == files.mr_stack()
                    && same_file_set(&choice.acquisition.file_paths, &wanted)
            })
            .ok_or_else(|| anyhow!("selected acquisition is absent from study"));
    }
    match uid {
        Some("") => anyhow::bail!("empty SeriesInstanceUID cannot select an acquisition"),
        Some(uid) => choices
            .iter()
            .position(|choice| choice.acquisition.series_instance_uid() == uid)
            .ok_or_else(|| anyhow!("selected SeriesInstanceUID is absent from study")),
        None => Ok(0),
    }
}

fn same_file_set(paths: &[PathBuf], wanted: &[&std::ffi::OsStr]) -> bool {
    let mut actual: Vec<&std::ffi::OsStr> = paths.iter().map(|path| path.as_os_str()).collect();
    actual.sort_unstable();
    actual == *wanted
}
