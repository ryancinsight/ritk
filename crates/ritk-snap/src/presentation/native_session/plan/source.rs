//! Partition explicitly selected acquisitions without copying or renaming source files.
use super::*;
use crate::dicom::loader::{load_volume_from_series_info, scan_folder_for_series};
use ritk_dicom::dataset::{DicomFile, DicomTag};
use std::collections::BTreeMap;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Source {
    pub name: String,
    folder: PathBuf,
    #[serde(default)]
    pub partition: Option<usize>,
    pub pose_from: Option<String>,
}

impl Source {
    pub fn folder(&self, root: &Path) -> Result<PathBuf> {
        let path = root.join(&self.folder).canonicalize()?;
        ensure!(
            path.starts_with(root) && path.is_dir(),
            "invalid series path"
        );
        Ok(path)
    }
    pub fn load(&self, root: &Path) -> Result<LoadedVolume> {
        let path = self.folder(root)?;
        let tree = scan_folder_for_series(&path)?;
        ensure!(tree.total_series() == 1, "use a single acquisition folder");
        let series = &tree
            .iter_series()
            .next()
            .context("missing series")?
            .acquisition;
        let mut paths = series.file_paths.clone();
        if let Some(index) = self.partition {
            // Classic multi-stack objects can share one SeriesInstanceUID.
            // Split only on explicit request and rank by size then sequence/IOP.
            let mut groups = BTreeMap::new();
            for file in paths {
                let obj = DicomFile::open(&file)?;
                let seq = obj
                    .element(DicomTag::new(0x18, 0x24))
                    .ok()
                    .map(|e| e.to_str())
                    .transpose()?
                    .unwrap_or_default();
                let iop = obj.element(DicomTag::new(0x20, 0x37))?.to_str()?;
                groups
                    .entry((seq.trim().to_owned(), iop.trim().to_owned()))
                    .or_insert_with(Vec::new)
                    .push(file);
            }
            let mut groups: Vec<_> = groups.into_values().collect();
            groups.sort_by_key(|g| std::cmp::Reverse(g.len()));
            tracing::info!(
                "{} stack sizes {:?}",
                self.name,
                groups.iter().map(Vec::len).collect::<Vec<_>>()
            );
            paths = groups.into_iter().nth(index).context("partition missing")?;
        }
        let mut selected = series.as_ref().clone();
        selected.file_paths = paths;
        load_volume_from_series_info(&selected)
    }
}
