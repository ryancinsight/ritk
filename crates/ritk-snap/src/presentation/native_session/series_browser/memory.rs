//! Browser series retain their selected Part 10 payloads for later panel assignments.
use super::*;
use crate::dicom::loader::{load_volume_from_borrowed_series, load_volume_from_preview_bytes};
use crate::dicom::series_tree::DiscoveredSeries;
use ritk_io::format::dicom::DicomSourceFraming;
use std::collections::BTreeMap;

impl SeriesBrowser {
    pub(in crate::presentation::native_session) fn from_scans(
        scans: Vec<ritk_io::ScannedDicomSeries>,
    ) -> Result<Self> {
        let mut entries = Vec::new();
        let mut sources = BTreeMap::new();
        for scan in scans {
            let meta = &scan.metadata;
            let uid = meta
                .series_instance_uid
                .as_deref()
                .ok_or_else(|| anyhow!("missing series UID"))?;
            let info = DicomSeriesInfo::new(
                uid,
                meta.series_description.clone().unwrap_or_default(),
                meta.modality.as_deref().unwrap_or(""),
                meta.patient_id.clone().unwrap_or_default(),
                meta.slices.iter().map(|slice| slice.path.clone()).collect(),
            );
            entries.push(DiscoveredSeries::new(info, meta));
            sources.insert(uid.to_owned(), scan);
        }
        let mut browser = Self::from_tree(&SeriesTree::from_discovery(entries), None)?;
        browser.sources = sources;
        Ok(browser)
    }

    pub(in crate::presentation::native_session) fn load(
        &self,
        index: usize,
    ) -> Result<crate::LoadedVolume> {
        let choice = self
            .choice(index)
            .ok_or_else(|| anyhow!("series outside catalog"))?;
        let scan = self
            .sources
            .get(choice.acquisition.series_instance_uid())
            .ok_or_else(|| anyhow!("missing selected series bytes"))?;
        load_volume_from_borrowed_series(scan)
    }

    pub(in crate::presentation::native_session) fn export_files(
        &self,
        choice: &SeriesChoice,
    ) -> Result<impl Iterator<Item = Result<(&std::path::Path, &[u8])>>> {
        let scan = self
            .sources
            .get(choice.acquisition.series_instance_uid())
            .ok_or_else(|| anyhow!("missing selected series"))?;
        Ok(scan.metadata.slices.iter().map(|slice| {
            // A DICM marker at offset zero already passes the Part 10 parser.
            // An envelope synthesized for viewing cannot supply source file meta.
            anyhow::ensure!(
                matches!(
                    slice.preservation.source_framing,
                    DicomSourceFraming::OriginalPart10 | DicomSourceFraming::RestoredPreamble
                ),
                "DICOM export requires original file metadata for every instance"
            );
            let bytes = slice
                .part10_bytes
                .as_deref()
                .ok_or_else(|| anyhow!("missing DICOM instance"))?;
            Ok((slice.path.as_path(), bytes))
        }))
    }

    pub(super) fn preview_volume(&self, choice: &SeriesChoice) -> Result<crate::LoadedVolume> {
        let slice = self
            .sources
            .get(choice.acquisition.series_instance_uid())
            .and_then(|scan| scan.metadata.slices.first())
            .ok_or_else(|| anyhow!("series preview requires an instance"))?;
        let bytes = slice
            .part10_bytes
            .as_deref()
            .ok_or_else(|| anyhow!("missing preview bytes"))?;
        load_volume_from_preview_bytes(
            slice
                .path
                .to_str()
                .ok_or_else(|| anyhow!("invalid browser filename"))?,
            bytes,
        )
    }
}
