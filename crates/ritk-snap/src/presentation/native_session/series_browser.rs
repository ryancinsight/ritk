//! Persistent study-series catalog for the native RITK viewer.

use crate::render::grayscale::SliceVoi;
use anyhow::{anyhow, Result};
use arrayvec::ArrayVec;
use ritk_io::DicomSeriesInfo;
#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;
use std::path::PathBuf;
use std::sync::Arc;

use crate::app::SnapApp;
#[cfg(not(target_arch = "wasm32"))]
use crate::dicom::loader::load_volume_from_dicom_instance;
#[cfg(target_arch = "wasm32")]
mod memory;
use crate::dicom::series_tree::SeriesTree;
use crate::presentation::{PresentationFrame, PresentationSpacing};

// Twenty grid panels plus six rail cards, each retaining at most 16 KiB RGBA.
const THUMBNAIL_CAPACITY: usize = 26;
const THUMBNAIL_EDGE: u32 = 64;

struct SeriesThumbnail {
    index: usize,
    frame: Option<PresentationFrame>,
}

/// One discovered series and the display metadata used by its preview card.
pub(crate) struct SeriesChoice {
    pub(crate) acquisition: Arc<DicomSeriesInfo>,
    pub(crate) description: Box<str>,
    pub(crate) modality: Box<str>,
    pub(crate) image_count: usize,
    pub(crate) patient_name: Box<str>,
    pub(crate) study_date: Option<Box<str>>,

    pub(super) study_uid: Option<Arc<str>>,
    pub(crate) series_time: Option<Box<str>>,
    pub(crate) patient_number: usize,
    pub(crate) study_number: usize,
    pub(crate) study_series_number: usize,
    pub(crate) study_series_count: usize,
}

/// Discovered series retained while the user switches the active acquisition.
pub(crate) struct SeriesBrowser {
    #[cfg(target_arch = "wasm32")]
    sources: Vec<ritk_io::ScannedDicomSeries>,
    choices: Vec<SeriesChoice>,
    #[cfg(not(target_arch = "wasm32"))]
    pub(super) incomplete: bool,
    #[cfg(not(target_arch = "wasm32"))]
    pub(super) pending: Option<card::Card>,
    active_index: usize,
    first_visible: usize,
    study_count: usize,
    patient_count: usize,
    thumbnails: ArrayVec<SeriesThumbnail, THUMBNAIL_CAPACITY>,
}

impl SeriesBrowser {
    /// Build the browser from RITK's validated study tree.
    pub(crate) fn from_tree(tree: &SeriesTree<'_>, active_uid: Option<&str>) -> Result<Self> {
        Self::from_acquired_tree(tree, active_uid, None)
    }

    /// Rebuild the browser and keep the same acquisition, not merely its UID.
    ///
    /// Split echoes share a Series Instance UID. The file set is what distinguishes
    /// the row whose pixels are already on screen.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn from_tree_keeping(
        tree: &SeriesTree<'_>,
        active: Option<&DicomSeriesInfo>,
    ) -> Result<Self> {
        match active {
            Some(info) => {
                Self::from_acquired_tree(tree, Some(info.series_instance_uid()), Some(info))
            }
            None => Self::from_acquired_tree(tree, None, None),
        }
    }

    fn from_acquired_tree(
        tree: &SeriesTree<'_>,
        active_uid: Option<&str>,
        active_files: Option<&DicomSeriesInfo>,
    ) -> Result<Self> {
        let total = tree.total_series();
        if total == 0 {
            return Err(anyhow!("series browser requires a non-empty study tree"));
        }
        let mut choices = Vec::new();
        choices
            .try_reserve_exact(total)
            .map_err(|_| anyhow!("series browser allocation failed"))?;
        let mut study_count = 0_usize;
        for (patient_index, patient) in tree.patients.iter().enumerate() {
            study_count = study_count
                .checked_add(patient.studies.len())
                .ok_or_else(|| anyhow!("study count overflows usize"))?;
            for (study_index, study) in patient.studies.iter().enumerate() {
                let study_series_count = study.series.len();

                let study_uid = study.study_uid.as_deref().map(Arc::from);
                for (series_index, series) in study.series.iter().enumerate() {
                    let acquisition = Arc::clone(&series.acquisition);
                    let description = acquisition.catalog_title(choices.len());
                    choices.push(SeriesChoice {
                        image_count: acquisition
                            .mr_stack()
                            .map_or(acquisition.file_paths.len(), |stack| stack.frames.len()),
                        modality: acquisition.modality().into(),
                        description: description.into_boxed_str(),
                        patient_name: patient.patient_name.as_ref().into(),
                        study_date: study.study_date.as_deref().map(|value| value.into()),

                        study_uid: study_uid.clone(),
                        series_time: study.series_time.as_deref().map(|value| value.into()),
                        patient_number: patient_index.saturating_add(1),
                        study_number: study_index.saturating_add(1),
                        study_series_number: series_index.saturating_add(1),
                        study_series_count,
                        acquisition,
                    });
                }
            }
        }
        if choices.len() != total {
            return Err(anyhow!(
                "study tree reported {total} series but exposed {}",
                choices.len()
            ));
        }
        let active_index = selected_acquisition(&choices, active_uid, active_files)?;
        let first_visible = active_index;
        Ok(Self {
            #[cfg(target_arch = "wasm32")]
            sources: Default::default(),
            choices,
            #[cfg(not(target_arch = "wasm32"))]
            incomplete: false,
            #[cfg(not(target_arch = "wasm32"))]
            pending: None,
            active_index,
            first_visible,
            study_count,
            patient_count: tree.patients.len(),
            thumbnails: ArrayVec::new(),
        })
    }

    pub(super) fn load_initial(
        &mut self,
        selected: Option<usize>,
    ) -> Result<(crate::LoadedVolume, String)> {
        let (index, volume) = match selected {
            Some(index) => (index, self.load(index)?),
            None => {
                crate::dicom::loader::initial::first_readable(self.len(), |index| self.load(index))?
            }
        };
        let status = self.select_initial(index, selected.is_none())?;
        Ok((volume, status))
    }

    /// Publish the selection of an already decoded initial series.
    pub(super) fn select_initial(&mut self, index: usize, rank_fallback: bool) -> Result<String> {
        let choice = self
            .choice(index)
            .ok_or_else(|| anyhow!("selected series is outside the study catalog"))?;
        let status = if rank_fallback && index > 0 {
            format!(
                "Loaded {} series ({} images); skipped {index} unreadable series.",
                choice.modality, choice.image_count
            )
        } else {
            format!(
                "Loaded {} series ({} images).",
                choice.modality, choice.image_count
            )
        };
        self.set_active(index);
        Ok(status)
    }

    /// Load the selected instance's stack within the discovered file set. Keep
    /// the same exact members for subsequent panel assignment and export.
    #[cfg(not(target_arch = "wasm32"))]
    pub(super) fn load_instance(
        &mut self,
        index: usize,
        instance: &Path,
    ) -> Result<(crate::LoadedVolume, String)> {
        let choice = self
            .choices
            .get_mut(index)
            .ok_or_else(|| anyhow!("selected series is outside the study catalog"))?;
        if choice.acquisition.mr_stack().is_some() {
            let volume = crate::dicom::loader::load_volume_from_series_info(&choice.acquisition)?;
            self.set_active(index);
            return Ok((volume, "Loaded Enhanced MR.".into()));
        }
        if choice.acquisition.series_instance_uid().is_empty() {
            let volume = crate::dicom::loader::load_volume_from_series_info(&choice.acquisition)?;
            self.set_active(index);
            return Ok((volume, "Loaded standalone CT.".into()));
        }
        let _permit = crate::dicom::loader::pressure::selected(&choice.acquisition.file_paths)?;
        let mut scan = ritk_io::scan_dicom_stack_from_files_with_budget(
            &choice.acquisition.file_paths,
            instance,
            crate::dicom::loader::disk_budget(),
        )?;
        anyhow::ensure!(
            scan.metadata.series_instance_uid.as_deref()
                == Some(choice.acquisition.series_instance_uid()),
            "selected DICOM SeriesInstanceUID changed since discovery"
        );
        if choice.acquisition.modality() == "MR" && scan.metadata.classic_mr_group.is_none() {
            scan.metadata.classic_mr_group =
                choice.acquisition.stack_qualifier().map(str::to_owned);
        }
        let mut members: Vec<_> = scan
            .metadata
            .slices
            .iter()
            .map(|slice| slice.path.clone())
            .collect();
        members.sort();
        let mut volume = crate::dicom::loader::load_disk_series(scan)?;
        volume.source = Some(instance.to_owned());
        Arc::make_mut(&mut choice.acquisition).file_paths = members;
        choice.image_count = choice.acquisition.file_paths.len();
        let status = format!(
            "Loaded {} series ({} images).",
            choice.modality, choice.image_count
        );
        self.set_active(index);
        Ok((volume, status))
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(super) fn load(&self, index: usize) -> Result<crate::LoadedVolume> {
        let choice = self
            .choice(index)
            .ok_or_else(|| anyhow!("series outside catalog"))?;
        crate::dicom::loader::load_volume_from_series_info(&choice.acquisition)
    }

    pub(crate) const fn len(&self) -> usize {
        self.choices.len()
    }

    /// In a multi-series catalog, Home and End select a series even if it
    /// is already displayed. With a single series the viewer owns these keys.
    pub(super) fn keyboard_target(&self, key: u32, displayed: Option<usize>) -> Option<usize> {
        use crate::app::action_adapter::{VIRTUAL_KEY_END, VIRTUAL_KEY_HOME};

        let current = displayed.unwrap_or(self.active_index());
        match key {
            VIRTUAL_KEY_HOME if self.len() > 1 => Some(0),
            VIRTUAL_KEY_END if self.len() > 1 => Some(self.len() - 1),
            0x25 => current.checked_sub(1),
            0x27 => current.checked_add(1).filter(|index| *index < self.len()),
            _ => None,
        }
    }

    pub(crate) const fn patient_count(&self) -> usize {
        self.patient_count
    }

    pub(crate) const fn study_count(&self) -> usize {
        self.study_count
    }

    pub(crate) const fn active_index(&self) -> usize {
        self.active_index
    }

    pub(crate) const fn first_visible(&self) -> usize {
        self.first_visible
    }

    /// Restore a scroll position saved before validating a host input batch.
    pub(crate) fn restore_first_visible(&mut self, index: usize) {
        self.first_visible = index.min(self.choices.len().saturating_sub(1));
    }

    pub(crate) fn choice(&self, index: usize) -> Option<&SeriesChoice> {
        self.choices.get(index)
    }

    /// Match the DICOM study even when its series appear in separate patient rows.
    pub(super) fn study_choices<'a>(
        &'a self,
        uid: &'a str,
    ) -> impl Iterator<Item = &'a SeriesChoice> {
        // Multiple Enhanced MR selections share one source object. Study
        // exports must include its original frames once, even on the web
        // where distinct retained objects may have identical filenames.
        let mut seen = std::collections::HashSet::new();
        self.choices.iter().filter(move |choice| {
            let info = &choice.acquisition;
            choice.study_uid.as_deref() == Some(uid)
                && (info.mr_stack().is_none()
                    || seen.insert((info.source_index(), info.file_paths.as_slice())))
        })
    }

    /// Decode a displayed row on first use, retaining only its bounded frame.
    /// Missing or unsupported instances remain unavailable until eviction.
    #[cfg(test)]
    pub(crate) fn thumbnail(&mut self, index: usize) -> Option<&PresentationFrame> {
        self.ensure_thumbnail(index).then_some(())?;
        self.cached_thumbnail(index)
    }

    /// Cache the real first-instance preview for a catalog row.
    pub(crate) fn ensure_thumbnail(&mut self, index: usize) -> bool {
        let Some(choice) = self.choices.get(index) else {
            return false;
        };
        let thumbnail =
            if let Some(position) = self.thumbnails.iter().position(|item| item.index == index) {
                self.thumbnails.remove(position)
            } else {
                if self.thumbnails.is_full() {
                    self.thumbnails.remove(0);
                }
                match self.preview_volume(choice).and_then(render_thumbnail) {
                    Ok(frame) => SeriesThumbnail {
                        index,
                        frame: Some(frame),
                    },
                    Err(_error) => {
                        tracing::warn!(
                            failure = "dicom_decode_or_presentation",
                            "series preview unavailable"
                        );
                        SeriesThumbnail { index, frame: None }
                    }
                }
            };
        self.thumbnails.push(thumbnail);
        true
    }

    /// Read a previously requested card without decoding during drawing.
    pub(crate) fn cached_thumbnail(&self, index: usize) -> Option<&PresentationFrame> {
        self.thumbnails
            .iter()
            .find(|item| item.index == index)?
            .frame
            .as_ref()
    }

    pub(crate) fn index_for_uid(&self, uid: &str) -> Option<usize> {
        if uid.is_empty() {
            return None;
        }
        self.choices
            .iter()
            .position(|choice| choice.acquisition.series_instance_uid() == uid)
    }

    /// Locate a resolved instance by file-set membership, including DICOMDIR.
    #[cfg(not(target_arch = "wasm32"))]
    pub(super) fn index_for_instance(&self, instance: &Path) -> Option<usize> {
        self.choices.iter().position(|choice| {
            choice.acquisition.file_paths.iter().any(|member| {
                member == instance
                    || member
                        .canonicalize()
                        .is_ok_and(|resolved| resolved == instance)
            })
        })
    }

    /// Commit a successfully loaded series as active and keep it in view.
    pub(crate) fn set_active(&mut self, index: usize) -> bool {
        if index >= self.choices.len() {
            return false;
        }
        #[cfg(not(target_arch = "wasm32"))]
        self.pending.take();
        self.active_index = index;
        self.first_visible = index;
        true
    }

    /// Scroll the visible series rows without decoding their pixel data.
    pub(crate) fn scroll_series(&mut self, delta: i32, visible_count: usize) -> bool {
        if delta == 0 || self.choices.is_empty() {
            return false;
        }
        let previous = self.first_visible;
        let visible_count = visible_count.max(1);
        let maximum = self.choices.len().saturating_sub(visible_count);
        self.first_visible = self.first_visible.min(maximum);
        let step = usize::try_from(delta.unsigned_abs())
            .expect("invariant: absolute i32 scroll step fits in usize");
        let next = if delta.is_negative() {
            self.first_visible.saturating_sub(step)
        } else {
            self.first_visible.saturating_add(step).min(maximum)
        };
        if next == previous {
            return false;
        }
        self.first_visible = next;
        true
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl SeriesBrowser {
    fn preview_volume(&self, choice: &SeriesChoice) -> Result<crate::LoadedVolume> {
        let path = choice
            .acquisition
            .file_paths
            .first()
            .ok_or_else(|| anyhow!("series preview requires an instance"))?;
        if let Some(stack) = choice.acquisition.mr_stack() {
            return crate::dicom::loader::enhanced_mr::preview_file(path, stack);
        }
        load_volume_from_dicom_instance(path)
    }
}

fn render_thumbnail(volume: crate::LoadedVolume) -> Result<PresentationFrame> {
    let mut app = SnapApp::default();
    app.load_volume(volume, "Loaded series preview.".into());
    let volume = app
        .loaded
        .as_ref()
        .ok_or_else(|| anyhow!("series preview requires a loaded volume"))?;
    let table = app.followed_file_table(0, 0);
    let window = SliceVoi::Window(super::frame::window_level_for_app(&app));
    let voi = table.map_or(window, SliceVoi::Table);
    let mut frame = PresentationFrame::empty();
    let mut scratch = crate::render::FrameRenderScratch::default();
    frame.render_voi_slice_into(
        volume,
        (0, 0),
        voi,
        app.colormap,
        false,
        app.show_graphic_overlays,
        &mut scratch,
    )?;
    let longest = frame.width().max(frame.height());
    if longest <= THUMBNAIL_EDGE {
        return Ok(frame);
    }
    let scaled = |length: u32| -> Result<u32> {
        Ok(
            u32::try_from(u64::from(length) * u64::from(THUMBNAIL_EDGE) / u64::from(longest))?
                .max(1),
        )
    };
    let width = scaled(frame.width())?;
    let height = scaled(frame.height())?;
    let byte_count = usize::try_from(width * height * 4)?;
    let mut rgba = Vec::new();
    rgba.try_reserve_exact(byte_count)?;
    for row in 0..height {
        let source_row = u64::from(row) * u64::from(frame.height()) / u64::from(height);
        for column in 0..width {
            let source_column = u64::from(column) * u64::from(frame.width()) / u64::from(width);
            let offset =
                usize::try_from((source_row * u64::from(frame.width()) + source_column) * 4)?;
            let pixel = frame
                .rgba()
                .get(offset..offset + 4)
                .ok_or_else(|| anyhow!("series preview sample lies outside frame"))?;
            rgba.extend_from_slice(pixel);
        }
    }
    let [row_spacing, column_spacing] = frame.display_spacing().values();
    let spacing = PresentationSpacing::try_new(
        row_spacing * f64::from(frame.height()) / f64::from(height),
        column_spacing * f64::from(frame.width()) / f64::from(width),
    )?;
    frame.replace_rgba_storage(width, height, spacing, &mut rgba)?;
    Ok(frame)
}

#[cfg(not(target_arch = "wasm32"))]
mod append;
#[cfg(not(target_arch = "wasm32"))]
mod card;
mod selection;
use selection::selected_acquisition;

#[cfg(test)]
#[path = "series_browser/tests.rs"]
mod tests;

#[cfg(test)]
#[path = "series_browser/echo_identity.rs"]
mod echo_identity;
