//! Study opening and multi-series workspace transitions.

#[cfg(not(target_arch = "wasm32"))]
use super::dialog::pick_folder;
use super::layout::{PanelGrid, WorkspaceLayout, MAX_GRID_PANELS};
use super::series_browser::SeriesBrowser;
use super::session::NativeViewerSession;
#[cfg(not(target_arch = "wasm32"))]
use crate::dicom::loader::{load_volume_from_path, scan_folder_for_series};
use anyhow::{anyhow, Context, Result};
#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;

impl NativeViewerSession {
    pub(super) fn assign_series_to_next_panel(&mut self, index: usize) -> Result<bool> {
        let browser = self
            .series_browser
            .as_ref()
            .ok_or_else(|| anyhow!("series assignment requires a study catalog"))?;
        if browser.choice(index).is_none() {
            return Err(anyhow!("selected series row is outside the study"));
        }
        self.restore_maximized_panel()?;
        let target = self
            .compare_panels
            .iter()
            .position(|panel| panel.series_index.is_none())
            .map_or_else(
                || self.compare_panels.len().saturating_add(1),
                |index| index + 1,
            );
        if target >= MAX_GRID_PANELS {
            return Err(anyhow!(
                "the viewer has reached its {MAX_GRID_PANELS}-panel limit"
            ));
        }
        if self
            .workspace_layout
            .grid()
            .is_none_or(|grid| grid.panel_count() <= target)
        {
            let grid = PanelGrid::containing_panel(target)
                .ok_or_else(|| anyhow!("selected series exceeds the supported panel range"))?;
            self.set_workspace_layout(WorkspaceLayout::Panels(grid))?;
        }
        self.assign_series_to_panel(index, target)
    }

    /// Replace the displayed study with the one at `path` and remember where
    /// it came from. A study that cannot be opened leaves both as they were.
    #[cfg(not(target_arch = "wasm32"))]
    pub(super) fn open_study_path(&mut self, path: &Path) -> Result<()> {
        self.cancel_study_open();
        self.load_study_path(path)?;
        self.clear_registered();
        self.study_root = Some(path.to_path_buf());
        self.exported_copy = None;
        Ok(())
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn load_study_path(&mut self, path: &Path) -> Result<()> {
        self.end_held_gestures();
        if path.is_dir() {
            let tree = scan_folder_for_series(path).context("discover selected RITK study")?;
            if tree.total_series() == 0 {
                let volume = load_volume_from_path(path).context("open selected RITK study")?;
                self.app
                    .load_volume(volume, "Loaded DICOM study.".to_owned());
                self.series_browser = None;
                self.primary_series_index = None;
                self.reset_comparison();
                return Ok(());
            }

            self.open_catalog(SeriesBrowser::from_tree(&tree, None)?)?;
        } else {
            let volume = load_volume_from_path(path).context("open selected RITK study")?;
            self.app
                .load_volume(volume, "Loaded DICOM study.".to_owned());
            self.series_browser = None;
            self.primary_series_index = None;
            self.reset_comparison();
        }
        Ok(())
    }

    pub(super) fn open_catalog(&mut self, mut browser: SeriesBrowser) -> Result<()> {
        let (volume, status) = browser.load_initial(None)?;
        self.install_loaded_catalog(browser, volume, status);
        Ok(())
    }

    pub(super) fn install_loaded_catalog(
        &mut self,
        browser: SeriesBrowser,
        volume: crate::LoadedVolume,
        status: String,
    ) {
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.cancel_series_loads();
            self.registration = None;
            self.clear_registered();
        }
        #[cfg(target_arch = "wasm32")]
        {
            self.web_export = None;
        }
        self.app.load_volume(volume, status);
        self.primary_series_index = Some(browser.active_index());
        self.series_browser = Some(browser);
        self.reset_comparison();
    }

    pub(super) fn select_series(&mut self, index: usize) -> Result<bool> {
        let Some(browser) = self.series_browser.as_ref() else {
            return Ok(false);
        };
        if browser.choice(index).is_none() {
            return Err(anyhow!("selected series row is outside the study"));
        }
        if self.maximized_panel.is_some() && self.primary_series_index != Some(index) {
            self.restore_maximized_panel()?;
        }
        let browser = self
            .series_browser
            .as_ref()
            .ok_or_else(|| anyhow!("selected series lost its study catalog"))?;
        let browser_active_index = browser.active_index();
        if self.primary_series_index == Some(index) {
            let changed = self.active_panel != 0 || browser_active_index != index;
            self.active_panel = 0;
            self.series_browser
                .as_mut()
                .expect("invariant: selected series retains its study browser")
                .set_active(index);
            return Ok(changed);
        }
        if let Some(panel_index) = self
            .compare_panels
            .iter()
            .position(|panel| panel.series_index == Some(index))
            .map(|index| index.saturating_add(1))
        {
            let panel_is_visible = self
                .workspace_layout
                .grid()
                .is_some_and(|grid| panel_index < grid.panel_count());
            let layout_changed = if panel_is_visible {
                false
            } else {
                let grid = PanelGrid::containing_panel(panel_index)
                    .ok_or_else(|| anyhow!("assigned series exceeds the supported panel range"))?;
                self.set_workspace_layout(WorkspaceLayout::Panels(grid))?
            };
            let changed =
                layout_changed || self.active_panel != panel_index || browser_active_index != index;
            self.active_panel = panel_index;
            self.series_browser
                .as_mut()
                .expect("invariant: selected series retains its study browser")
                .set_active(index);
            return Ok(changed);
        }
        self.assign_series_to_panel(index, self.active_panel)
    }

    pub(super) fn browse_series(&mut self, index: usize, panel_index: usize) -> Result<bool> {
        let Some(browser) = self.series_browser.as_ref() else {
            return Ok(false);
        };
        if browser.choice(index).is_none() {
            return Err(anyhow!("selected series row is outside the study"));
        }
        let layout = self
            .maximized_panel
            .map_or(self.workspace_layout, |maximized| maximized.layout);
        let panel_count = layout.grid().map_or(1, PanelGrid::panel_count);
        if panel_index >= panel_count {
            return Err(anyhow!("browsed series target is outside the study layout"));
        }
        let hidden_panel = self.maximized_panel.is_some() && panel_index != 0;
        let current_series = if panel_index == 0 {
            self.primary_series_index
        } else {
            self.compare_panels
                .get(panel_index - 1)
                .and_then(|panel| panel.series_index)
        };
        if current_series == Some(index) {
            if hidden_panel {
                return Ok(false);
            }
            let changed = self.active_panel != panel_index
                || self
                    .series_browser
                    .as_ref()
                    .is_some_and(|browser| browser.active_index() != index);
            self.active_panel = panel_index;
            self.series_browser
                .as_mut()
                .expect("invariant: browsed series retains its study browser")
                .set_active(index);
            return Ok(changed);
        }

        self.replace_series_at(index, panel_index)?;
        if !hidden_panel {
            self.active_panel = panel_index;
            self.series_browser
                .as_mut()
                .expect("invariant: browsed series retains its study browser")
                .set_active(index);
        }
        Ok(true)
    }

    pub(super) fn assign_series_to_panel(
        &mut self,
        index: usize,
        panel_index: usize,
    ) -> Result<bool> {
        let browser = self
            .series_browser
            .as_ref()
            .ok_or_else(|| anyhow!("series assignment requires a study catalog"))?;
        if browser.choice(index).is_none() {
            return Err(anyhow!("selected series row is outside the study"));
        }
        let panel_count = self
            .workspace_layout
            .grid()
            .map_or(1, |grid| grid.panel_count());
        if panel_index >= panel_count {
            return Err(anyhow!(
                "series assignment target is outside the active layout"
            ));
        }
        let previous_panel = self.active_panel;
        let previous_series = if panel_index == 0 {
            self.primary_series_index
        } else {
            self.compare_panels
                .get(panel_index - 1)
                .ok_or_else(|| anyhow!("series assignment panel is not initialized"))?
                .series_index
        };
        let changed = previous_panel != panel_index || previous_series != Some(index);
        if previous_series == Some(index) {
            self.active_panel = panel_index;
            self.series_browser
                .as_mut()
                .expect("invariant: selected series retains its study browser")
                .set_active(index);
            return Ok(changed);
        }

        self.replace_series_at(index, panel_index)?;
        self.active_panel = panel_index;
        self.series_browser
            .as_mut()
            .expect("invariant: selected series retains its study browser")
            .set_active(index);
        Ok(true)
    }

    fn replace_series_at(&mut self, index: usize, panel_index: usize) -> Result<()> {
        let (browser, modality, image_count) = {
            let browser = self
                .series_browser
                .as_ref()
                .ok_or_else(|| anyhow!("series replacement requires a study catalog"))?;
            let choice = browser
                .choice(index)
                .ok_or_else(|| anyhow!("selected series row is outside the study"))?;
            (browser, choice.modality.to_string(), choice.image_count)
        };
        let volume = if self.primary_series_index == Some(index) {
            self.app
                .loaded
                .as_ref()
                .ok_or_else(|| anyhow!("primary series {index} has no decoded volume"))?
                .clone()
        } else if let Some(panel) = self
            .compare_panels
            .iter()
            .find(|panel| panel.series_index == Some(index))
        {
            panel
                .app
                .loaded
                .as_ref()
                .ok_or_else(|| anyhow!("comparison series {index} has no decoded volume"))?
                .clone()
        } else {
            browser
                .load(index)
                .with_context(|| "open the selected DICOM series")?
        };
        let status = format!("Loaded {modality} series ({image_count} images).");
        if panel_index == 0 {
            self.app.load_volume(volume, status);
            self.primary_series_index = Some(index);
        } else {
            self.compare_panels
                .get_mut(panel_index - 1)
                .ok_or_else(|| anyhow!("series replacement panel is not initialized"))?
                .replace(volume, index, status)?;
        }
        Ok(())
    }

    /// Keep the open catalog and append another study's series after it.
    #[cfg(not(target_arch = "wasm32"))]
    pub(super) fn add_study_path(&mut self, path: &Path) -> Result<()> {
        if self.series_browser.is_none() {
            return self.open_study_path(path);
        }
        let added = scan_folder_for_series(path).context("discover the study to add")?;
        let browser = self
            .series_browser
            .as_ref()
            .ok_or_else(|| anyhow!("the open catalog disappeared while adding a study"))?;
        let mut current =
            crate::dicom::series_tree::SeriesTree::from_entries(entries_from_browser(browser)?);
        let active = self.primary_series_index.and_then(|index| {
            browser
                .choice(index)
                .map(|choice| std::sync::Arc::clone(&choice.acquisition))
        });
        current.append_study(added);
        let browser = SeriesBrowser::from_tree_keeping(&current, active.as_deref())?;
        let added_count = browser.len().saturating_sub(
            self.series_browser
                .as_ref()
                .map(SeriesBrowser::len)
                .unwrap_or(0),
        );
        self.primary_series_index = Some(browser.active_index());
        self.series_browser = Some(browser);
        self.active_app_mut().status_message = if added_count == 0 {
            "That study is already in the catalog.".to_owned()
        } else {
            format!("Added {added_count} series.")
        };
        Ok(())
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(super) fn add_study_from_dialog(&mut self) -> Result<bool> {
        self.end_held_gestures();
        let selected = pick_folder().context("show native study picker")?;
        let Some(path) = selected else {
            return Ok(false);
        };
        self.add_study_path(&path)?;
        Ok(true)
    }

    pub(super) fn apply_image_sort(
        &mut self,
        mode: ritk_io::format::dicom::ImageSortMode,
    ) -> Result<()> {
        let mut maps = {
            let mut volumes = Vec::with_capacity(self.compare_panels.len().saturating_add(1));
            volumes.push(self.app.loaded.as_ref());
            for panel in &self.compare_panels {
                volumes.push(panel.app.loaded.as_ref());
            }
            crate::volume::plan_image_browse(&volumes, mode)?
        };
        self.end_held_gestures();
        self.image_sort = mode;
        if let Some(Some(map)) = maps.first_mut() {
            self.app.install_image_order(std::mem::take(map));
        }
        for (panel, planned) in self.compare_panels.iter_mut().zip(maps.into_iter().skip(1)) {
            if let Some(map) = planned {
                panel.app.install_image_order(map);
            }
        }
        self.refresh_frame()?;
        self.active_app_mut().status_message =
            format!("Sorted images by {}.", sort_mode_label(mode));
        Ok(())
    }

    pub(super) fn report_catalog_result(
        &mut self,
        result: Result<bool>,
        failure: &str,
    ) -> std::result::Result<bool, super::NativeViewerError> {
        match result {
            Ok(changed) => Ok(changed),
            Err(error) => {
                self.active_app_mut().status_message = format!("{failure}: {error:#}");
                Ok(true)
            }
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(super) fn open_study_from_dialog(&mut self) -> Result<bool> {
        self.begin_study_open()
    }
}

fn sort_mode_label(mode: ritk_io::format::dicom::ImageSortMode) -> &'static str {
    use ritk_io::format::dicom::ImageSortMode;
    match mode {
        ImageSortMode::InstanceNumber => "instance number",
        ImageSortMode::Position => "position",
        ImageSortMode::AcquisitionTime => "time",
        ImageSortMode::FileName => "file name",
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn entries_from_browser(
    browser: &SeriesBrowser,
) -> Result<Vec<crate::dicom::series_tree::SeriesEntry<'static>>> {
    let mut entries = Vec::new();
    for index in 0..browser.len() {
        let choice = browser
            .choice(index)
            .ok_or_else(|| anyhow!("catalog row disappeared while adding a study"))?;
        entries.push(crate::dicom::series_tree::SeriesEntry {
            acquisition: std::sync::Arc::clone(&choice.acquisition),
            patient_name: std::borrow::Cow::Owned(choice.patient_name.to_string()),
            study_date: choice
                .study_date
                .as_deref()
                .map(|value| std::borrow::Cow::Owned(value.to_owned())),
            study_uid: choice
                .study_uid
                .as_deref()
                .map(|value| std::borrow::Cow::Owned(value.to_owned())),
            series_time: choice
                .series_time
                .as_deref()
                .map(|value| std::borrow::Cow::Owned(value.to_owned())),
        });
    }
    Ok(entries)
}
