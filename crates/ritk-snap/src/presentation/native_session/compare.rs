//! Independent state for additional series in the native grid layout.

use super::frame::{empty_axial_view, render_view_into, RenderedView};
use super::layout::{PanelGrid, WorkspaceLayout, MAX_COMPARISON_PANELS};
use super::session::NativeViewerSession;
use crate::app::SnapApp;
use crate::render::FrameRenderScratch;
use crate::LoadedVolume;
use anyhow::{anyhow, Context, Result};
use arrayvec::ArrayString;
use std::fmt::Write as _;
pub(super) mod dimensions;
use dimensions::key;

pub(super) struct ComparePanel {
    pub(super) app: SnapApp,
    pub(super) view: RenderedView,
    scratch: FrameRenderScratch,
    pub(super) series_index: Option<usize>,
}

/// Lazily allocated comparison state with the same logical panel limit as the grid.
#[derive(Default)]
pub(super) struct ComparisonPanels(Vec<ComparePanel>);

impl ComparisonPanels {
    pub(super) fn try_push(&mut self, panel: ComparePanel) -> Result<()> {
        anyhow::ensure!(
            self.0.len() < MAX_COMPARISON_PANELS,
            "comparison panel capacity is full"
        );
        if self.0.len() == self.0.capacity() {
            let next_capacity = self
                .0
                .capacity()
                .saturating_mul(2)
                .clamp(1, MAX_COMPARISON_PANELS);
            self.0.try_reserve_exact(next_capacity - self.0.len())?;
        }
        self.0.push(panel);
        Ok(())
    }

    pub(super) fn remove(&mut self, index: usize) -> ComparePanel {
        self.0.remove(index)
    }

    pub(super) fn clear(&mut self) {
        self.0 = Vec::new();
    }
}

impl std::ops::Deref for ComparisonPanels {
    type Target = [ComparePanel];

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl std::ops::DerefMut for ComparisonPanels {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl<'a> IntoIterator for &'a ComparisonPanels {
    type Item = &'a ComparePanel;
    type IntoIter = std::slice::Iter<'a, ComparePanel>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl<'a> IntoIterator for &'a mut ComparisonPanels {
    type Item = &'a mut ComparePanel;
    type IntoIter = std::slice::IterMut<'a, ComparePanel>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter_mut()
    }
}

impl ComparePanel {
    // A derived panel has no catalog index. A worker can own a slot
    // before it has committed pixels. Neither is available for reuse.
    pub(super) fn vacant(&self) -> bool {
        #[cfg(not(target_arch = "wasm32"))]
        if self.app.primary_load_active() {
            return false;
        }
        self.series_index.is_none() && self.app.loaded.is_none()
    }

    pub(super) fn empty() -> Result<Self> {
        Ok(Self {
            app: SnapApp::default(),
            view: empty_axial_view()?,
            scratch: FrameRenderScratch::default(),
            series_index: None,
        })
    }

    pub(super) fn replace(
        &mut self,
        volume: LoadedVolume,
        series_index: usize,
        status: String,
    ) -> Result<()> {
        self.replace_volume(volume, Some(series_index), status)
    }

    pub(super) fn replace_volume(
        &mut self,
        volume: LoadedVolume,
        series_index: Option<usize>,
        status: String,
    ) -> Result<()> {
        let mut app = SnapApp::default();
        app.load_volume(volume, status);
        let mut view = empty_axial_view()?;
        let mut scratch = FrameRenderScratch::default();
        render_view_into(&app, app.axis, &mut view, &mut scratch)?;
        self.app = app;
        self.view = view;
        self.scratch = scratch;
        self.series_index = series_index;
        Ok(())
    }

    pub(super) fn refresh(&mut self) -> Result<()> {
        if self.app.loaded.is_some() {
            render_view_into(&self.app, self.app.axis, &mut self.view, &mut self.scratch)?;
        }
        Ok(())
    }

    pub(super) fn clear(&mut self) -> Result<()> {
        self.app = SnapApp::default();
        self.view = empty_axial_view()?;
        self.scratch = FrameRenderScratch::default();
        self.series_index = None;
        Ok(())
    }

    pub(super) fn swap_primary(
        &mut self,
        app: &mut SnapApp,
        view: &mut RenderedView,
        scratch: &mut FrameRenderScratch,
        series_index: &mut Option<usize>,
    ) {
        std::mem::swap(&mut self.app, app);
        std::mem::swap(&mut self.view, view);
        std::mem::swap(&mut self.scratch, scratch);
        std::mem::swap(&mut self.series_index, series_index);
    }

    pub(super) const fn rendered_view(&self) -> &RenderedView {
        &self.view
    }
}

impl NativeViewerSession {
    pub(super) fn initialize_comparison_uid(&mut self, uid: &str) -> Result<()> {
        let browser = self
            .series_browser
            .as_ref()
            .ok_or_else(|| anyhow!("series comparison requires a DICOM study catalog"))?;
        let index = browser
            .index_for_uid(uid)
            .ok_or_else(|| anyhow!("comparison SeriesInstanceUID is absent from the study"))?;
        if self.primary_series_index == Some(index) {
            return Err(anyhow!(
                "comparison SeriesInstanceUID must differ from the primary series"
            ));
        }
        let choice = browser
            .choice(index)
            .ok_or_else(|| anyhow!("comparison series index is outside the study catalog"))?;
        let modality = choice.modality.to_string();
        let image_count = choice.image_count;
        let volume = browser
            .load(index)
            .with_context(|| "open the comparison DICOM series")?;
        let mut panel = ComparePanel::empty()?;
        panel.replace(
            volume,
            index,
            format!("Loaded {modality} series ({image_count} images)."),
        )?;
        let grid = PanelGrid::new(2, 1).ok_or_else(|| {
            anyhow!("side-by-side comparison grid is outside the supported range")
        })?;
        self.set_workspace_layout(WorkspaceLayout::Panels(grid))?;
        let target = self
            .compare_panels
            .get_mut(0)
            .ok_or_else(|| anyhow!("side-by-side layout has no second panel"))?;
        *target = panel;
        self.active_panel = 0;
        Ok(())
    }

    pub(super) fn series_panel_label(&self, panel: usize) -> Result<ArrayString<96>> {
        let (index, app) = if panel == 0 {
            (self.primary_series_index, &self.app)
        } else {
            let compare = self
                .compare_panels
                .get(panel - 1)
                .ok_or_else(|| anyhow!("missing comparison panel"))?;
            (compare.series_index, &compare.app)
        };
        let mut label = ArrayString::<96>::new();
        #[cfg(not(target_arch = "wasm32"))]
        if let Some([base, overlay]) = app.overlays.fusion_rows() {
            let view = if panel == 0 {
                &self.views[app.axis]
            } else {
                self.compare_panels[panel - 1].rendered_view()
            };
            let status = view.slice_label.context("missing fusion status")?;
            let selected = app.enhanced_pet_selection();
            let other = app.overlays.overlay_pet_selection();
            let area = self
                .window_chrome
                .viewport_area(self.surface_width, self.surface_height)?;
            let grid = self
                .workspace_layout
                .grid()
                .context("missing comparison grid")?;
            // Prioritize availability and both volume identifiers over the
            // detailed ordinals on narrow panes. Maximize to read the full key.
            for compact in [false, true] {
                label.clear();
                let left = key(other, compact)?;
                let right = key(selected, compact)?;
                let result = if compact {
                    write!(
                        label,
                        "{status} S{}{left}/S{}{right}",
                        overlay + 1,
                        base + 1
                    )
                } else {
                    write!(
                        label,
                        "P{}  S{}{left}/S{}{right}  {status}",
                        panel + 1,
                        overlay + 1,
                        base + 1
                    )
                };
                if result.is_ok()
                    && (compact
                        || (selected.is_none() && other.is_none())
                        || grid.title_fits(area, panel, &label)?)
                {
                    return Ok(label);
                }
            }
            anyhow::bail!("fusion panel label exceeds its buffer");
        }
        // Show actual correspondence, not just whether linking is enabled.
        if panel != self.active_panel
            && self
                .window_chrome
                .position_sync
                .matching_plane(self.active_app(), app)
                == Some(app.displayed_plane(app.axis))
        {
            label
                .try_push_str("Linked | ")
                .map_err(|_| anyhow!("link label exceeds its buffer"))?;
        }
        if app.jpeg2000_sign_conflict {
            label
                .try_push_str("J2K sign conflict | ")
                .map_err(|_| anyhow!("panel warning exceeds its buffer"))?;
        }
        if let Some(selection) = app.enhanced_pet_selection() {
            write!(label, "{} ", key(Some(selection), false)?)
                .map_err(|_| anyhow!("PET label exceeds its buffer"))?;
        }
        if let (Some(browser), Some(index)) = (self.series_browser.as_ref(), index) {
            let choice = browser
                .choice(index)
                .ok_or_else(|| anyhow!("displayed series is absent from its study catalog"))?;
            append_series_panel_label(
                &mut label,
                panel + 1,
                &choice.modality,
                &choice.description,
            )?;
        } else if let Some(volume) = app.loaded.as_ref().filter(|v| v.is_registration_preview()) {
            append_series_panel_label(
                &mut label,
                panel + 1,
                volume.modality.as_deref().unwrap_or("Volume"),
                LoadedVolume::REGISTRATION_PREVIEW,
            )?;
        } else if panel == 0 && self.app.loaded.is_some() {
            write!(&mut label, "P1  |  RITK volume")
                .map_err(|_| anyhow!("primary comparison label exceeds its buffer"))?;
        } else {
            write!(&mut label, "P{}  |  Select a series", panel + 1)
                .map_err(|_| anyhow!("empty comparison label exceeds its buffer"))?;
        }
        Ok(label)
    }

    pub(super) fn reset_comparison(&mut self) {
        if self.window_chrome.position_sync == super::synchronization::PositionSync::Manual {
            self.window_chrome.position_sync = super::synchronization::PositionSync::Automatic;
        }
        self.menu_pane = None;
        self.mpr_axes = [0, 1, 2];
        self.compare_panels.clear();
        self.maximized_panel = None;
        self.workspace_layout = WorkspaceLayout::Orthogonal;
        self.active_panel = 0;
        self.active_view = None;
    }
}

fn append_series_panel_label(
    label: &mut ArrayString<96>,
    panel: usize,
    modality: &str,
    description: &str,
) -> Result<()> {
    write!(label, "P{panel}  |  {modality}  |  ")
        .map_err(|_| anyhow!("comparison modality label exceeds its buffer"))?;
    let mut remaining = label.capacity().saturating_sub(label.len());
    for character in description.chars() {
        let bytes = character.len_utf8();
        if bytes > remaining {
            break;
        }
        label
            .try_push(character)
            .map_err(|_| anyhow!("comparison series label exceeds its buffer"))?;
        remaining = remaining.saturating_sub(bytes);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{append_series_panel_label, ComparePanel, ComparisonPanels, MAX_COMPARISON_PANELS};

    #[test]
    fn comparison_panels_allocate_lazily_and_preserve_capacity_limit() {
        let mut panels = ComparisonPanels::default();
        assert_eq!(panels.0.capacity(), 0);
        assert_eq!(
            std::mem::size_of::<ComparisonPanels>(),
            std::mem::size_of::<Vec<ComparePanel>>()
        );
        let inline_bytes =
            std::mem::size_of::<arrayvec::ArrayVec<ComparePanel, MAX_COMPARISON_PANELS>>();
        assert!(inline_bytes > std::mem::size_of::<ComparisonPanels>());
        for index in 0..MAX_COMPARISON_PANELS {
            let mut panel = ComparePanel::empty().expect("empty panel");
            panel.series_index = Some(index);
            panels.try_push(panel).expect("bounded panel");
        }
        assert!(panels
            .try_push(ComparePanel::empty().expect("empty panel"))
            .is_err());
        assert_eq!(panels.remove(0).series_index, Some(0));
        assert_eq!(panels[0].series_index, Some(1));
        panels.clear();
        assert!(panels.is_empty());
        assert_eq!(panels.0.capacity(), 0);
    }
    use arrayvec::ArrayString;

    #[test]
    fn multibyte_series_descriptions_fit_the_panel_label_buffer() {
        let description = "頭部画像".repeat(20);
        let mut label = ArrayString::<96>::new();

        append_series_panel_label(&mut label, 1, "MR", &description)
            .expect("truncate the label at a UTF-8 character boundary");

        assert_eq!(label.len(), 95);
        assert!(label.as_str().starts_with("P1  |  MR  |  "));
        assert!(label.as_str().ends_with("頭部画"));
    }
}
