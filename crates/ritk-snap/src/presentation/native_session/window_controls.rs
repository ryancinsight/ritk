//! RITK-owned controls rendered in the visible Métis native client area.

mod calibration;
mod events;
mod key_bindings;
mod layout;
mod multi_series;
#[cfg(not(target_arch = "wasm32"))]
mod opacity;
mod series;
mod slice_drag;
mod subject;
#[cfg(test)]
mod test_positions;
use self::layout::{ChromeGeometry, ChromeLayout};
use self::multi_series::MultiSeriesDialog;

use super::export_profile::{AnonymizationScope, Deidentification};
use super::layout::{ViewportArea, WorkspaceLayout};
use super::pressed_buttons::PressedButtons;
use super::series_browser::SeriesBrowser;
use crate::app::SnapApp;
use crate::presentation::{
    PointerButton, PresentationEvent, PresentationFrame, PresentationModifiers,
};
use crate::tools::kind::ToolKind;
use anyhow::Result;
use metis_platform::Framebuffer;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Menu {
    File,
    View,
    Tools,
    Window,
    Display,
    Labels(usize),
    Anonymize,
    AdvancedAnonymize,
    GridPicker,
}

impl Menu {
    fn tab(self) -> Self {
        match self {
            Self::AdvancedAnonymize => Self::Anonymize,
            other => other,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum WindowAction {
    OpenMenu(Menu),
    OpenStudy,
    #[cfg(not(target_arch = "wasm32"))]
    OpenRegisteredWorkspace,
    #[cfg(not(target_arch = "wasm32"))]
    Registered {
        pane: usize,
        control: super::registered_controls::Control,
    },
    AddStudy,
    Labels(super::labels::LabelAction),
    #[cfg(not(target_arch = "wasm32"))]
    Overlay(super::overlays::Action),
    SetImageSort(ritk_io::format::dicom::ImageSortMode),

    Anonymize(AnonymizationScope, Deidentification),

    ReviewStudy,
    ToggleBurnedText,
    ToggleMaskReview,
    ApplyMaskReview,
    CloseMaskReview,
    OpenExportedCopy,
    #[cfg(not(target_arch = "wasm32"))]
    RepairStudy,
    #[cfg(not(target_arch = "wasm32"))]
    ExportCorrected,
    #[cfg(not(target_arch = "wasm32"))]
    RigidRegistration,
    OpenSeriesPicker,
    LoadSelectedSeries,
    Exit,
    SelectSeries(usize),
    SelectSlice {
        panel_index: usize,
        axis: usize,
        index: Option<usize>,
    },
    BrowseSeries {
        series_index: usize,
        panel_index: usize,
    },
    OpenSeriesInNextPanel(usize),
    MaximizePanel(usize),
    ClosePanel {
        index: usize,
        kind: PanelCloseKind,
    },
    ToggleActivePanel,
    CloseActivePanel,
    CloseAllPanels,
    CancelInteraction,
    ActivateNextPanel,
    ActivatePreviousPanel,
    AssignSeries {
        series_index: usize,
        panel_index: usize,
    },
    SelectTool(ToolKind),
    LengthCalibration,
    ApplyLengthCalibration {
        panel: usize,
        reference: crate::app::LengthCalibrationReference,
        known_mm: Option<u32>,
    },
    AssignPointerTool {
        button: PointerButton,
        tool: ToolKind,
    },
    ToggleSeriesPreview,
    SetLayout(WorkspaceLayout),
    SetPlane(crate::ui::AnatomicalPlane),
    ToggleCrosshair,
    TogglePositionSync,
    ToggleNavigationLink,
    ToggleWindowLink,
    AlignCurrentSlices,
    ToggleReferenceLines,
    ToggleOverlay,
    ToggleGraphicOverlays,
    ToggleAnonymizedOverlay,
    ToggleCine,
    StepEnhancedPetVolume(isize),
    ResetView,
    RestoreFileWindow,
    ApplyWindowPreset {
        index: usize,
    },
    ToggleInvert,
    SetColormap(crate::render::NamedColorMap),
    RotateCw,
    RotateCcw,
    RotateHalfTurn,
    FlipHorizontal,
    FlipVertical,
    ResetOrientation,
    ZoomFit,
    ZoomOneToOne,
    ApplyCustomPreset {
        index: usize,
    },
    SaveCustomPreset {
        index: Option<usize>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum PanelCloseKind {
    Close,
    Clear,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PointerOwner {
    None,
    Chrome,
    Pane,
    Series(usize),
    Slice(slice_drag::SliceDrag),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct WindowChromeEvent {
    pub(super) consumed: bool,
    pub(super) repaint: bool,
    pub(super) action: Option<WindowAction>,
}

impl WindowAction {
    /// Defer catalog replacement until all input routed against the old frame has run.
    pub(super) fn opens_study(self) -> bool {
        if self == Self::OpenExportedCopy {
            return true;
        }
        #[cfg(not(target_arch = "wasm32"))]
        if self == Self::OpenRegisteredWorkspace {
            return true;
        }
        matches!(self, Self::OpenStudy | Self::AddStudy)
    }
}

impl WindowChromeEvent {
    const fn consumed(repaint: bool) -> Self {
        Self {
            consumed: true,
            repaint,
            action: None,
        }
    }

    const fn passed() -> Self {
        Self {
            consumed: false,
            repaint: false,
            action: None,
        }
    }
}

#[derive(Clone)]
pub(super) struct WindowChrome {
    #[cfg(not(target_arch = "wasm32"))]
    pub(super) progress: Option<crate::dicom::study_open::stream::Progress>,
    visible: bool,
    #[cfg(not(target_arch = "wasm32"))]
    opacity: opacity::VolumeOpacity,
    #[cfg(not(target_arch = "wasm32"))]
    opacity_strip: Option<metis_platform::Rect>,
    open_menu: Option<Menu>,
    multi_series_dialog: Option<MultiSeriesDialog>,
    subject: Option<subject::SubjectDialog>,
    pub(super) mask_burned_text: bool,
    pub(super) review_masks: bool,
    pub(super) preview: Option<super::mask_preview::Preview>,
    calibration: Option<calibration::CalibrationDialog>,
    pub(super) position_sync: super::synchronization::PositionSync,
    pub(super) link_navigation: bool,
    pub(super) link_window: bool,
    show_series_preview: bool,
    modifiers: PresentationModifiers,
    pointer_owner: PointerOwner,
    pressed_buttons: PressedButtons,
}

impl WindowChrome {
    fn toggle_menu(&mut self, menu: Menu) -> WindowChromeEvent {
        self.open_menu = (self.open_menu != Some(menu)).then_some(menu);
        WindowChromeEvent {
            consumed: true,
            repaint: true,
            action: self
                .open_menu
                .filter(|m| matches!(m, Menu::View | Menu::Anonymize))
                .map(WindowAction::OpenMenu),
        }
    }

    fn observe_modifiers(&mut self, event: &PresentationEvent) {
        self.modifiers = Self::updated_modifiers(self.modifiers, event);
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(super) fn attach_cursor_chord(&self, events: &mut [PresentationEvent]) {
        let mut keys = self.modifiers;
        for event in events {
            keys = Self::updated_modifiers(keys, event);
            if keys.ctrl()
                && keys.shift()
                && let PresentationEvent::PointerDown { modifiers, .. } = event
            {
                *modifiers = keys;
            }
        }
    }

    fn updated_modifiers(
        previous: PresentationModifiers,
        event: &PresentationEvent,
    ) -> PresentationModifiers {
        match event {
            PresentationEvent::KeyDown {
                virtual_key,
                modifiers,
                ..
            } if *virtual_key == 0x11 => PresentationModifiers::new(
                true,
                modifiers.shift(),
                modifiers.alt(),
                modifiers.meta(),
            ),
            PresentationEvent::KeyUp {
                virtual_key,
                modifiers,
            } if *virtual_key == 0x11 => PresentationModifiers::new(
                false,
                modifiers.shift(),
                modifiers.alt(),
                modifiers.meta(),
            ),
            PresentationEvent::KeyDown { modifiers, .. }
            | PresentationEvent::KeyUp { modifiers, .. } => *modifiers,
            PresentationEvent::FocusLost => PresentationModifiers::NONE,
            _ => previous,
        }
    }

    pub(super) const fn new(visible: bool) -> Self {
        Self {
            visible,
            #[cfg(not(target_arch = "wasm32"))]
            opacity: opacity::VolumeOpacity::Default,
            #[cfg(not(target_arch = "wasm32"))]
            opacity_strip: None,
            open_menu: None,
            #[cfg(not(target_arch = "wasm32"))]
            progress: None,
            multi_series_dialog: None,
            subject: None,
            mask_burned_text: false,
            review_masks: false,
            preview: None,
            calibration: None,
            position_sync: super::synchronization::PositionSync::Automatic,
            link_navigation: true,
            link_window: false,
            show_series_preview: true,
            modifiers: PresentationModifiers::NONE,
            pointer_owner: PointerOwner::None,
            pressed_buttons: PressedButtons::EMPTY,
        }
    }

    #[cfg(test)]
    pub(super) const fn multi_series_dialog_is_open(&self) -> bool {
        self.multi_series_dialog.is_some()
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(super) fn blocks_patient_tab(&self) -> bool {
        self.preview.is_some()
            || self.open_menu.is_some()
            || self.multi_series_dialog.is_some()
            || self.calibration.is_some()
            || self.subject.is_some()
    }

    #[cfg(test)]
    pub(super) const fn open_menu(&self) -> Option<Menu> {
        self.open_menu
    }

    pub(super) fn viewport_area(&self, width: u32, height: u32) -> Result<ViewportArea> {
        if !self.visible {
            return Ok(ViewportArea::full(width, height));
        }
        Ok(ChromeGeometry::new(width, height, self.show_series_preview)?.viewport_area)
    }

    pub(super) fn render(
        &self,
        framebuffer: &mut Framebuffer,
        app: &SnapApp,
        series_previews: &[Option<&PresentationFrame>],
        mut browser: Option<&mut SeriesBrowser>,
        workspace_layout: WorkspaceLayout,
        active_panel: usize,
        displayed_series: &[Option<usize>],
    ) -> Result<()> {
        if let Some(preview) = &self.preview {
            return preview.draw(framebuffer);
        }
        if !self.visible {
            return Ok(());
        }
        let mut layout = ChromeLayout::new(
            framebuffer.width(),
            framebuffer.height(),
            self.open_menu,
            app,
            self.show_series_preview,
            workspace_layout,
        )?;
        #[cfg(not(target_arch = "wasm32"))]
        {
            layout.progress = self.progress;
        }
        layout.mark_settings(self);
        if let Some(series_browser) = browser.as_deref_mut() {
            series::prepare_thumbnails(
                series_browser,
                layout.series_preview_area(),
                displayed_series,
            )?;
        }
        layout.render(
            framebuffer,
            app,
            series_previews,
            browser.as_deref(),
            workspace_layout,
            active_panel,
            displayed_series,
        )?;
        if let (Some(dialog), Some(browser)) = (&self.multi_series_dialog, browser.as_deref()) {
            dialog.render(framebuffer, browser)?;
        }
        if let Some(dialog) = &self.subject {
            dialog.render(framebuffer, self.mask_burned_text, self.review_masks)?;
        }
        if let Some(dialog) = &self.calibration {
            dialog.render(framebuffer)?;
        }
        Ok(())
    }

    pub(super) fn volume_opacity(&self) -> f32 {
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.opacity.alpha()
        }
        #[cfg(target_arch = "wasm32")]
        {
            crate::render::mip_vr::DEFAULT_VR_ALPHA
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(super) fn refresh_progress(
        &self,
        framebuffer: &mut Framebuffer,
        app: &SnapApp,
        workspace: WorkspaceLayout,
        panel: usize,
    ) -> Result<Option<metis_platform::Rect>> {
        if !self.visible || self.blocks_patient_tab() || self.progress.is_none() {
            return Ok(None);
        }
        let mut layout = ChromeLayout::new(
            framebuffer.width(),
            framebuffer.height(),
            None,
            app,
            self.show_series_preview,
            workspace,
        )?;
        layout.progress = self.progress;
        layout
            .refresh_status(framebuffer, app, workspace, panel)
            .map(Some)
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(super) fn replace_catalog(&mut self) {
        self.multi_series_dialog = None;
        self.calibration = None;
        self.open_menu = None;
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(super) fn extend_catalog(&mut self, browser: &SeriesBrowser, start: usize) -> Result<()> {
        if let Some(dialog) = &mut self.multi_series_dialog {
            dialog.extend_matches(browser, start)?;
        }
        Ok(())
    }

    pub(super) fn toggle_series_preview(&mut self) {
        self.show_series_preview = !self.show_series_preview;
        self.open_menu = None;
    }

    pub(super) fn open_series_picker(&mut self, browser: Option<&SeriesBrowser>) -> Result<bool> {
        let Some(browser) = browser else {
            return Ok(false);
        };
        self.multi_series_dialog = Some(MultiSeriesDialog::new(browser)?);
        self.open_menu = None;
        self.cancel_pointer_capture();
        Ok(true)
    }

    pub(super) fn take_selected_series(
        &mut self,
    ) -> Option<arrayvec::ArrayVec<usize, { super::layout::MAX_GRID_PANELS }>> {
        self.multi_series_dialog
            .take()
            .map(|dialog| dialog.selected().clone())
    }

    pub(super) fn cancel_pointer_capture(&mut self) {
        self.pointer_owner = PointerOwner::None;
        self.pressed_buttons = PressedButtons::EMPTY;
    }

    pub(super) fn cancel_slice_drag(&mut self) {
        if matches!(self.pointer_owner, PointerOwner::Slice(_)) {
            self.pointer_owner = PointerOwner::Chrome;
        }
    }
}

#[cfg(test)]
#[path = "window_controls/tests.rs"]
mod tests;
