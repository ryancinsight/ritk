//! Menu rows, counts and tab geometry for the native window chrome.
//!
//! The menu tables live beside the panel constructor without growing it past
//! the file budget; `construction` reimports what `ChromeLayout::new` needs.

use super::super::super::labels::LabelAction;
use super::super::super::layout::WorkspaceLayout;
#[cfg(not(target_arch = "wasm32"))]
use super::super::super::overlays::Action;
use super::super::{Menu, WindowAction};
use crate::app::SnapApp;
use crate::label::brush::BrushRadius::{self, Millimeters, Voxels};

mod anonymize;
#[cfg(not(target_arch = "wasm32"))]
mod fusion;
use crate::presentation::PointerButton;
use crate::tools::kind::ToolKind;
use anonymize::{ADVANCED_ITEMS, ANONYMIZE_ITEMS};
use anyhow::{anyhow, Result};
use ritk_io::format::dicom::ImageSortMode;

/// Reassignable pointer buttons in Tools-menu row order with static labels.
///
/// Selecting a row binds the currently selected tool to that button, so the
/// labels stay static while the action carries the tool chosen at click time.
pub(super) const POINTER_BUTTON_ROWS: [(&str, PointerButton); 4] = [
    ("Bind middle button", PointerButton::Middle),
    ("Bind right button", PointerButton::Right),
    ("Bind back button", PointerButton::X1),
    ("Bind forward button", PointerButton::X2),
];

const FILE_ITEMS: &[(&str, WindowAction)] = &[
    ("Open Study...", WindowAction::OpenStudy),
    ("Add Study...", WindowAction::AddStudy),
    #[cfg(not(target_arch = "wasm32"))]
    ("Repair Study Copy...", WindowAction::RepairStudy),
];

const WORKSPACE_ITEMS: &[(&str, WindowAction)] = &[
    #[cfg(not(target_arch = "wasm32"))]
    (
        "Open Registered Workspace...",
        WindowAction::OpenRegisteredWorkspace,
    ),
];

const fn radius(value: BrushRadius) -> WindowAction {
    WindowAction::Labels(LabelAction::Radius(value))
}

const LABEL_ITEMS: &[(&str, WindowAction)] = &[
    #[cfg(not(target_arch = "wasm32"))]
    (
        "Import NIfTI labels...",
        WindowAction::Labels(LabelAction::Nifti),
    ),
    #[cfg(not(target_arch = "wasm32"))]
    (
        "Import DICOM SEG...",
        WindowAction::Labels(LabelAction::Seg),
    ),
    ("Next label", WindowAction::Labels(LabelAction::Next)),
    (
        "Toggle label visibility",
        WindowAction::Labels(LabelAction::Visibility),
    ),
    (
        "Undo label edit  Ctrl+Z",
        WindowAction::Labels(LabelAction::Undo),
    ),
    (
        "Redo label edit  Ctrl+Y",
        WindowAction::Labels(LabelAction::Redo),
    ),
    ("Add label", WindowAction::Labels(LabelAction::Add)),
    ("Single voxel", radius(Voxels(0))),
    ("Radius 1 voxel", radius(Voxels(1))),
    ("Radius 2 voxels", radius(Voxels(2))),
    ("Radius 1 mm", radius(Millimeters(1))),
    ("Radius 2 mm", radius(Millimeters(2))),
    #[cfg(not(target_arch = "wasm32"))]
    (
        "Overlay TRK or TCK...",
        WindowAction::Overlay(Action::Tracts),
    ),
    #[cfg(not(target_arch = "wasm32"))]
    ("Overlay PET folder...", WindowAction::Overlay(Action::Pet)),
    #[cfg(not(target_arch = "wasm32"))]
    ("Cycle PET opacity", WindowAction::Overlay(Action::Opacity)),
    #[cfg(not(target_arch = "wasm32"))]
    ("Clear PET and tracts", WindowAction::Overlay(Action::Clear)),
    #[cfg(not(target_arch = "wasm32"))]
    ("Export Corrected Series...", WindowAction::ExportCorrected),
    #[cfg(not(target_arch = "wasm32"))]
    (
        "Export Corrected PET...",
        WindowAction::Overlay(Action::ExportPet),
    ),
];

const IMAGE_SORTS: &[(&str, ImageSortMode)] = &[
    (
        "Sort images by instance number",
        ImageSortMode::InstanceNumber,
    ),
    ("Sort images by position", ImageSortMode::Position),
    ("Sort images by time", ImageSortMode::AcquisitionTime),
    ("Sort images by file name", ImageSortMode::FileName),
];

const DISPLAY_CONTROLS: &[(&str, WindowAction)] = &[
    ("Flip horizontal  H", WindowAction::FlipHorizontal),
    ("Flip vertical  V", WindowAction::FlipVertical),
    ("Rotate 90 CW  R", WindowAction::RotateCw),
    ("Rotate 90 CCW  Shift+R", WindowAction::RotateCcw),
    ("Rotate 180", WindowAction::RotateHalfTurn),
    ("Reset orientation  Shift+O", WindowAction::ResetOrientation),
    ("Zoom to fit  Ctrl+0", WindowAction::ZoomFit),
    ("Zoom 1:1", WindowAction::ZoomOneToOne),
    (
        "Save W/L as custom...",
        WindowAction::SaveCustomPreset { index: None },
    ),
];

pub(super) const MENU_TABS: &[(Menu, &str, u32)] = &[
    (Menu::File, "File", 54),
    (Menu::View, "View", 58),
    (Menu::Tools, "Tools", 66),
    (Menu::Window, "Window", 78),
    (Menu::Anonymize, "Anonymize", 102),
    (Menu::Display, "Display", 76),
    (Menu::Labels(0), "Labels", 72),
];

pub(super) fn menu_tab_geometry(menu: Menu) -> u32 {
    let menu = menu.tab();
    let mut x = 8_u32;
    for (candidate, _, width) in MENU_TABS.iter().copied() {
        if candidate == menu {
            return x;
        }
        x = x.saturating_add(width);
    }
    0
}

pub(super) fn menu_item_count(
    menu: Menu,
    app: &SnapApp,
    workspace_layout: WorkspaceLayout,
) -> usize {
    match menu {
        Menu::File => {
            FILE_ITEMS.len()
                + usize::from(app.loaded.is_some()) * LABEL_ITEMS.len()
                + WORKSPACE_ITEMS.len()
                + 1
        }

        Menu::Anonymize => ANONYMIZE_ITEMS.len(),
        Menu::AdvancedAnonymize => ADVANCED_ITEMS.len(),
        #[cfg(not(target_arch = "wasm32"))]
        Menu::Fusion => fusion::items(app).len(),
        #[cfg(not(target_arch = "wasm32"))]
        Menu::FusionPalette => crate::render::NamedColorMap::ALL.len(),
        Menu::View => {
            let base = if workspace_layout.is_grid() { 8 } else { 7 };
            base + IMAGE_SORTS.len()
                + 2 * usize::from(has_enhanced_pet_volumes(app))
                + 3
                + usize::from(cfg!(not(target_arch = "wasm32")))
        }
        Menu::Tools => {
            ToolKind::all().len()
                + usize::from(cfg!(not(target_arch = "wasm32")))
                + POINTER_BUTTON_ROWS.len()
                + usize::from(app.has_length_calibration() || app.can_calibrate_length())
        }
        Menu::Window => 6,
        Menu::Display => app
            .browser_window_presets()
            .len()
            .saturating_add(2)
            .saturating_add(crate::render::NamedColorMap::ALL.len())
            .saturating_add(DISPLAY_CONTROLS.len())
            .saturating_add(crate::app::state::MAX_CUSTOM_PRESETS),
        Menu::GridPicker | Menu::Labels(_) => 0,
    }
}

fn has_enhanced_pet_volumes(app: &SnapApp) -> bool {
    #[cfg(not(target_arch = "wasm32"))]
    if app.overlays.has_fusion() {
        return false;
    }
    app.enhanced_pet_selection()
        .is_some_and(|selection| selection.volumes().len() > 1)
}

fn image_sort_or_pet(
    index: usize,
    base: usize,
    app: &SnapApp,
) -> Result<(&'static str, WindowAction, bool)> {
    if let Some(offset) = index.checked_sub(base)
        && let Some(&(label, mode)) = IMAGE_SORTS.get(offset)
    {
        return Ok((label, WindowAction::SetImageSort(mode), false));
    }
    pet_view_item(index - base - IMAGE_SORTS.len(), app)
}

fn pet_view_item(index: usize, app: &SnapApp) -> Result<(&'static str, WindowAction, bool)> {
    match (has_enhanced_pet_volumes(app), index) {
        (true, 0) => Ok((
            "Previous PET volume",
            WindowAction::StepEnhancedPetVolume(-1),
            false,
        )),
        (true, 1) => Ok((
            "Next PET volume",
            WindowAction::StepEnhancedPetVolume(1),
            false,
        )),
        _ => Err(anyhow!("native View menu row is outside its items")),
    }
}

pub(super) fn menu_item(
    menu: Menu,
    index: usize,
    app: &SnapApp,
    workspace_layout: WorkspaceLayout,
) -> Result<(&'static str, WindowAction, bool)> {
    if menu == Menu::View {
        use crate::ui::AnatomicalPlane::{Axial, Coronal, Sagittal};
        let end = menu_item_count(menu, app, workspace_layout);
        #[cfg(not(target_arch = "wasm32"))]
        if index == end - 1 {
            return Ok((
                "Fusion...",
                WindowAction::OpenMenu(Menu::Fusion),
                app.overlays.has_fusion(),
            ));
        }
        let first = end - usize::from(cfg!(not(target_arch = "wasm32"))) - 3;
        if let Some(plane) = index
            .checked_sub(first)
            .and_then(|i| [Axial, Coronal, Sagittal].get(i).copied())
        {
            return Ok((
                plane.label(),
                WindowAction::SetPlane(plane),
                app.axis_for_plane(plane) == app.axis,
            ));
        }
    }
    match menu {
        #[cfg(not(target_arch = "wasm32"))]
        Menu::Fusion | Menu::FusionPalette => fusion::item(menu, app, index),
        Menu::File if index == menu_item_count(menu, app, workspace_layout) - 1 => {
            Ok(("Exit", WindowAction::Exit, false))
        }
        Menu::File => FILE_ITEMS
            .iter()
            .chain(LABEL_ITEMS.iter().filter(|_| app.loaded.is_some()))
            .chain(WORKSPACE_ITEMS)
            .nth(index)
            .map(|&(label, action)| {
                let selected = action == radius(app.label_brush_radius);
                (label, action, selected)
            })
            .ok_or_else(|| anyhow!("native File menu row is outside its items")),

        Menu::Anonymize | Menu::AdvancedAnonymize => {
            let items = if menu == Menu::Anonymize {
                &ANONYMIZE_ITEMS[..]
            } else {
                &ADVANCED_ITEMS[..]
            };
            let &(label, action) = items
                .get(index)
                .ok_or_else(|| anyhow!("native Anonymize menu row is outside its items"))?;
            Ok((label, action, false))
        }
        Menu::View if workspace_layout.is_grid() => match index {
            0 => Ok((
                "Toggle series browser",
                WindowAction::ToggleSeriesPreview,
                false,
            )),
            1 => Ok((
                "Toggle cine playback",
                WindowAction::ToggleCine,
                app.cine.enabled,
            )),
            2 => Ok(("Reset view", WindowAction::ResetView, false)),
            3 => Ok((
                "Toggle position sync  F5",
                WindowAction::TogglePositionSync,
                false,
            )),
            4 => Ok((
                "Align current slices  Shift+F5",
                WindowAction::AlignCurrentSlices,
                false,
            )),
            5 => Ok((
                "Cross-reference lines  Ctrl+F12",
                WindowAction::ToggleReferenceLines,
                false,
            )),
            6 => Ok((
                "Link pan and zoom  F6",
                WindowAction::ToggleNavigationLink,
                false,
            )),
            7 => Ok((
                "Link window settings  Shift+F6",
                WindowAction::ToggleWindowLink,
                false,
            )),
            _ => image_sort_or_pet(index, 8, app),
        },
        Menu::View => match index {
            0 => Ok((
                "Toggle series browser",
                WindowAction::ToggleSeriesPreview,
                false,
            )),
            1 => Ok((
                "Toggle linked crosshair",
                WindowAction::ToggleCrosshair,
                app.show_crosshair,
            )),
            2 => Ok((
                "Toggle clinical overlay",
                WindowAction::ToggleOverlay,
                app.show_overlay,
            )),
            3 => Ok((
                "Toggle graphic overlays",
                WindowAction::ToggleGraphicOverlays,
                app.show_graphic_overlays,
            )),
            // Chrome-level state is invisible to the menu layout, so the row
            // never shows checked; see ToggleSeriesPreview above.
            4 => Ok((
                "Toggle anonymized overlay",
                WindowAction::ToggleAnonymizedOverlay,
                false,
            )),
            5 => Ok((
                "Toggle cine playback",
                WindowAction::ToggleCine,
                app.cine.enabled,
            )),
            6 => Ok(("Reset view", WindowAction::ResetView, false)),
            _ => image_sort_or_pet(index, 7, app),
        },
        Menu::Tools => {
            let tool_rows = ToolKind::all().len();
            if index < tool_rows {
                let tool = ToolKind::all()
                    .iter()
                    .copied()
                    .nth(index)
                    .ok_or_else(|| anyhow!("native Tools menu row is outside its items"))?;
                return Ok((
                    if workspace_layout.is_grid() && tool == ToolKind::Crosshair {
                        "3D cursor  Q"
                    } else {
                        tool.label()
                    },
                    WindowAction::SelectTool(tool),
                    app.active_tool == tool,
                ));
            }
            let calibrated = app.has_length_calibration();
            let calibration_row = calibrated || app.can_calibrate_length();
            if calibration_row && index == tool_rows {
                let label = if calibrated {
                    "Reset length calibration"
                } else {
                    "Calibrate last distance..."
                };
                return Ok((label, WindowAction::LengthCalibration, false));
            }
            #[cfg(not(target_arch = "wasm32"))]
            if index == tool_rows + usize::from(calibration_row) + POINTER_BUTTON_ROWS.len() {
                return Ok((
                    "Rigid registration (P2 to P1)",
                    WindowAction::RigidRegistration,
                    false,
                ));
            }
            let (label, button) = POINTER_BUTTON_ROWS
                .get(index - tool_rows - usize::from(calibration_row))
                .ok_or_else(|| anyhow!("native Tools menu row is outside its items"))?;
            Ok((
                label,
                WindowAction::AssignPointerTool {
                    button: *button,
                    tool: app.active_tool,
                },
                app.pointer.bindings.tool_for(*button, app.active_tool) == app.active_tool,
            ))
        }
        Menu::Window => match index {
            0 => Ok((
                "Three-plane MPR",
                WindowAction::SetLayout(WorkspaceLayout::Orthogonal),
                !workspace_layout.is_grid(),
            )),
            1 => Ok((
                "Panel layout...",
                WindowAction::OpenMenu(Menu::GridPicker),
                workspace_layout.is_grid(),
            )),
            2 => Ok((
                "Maximize / restore panel  Ctrl+M",
                WindowAction::ToggleActivePanel,
                false,
            )),
            3 => Ok((
                "Close active panel  Ctrl+F4",
                WindowAction::CloseActivePanel,
                false,
            )),
            4 => Ok((
                "Close all panels  Shift+F4",
                WindowAction::CloseAllPanels,
                false,
            )),
            5 => Ok((
                "Open multiple series...  F4",
                WindowAction::OpenSeriesPicker,
                false,
            )),
            _ => Err(anyhow!("native Window menu row is outside its items")),
        },
        Menu::Display => {
            if index == 0 {
                return Ok((
                    "Default file window  0",
                    WindowAction::RestoreFileWindow,
                    false,
                ));
            }
            let index = index - 1;
            let presets = app.browser_window_presets();
            if let Some(preset) = presets.get(index) {
                return Ok((
                    preset.name,
                    WindowAction::ApplyWindowPreset { index },
                    app.browser_window_preset_index() == Some(index),
                ));
            }
            if index == presets.len() {
                return Ok((
                    "Invert display  I",
                    WindowAction::ToggleInvert,
                    app.invert_display,
                ));
            }
            let colormap_index = index.saturating_sub(presets.len().saturating_add(1));
            if colormap_index < crate::render::NamedColorMap::ALL.len() {
                let map = crate::render::NamedColorMap::ALL[colormap_index];
                return Ok((
                    map.label(),
                    WindowAction::SetColormap(map),
                    app.colormap == map,
                ));
            }
            let control_index = colormap_index - crate::render::NamedColorMap::ALL.len();
            if let Some(&(label, action)) = DISPLAY_CONTROLS.get(control_index) {
                let checked = match action {
                    WindowAction::FlipHorizontal => app.view_transform.flip_h,
                    WindowAction::FlipVertical => app.view_transform.flip_v,
                    _ => false,
                };
                return Ok((label, action, checked));
            }
            let custom = control_index - DISPLAY_CONTROLS.len();
            let label = crate::app::state::CUSTOM_PRESET_LABELS
                .get(custom)
                .ok_or_else(|| anyhow!("native Display menu row is outside its items"))?;
            Ok((
                label,
                WindowAction::ApplyCustomPreset { index: custom },
                app.custom_preset_index() == Some(custom),
            ))
        }
        Menu::GridPicker | Menu::Labels(_) => Err(anyhow!("custom popup has no static menu rows")),
    }
}
