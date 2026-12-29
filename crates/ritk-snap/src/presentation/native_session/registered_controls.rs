//! Per-pane registered display controls. Geometry is shared by drawing and
//! hit-testing, and controls never forward their pointer drag to image tools.

mod input;
mod painting;
mod selection;

pub(super) use painting::paint_row;
pub(super) use selection::apply;
#[cfg(test)]
use selection::step;
use selection::{image_index, image_name};

use super::layout::NativeViewport;
#[cfg(test)]
use super::window_controls::WindowAction;
use crate::presentation::PointerButton;
#[cfg(test)]
use crate::presentation::PresentationEvent;
#[cfg(test)]
use crate::render::registered_slice::RegisteredImage;
#[cfg(test)]
use anyhow::{Context, Result};
use metis_platform::Rect;

const HEIGHT: i32 = 24;
const WIDTH: i32 = 246;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Control {
    ChooseBase(usize),
    ChooseOverlay(usize),
    StepBase(i8),
    StepOverlay(i8),
    ImageOpacity(u8),
    ToggleLabels,
    TogglePetPalette,
    LabelOpacity(u8),
    SurfacePreset(SurfacePreset),
    RotateSurface { azimuth: i8, elevation: i8 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SurfacePreset {
    Home,
    Left,
    Right,
    Posterior,
    Anterior,
    Superior,
    Inferior,
}

impl SurfacePreset {
    pub(super) fn angles(self) -> [f64; 2] {
        match self {
            Self::Home => [35., 25.],
            // Camera position in primary LPS coordinates, looking at the center.
            Self::Left => [0., 0.],
            Self::Right => [180., 0.],
            Self::Posterior => [90., 0.],
            Self::Anterior => [270., 0.],
            Self::Superior => [0., 90.],
            Self::Inferior => [0., -90.],
        }
    }
}

#[derive(Clone, Copy)]
enum DragKind {
    Image,
    Label,
}

#[derive(Clone, Copy)]
struct Capture {
    pane: usize,
    slider: Option<DragKind>,
    button: PointerButton,
}

#[derive(Default, Clone)]
pub(super) struct RegisteredControls {
    // Menus are explicitly pinned until toggled closed; each pane is independent.
    open: [bool; 3],
    has_pet: bool,
    lists: [Option<AcquisitionList>; 3],
    image_count: usize,
    capture: Option<Capture>,
}

#[derive(Clone, Copy)]
struct AcquisitionList {
    overlay: bool,
    start: usize,
}

impl AcquisitionList {
    const PAGE: usize = 3;

    fn choice(self, row: usize, count: usize) -> Option<usize> {
        let index = self.start + row.checked_sub(1)?;
        (row <= Self::PAGE && index < count).then_some(index)
    }

    fn next(self, count: usize) -> usize {
        let next = self.start + Self::PAGE;
        if next < count {
            next
        } else {
            0
        }
    }
}

struct Layout {
    header: Rect,
    rows: [Rect; 5],
}

impl Layout {
    fn for_pane(viewport: &NativeViewport) -> Option<Self> {
        Self::in_panel(viewport.panel_rect().ok()?)
    }

    fn in_panel(panel: Rect) -> Option<Self> {
        // Reserve the title, footer and all four anatomical edge labels.
        // The right edge also carries the slice rail and display color bar.
        let inset = super::slice_scrollbar::RIGHT_GUTTER + 70;
        let width = WIDTH.min(panel.width - inset - 32);
        let height = HEIGHT.min((panel.height - 4 * HEIGHT) / 6);
        if width < 120 || height < 15 {
            return None;
        }
        let x = panel.x + panel.width - width - inset;
        let y = panel.y + 2 * HEIGHT;
        let header = Rect::new(x, y, width, height);
        let rows =
            std::array::from_fn(|i| Rect::new(x, y + (i as i32 + 1) * height, width, height));
        Some(Self { header, rows })
    }

    fn pet_button(&self) -> Rect {
        let row = self.rows[3];
        let width = row.width.min(160) / 2;
        Rect::new(row.x + row.width - width, row.y, width, row.height)
    }

    fn slider(&self, kind: DragKind) -> Rect {
        let row = self.rows[match kind {
            DragKind::Image => 2,
            DragKind::Label => 4,
        }];
        Rect::new(
            row.x + row.width / 2,
            row.y + 4,
            row.width - row.width / 2 - 8,
            row.height - 8,
        )
    }
}

pub(super) fn contains(rect: Rect, x: f64, y: f64) -> bool {
    x.is_finite()
        && y.is_finite()
        && x >= f64::from(rect.x)
        && x < f64::from(rect.x + rect.width)
        && y >= f64::from(rect.y)
        && y < f64::from(rect.y + rect.height)
}

fn percent(rect: Rect, x: f64) -> u8 {
    if !x.is_finite() {
        return 0;
    }
    ((x - f64::from(rect.x)) / f64::from((rect.width - 1).max(1)) * 100.)
        .round()
        .clamp(0., 100.) as u8
}

fn slider_action(kind: DragKind, rect: Rect, x: f64) -> Control {
    let value = percent(rect, x);
    match kind {
        DragKind::Image => Control::ImageOpacity(value),
        DragKind::Label => Control::LabelOpacity(value),
    }
}

impl RegisteredControls {
    pub(super) fn new(image_count: usize) -> Self {
        Self {
            image_count,
            ..Self::default()
        }
    }

    pub(super) fn for_subject(model: &crate::render::registered_slice::RegisteredViewer) -> Self {
        let mut controls = Self::new(model.image_count());
        controls.has_pet = (1..model.image_count()).any(|index| model.image_uses_suv(index));
        controls
    }

    pub(super) fn owns_capture(&self) -> bool {
        self.capture.is_some()
    }

    pub(super) fn cancel_capture(&mut self) {
        self.capture = None;
    }
}

// Fixed 2×2 registered layout: viewport 1 defines the right column and
// viewport 2 the lower row. These hit targets lie only in the surface pane.
fn surface_controls(viewports: &[NativeViewport]) -> Option<[Rect; 4]> {
    let right = viewports.get(1)?.panel_rect().ok()?;
    let bottom = viewports.get(2)?.panel_rect().ok()?;
    if right.width < 180 || bottom.height < HEIGHT * 4 + 2 {
        return None;
    }
    let width = (right.width - 12).min(WIDTH);
    let x = right.x + right.width - width - 6;
    Some(std::array::from_fn(|i| {
        Rect::new(
            x + i as i32 * (width / 4),
            bottom.y + HEIGHT + 2,
            width / 4 - 1,
            HEIGHT,
        )
    }))
}

fn surface_presets(rects: &[Rect; 4]) -> [(Rect, &'static str, Control); 7] {
    let first = rects[0];
    let width = rects[3].x + rects[3].width - first.x + 1;
    let home = 48;
    let edge = |i: i32| first.x + home + i * (width - home) / 6;
    let y = first.y + 2 * HEIGHT;
    let button = |index: i32, label, preset| {
        let x = if index == 0 { first.x } else { edge(index - 1) };
        let rect = Rect::new(x, y, edge(index) - x - 1, HEIGHT);
        (rect, label, Control::SurfacePreset(preset))
    };
    [
        button(0, "Home", SurfacePreset::Home),
        button(1, "L", SurfacePreset::Left),
        button(2, "R", SurfacePreset::Right),
        button(3, "P", SurfacePreset::Posterior),
        button(4, "A", SurfacePreset::Anterior),
        button(5, "S", SurfacePreset::Superior),
        button(6, "I", SurfacePreset::Inferior),
    ]
}

#[cfg(test)]
mod pet_tests;
#[cfg(test)]
mod tests;
