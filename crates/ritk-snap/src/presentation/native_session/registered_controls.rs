//! Per-pane registered display controls. Geometry is shared by drawing and
//! hit-testing, and controls never forward their pointer drag to image tools.

use super::layout::text::{fit_text, text_command};
use super::layout::{text_style, NativeViewport, OverlayCommands};
use super::window_controls::{WindowAction, WindowChromeEvent};
use crate::presentation::{PointerButton, PresentationEvent};
use crate::render::registered_slice::{RegisteredImage, RegisteredViewer, RegisteredViewport};
use anyhow::{Context, Result};
use metis_platform::rasterizer::CornerRadius;
use metis_platform::{Color, Framebuffer, Rect};
use metis_ui_lang::DisplayCommand;

const HEIGHT: i32 = 24;
const WIDTH: i32 = 246;
const BG: Color = Color::rgb(35, 40, 47);
const BTN: Color = Color::rgb(56, 63, 72);
const ACTIVE: Color = Color::rgb(32, 105, 145);
const FG: Color = Color::rgb(232, 239, 245);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Control {
    StepBase(i8),
    StepOverlay(i8),
    ImageOpacity(u8),
    ToggleLabels,
    LabelOpacity(u8),
    RotateSurface { azimuth: i8, elevation: i8 },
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
    capture: Option<Capture>,
}

struct Layout {
    header: Rect,
    rows: [Rect; 5],
}

impl Layout {
    fn for_pane(viewport: &NativeViewport) -> Option<Self> {
        let panel = viewport.panel_rect().ok()?;
        if panel.width < 148 || panel.height < HEIGHT * 7 + 4 {
            return None;
        }
        let inset = super::slice_scrollbar::RIGHT_GUTTER + 6;
        let width = WIDTH.min(panel.width - inset - 6);
        let x = panel.x + panel.width - width - inset;
        let y = panel.y + HEIGHT + 2;
        let header = Rect::new(x, y, width, HEIGHT);
        let rows =
            std::array::from_fn(|i| Rect::new(x, y + (i as i32 + 1) * HEIGHT, width, HEIGHT));
        Some(Self { header, rows })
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
    pub(super) fn owns_capture(&self) -> bool {
        self.capture.is_some()
    }

    pub(super) fn cancel_capture(&mut self) {
        self.capture = None;
    }

    fn outcome(repaint: bool, action: Option<WindowAction>) -> WindowChromeEvent {
        WindowChromeEvent {
            consumed: true,
            repaint,
            action,
        }
    }

    /// Called only for events not already consumed by the main chrome. A
    /// capture that begins here owns completion even outside its pane.
    pub(super) fn handle_event(
        &mut self,
        event: &PresentationEvent,
        viewports: &[NativeViewport],
        surface_visible: bool,
    ) -> Option<WindowChromeEvent> {
        if matches!(
            event,
            PresentationEvent::FocusLost
                | PresentationEvent::PointerCaptureLost
                | PresentationEvent::Resized { .. }
                | PresentationEvent::DpiChanged { .. }
        ) {
            self.cancel_capture();
            return None;
        }
        if let Some(capture) = self.capture {
            let move_x = match event {
                PresentationEvent::PointerMove { x, .. } => Some(*x),
                PresentationEvent::PointerUp { x, button, .. } if *button == capture.button => {
                    self.cancel_capture();
                    Some(*x)
                }
                PresentationEvent::PointerCancel { button, .. } if *button == capture.button => {
                    self.cancel_capture();
                    return Some(Self::outcome(false, None));
                }
                PresentationEvent::PointerDown { button, .. } if *button == capture.button => {
                    // Lost release: abandon the old control before rehit-testing.
                    self.cancel_capture();
                    None
                }
                PresentationEvent::PointerDown { .. }
                | PresentationEvent::PointerUp { .. }
                | PresentationEvent::PointerCancel { .. }
                | PresentationEvent::PointerDoubleClick { .. } => {
                    return Some(Self::outcome(false, None));
                }
                _ => return None,
            };
            if let Some(x) = move_x {
                let action = capture.slider.and_then(|kind| {
                    let layout = Layout::for_pane(viewports.get(capture.pane)?)?;
                    x.is_finite().then(|| WindowAction::Registered {
                        pane: capture.pane,
                        control: slider_action(kind, layout.slider(kind), x),
                    })
                });
                return Some(Self::outcome(action.is_some(), action));
            }
        }
        let (x, y, button) = match event {
            PresentationEvent::PointerDown { x, y, button, .. } => (*x, *y, Some(*button)),
            PresentationEvent::PointerDoubleClick { x, y, .. }
            | PresentationEvent::PointerWheel { x, y, .. } => (*x, *y, None),
            _ => return None,
        };
        let down = button == Some(PointerButton::Left);
        if surface_visible && let Some(rects) = surface_controls(viewports) {
            for (rect, (azimuth, elevation)) in
                rects.into_iter().zip([(-1, 0), (1, 0), (0, -1), (0, 1)])
            {
                if contains(rect, x, y) {
                    if let Some(button) = button {
                        self.capture = Some(Capture {
                            pane: 0,
                            slider: None,
                            button,
                        });
                    }
                    return Some(Self::outcome(
                        down,
                        down.then_some(WindowAction::Registered {
                            pane: 0,
                            control: Control::RotateSurface { azimuth, elevation },
                        }),
                    ));
                }
            }
        }
        for (pane, viewport) in viewports.iter().take(3).enumerate() {
            let Some(layout) = Layout::for_pane(viewport) else {
                continue;
            };
            if contains(layout.header, x, y) {
                if down {
                    self.open[pane] = !self.open[pane];
                }
                if let Some(button) = button {
                    self.capture = Some(Capture {
                        pane,
                        slider: None,
                        button,
                    });
                }
                return Some(Self::outcome(down, None));
            }
            if !self.open[pane] {
                continue;
            }
            for (index, row) in layout.rows.into_iter().enumerate() {
                if !contains(row, x, y) {
                    continue;
                }
                if !down {
                    if let Some(button) = button {
                        self.capture = Some(Capture {
                            pane,
                            slider: None,
                            button,
                        });
                    }
                    return Some(Self::outcome(false, None));
                }
                let mut slider = None;
                let control = match index {
                    0 | 1 => {
                        let direction = if x < f64::from(row.x + HEIGHT) {
                            Some(-1)
                        } else if x >= f64::from(row.x + row.width - HEIGHT) {
                            Some(1)
                        } else {
                            None
                        };
                        direction.map(|direction| {
                            if index == 0 {
                                Control::StepBase(direction)
                            } else {
                                Control::StepOverlay(direction)
                            }
                        })
                    }
                    2 | 4 => {
                        let kind = if index == 2 {
                            DragKind::Image
                        } else {
                            DragKind::Label
                        };
                        let track = layout.slider(kind);
                        if contains(track, x, y) {
                            slider = Some(kind);
                            Some(slider_action(kind, track, x))
                        } else {
                            None
                        }
                    }
                    _ => Some(Control::ToggleLabels),
                };
                self.capture = Some(Capture {
                    pane,
                    slider,
                    button: PointerButton::Left,
                });
                return Some(Self::outcome(
                    control.is_some(),
                    control.map(|control| WindowAction::Registered { pane, control }),
                ));
            }
        }
        None
    }

    pub(super) fn render(
        &self,
        framebuffer: &mut Framebuffer,
        viewports: &[NativeViewport],
        model: &RegisteredViewer,
        camera: Option<[f64; 2]>,
        anonymize: bool,
    ) -> Result<()> {
        let style = text_style(FG, 13)?;
        for (pane, viewport) in viewports.iter().take(3).enumerate() {
            let Some(layout) = Layout::for_pane(viewport) else {
                continue;
            };
            let Some(settings) = model.viewport(pane) else {
                continue;
            };
            let mut overlay = OverlayCommands::with_capacity(25)?;
            let name = |image| image_name(model, image, anonymize);
            let base = name(settings.base);
            let caption = match settings.overlay {
                Some(image) if settings.opacity > 0. => format!(
                    "{} {} + {} @ {:.0}%",
                    if self.open[pane] { "[-]" } else { "[+]" },
                    image_index(settings.base) + 1,
                    image_index(image) + 1,
                    settings.opacity * 100.
                ),
                _ => format!("{} | {}", if self.open[pane] { "[-]" } else { "[+]" }, base),
            };
            paint_row(&mut overlay, layout.header, &caption, ACTIVE, style);
            if self.open[pane] {
                let secondary = settings.overlay.map_or_else(|| "None".to_owned(), name);
                paint_selector(
                    &mut overlay,
                    layout.rows[0],
                    &format!("Image: {base}"),
                    style,
                );
                paint_selector(
                    &mut overlay,
                    layout.rows[1],
                    &format!("Overlay: {secondary}"),
                    style,
                );
                paint_slider(
                    &mut overlay,
                    &layout,
                    DragKind::Image,
                    settings.opacity,
                    style,
                );
                paint_row(
                    &mut overlay,
                    layout.rows[3],
                    if settings.labels_visible {
                        "[x] Canonical labels"
                    } else {
                        "[ ] Canonical labels"
                    },
                    BTN,
                    style,
                );
                paint_slider(
                    &mut overlay,
                    &layout,
                    DragKind::Label,
                    settings.label_opacity,
                    style,
                );
            }
            overlay.into_display_list().render_to(framebuffer);
        }
        if let Some(camera) = camera
            && let Some(rects) = surface_controls(viewports)
        {
            let mut overlay = OverlayCommands::with_capacity(12)?;
            let labels = ["Az -", "Az +", "El -", "El +"];
            for (rect, label) in rects.into_iter().zip(labels) {
                paint_row(&mut overlay, rect, label, ACTIVE, style);
            }
            let first = rects[0];
            let last = rects[3];
            paint_row(
                &mut overlay,
                Rect::new(
                    first.x,
                    first.y + HEIGHT,
                    last.x + last.width - first.x,
                    HEIGHT,
                ),
                &format!("Surface | Az {:.0} / El {:.0}", camera[0], camera[1]),
                BG,
                style,
            );
            overlay.into_display_list().render_to(framebuffer);
        }
        Ok(())
    }
}

// Fixed 2×2 registered layout: viewport 1 defines the right column and
// viewport 2 the lower row. These hit targets lie only in the surface pane.
fn surface_controls(viewports: &[NativeViewport]) -> Option<[Rect; 4]> {
    let right = viewports.get(1)?.panel_rect().ok()?;
    let bottom = viewports.get(2)?.panel_rect().ok()?;
    if right.width < 180 || bottom.height < HEIGHT * 4 {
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

fn image_index(image: RegisteredImage) -> usize {
    match image {
        RegisteredImage::Primary => 0,
        RegisteredImage::Secondary(i) => i + 1,
    }
}

fn from_index(index: usize) -> RegisteredImage {
    if index == 0 {
        RegisteredImage::Primary
    } else {
        RegisteredImage::Secondary(index - 1)
    }
}

fn image_name(model: &RegisteredViewer, image: RegisteredImage, anonymize: bool) -> String {
    if anonymize {
        return format!("Image {}", image_index(image) + 1);
    }
    model
        .image_name(image_index(image))
        .unwrap_or_else(|| "Unavailable".to_owned())
}

fn step(index: usize, count: usize, direction: i8) -> usize {
    if direction < 0 {
        index.checked_sub(1).unwrap_or(count - 1)
    } else {
        (index + 1) % count
    }
}

pub(super) fn apply(model: &mut RegisteredViewer, pane: usize, control: Control) -> Result<()> {
    let mut state: RegisteredViewport = *model
        .viewport(pane)
        .context("missing registered viewport")?;
    match control {
        Control::StepBase(direction) => {
            let next = from_index(step(
                image_index(state.base),
                model.image_count(),
                direction,
            ));
            if state.overlay == Some(next) {
                state.overlay = Some(state.base);
            }
            state.base = next;
        }
        Control::StepOverlay(direction) => {
            // Slot 0 is no overlay; subsequent slots correspond to image IDs.
            let count = model.image_count() + 1;
            let mut index = state.overlay.map_or(0, |i| image_index(i) + 1);
            loop {
                index = step(index, count, direction);
                if index == 0 || from_index(index - 1) != state.base {
                    break;
                }
            }
            state.overlay = index.checked_sub(1).map(from_index);
        }
        Control::ImageOpacity(value) => state.opacity = f32::from(value) / 100.,
        Control::ToggleLabels => state.labels_visible = !state.labels_visible,
        Control::LabelOpacity(value) => state.label_opacity = f32::from(value) / 100.,
        Control::RotateSurface { .. } => {
            anyhow::bail!("surface camera control is not a slice control")
        }
    }
    model.set_viewport(pane, state)
}

fn fill(commands: &mut OverlayCommands, rect: Rect, color: Color) {
    commands.push(DisplayCommand::FillRect {
        rect,
        radius: CornerRadius::SQUARE,
        color,
    });
}

pub(super) fn paint_row(
    commands: &mut OverlayCommands,
    rect: Rect,
    label: &str,
    color: Color,
    style: super::layout::TextStyle,
) {
    fill(commands, rect, color);
    let label = fit_text(label, rect.width - 10, style);
    if let Some(bounds) = style.extent(0, 0, &label) {
        commands.push(text_command(
            label.into_owned(),
            rect.x + 5 - bounds.x,
            rect.y + (rect.height - bounds.height) / 2 - bounds.y,
            style,
        ));
    }
}

fn paint_selector(
    commands: &mut OverlayCommands,
    rect: Rect,
    label: &str,
    style: super::layout::TextStyle,
) {
    paint_row(
        commands,
        Rect::new(rect.x, rect.y, HEIGHT, HEIGHT),
        "<",
        ACTIVE,
        style,
    );
    paint_row(
        commands,
        Rect::new(rect.x + HEIGHT, rect.y, rect.width - 2 * HEIGHT, HEIGHT),
        label,
        BTN,
        style,
    );
    paint_row(
        commands,
        Rect::new(rect.x + rect.width - HEIGHT, rect.y, HEIGHT, HEIGHT),
        ">",
        ACTIVE,
        style,
    );
}

fn paint_slider(
    commands: &mut OverlayCommands,
    layout: &Layout,
    kind: DragKind,
    value: f32,
    style: super::layout::TextStyle,
) {
    let row = layout.rows[match kind {
        DragKind::Image => 2,
        DragKind::Label => 4,
    }];
    let prefix = match kind {
        DragKind::Image => "Mix",
        DragKind::Label => "Labels",
    };
    paint_row(
        commands,
        row,
        &format!("{prefix} {:.0}%", value * 100.),
        BG,
        style,
    );
    let track = layout.slider(kind);
    fill(commands, track, BTN);
    let width = (f64::from(value) * f64::from(track.width)).round() as i32;
    if width > 0 {
        fill(
            commands,
            Rect::new(track.x, track.y, width, track.height),
            ACTIVE,
        );
    }
}
