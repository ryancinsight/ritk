//! Pointer capture and event routing for registered controls.

use super::super::layout::NativeViewport;
use super::super::window_controls::{WindowAction, WindowChromeEvent};
use super::{
    contains, slider_action, surface_controls, Capture, Control, DragKind, Layout,
    RegisteredControls, HEIGHT,
};
use crate::presentation::{PointerButton, PresentationEvent};

impl RegisteredControls {
    fn outcome(repaint: bool, action: Option<WindowAction>) -> WindowChromeEvent {
        WindowChromeEvent {
            consumed: true,
            repaint,
            action,
        }
    }

    /// Called only for events not already consumed by the main chrome. A
    /// capture that begins here owns completion even outside its pane.
    pub(in crate::presentation::native_session) fn handle_event(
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
            let rotations = rects.into_iter().zip([(-1, 0), (1, 0), (0, -1), (0, 1)]);
            let rotations = rotations.map(|(rect, (azimuth, elevation))| {
                (rect, Control::RotateSurface { azimuth, elevation })
            });
            let presets = super::surface_presets(&rects);
            let buttons = rotations.chain(presets.map(|(rect, _, action)| (rect, action)));
            for (rect, control) in buttons {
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
                        down.then_some(WindowAction::Registered { pane: 0, control }),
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
                    self.lists[pane] = None;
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
                if let Some(list) = self.lists[pane] {
                    self.capture = Some(Capture {
                        pane,
                        slider: None,
                        button: PointerButton::Left,
                    });
                    let choice = list.choice(index, self.image_count);
                    if index == 4 && self.image_count > super::AcquisitionList::PAGE {
                        self.lists[pane] = Some(super::AcquisitionList {
                            start: list.next(self.image_count),
                            ..list
                        });
                    } else if index == 0 || choice.is_some() {
                        self.lists[pane] = None;
                    }
                    let action = choice.map(|slot| WindowAction::Registered {
                        pane,
                        control: if list.overlay {
                            Control::ChooseOverlay(slot)
                        } else {
                            Control::ChooseBase(slot)
                        },
                    });
                    return Some(Self::outcome(true, action));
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
                        if direction.is_none() {
                            self.lists[pane] = Some(super::AcquisitionList {
                                overlay: index == 1,
                                start: 0,
                            });
                        }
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
                    3 if self.has_pet && contains(layout.pet_button(), x, y) => {
                        Some(Control::TogglePetPalette)
                    }
                    _ => Some(Control::ToggleLabels),
                };
                self.capture = Some(Capture {
                    pane,
                    slider,
                    button: PointerButton::Left,
                });
                return Some(Self::outcome(
                    control.is_some() || self.lists[pane].is_some(),
                    control.map(|control| WindowAction::Registered { pane, control }),
                ));
            }
        }
        None
    }
}
