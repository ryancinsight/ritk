// Adapted from Métis c8692b9, copyright (c) 2026 Ryan Clanton, MIT (see LICENSE-MIT).
//! Translate physical client coordinates and logical keys into the shared PAL vocabulary.

use metis_core::input::{FunctionKey, Key as Shortcut};
use metis_platform::native::{
    CompositionPhase, ModifierState, MouseButton, WindowEvent, MAX_COMPOSITION_UNITS,
    MAX_WINDOW_EVENTS,
};
use num_traits::ToPrimitive;
use std::io;
use winit::{
    dpi::PhysicalPosition,
    event::{ElementState, Ime, MouseButton as Button, MouseScrollDelta, WindowEvent as Event},
    keyboard::{Key, ModifiersState, NamedKey},
    platform::modifier_supplement::KeyEventExtModifierSupplement,
};

#[derive(Default)]
pub(super) struct Input {
    pub(super) events: Vec<WindowEvent>,
    modifiers: ModifierState,
    position: Option<(i32, i32)>,
    composing: bool,
    last_dpi: Option<u32>,
}

impl Input {
    pub(super) fn push(&mut self, event: WindowEvent) -> io::Result<()> {
        if self.events.len() >= MAX_WINDOW_EVENTS {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "native input batch overflow",
            ));
        }
        self.events.push(event);
        Ok(())
    }

    pub(super) fn scale(&mut self, scale: f64) -> io::Result<()> {
        let current = dpi(scale)?;
        if self.last_dpi != Some(current) {
            self.push(WindowEvent::DpiChanged { dpi: current })?;
            self.last_dpi = Some(current);
        }
        Ok(())
    }

    pub(super) fn event(&mut self, event: Event) -> io::Result<()> {
        match event {
            Event::CloseRequested => self.push(WindowEvent::CloseRequested),
            Event::Destroyed => self.push(WindowEvent::Destroyed),
            Event::Focused(true) => self.push(WindowEvent::FocusGained),
            Event::Focused(false) => {
                self.modifiers = ModifierState::NONE;
                self.cancel()?;
                self.push(WindowEvent::FocusLost)
            }
            Event::Resized(size) => self.push(WindowEvent::Resized {
                width: size.width,
                height: size.height,
            }),
            Event::ScaleFactorChanged { scale_factor, .. } => self.scale(scale_factor),
            Event::ModifiersChanged(modifiers) => {
                self.modifiers = held(modifiers.state());
                Ok(())
            }
            Event::CursorMoved { position, .. } => self.cursor(position),
            Event::CursorLeft { .. } => {
                self.position = None;
                self.push(WindowEvent::PointerCaptureLost)
            }
            Event::MouseInput { state, button, .. } => self.button(state, button),
            Event::MouseWheel { delta, .. } => self.wheel(delta),
            Event::KeyboardInput {
                event,
                is_synthetic: false,
                ..
            } => self.key(
                &event.key_without_modifiers(),
                event.state,
                event.repeat,
                event.text.as_deref(),
            ),
            Event::Ime(ime) => self.ime(ime),
            _ => Ok(()),
        }
    }

    pub(super) fn cursor(&mut self, position: PhysicalPosition<f64>) -> io::Result<()> {
        let (x, y) = (coordinate(position.x)?, coordinate(position.y)?);
        self.position = Some((x, y));
        self.push(WindowEvent::PointerMove { x, y })
    }

    pub(super) fn button(&mut self, state: ElementState, button: Button) -> io::Result<()> {
        // A button alone has no coordinates. Never synthesize a click at the origin.
        let Some((x, y)) = self.position else {
            return Ok(());
        };
        let button = match button {
            Button::Left => MouseButton::Left,
            Button::Right => MouseButton::Right,
            Button::Middle => MouseButton::Middle,
            Button::Back => MouseButton::X1,
            Button::Forward => MouseButton::X2,
            Button::Other(_) => return Ok(()),
        };
        self.push(match state {
            ElementState::Pressed => WindowEvent::PointerDown { x, y, button },
            ElementState::Released => WindowEvent::PointerUp { x, y, button },
        })
    }

    fn wheel(&mut self, delta: MouseScrollDelta) -> io::Result<()> {
        let Some((x, y)) = self.position else {
            return Ok(());
        };
        // Match the PAL's 120 units per discrete step. Continuous devices have
        // no detents, so preserve a unit per physical pixel.
        let (dx, dy) = match delta {
            MouseScrollDelta::LineDelta(dx, dy) => (f64::from(dx) * 120.0, f64::from(dy) * 120.0),
            MouseScrollDelta::PixelDelta(p) => (p.x, p.y),
        };
        let units = |v| i16::try_from(coordinate(v)?).map_err(io::Error::other);
        self.push(WindowEvent::PointerWheel {
            x,
            y,
            delta_x: units(dx)?,
            delta_y: units(dy)?,
            modifiers: self.modifiers,
        })
    }

    pub(super) fn key(
        &mut self,
        key: &Key,
        state: ElementState,
        repeated: bool,
        text: Option<&str>,
    ) -> io::Result<()> {
        let modifiers = self.modifiers;
        if let Some(virtual_key) = shortcut(key).and_then(Shortcut::windows_virtual_key) {
            if cfg!(target_os = "macos")
                && modifiers.meta()
                && matches!(virtual_key, 0x51 | 0x57)
                && state.is_pressed()
                && !repeated
            {
                return self.push(WindowEvent::CloseRequested);
            }
            self.push(match state {
                ElementState::Pressed => WindowEvent::KeyDown {
                    virtual_key,
                    repeated,
                    modifiers,
                },
                ElementState::Released => WindowEvent::KeyUp {
                    virtual_key,
                    modifiers,
                },
            })?;
        }
        if state.is_pressed()
            && !self.composing
            && !modifiers.meta()
            && (!modifiers.ctrl() || modifiers.alt())
            && let Some(text) = text
        {
            for character in text.chars().filter(|ch| !ch.is_control()) {
                self.push(WindowEvent::TextInput { character })?;
            }
        }
        Ok(())
    }

    fn cancel(&mut self) -> io::Result<()> {
        if self.composing {
            self.composing = false;
            self.push(WindowEvent::TextComposition {
                phase: CompositionPhase::Canceled,
                text: String::new(),
            })?;
        }
        Ok(())
    }

    fn ime(&mut self, ime: Ime) -> io::Result<()> {
        let (phase, text) = match ime {
            Ime::Enabled => return Ok(()),
            Ime::Disabled => return self.cancel(),
            Ime::Preedit(text, _) if text.is_empty() => return self.cancel(),
            Ime::Preedit(text, _) => (CompositionPhase::Updated, text),
            Ime::Commit(text) => (CompositionPhase::Committed, text),
        };
        if text.encode_utf16().nth(MAX_COMPOSITION_UNITS).is_some() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "native composition exceeds limit",
            ));
        }
        if phase == CompositionPhase::Updated && !self.composing {
            self.push(WindowEvent::TextComposition {
                phase: CompositionPhase::Started,
                text: String::new(),
            })?;
        }
        self.composing = phase == CompositionPhase::Updated;
        self.push(WindowEvent::TextComposition { phase, text })
    }
}

fn coordinate(value: f64) -> io::Result<i32> {
    value
        .round()
        .to_i32()
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "invalid native coordinate"))
}

pub(super) fn dpi(scale: f64) -> io::Result<u32> {
    u32::try_from(coordinate(96.0 * scale)?)
        .ok()
        .filter(|dpi| *dpi > 0)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "invalid native display scale"))
}

fn held(state: ModifiersState) -> ModifierState {
    let mut held = ModifierState::NONE;
    for (down, modifier) in [
        (state.shift_key(), ModifierState::SHIFT),
        (state.control_key(), ModifierState::CONTROL),
        (state.alt_key(), ModifierState::ALT),
        (state.super_key(), ModifierState::META),
    ] {
        if down {
            held |= modifier;
        }
    }
    held
}

fn shortcut(key: &Key) -> Option<Shortcut> {
    Some(match key {
        Key::Character(text) => return Shortcut::from_browser_key(text),
        Key::Named(named) => match named {
            NamedKey::Tab => Shortcut::Tab,
            NamedKey::Space => Shortcut::Space,
            NamedKey::Enter => Shortcut::Enter,
            NamedKey::Escape => Shortcut::Escape,
            NamedKey::Backspace => Shortcut::Backspace,
            NamedKey::Delete => Shortcut::Delete,
            NamedKey::Insert => Shortcut::Insert,
            NamedKey::Home => Shortcut::Home,
            NamedKey::End => Shortcut::End,
            NamedKey::PageUp => Shortcut::PageUp,
            NamedKey::PageDown => Shortcut::PageDown,
            NamedKey::ArrowLeft => Shortcut::ArrowLeft,
            NamedKey::ArrowUp => Shortcut::ArrowUp,
            NamedKey::ArrowRight => Shortcut::ArrowRight,
            NamedKey::ArrowDown => Shortcut::ArrowDown,
            _ => {
                const FUNCTION_KEYS: [NamedKey; 24] = [
                    NamedKey::F1,
                    NamedKey::F2,
                    NamedKey::F3,
                    NamedKey::F4,
                    NamedKey::F5,
                    NamedKey::F6,
                    NamedKey::F7,
                    NamedKey::F8,
                    NamedKey::F9,
                    NamedKey::F10,
                    NamedKey::F11,
                    NamedKey::F12,
                    NamedKey::F13,
                    NamedKey::F14,
                    NamedKey::F15,
                    NamedKey::F16,
                    NamedKey::F17,
                    NamedKey::F18,
                    NamedKey::F19,
                    NamedKey::F20,
                    NamedKey::F21,
                    NamedKey::F22,
                    NamedKey::F23,
                    NamedKey::F24,
                ];
                let index = FUNCTION_KEYS.iter().position(|key| key == named)?;
                Shortcut::Function(FunctionKey::new(u8::try_from(index + 1).ok()?)?)
            }
        },
        _ => return None,
    })
}
