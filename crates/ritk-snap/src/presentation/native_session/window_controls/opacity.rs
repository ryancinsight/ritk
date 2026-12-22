//! Per-sample opacity selection for the native axial volume pane.

use super::super::layout::{text_style, OverlayCommands};
use super::super::registered_controls::{contains, paint_row};
use super::super::NativeViewerSession;
use super::{PointerButton, PointerOwner, WindowChrome, WindowChromeEvent};
use crate::launch::{NativePresentationMode, NativePresentationSelection};
use crate::render::mip_vr::DEFAULT_VR_ALPHA;
use anyhow::Result;
use metis_platform::{Color, Rect};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum VolumeOpacity {
    Low,
    Default,
    High,
}

impl VolumeOpacity {
    pub(super) fn alpha(self) -> f32 {
        match self {
            Self::Low => DEFAULT_VR_ALPHA * 0.5,
            Self::Default => DEFAULT_VR_ALPHA,
            Self::High => DEFAULT_VR_ALPHA * 2.0,
        }
    }
}

fn buttons(strip: Rect) -> [(Rect, VolumeOpacity); 3] {
    let width = strip.width / 3;
    let button = |i: i32, preset| {
        let rect = Rect::new(strip.x + i * width, strip.y, width - 1, strip.height);
        (rect, preset)
    };
    [
        button(0, VolumeOpacity::Low),
        button(1, VolumeOpacity::Default),
        button(2, VolumeOpacity::High),
    ]
}

impl WindowChrome {
    // Called only on a fresh left press. The chrome owns the matching release.
    pub(super) fn press_opacity(&mut self, x: f64, y: f64) -> Option<WindowChromeEvent> {
        if self.blocks_patient_tab() {
            return None;
        }
        let (_, preset) = buttons(self.opacity_strip?)
            .into_iter()
            .find(|(rect, _)| contains(*rect, x, y))?;
        self.pointer_owner = PointerOwner::Chrome;
        self.press(PointerButton::Left);
        let changed = self.opacity != preset;
        self.opacity = preset;
        Some(WindowChromeEvent::consumed(changed))
    }
}

impl NativeViewerSession {
    fn volume_strip(&self) -> Option<Rect> {
        if !self.window_chrome.visible
            || self.workspace_layout.is_grid()
            || self.registered.is_some()
            || self.app.loaded.is_none()
            || !matches!(
                self.presentation_mode,
                NativePresentationSelection::Fixed(NativePresentationMode::OrthogonalWithVr)
            )
        {
            return None;
        }
        let right = self.viewports.get(1)?.panel_rect().ok()?;
        let bottom = self.viewports.get(2)?.panel_rect().ok()?;
        if right.width < 210 || bottom.height < 108 {
            return None;
        }
        Some(Rect::new(
            right.x + right.width - 204,
            bottom.y + 48,
            198,
            24,
        ))
    }

    pub(in crate::presentation::native_session) fn render_volume_opacity(&mut self) -> Result<()> {
        self.window_chrome.opacity_strip = self.volume_strip();
        let Some(strip) = self.window_chrome.opacity_strip else {
            return Ok(());
        };
        let mut overlay = OverlayCommands::with_capacity(8)?;
        let style = text_style(Color::rgb(241, 246, 249), 13)?;
        let background = Color::rgb(35, 40, 47);
        let title = Rect::new(strip.x, strip.y - 24, strip.width - 1, 24);
        paint_row(&mut overlay, title, "Sample opacity", background, style);
        for (rect, preset) in buttons(strip) {
            let color = if self.window_chrome.opacity == preset {
                Color::rgb(32, 105, 145)
            } else {
                Color::rgb(56, 63, 72)
            };
            let label = format!("{:.0}%", preset.alpha() * 100.);
            paint_row(&mut overlay, rect, &label, color, style);
        }
        overlay.into_display_list().render_to(&mut self.framebuffer);
        Ok(())
    }
}
