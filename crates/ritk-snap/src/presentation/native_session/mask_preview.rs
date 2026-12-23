//! One source frame and reversible mask edits. Client pixels are never copied
//! back into the dataset. Only approved integer bounds reach the writer.
use super::layout::{draw_text, text_style};
use super::WindowAction;
use crate::{
    dicom::identifiers::grayscale,
    presentation::{PointerButton, PresentationEvent},
};
use anyhow::Result;
use metis_platform::{
    rasterizer::{fill_rect, CornerRadius},
    Color, Framebuffer, Rect,
};
use ritk_io::format::dicom::anonymize::{MaskFrame, MaskRect};
use std::sync::Arc;

#[derive(Clone)]
pub(super) struct Preview {
    pixels: Arc<[u8]>,
    width: usize,
    height: usize,
    pub(super) index: usize,
    pub(super) regions: Vec<MaskRect>,
    original: Vec<MaskRect>,
    drag: Option<(MaskRect, MaskRect)>,
    filled: bool,
}

fn enclosing(a: MaskRect, b: MaskRect) -> MaskRect {
    MaskRect {
        left: a.left.min(b.left),
        top: a.top.min(b.top),
        right: a.right.max(b.right),
        bottom: a.bottom.max(b.bottom),
    }
}

fn footer(w: i32, h: i32) -> [Rect; 4] {
    let gap = 6;
    let width = (w.min(620) - 5 * gap) / 4;
    let left = (w - w.min(620)) / 2;
    std::array::from_fn(|i| {
        Rect::new(
            left + gap + i32::try_from(i).expect("four controls") * (width + gap),
            h - 42,
            width,
            32,
        )
    })
}

fn inside(r: Rect, x: f64, y: f64) -> bool {
    x >= f64::from(r.x)
        && x < f64::from(r.x + r.width)
        && y >= f64::from(r.y)
        && y < f64::from(r.y + r.height)
}

impl Preview {
    pub(super) fn new(frame: MaskFrame<'_>, regions: Vec<MaskRect>) -> Self {
        Self {
            pixels: grayscale(frame).into(),
            width: frame.width,
            height: frame.samples.len() / frame.width,
            index: frame.index,
            original: regions.clone(),
            regions,
            drag: None,
            filled: false,
        }
    }

    fn view(&self, w: i32, h: i32) -> Rect {
        // Use the smaller axis ratio. DICOM row and column counts fit u16.
        let (sw, sh) = (
            i64::try_from(self.width).expect("columns"),
            i64::try_from(self.height).expect("rows"),
        );
        let aw = i64::from((w - 20).max(1));
        let ah = i64::from((h - 116).max(1));
        let width = i32::try_from(aw.min(ah * sw / sh).max(1)).expect("bounded by viewport");
        let height = i32::try_from(ah.min(aw * sh / sw).max(1)).expect("bounded by viewport");
        Rect::new((w - width) / 2, (h - height) / 2 + 5, width, height)
    }

    // A display cell covers [i*n/d, (i+1)*n/d) in source coordinates.
    // Floor the first and ceil the last edge to include every intersected
    // sample. The product of a 31-bit display extent and a 16-bit
    // DICOM dimension needs up to 47 bits on wasm32.
    fn cell(&self, r: Rect, x: f64, y: f64) -> Option<MaskRect> {
        if !x.is_finite() || !y.is_finite() {
            return None;
        }
        let axis = |x: f64, start: i32, size: i32, n: usize| {
            let clipped = (x - f64::from(start)).clamp(0.0, f64::from(size - 1));
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "finite nonnegative display coordinate bounded by i32::MAX, rounded down"
            )]
            let i = clipped as u64;
            let d = u64::try_from(size).expect("positive view");
            let n = u64::try_from(n).expect("DICOM dimension");
            (
                usize::try_from(i * n / d).expect("within source"),
                usize::try_from(((i + 1) * n).div_ceil(d)).expect("within source"),
            )
        };
        let (left, right) = axis(x, r.x, r.width, self.width);
        let (top, bottom) = axis(y, r.y, r.height, self.height);
        Some(MaskRect {
            left,
            right,
            top,
            bottom,
        })
    }

    fn reset(&mut self) {
        self.regions.clone_from(&self.original);
        self.drag = None;
    }

    pub(super) fn handle(
        &mut self,
        event: &PresentationEvent,
        width: u32,
        height: u32,
    ) -> super::window_controls::WindowChromeEvent {
        super::window_controls::WindowChromeEvent {
            consumed: true,
            repaint: true,
            action: self.action(event, width, height),
        }
    }
    fn action(
        &mut self,
        event: &PresentationEvent,
        width: u32,
        height: u32,
    ) -> Option<WindowAction> {
        let (w, h) = (i32::try_from(width).ok()?, i32::try_from(height).ok()?);
        let view = self.view(w, h);
        let controls = footer(w, h);
        match *event {
            PresentationEvent::KeyDown {
                virtual_key,
                repeated: false,
                ..
            } => match virtual_key {
                0x1b => return Some(WindowAction::CloseMaskReview),
                0x0d if self.drag.is_none() => return Some(WindowAction::ApplyMaskReview),
                0x20 => self.filled = !self.filled,
                0x52 => self.reset(),
                _ => {}
            },
            PresentationEvent::PointerDown {
                x,
                y,
                button: PointerButton::Left,
                ..
            } => {
                self.drag = None;
                match controls.iter().position(|&r| inside(r, x, y)) {
                    Some(0) => return Some(WindowAction::CloseMaskReview),
                    Some(1) => self.reset(),
                    Some(2) => self.filled = !self.filled,
                    Some(3) => return Some(WindowAction::ApplyMaskReview),
                    _ if inside(view, x, y) => self.drag = self.cell(view, x, y).map(|p| (p, p)),
                    _ => {}
                }
            }
            PresentationEvent::PointerMove { x, y } => {
                if let Some(p) = self.cell(view, x, y)
                    && let Some((_, b)) = self.drag.as_mut()
                {
                    *b = p;
                }
            }
            PresentationEvent::PointerUp {
                x,
                y,
                button: PointerButton::Left,
            } => {
                if let Some((a, _)) = self.drag.take()
                    && let Some(b) = self.cell(view, x, y)
                {
                    if a == b {
                        if let Some(i) = self.regions.iter().rposition(|r| {
                            r.left < a.right
                                && r.right > a.left
                                && r.top < a.bottom
                                && r.bottom > a.top
                        }) {
                            self.regions.remove(i);
                        }
                    } else {
                        self.regions.push(enclosing(a, b));
                    }
                }
            }
            PresentationEvent::FocusLost
            | PresentationEvent::PointerCaptureLost
            | PresentationEvent::Resized { .. } => self.drag = None,
            _ => {}
        }
        None
    }

    pub(super) fn draw(&self, fb: &mut Framebuffer) -> Result<()> {
        let (w, h) = (i32::try_from(fb.width())?, i32::try_from(fb.height())?);
        let view = self.view(w, h);
        let dark = Color::rgb(15, 24, 34);
        let accent = Color::rgb(100, 227, 203);
        let amber = Color::rgb(255, 174, 65);
        fb.clear(dark);
        let (vw, vh) = (usize::try_from(view.width)?, usize::try_from(view.height)?);
        for y in 0..vh {
            let row = (y * self.height / vh) * self.width;
            for x in 0..vw {
                let v = self.pixels[row + x * self.width / vw];
                fb.set_pixel(
                    view.x + i32::try_from(x)?,
                    view.y + i32::try_from(y)?,
                    Color::rgb(v, v, v),
                );
            }
        }
        for (index, r) in self
            .regions
            .iter()
            .copied()
            .chain(self.drag.map(|(a, b)| enclosing(a, b)))
            .enumerate()
        {
            let x = view.x + i32::try_from(r.left * vw / self.width)?;
            let y = view.y + i32::try_from(r.top * vh / self.height)?;
            let rw = view.x + i32::try_from((r.right * vw).div_ceil(self.width))? - x;
            let rh = view.y + i32::try_from((r.bottom * vh).div_ceil(self.height))? - y;
            if self.filled && index < self.regions.len() {
                fill_rect(
                    fb,
                    Rect::new(x, y, rw, rh),
                    CornerRadius::SQUARE,
                    Color::BLACK,
                );
            } else {
                let color = if index == self.regions.len() {
                    accent
                } else {
                    amber
                };
                for edge in [
                    Rect::new(x, y, rw, 1),
                    Rect::new(x, y + rh - 1, rw, 1),
                    Rect::new(x, y, 1, rh),
                    Rect::new(x + rw - 1, y, 1, rh),
                ] {
                    fill_rect(fb, edge, CornerRadius::SQUARE, color);
                }
            }
        }
        draw_text(
            fb,
            14,
            10,
            &format!(
                "Review frame {}    /    Masks {}    /    Local OCR",
                self.index + 1,
                self.regions.len()
            ),
            text_style(accent, 16)?,
        );
        draw_text(
            fb,
            14,
            34,
            "Drag to add a mask. Click a mask to remove it. Check for missed identifiers.",
            text_style(Color::WHITE, 13)?,
        );
        let labels = [
            "Cancel  Esc",
            "Reset  R",
            if self.filled {
                "Outline  Space"
            } else {
                "Preview  Space"
            },
            "Apply  Enter",
        ];
        for (i, (r, label)) in footer(w, h).into_iter().zip(labels).enumerate() {
            fill_rect(
                fb,
                r,
                CornerRadius::clamped(5, r),
                if i == 3 {
                    accent
                } else {
                    Color::rgb(44, 61, 79)
                },
            );
            draw_text(
                fb,
                r.x + 9,
                r.y + 8,
                label,
                text_style(if i == 3 { dark } else { Color::WHITE }, 13)?,
            );
        }
        Ok(())
    }
}

impl super::NativeViewerSession {
    pub(super) fn show_mask_review(&mut self, preview: Preview) {
        self.active_app_mut().status_message = format!(
            "Review frame {} | Enter applies, Esc cancels",
            preview.index + 1
        );
        self.window_chrome.preview = Some(preview);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn review_covers_whole_display_cells_in_both_directions() {
        let _trace = crate::tests::trace();
        let arrange = tracing::info_span!("arrange").entered();
        // A nine-pixel frame in five display cells. Cell 2 covers
        // [3.6, 5.4), so pixels 3, 4 and 5 must all be writable.
        let frame = MaskFrame {
            samples: &[700; 81],
            width: 9,
            inverse: false,
            flagged: false,
            modality: "DX",
            index: 0,
        };
        let preview = Preview::new(frame, Vec::new());
        let v = preview.view(25, 121);
        assert_eq!((v.width, v.height), (5, 5));
        drop(arrange);
        for (a, b, right) in [(0, 2, 6), (2, 0, 6), (0, 5, 9)] {
            let act = tracing::info_span!("act", a, b).entered();
            let mut work = preview.clone();
            let button = PointerButton::Left;
            work.handle(
                &PresentationEvent::PointerDown {
                    x: f64::from(v.x + a),
                    y: f64::from(v.y),
                    button,
                    modifiers: crate::presentation::PresentationModifiers::NONE,
                },
                25,
                121,
            );
            work.handle(
                &PresentationEvent::PointerUp {
                    x: f64::from(v.x + b),
                    y: f64::from(v.y + 2),
                    button,
                },
                25,
                121,
            );
            drop(act);
            let _check = tracing::info_span!("assert").entered();
            assert_eq!(
                work.regions,
                [MaskRect {
                    left: 0,
                    top: 0,
                    right,
                    bottom: 6
                }]
            );
        }
    }
}
