//! One transient subject entry per active study. No source identifiers are
//! displayed as suggestions or included in the exported filename or report.
use super::super::export_profile::{clock_warning, StudySummary};
use super::super::layout::{draw_text, text_style, WorkspaceLayout};
use super::super::series_browser::SeriesBrowser;
use super::{AnonymizationScope, Deidentification, WindowAction, WindowChrome, WindowChromeEvent};
use crate::presentation::{PointerButton, PresentationEvent};
use anyhow::Result;
use arrayvec::ArrayString;
use metis_platform::{
    rasterizer::{fill_rect, CornerRadius},
    Color, Framebuffer, Rect,
};
use ritk_io::format::dicom::anonymize::{CodedStudyProfile, SunriseIiProfile, TextMaskReport};
use std::sync::Arc;

// Keep the hit target and the rendered switch at exactly the same coordinates.
fn bounds(width: u32, height: u32) -> Rect {
    let width = i32::try_from(width).unwrap_or(i32::MAX);
    let height = i32::try_from(height).unwrap_or(i32::MAX);
    let w = width.min(520);
    Rect::new((width - w) / 2, ((height - 282) / 2).max(0), w, 282)
}

fn switch(dialog: Rect) -> Rect {
    Rect::new(dialog.x + 16, dialog.y + 181, dialog.width - 32, 31)
}

#[derive(Clone)]
pub(super) enum SubjectDialog {
    Entry {
        study: Arc<str>,
        series: usize,
        modality: &'static str,
        input: ArrayString<9>,
        review: Option<CodedStudyProfile>,
        invalid: bool,
    },
    Result {
        summary: Option<StudySummary>,
        detail: String,
        counts: Option<TextMaskReport>,
    },
}

impl WindowChrome {
    pub(in crate::presentation::native_session) fn start_subject(
        &mut self,
        study: Arc<str>,
        series: usize,
        modality: &'static str,
    ) {
        self.cancel_pointer_capture();
        self.subject = Some(SubjectDialog::Entry {
            study,
            series,
            modality,
            input: ArrayString::new(),
            review: None,
            invalid: false,
        });
    }

    pub(in crate::presentation::native_session) fn subject_report(
        &mut self,
        summary: Option<StudySummary>,
        detail: String,
        counts: Option<TextMaskReport>,
    ) {
        self.subject = Some(SubjectDialog::Result {
            summary,
            detail,
            counts,
        });
    }

    pub(in crate::presentation::native_session) fn clear_subject(&mut self) {
        self.subject = None;
    }

    pub(super) fn edit_subject(
        &mut self,
        event: &PresentationEvent,
        viewport: (u32, u32),
        layout: WorkspaceLayout,
        panel: usize,
        displayed_series: &[Option<usize>],
        browser: Option<&SeriesBrowser>,
    ) -> Option<WindowChromeEvent> {
        let dialog = self.subject.as_mut()?;
        let mut change = WindowChromeEvent::consumed(true);
        if matches!(
            event,
            PresentationEvent::KeyDown {
                virtual_key: 0x1b,
                ..
            }
        ) {
            self.clear_subject();
            return Some(change);
        }
        let SubjectDialog::Entry {
            study,
            input,
            review,
            invalid,
            ..
        } = dialog
        else {
            if matches!(
                event,
                PresentationEvent::KeyDown {
                    virtual_key: 0x0d,
                    repeated: false,
                    ..
                }
            ) {
                self.clear_subject();
            } else {
                change.repaint = false;
            }
            return Some(change);
        };
        // The three orthogonal planes share the same primary series.
        let active = displayed_series
            .get(if layout.is_grid() { panel } else { 0 })
            .copied()
            .flatten()
            .and_then(|i| browser?.choice(i)?.study_uid.as_ref());
        if matches!(event, PresentationEvent::FocusLost)
            || !active.is_some_and(|uid| Arc::ptr_eq(uid, study))
        {
            self.clear_subject();
            return Some(change);
        }
        if matches!(event, PresentationEvent::PointerDown { x,y,button:PointerButton::Left,.. }
            if super::series::rect_contains(switch(bounds(viewport.0,viewport.1)),*x,*y))
            || matches!(
                event,
                PresentationEvent::KeyDown {
                    virtual_key: 0x71,
                    repeated: false,
                    ..
                }
            )
        {
            // Changing pixel policy invalidates confirmation, never the typed code.
            *review = None;
            change.action = Some(WindowAction::ToggleBurnedText);
            return Some(change);
        }
        let r = bounds(viewport.0, viewport.1);
        if self.mask_burned_text
            && (matches!(
                event,
                PresentationEvent::KeyDown {
                    virtual_key: 0x72,
                    repeated: false,
                    ..
                }
            ) || matches!(event, PresentationEvent::PointerDown{x,y,button:PointerButton::Left,..}
              if super::series::rect_contains(Rect::new(r.x+16,r.y+213,r.width-32,25),*x,*y)))
        {
            *review = None;
            change.action = Some(WindowAction::ToggleMaskReview);
            return Some(change);
        }
        match event {
            PresentationEvent::TextInput { character } if !character.is_control() => {
                *review = None;
                if (*invalid && input.is_empty())
                    || !character.is_ascii()
                    || input.try_push(*character).is_err()
                {
                    // Never silently truncate a longer code to a valid subject.
                    input.clear();
                    *invalid = true;
                } else {
                    *invalid = false;
                }
            }
            PresentationEvent::KeyDown {
                virtual_key: 0x08, ..
            } => {
                input.pop();
                *review = None;
                *invalid = false;
            }
            PresentationEvent::KeyDown {
                virtual_key: 0x0d,
                repeated: false,
                ..
            } => {
                if let Some(profile) = review.take() {
                    change.action = Some(WindowAction::Anonymize(
                        AnonymizationScope::Study,
                        Deidentification::Coded(profile),
                    ));
                    self.clear_subject();
                } else {
                    *review = CodedStudyProfile::new(input.as_str()).ok();
                    *invalid = review.is_none();
                }
            }
            _ => change.repaint = false,
        }
        Some(change)
    }
}

impl SubjectDialog {
    pub(super) fn render(
        &self,
        fb: &mut Framebuffer,
        masking: bool,
        review_masks: bool,
    ) -> Result<()> {
        let dialog = bounds(fb.width(), fb.height());
        let (x, y, w) = (dialog.x, dialog.y, dialog.width);
        let paper = Color::rgb(237, 243, 250);
        let muted = Color::rgb(191, 207, 222);
        let accent = Color::rgb(109, 223, 210);
        let warn = Color::rgb(255, 187, 123);
        fill_rect(fb, dialog, CornerRadius::SQUARE, Color::rgb(26, 36, 49));
        fill_rect(fb, Rect::new(x, y, w, 3), CornerRadius::SQUARE, accent);
        if matches!(self, Self::Entry { .. }) {
            let row = switch(dialog);
            let track = Rect::new(row.x + row.width - 48, row.y + 6, 38, 19);
            let knob = Rect::new(track.x + if masking { 21 } else { 3 }, track.y + 3, 13, 13);
            fill_rect(
                fb,
                row,
                CornerRadius::clamped(4, row),
                Color::rgb(36, 51, 68),
            );
            fill_rect(
                fb,
                track,
                CornerRadius::clamped(10, track),
                if masking {
                    accent
                } else {
                    Color::rgb(96, 117, 139)
                },
            );
            fill_rect(
                fb,
                knob,
                CornerRadius::clamped(7, knob),
                if masking {
                    Color::rgb(26, 36, 49)
                } else {
                    paper
                },
            );
            let style = text_style(if masking { accent } else { paper }, 14)?;
            draw_text(
                fb,
                track.x - 35,
                row.y + 7,
                if masking { "On" } else { "Off" },
                style,
            );
        }
        let mut line = |dy, caption: &str, color, size| -> Result<()> {
            let style = text_style(color, size)?;
            draw_text(fb, x + 18, y + dy, caption, style);
            Ok(())
        };
        match self {
            Self::Entry {
                series,
                modality,
                input,
                invalid,
                review,
                ..
            } => {
                line(16, &format!("Anonymize study   /   {modality}"), paper, 17)?;
                line(
                    47,
                    &format!("{series} series   /   Known study dates and times are preserved"),
                    muted,
                    13,
                )?;
                line(
                    78,
                    &format!(
                        "Assigned subject code     {}",
                        SunriseIiProfile::SUBJECT_ID_FORMAT
                    ),
                    paper,
                    13,
                )?;
                let display = if input.is_empty() {
                    "_________"
                } else {
                    input.as_str()
                };
                line(
                    100,
                    &format!("Patient Name  =  Patient ID  =  {display}"),
                    accent,
                    16,
                )?;
                if *invalid {
                    line(
                        136,
                        "Invalid code. Press Backspace to edit. Use the assigned code only.",
                        warn,
                        13,
                    )?;
                } else if review.is_some() {
                    line(
                        136,
                        "I verified the code, reviewed all images and may retain dates.",
                        warn,
                        13,
                    )?;
                } else {
                    line(
                        136,
                        "Check all images for identifying text before continuing.",
                        warn,
                        13,
                    )?;
                }
                line(
                    159,
                    "Missing dates use 1900-01-01, times 00:00. Lossy input is review only.",
                    muted,
                    13,
                )?;
                line(
                    188,
                    "  Mask burned-in text     F2    /    Local OCR",
                    paper,
                    14,
                )?;
                if masking {
                    line(
                        216,
                        if review_masks {
                            "Review each frame   F3   On    /    Check masks before saving"
                        } else {
                            "Review each frame   F3   Off    /    Check for missed text"
                        },
                        if review_masks { accent } else { warn },
                        13,
                    )?;
                } else {
                    line(216, "Burned-in text will remain in the copy.", muted, 13)?;
                }
                let next = if review.is_some() {
                    "Confirm and export"
                } else {
                    "Review code"
                };
                line(
                    246,
                    &format!("Enter   {next}      Backspace   Edit      Esc   Cancel"),
                    paper,
                    14,
                )?;
            }
            Self::Result {
                summary,
                detail,
                counts,
            } => {
                line(18, "Study export", paper, 17)?;
                if let Some(counts) = counts {
                    line(
                        188,
                        &format!(
                            "{} regions masked in {} frames",
                            counts.regions, counts.frames
                        ),
                        accent,
                        14,
                    )?;
                    line(
                        211,
                        "Check for missed text and obscured anatomy before transfer.",
                        warn,
                        13,
                    )?;
                }
                if let Some(study) = summary {
                    if study.review_only > 0 {
                        line(
                            55,
                            "Review only. Do not use for treatment planning.",
                            warn,
                            16,
                        )?;
                        line(86, detail, muted, 13)?;
                        line(
                            111,
                            &format!(
                                "Images with prior loss or uncertain compression   {}",
                                study.review_only
                            ),
                            warn,
                            14,
                        )?;
                        line(
                            135,
                            "Verified against decoded pixels before any masking.",
                            paper,
                            13,
                        )?;
                        if let Some(warning) = clock_warning(study.clock) {
                            line(159, warning, warn, 13)?;
                        }
                    } else if let Some(warning) = clock_warning(study.clock) {
                        line(60, "Check the study clock before use", warn, 16)?;
                        line(93, detail, muted, 13)?;
                        line(130, warning, warn, 14)?;
                        line(
                            154,
                            "Do not use this copy to establish scan order or elapsed time.",
                            paper,
                            13,
                        )?;
                    } else {
                        line(60, "Metadata and pixel checks passed", accent, 16)?;
                        line(93, detail, muted, 13)?;
                        line(
                            130,
                            "Open the copy. Check the assigned code, dates, count and pixels.",
                            paper,
                            13,
                        )?;
                        line(
                            154,
                            "Metadata checks alone cannot clear this copy for transfer.",
                            warn,
                            13,
                        )?;
                    }
                } else {
                    line(60, "Do not import", warn, 17)?;
                    line(93, detail, paper, 13)?;
                    line(
                        130,
                        "Keep the files local. Resolve the issue with site staff or engineering.",
                        muted,
                        13,
                    )?;
                }
                line(246, "Esc   Close", paper, 14)?;
            }
        }
        Ok(())
    }
}
