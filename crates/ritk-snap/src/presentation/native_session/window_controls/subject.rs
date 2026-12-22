//! One transient subject entry per active study. No source identifiers are
//! displayed as suggestions or included in the exported filename or report.
use super::super::export_profile::clock_warning;
use super::super::layout::{draw_text, text_style, WorkspaceLayout};
use super::super::series_browser::SeriesBrowser;
use super::{AnonymizationScope, Deidentification, WindowAction, WindowChrome, WindowChromeEvent};
use crate::presentation::PresentationEvent;
use anyhow::Result;
use arrayvec::ArrayString;
use metis_platform::{
    rasterizer::{fill_rect, CornerRadius},
    Color, Framebuffer, Rect,
};
use ritk_io::format::dicom::anonymize::{CodedStudyProfile, StudyClock};
use std::sync::Arc;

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
        clock: Option<StudyClock>,
        detail: String,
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
        clock: Option<StudyClock>,
        detail: String,
    ) {
        self.subject = Some(SubjectDialog::Result { clock, detail });
    }

    pub(in crate::presentation::native_session) fn clear_subject(&mut self) {
        self.subject = None;
    }

    pub(super) fn edit_subject(
        &mut self,
        event: &PresentationEvent,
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
    pub(super) fn render(&self, fb: &mut Framebuffer) -> Result<()> {
        let w = i32::try_from(fb.width())?.min(520);
        let x = (i32::try_from(fb.width())? - w) / 2;
        let y = ((i32::try_from(fb.height())? - 238) / 2).max(0);
        let paper = Color::rgb(237, 243, 250);
        let muted = Color::rgb(191, 207, 222);
        let accent = Color::rgb(109, 223, 210);
        let warn = Color::rgb(255, 187, 123);
        fill_rect(
            fb,
            Rect::new(x, y, w, 238),
            CornerRadius::SQUARE,
            Color::rgb(26, 36, 49),
        );
        fill_rect(fb, Rect::new(x, y, w, 3), CornerRadius::SQUARE, accent);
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
                line(78, "Assigned subject code     S2-NN-NNN", paper, 13)?;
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
                    "Missing date or time uses 1900-01-01 or 00:00. Check the report.",
                    muted,
                    13,
                )?;
                let next = if review.is_some() {
                    "Confirm and export"
                } else {
                    "Review code"
                };
                line(
                    198,
                    &format!("Enter   {next}      Backspace   Edit      Esc   Cancel"),
                    paper,
                    14,
                )?;
            }
            Self::Result { clock, detail } => {
                line(18, "Study export", paper, 17)?;
                if let Some(clock) = clock {
                    if let Some(warning) = clock_warning(*clock) {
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
                line(198, "Esc   Close", paper, 14)?;
            }
        }
        Ok(())
    }
}
