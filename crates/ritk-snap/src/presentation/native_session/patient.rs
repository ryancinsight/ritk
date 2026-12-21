//! Opt-in native Patient tab. The viewer remains the sole owner of active images.

use super::layout::{text_style, OverlayCommands};
use super::registered_controls::{contains, paint_row};
use super::NativeViewerSession;
use crate::presentation::{PointerButton, PresentationEvent};
use crate::session::patients::PatientDatabase;
use anyhow::{Context, Result};
use metis_platform::{Color, Framebuffer, Rect};
use std::path::Path;

const ROW: i32 = 32;
const LAST: usize = 7;

pub(super) struct PatientTab {
    db: PatientDatabase,
    records: Vec<(String, Vec<u64>)>,
    revision: usize,
    selected: Option<usize>,
    expanded: bool,
    pressed: Option<usize>,
    status: &'static str,
}

impl PatientTab {
    pub(super) fn open(root: &Path) -> Result<Self> {
        let db = PatientDatabase::open(root)?;
        let records = db.history()?.into_iter().collect();
        Ok(Self {
            db,
            records,
            selected: Some(0),
            revision: 0,
            expanded: true,
            pressed: None,
            status: "Select or add a patient",
        })
    }

    fn selection(&self) -> Option<(&str, u64)> {
        let (id, versions) = self.records.get(self.selected?)?;
        Some((id, *versions.get(self.revision)?))
    }

    fn refresh(&mut self) -> Result<()> {
        let records: Vec<_> = self.db.history()?.into_iter().collect();
        let current = self.selection();
        let restored = current.and_then(|(id, version)| {
            let index = records.iter().position(|entry| entry.0 == id)?;
            let revision = records[index].1.iter().position(|&v| v == version)?;
            Some((index, revision))
        });
        self.status = if restored.is_none() && !records.is_empty() {
            "Select a patient with Next"
        } else {
            "Catalog refreshed"
        };
        self.selected = restored.map(|pair| pair.0);
        self.revision = restored.map_or(0, |pair| pair.1);
        self.records = records;
        Ok(())
    }

    fn select_patient(&mut self, index: usize) {
        if Some(index) != self.selected && index < self.records.len() {
            self.selected = Some(index);
            self.revision = 0;
            self.status = "Latest saved revision";
        }
    }

    fn add(&mut self, path: &Path) -> Result<()> {
        let next = self
            .db
            .list()?
            .keys()
            .filter_map(|id| id.strip_prefix("case-")?.parse::<u64>().ok())
            .max()
            .unwrap_or_default()
            .checked_add(1)
            .context("patient number overflow")?;
        let id = format!("case-{next:06}");
        self.db.append(&id, 0, path)?;
        self.refresh()?;
        let index = self
            .records
            .iter()
            .position(|entry| entry.0 == id)
            .context("patient no longer available")?;
        self.selected = Some(index);
        self.revision = 0;
        self.status = "Patient added. Open to review.";
        Ok(())
    }

    fn activate(&mut self, row: usize, viewer: &mut NativeViewerSession) -> Result<()> {
        match row {
            0 => {
                self.expanded = !self.expanded;
                if self.expanded {
                    viewer.end_held_gestures();
                    if let Some(state) = &mut viewer.registered {
                        state.controls.cancel_capture();
                    }
                    self.refresh()?;
                }
            }
            1 => {
                if let Some(path) = super::dialog::pick_file()? {
                    self.add(&path)?;
                }
            }
            2 => self.refresh()?,
            3 => {
                let index = self.selected.unwrap_or(self.records.len());
                self.select_patient(index.saturating_sub(1));
            }
            4 => {
                let last = self.records.len().saturating_sub(1);
                self.select_patient(self.selected.map_or(0, |i| (i + 1).min(last)));
            }
            5 => {
                if viewer.registered.is_none() && viewer.app.loaded.is_some() {
                    self.status = "Close the editable study first.";
                    return Ok(());
                }
                let Some((id, version)) = self.selection() else {
                    self.status = "Add or select a patient first";
                    return Ok(());
                };
                viewer.open_registered_path(&self.db.manifest(id, version)?)?;
                let state = viewer.registered.as_mut().context("missing workspace")?;
                state.patient = Some((id.to_owned(), version));
                self.expanded = false;
            }
            6 | 7 => {
                if let Some((_, versions)) = self.selected.and_then(|i| self.records.get(i)) {
                    self.revision = if row == 6 {
                        (self.revision + 1).min(versions.len().saturating_sub(1))
                    } else {
                        self.revision.saturating_sub(1)
                    };
                    self.status = if self.revision == 0 {
                        "Latest saved revision"
                    } else {
                        "Earlier revision selected"
                    };
                }
            }
            _ => {}
        }
        Ok(())
    }

    fn rect(row: usize) -> Rect {
        Rect::new(8, 80 + ROW * row as i32, 258, ROW)
    }

    pub(super) fn route(
        &mut self,
        viewer: &mut NativeViewerSession,
        events: &mut Vec<PresentationEvent>,
    ) -> bool {
        if viewer.window_chrome.blocks_patient_tab() {
            self.pressed = None;
            return false;
        }
        let mut changed = false;
        events.retain(|event| {
            match event {
                PresentationEvent::PointerCancel { .. }
                | PresentationEvent::FocusLost
                | PresentationEvent::PointerCaptureLost
                | PresentationEvent::Resized { .. }
                | PresentationEvent::DpiChanged { .. }
                | PresentationEvent::Destroyed
                | PresentationEvent::CloseRequested => {
                    self.pressed = None;
                    return true;
                }
                _ if changed => return false,
                PresentationEvent::PointerDown {
                    x,
                    y,
                    button: PointerButton::Left,
                    ..
                } => {
                    let last = if self.expanded { LAST } else { 0 };
                    self.pressed = (0..=last).find(|&row| contains(Self::rect(row), *x, *y));
                }
                PresentationEvent::PointerUp {
                    x,
                    y,
                    button: PointerButton::Left,
                } => {
                    if let Some(row) = self.pressed.take() {
                        if contains(Self::rect(row), *x, *y) {
                            if self.activate(row, viewer).is_err() {
                                self.status = "Action failed. Check source files.";
                            }
                            changed = true;
                        }
                        return false;
                    }
                }
                _ => {}
            }
            !self.expanded && self.pressed.is_none()
        });
        if changed {
            // Do not replay gestures queued for an earlier subject.
            events.retain(|event| {
                matches!(
                    event,
                    PresentationEvent::FocusLost
                        | PresentationEvent::PointerCaptureLost
                        | PresentationEvent::Resized { .. }
                        | PresentationEvent::DpiChanged { .. }
                        | PresentationEvent::Destroyed
                        | PresentationEvent::CloseRequested
                )
            });
        }
        changed
    }

    pub(super) fn render(
        &self,
        frame: &mut Framebuffer,
        anonymize: bool,
        record: Option<&(String, u64)>,
    ) -> Result<()> {
        let style = text_style(Color::rgb(241, 246, 249), 14)?;
        let mut overlay = OverlayCommands::with_capacity(16)?;
        let sign = if self.expanded { "[-]" } else { "[+]" };
        let title = match record {
            Some((id, version)) if !anonymize => format!("Patient {sign}  {id}  v{version}"),
            Some(_) => format!("Patient {sign}  Active"),
            None => format!("Patient {sign}"),
        };
        let active = Color::rgb(28, 104, 143);
        paint_row(&mut overlay, Self::rect(0), &title, active, style);
        if self.expanded {
            let selection = match self.selection() {
                Some((id, version)) => {
                    let key = if anonymize { "Patient" } else { id };
                    let position = self.selected.unwrap_or_default() + 1;
                    let count = self.records.len();
                    format!("Open v{version}   {position}/{count}   {key}")
                }
                None if self.records.is_empty() => "No saved patients".to_owned(),
                None => "No patient selected".to_owned(),
            };
            let rows = [
                "Add patient from workspace...",
                "Refresh database",
                "Previous patient",
                "Next patient",
                &selection,
                "Older revision",
                "Newer revision",
                self.status,
            ];
            for (index, text) in rows.into_iter().enumerate() {
                let color = if index == 4 {
                    active
                } else {
                    Color::rgb(39, 50, 62)
                };
                paint_row(&mut overlay, Self::rect(index + 1), text, color, style);
            }
        }
        overlay.into_display_list().render_to(frame);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::launch::NativePresentationSelection;
    use crate::presentation::PresentationModifiers;
    use crate::session::{save_to_file, workspace::tests::fixture};
    use std::sync::Arc;

    fn click(viewer: &mut NativeViewerSession, row: usize) -> Result<()> {
        let rect = PatientTab::rect(row);
        let x = f64::from(rect.x + 10);
        let y = f64::from(rect.y + 10);
        let button = PointerButton::Left;
        let events = vec![
            PresentationEvent::PointerDown {
                x,
                y,
                button,
                modifiers: PresentationModifiers::NONE,
            },
            PresentationEvent::PointerUp { x, y, button },
        ];
        assert!(viewer
            .reduce_events(events.into_boxed_slice(), 0.)?
            .is_some());
        Ok(())
    }

    #[test]
    fn registered_patient_tab_browses_and_pins_revisions() -> Result<()> {
        let root = tempfile::tempdir()?;
        let source = root.path().join("workspace.json");
        save_to_file(&fixture(&source)?, &source)?;
        let catalog = root.path().join("db");
        let writer = PatientDatabase::open(&catalog)?;
        writer.append("case-a", 0, &source)?;
        writer.append("case-a", 1, &source)?;
        writer.append("case-b", 0, &source)?;
        let mut viewer = super::super::startup::create_session(
            None,
            None,
            false,
            NativePresentationSelection::Responsive,
            false,
            None,
            Arc::default(),
        )?;
        viewer.patient_tab = Some(PatientTab::open(&catalog)?);
        viewer.refresh_frame()?;
        let selected = |viewer: &NativeViewerSession| {
            viewer
                .patient_tab
                .as_ref()
                .and_then(PatientTab::selection)
                .map(|(id, version)| (id.to_owned(), version))
        };
        assert_eq!(selected(&viewer), Some(("case-a".into(), 2)));
        click(&mut viewer, 6)?;
        click(&mut viewer, 6)?;
        writer.append("case-a", 2, &source)?;
        click(&mut viewer, 2)?;
        assert_eq!(selected(&viewer), Some(("case-a".into(), 1)));
        click(&mut viewer, 5)?;
        let active = viewer.registered.as_ref().context("historical subject")?;
        assert_eq!(active.patient, Some(("case-a".into(), 1)));
        click(&mut viewer, 0)?;
        click(&mut viewer, 7)?;
        assert_eq!(selected(&viewer), Some(("case-a".into(), 2)));
        click(&mut viewer, 4)?;
        assert_eq!(selected(&viewer), Some(("case-b".into(), 1)));
        click(&mut viewer, 3)?;
        click(&mut viewer, 7)?;
        assert_eq!(selected(&viewer), Some(("case-a".into(), 3)));
        std::fs::remove_file(writer.manifest("case-a", 3)?)?;
        click(&mut viewer, 2)?;
        assert_eq!(selected(&viewer), None);
        click(&mut viewer, 5)?;
        assert_eq!(selected(&viewer), None);
        click(&mut viewer, 4)?;
        assert_eq!(selected(&viewer), Some(("case-a".into(), 2)));
        let active = viewer.registered.as_ref().context("unchanged subject")?;
        assert_eq!(active.patient, Some(("case-a".into(), 1)));
        Ok(())
    }

    #[test]
    fn registered_patient_tab_reopens_and_retains_active_subject_on_error() -> Result<()> {
        let root = tempfile::tempdir()?;
        let catalog = root.path().join("db");
        let mut tab = PatientTab::open(&catalog)?;
        for name in ["first", "second"] {
            let folder = root.path().join(name);
            std::fs::create_dir(&folder)?;
            let source = folder.join("workspace.json");
            save_to_file(&fixture(&source)?, &source)?;
            tab.add(&source)?;
            std::fs::remove_file(source)?;
        }
        let mut viewer = super::super::startup::create_session(
            None,
            None,
            false,
            NativePresentationSelection::Responsive,
            false,
            None,
            Arc::default(),
        )?;
        viewer.patient_tab = Some(PatientTab::open(&catalog)?);
        viewer.refresh_frame()?;
        click(&mut viewer, 5)?;
        let first = viewer.registered.as_ref().context("first subject")?;
        assert_eq!(first.patient, Some(("case-000001".into(), 1)));
        let data = Arc::clone(&first.model.workspace().primary().data);
        assert_eq!(first.model.workspace().labels().as_slice()[33], 16_777_217);
        click(&mut viewer, 0)?;
        click(&mut viewer, 4)?;
        if let Some(output) = std::env::var_os("RITK_REGISTERED_CAPTURE_DIR") {
            let output = std::path::PathBuf::from(output);
            std::fs::create_dir_all(&output)?;
            super::super::save_capture(&viewer.framebuffer, &output.join("patient-tab.png"))?;
        }
        std::fs::remove_file(root.path().join("second/mr.nii.gz"))?;
        click(&mut viewer, 5)?;
        let current = viewer.registered.as_ref().context("retained subject")?;
        assert!(Arc::ptr_eq(
            &data,
            &current.model.workspace().primary().data
        ));
        let tab = viewer.patient_tab.as_ref().context("patient tab")?;
        assert!(tab.expanded && tab.status.starts_with("Action failed"));
        click(&mut viewer, 3)?;
        click(&mut viewer, 5)?;
        assert!(!viewer.patient_tab.as_ref().context("patient tab")?.expanded);
        Ok(())
    }
}
