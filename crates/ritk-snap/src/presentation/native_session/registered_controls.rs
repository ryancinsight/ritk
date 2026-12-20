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
    pub(super) fn new(image_count: usize) -> Self {
        Self {
            image_count,
            ..Self::default()
        }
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

#[cfg(test)]
mod tests {
    use super::*;

    fn click(viewer: &mut super::super::NativeViewerSession, point: (f64, f64)) -> Result<()> {
        use crate::presentation::PresentationModifiers;
        assert!(viewer
            .reduce_events(
                vec![
                    PresentationEvent::PointerDown {
                        x: point.0,
                        y: point.1,
                        button: PointerButton::Left,
                        modifiers: PresentationModifiers::NONE
                    },
                    PresentationEvent::PointerUp {
                        x: point.0,
                        y: point.1,
                        button: PointerButton::Left
                    },
                ]
                .into_boxed_slice(),
                0.0
            )?
            .is_some());
        Ok(())
    }

    fn center(rect: Rect) -> (f64, f64) {
        (
            f64::from(rect.x + rect.width / 2),
            f64::from(rect.y + rect.height / 2),
        )
    }

    #[test]
    fn registered_native_subject_controls() -> Result<()> {
        use super::super::{startup::create_session, NativeViewerObservation};
        use crate::launch::{NativePresentationMode, NativePresentationSelection};
        use crate::presentation::PresentationModifiers;
        use crate::session::{save_to_file, workspace::tests::fixture};
        use std::{fs, sync::Arc};

        let directory = tempfile::tempdir()?;
        let manifest = directory.path().join("workspace.json");
        let mut snapshot = fixture(&manifest)?;
        // Distinct acquisitions can legitimately share the same physical frame.
        let graph = snapshot.registered_workspace.as_mut().context("graph")?;
        for name in ["repeat-a.nii.gz", "repeat-b.nii.gz"] {
            let source = directory.path().join("mr.nii.gz");
            fs::copy(source, directory.path().join(name))?;
            let mut repeat = graph.secondary[0].clone();
            repeat.source = crate::session::StudySource::Path(name.into());
            repeat.revisions[0].path = name.into();
            graph.secondary.push(repeat);
        }
        snapshot.viewer_state.slice_index = 1;
        snapshot.coronal_slice = 2;
        snapshot.sagittal_slice = 3;
        snapshot.show_crosshair = true;
        snapshot.active_tool = crate::tools::kind::ToolKind::Pan;
        save_to_file(&snapshot, &manifest)?;
        let catalog = directory.path().join("patients");
        let db = crate::session::patients::PatientDatabase::open(&catalog)?;
        db.append("phantom", 0, &manifest)?;
        let manifest = db.manifest("phantom", 1)?;
        let snapshot = crate::session::load_from_file(&manifest)?;
        let assets = ["ct.nii", "mr.nii.gz", "labels.nii", "surface.obj"]
            .map(|file| directory.path().join(file));
        let before = assets
            .iter()
            .map(fs::read)
            .collect::<std::io::Result<Vec<_>>>()?;

        let mut viewer = create_session(
            Some(&manifest),
            None,
            false,
            NativePresentationSelection::Fixed(NativePresentationMode::OrthogonalWithMip),
            true,
            None,
            Arc::new(NativeViewerObservation::default()),
        )?;
        assert_eq!(viewer.app.axis_slice_info(0).0, 1);
        assert_eq!(viewer.app.axis_slice_info(1).0, 2);
        assert_eq!(viewer.app.axis_slice_info(2).0, 3);
        assert_eq!(
            viewer
                .app
                .loaded
                .as_ref()
                .context("reference volume")?
                .spacing,
            [2., 3., 0.5]
        );
        assert!(viewer.views.iter().all(|view| view.registered));
        assert!(
            viewer
                .projection
                .as_ref()
                .context("surface preview")?
                .registered_surface
        );
        let extraction = viewer.registered.as_ref().context("registered subject")?;
        assert_eq!(extraction.model.workspace().snapshot(), &snapshot);
        assert_eq!(
            image_name(&extraction.model, RegisteredImage::Primary, true),
            "Image 1"
        );
        let initial_geometry = viewer.views.each_ref().map(|view| {
            (
                view.source_size,
                view.frame.display_spacing(),
                view.transform,
            )
        });
        let initial_second = viewer.views[1].frame.clone();

        let first = Layout::for_pane(&viewer.viewports[0]).context("first menu")?;
        click(&mut viewer, center(first.header))?;
        assert!(
            viewer
                .registered
                .as_ref()
                .context("registered subject")?
                .controls
                .open[0]
        );
        // Second acquisition as overlay, while the base remains primary.
        let row = first.rows[1];
        click(
            &mut viewer,
            (f64::from(row.x + row.width - HEIGHT / 2), center(row).1),
        )?;
        let slider = first.slider(DragKind::Image);
        let start = center(slider);
        let end = f64::from(slider.x + slider.width + 40);
        assert!(viewer
            .reduce_events(
                vec![
                    PresentationEvent::PointerDown {
                        x: start.0,
                        y: start.1,
                        button: PointerButton::Left,
                        modifiers: PresentationModifiers::NONE
                    },
                    PresentationEvent::PointerMove { x: end, y: start.1 },
                    PresentationEvent::PointerUp {
                        x: end,
                        y: start.1,
                        button: PointerButton::Left
                    },
                ]
                .into_boxed_slice(),
                0.1
            )?
            .is_some());
        let registered = viewer.registered.as_ref().context("registered subject")?;
        let first_view = registered.model.viewport(0).context("first selection")?;
        assert_eq!(first_view.base, RegisteredImage::Primary);
        assert_eq!(first_view.overlay, Some(RegisteredImage::Secondary(0)));
        assert_eq!(first_view.opacity, 1.0);
        assert_eq!(
            registered
                .model
                .viewport(1)
                .context("second selection")?
                .overlay,
            None
        );
        assert_eq!(viewer.views[1].frame, initial_second);
        assert!(registered.controls.capture.is_none());

        let second = Layout::for_pane(&viewer.viewports[1]).context("second menu")?;
        click(&mut viewer, center(second.header))?;
        let row = second.rows[0];
        click(
            &mut viewer,
            (f64::from(row.x + row.width - HEIGHT / 2), center(row).1),
        )?;
        let registered = viewer.registered.as_ref().context("registered subject")?;
        assert_eq!(
            registered
                .model
                .viewport(1)
                .context("second selection")?
                .base,
            RegisteredImage::Secondary(0)
        );
        assert!(registered.controls.open[0] && registered.controls.open[1]);
        assert_eq!(
            viewer.views.each_ref().map(|view| (
                view.source_size,
                view.frame.display_spacing(),
                view.transform
            )),
            initial_geometry
        );
        // Canonical visibility and opacity are independent controls, and the
        // registered viewer cannot activate a label-editing tool.
        click(&mut viewer, center(second.rows[3]))?;
        assert!(
            !viewer
                .registered
                .as_ref()
                .context("registered subject")?
                .model
                .viewport(1)
                .context("second pane")?
                .labels_visible
        );
        click(&mut viewer, center(second.rows[3]))?;
        let label_slider = second.slider(DragKind::Label);
        click(
            &mut viewer,
            (f64::from(label_slider.x), center(label_slider).1),
        )?;
        assert_eq!(
            viewer
                .registered
                .as_ref()
                .context("registered subject")?
                .model
                .viewport(1)
                .context("second pane")?
                .label_opacity,
            0.0
        );
        click(&mut viewer, center(label_slider))?;
        assert_eq!(
            viewer
                .registered
                .as_ref()
                .context("registered subject")?
                .model
                .viewport(0)
                .context("first pane")?
                .label_opacity,
            0.5
        );
        let active = viewer.app.active_tool;
        assert!(viewer.apply_window_action(WindowAction::SelectTool(
            crate::tools::kind::ToolKind::LabelPaint
        ))?);
        assert_eq!(viewer.app.active_tool, active);
        // Independent camera control updates the surface image, not slice frames.
        let initial_surface = viewer.projection.as_ref().context("surface")?.frame.clone();
        assert_eq!(&initial_surface.rgba()[..4], &[0, 0, 0, 255]);
        let camera = surface_controls(&viewer.viewports).context("camera controls")?;
        click(&mut viewer, center(camera[1]))?;
        assert_eq!(
            viewer
                .registered
                .as_ref()
                .context("registered subject")?
                .camera,
            [50., 25.]
        );
        assert_ne!(
            viewer.projection.as_ref().context("surface")?.frame,
            initial_surface
        );

        if let Some(output) = std::env::var_os("RITK_REGISTERED_CAPTURE_DIR") {
            let output = std::path::PathBuf::from(output);
            fs::create_dir_all(&output)?;
            super::super::save_capture(
                &viewer.framebuffer,
                &output.join("registered-native-controls.png"),
            )?;
        }

        // Select by name, including the explicit no-overlay entry.
        click(&mut viewer, center(first.rows[1]))?;
        if let Some(output) = std::env::var_os("RITK_REGISTERED_CAPTURE_DIR") {
            let path = std::path::PathBuf::from(output).join("registered-dropdown.png");
            super::super::save_capture(&viewer.framebuffer, &path)?;
        }
        click(&mut viewer, center(first.rows[1]))?;
        let state = viewer.registered.as_ref().context("subject")?;
        assert_eq!(state.model.viewport(0).context("pane")?.overlay, None);
        click(&mut viewer, center(first.rows[0]))?;
        click(&mut viewer, center(first.rows[2]))?;
        let state = viewer.registered.as_ref().context("subject")?;
        assert_eq!(
            state.model.viewport(0).context("pane")?.base,
            RegisteredImage::Secondary(0)
        );
        assert!(state.controls.lists[0].is_none());
        click(&mut viewer, center(first.rows[1]))?;
        click(&mut viewer, center(first.rows[2]))?;
        let state = viewer.registered.as_ref().context("subject")?;
        assert_eq!(
            state.model.viewport(0).context("pane")?.overlay,
            Some(RegisteredImage::Primary)
        );
        click(&mut viewer, center(first.rows[0]))?;
        click(&mut viewer, center(first.rows[4]))?;
        click(&mut viewer, center(first.rows[1]))?;
        let state = viewer.registered.as_ref().context("subject")?;
        assert_eq!(
            state.model.viewport(0).context("pane")?.base,
            RegisteredImage::Secondary(2)
        );

        let after = assets
            .iter()
            .map(fs::read)
            .collect::<std::io::Result<Vec<_>>>()?;
        assert_eq!(before, after);
        // A failed reopen is transactional and leaves pane choices/frames intact.
        fs::write(&assets[1], b"changed source")?;
        let current_frame = viewer.framebuffer.clone();
        assert!(viewer.open_registered_path(&manifest).is_err());
        assert_eq!(viewer.framebuffer.pixels(), current_frame.pixels());
        assert_eq!(
            viewer
                .registered
                .as_ref()
                .context("registered subject")?
                .model
                .viewport(1)
                .context("second pane")?
                .base,
            RegisteredImage::Secondary(0)
        );
        assert!(viewer.close_all_panels()?);
        viewer.refresh_frame()?;
        assert!(viewer.registered.is_none());
        assert!(viewer.app.loaded.is_none());
        Ok(())
    }

    #[test]
    fn slider_endpoints_clamp_and_midpoint_is_exact() {
        let slider = Rect::new(50, 0, 101, 12);
        assert_eq!(percent(slider, -100.), 0);
        assert_eq!(percent(slider, 50.), 0);
        assert_eq!(percent(slider, 100.), 50);
        assert_eq!(percent(slider, 150.), 100);
        assert_eq!(percent(slider, 500.), 100);
    }

    #[test]
    fn registered_list_pages_cover_all_acquisitions() {
        let mut list = AcquisitionList {
            overlay: true,
            start: 0,
        };
        for start in [0, 3, 6] {
            assert_eq!(list.start, start);
            assert_eq!(list.choice(1, 7), Some(start));
            assert_eq!(list.choice(4, 7), None);
            if start == 6 {
                assert_eq!(list.choice(2, 7), None);
            }
            list.start = list.next(7);
        }
        assert_eq!(list.start, 0);
    }

    #[test]
    fn selection_cycles_bidirectionally() {
        assert_eq!(step(0, 3, -1), 2);
        assert_eq!(step(2, 3, 1), 0);
        assert_eq!(step(1, 3, -1), 0);
        assert_eq!(step(0, 3, 1), 1);
    }
}
