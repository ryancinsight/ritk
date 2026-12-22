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
    let assets = [
        "ct.nii",
        "mr.nii.gz",
        "repeat-a.nii.gz",
        "repeat-b.nii.gz",
        "labels.nii",
        "surface.obj",
    ]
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
    let panel = viewer.viewports[0].panel_rect()?;
    assert!(first.header.y >= panel.y + 48);
    if let Some(output) = std::env::var_os("RITK_REGISTERED_CAPTURE_DIR") {
        let output = std::path::PathBuf::from(output);
        fs::create_dir_all(&output)?;
        super::super::save_capture(&viewer.framebuffer, &output.join("registered-closed.png"))?;
    }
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

    let presets = super::surface_presets(&camera);
    for (rect, label, _) in presets {
        let background = viewer.framebuffer.get_pixel(rect.x + 1, rect.y + 1);
        let has_ink = (rect.y + 2..rect.y + rect.height - 2).any(|y| {
            (rect.x + 2..rect.x + rect.width - 2)
                .any(|x| viewer.framebuffer.get_pixel(x, y) != background)
        });
        assert!(has_ink, "missing surface button label {label}");
    }
    let slices = viewer.views.each_ref().map(|view| view.frame.clone());
    for (index, label, expected) in [
        (1, "L", [0., 0.]),
        (2, "R", [180., 0.]),
        (3, "P", [90., 0.]),
        (4, "A", [270., 0.]),
        (5, "S", [0., 90.]),
        (6, "I", [0., -90.]),
        (0, "Home", [35., 25.]),
    ] {
        assert_eq!(presets[index].1, label);
        click(&mut viewer, center(presets[index].0))?;
        let state = viewer.registered.as_ref().context("registered subject")?;
        assert_eq!(state.camera, expected);
        for (view, original) in viewer.views.iter().zip(&slices) {
            assert_eq!(&view.frame, original);
        }
        if label == "S" {
            click(&mut viewer, center(camera[1]))?;
            let state = viewer.registered.as_ref().context("polar camera")?;
            assert_eq!(state.camera, [15., 90.]);
        }
    }
    assert_eq!(
        viewer.projection.as_ref().context("surface")?.frame,
        initial_surface
    );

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

#[test]
fn registered_menus_leave_anatomical_edges_clear() -> Result<()> {
    for (width, height) in [(252, 186), (360, 212), (500, 300), (800, 600)] {
        let panel = Rect::new(11, 13, width, height);
        let layout = Layout::in_panel(panel).context("menu fits")?;
        for rect in std::iter::once(layout.header).chain(layout.rows) {
            assert!(rect.x >= panel.x + 32);
            assert!(rect.x + rect.width <= panel.x + width - 100);
            assert!(rect.y >= panel.y + 48);
            assert!(rect.y + rect.height <= panel.y + height - 48);
        }
    }
    assert!(Layout::in_panel(Rect::new(0, 0, 251, 300)).is_none());
    assert!(Layout::in_panel(Rect::new(0, 0, 500, 185)).is_none());
    Ok(())
}
