//! RITK projection rendering for the optional native Métis layout.

#[cfg(any(windows, all(test, not(target_arch = "wasm32"))))]
mod gpu;

use crate::app::SnapApp;
use crate::presentation::{PresentationFrame, PresentationSpacing};
use crate::render::mip_vr::DEFAULT_VR_ALPHA;
use crate::render::{
    map_scalar_value, render_mip_axial_rgba_into, render_vr_axial_rgba_into, GrayscalePresentation,
    ProjectionKind, ProjectionStatistic, SlabProjection,
};
use anyhow::{anyhow, bail, Context, Result};

#[cfg(test)]
use crate::render::{render_mip_axial_rgba, render_vr_axial_rgba};

use super::frame::window_level_for_app;

/// A display-only projection that shares the RITK display policy.
#[derive(Debug, Clone)]
pub(super) struct RenderedProjection {
    pub(super) frame: PresentationFrame,
    pub(super) kind: ProjectionKind,
    pub(super) registered_surface: bool,
}

/// Caller-owned storage for scalar projection reduction and display mapping.
#[derive(Default)]
pub(super) struct ProjectionRenderScratch {
    #[cfg(any(windows, all(test, not(target_arch = "wasm32"))))]
    pub(super) gpu: gpu::Lane,
    pub(super) pixels: Vec<f32>,
    pub(super) rgba: Vec<u8>,
}

pub(super) fn empty_projection(kind: ProjectionKind) -> Result<RenderedProjection> {
    let frame = PresentationFrame::from_rgba_storage(1, 1, vec![0, 0, 0, 255])
        .context("construct empty native projection selection frame")?;
    Ok(RenderedProjection {
        frame,
        kind,
        registered_surface: false,
    })
}

/// Render one axial projection for the native Métis layout.
#[cfg(test)]
pub(super) fn render_projection(app: &SnapApp, kind: ProjectionKind) -> Result<RenderedProjection> {
    let mut projection = empty_projection(kind)?;
    let mut scratch = ProjectionRenderScratch::default();
    render_projection_into(app, kind, &mut projection, &mut scratch)?;
    Ok(projection)
}

/// Re-render a projection into retained frame and scratch storage.
pub(super) fn render_projection_into(
    app: &SnapApp,
    kind: ProjectionKind,
    projection: &mut RenderedProjection,
    scratch: &mut ProjectionRenderScratch,
) -> Result<()> {
    render_projection_with_opacity(app, kind, projection, scratch, DEFAULT_VR_ALPHA)
}

pub(super) fn render_projection_with_opacity(
    app: &SnapApp,
    kind: ProjectionKind,
    projection: &mut RenderedProjection,
    scratch: &mut ProjectionRenderScratch,
    opacity: f32,
) -> Result<()> {
    let volume = app
        .loaded
        .as_ref()
        .ok_or_else(|| anyhow!("native viewer has no loaded RITK volume"))?;
    if volume.channels != 1 {
        bail!("native Métis projection requires a scalar RITK volume");
    }
    let window_level = window_level_for_app(app);
    let [width, height] = render_pixels(app, kind, scratch, opacity, volume, window_level)?;
    let [_, row_spacing, column_spacing] = volume.spacing;
    let width = u32::try_from(width).map_err(|_| anyhow!("native projection width exceeds u32"))?;
    let height =
        u32::try_from(height).map_err(|_| anyhow!("native projection height exceeds u32"))?;
    let spacing = PresentationSpacing::try_new(row_spacing, column_spacing)
        .context("validate native projection display spacing")?;
    projection
        .frame
        .replace_rgba_storage(width, height, spacing, &mut scratch.rgba)
        .context("replace native projection presentation storage")?;
    projection.kind = kind;
    projection.registered_surface = false;
    Ok(())
}

fn render_pixels(
    app: &SnapApp,
    kind: ProjectionKind,
    scratch: &mut ProjectionRenderScratch,
    opacity: f32,
    volume: &crate::LoadedVolume,
    window_level: crate::render::WindowLevel,
) -> Result<[usize; 2]> {
    #[cfg(any(windows, all(test, not(target_arch = "wasm32"))))]
    if let Some(size) = scratch
        .gpu
        .render(app, kind, opacity, Some(&mut scratch.rgba))
    {
        return Ok(size);
    }
    Ok(match kind {
        ProjectionKind::Slab(ProjectionStatistic::Maximum) => {
            render_mip_axial_rgba_into(&mut scratch.rgba, volume, window_level, app.colormap)
        }
        ProjectionKind::Slab(statistic) => {
            render_slab_projection_into(volume, window_level, app.colormap, statistic, scratch)?
        }
        ProjectionKind::VolumeRender => render_vr_axial_rgba_into(
            &mut scratch.rgba,
            volume,
            window_level,
            app.colormap,
            opacity,
        ),
    })
}

fn render_slab_projection_into(
    volume: &crate::LoadedVolume,
    window_level: crate::render::WindowLevel,
    colormap: crate::render::NamedColorMap,
    statistic: ProjectionStatistic,
    scratch: &mut ProjectionRenderScratch,
) -> Result<[usize; 2]> {
    let dimensions =
        SlabProjection::compute_full_axis_into(volume, 0, statistic, &mut scratch.pixels)
            .map_err(|error| anyhow!("compute native slab projection: {error}"))?;
    let presentation = GrayscalePresentation::for_volume(volume)
        .map_err(|error| anyhow!("validate native projection grayscale metadata: {error}"))?;
    let byte_len = scratch
        .pixels
        .len()
        .checked_mul(4)
        .ok_or_else(|| anyhow!("native projection byte count overflows usize"))?;
    scratch.rgba.resize(byte_len, 0);
    for (pixel, &value) in scratch.rgba.chunks_exact_mut(4).zip(&scratch.pixels) {
        if !value.is_finite() {
            pixel.copy_from_slice(&[0, 0, 0, 255]);
            continue;
        }
        pixel.copy_from_slice(&map_scalar_value(
            value,
            presentation,
            window_level,
            colormap,
        ));
    }
    Ok(dimensions)
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrayvec::ArrayString;
    use std::sync::Arc;

    pub(super) fn scalar_volume() -> crate::LoadedVolume {
        crate::LoadedVolume {
            data: Arc::new(vec![0.0, 50.0, 100.0, 200.0, 300.0, 400.0]),
            shape: [3, 1, 2],
            channels: 1,
            spacing: [2.0, 1.5, 0.75],
            origin: [0.0, 0.0, 0.0],
            direction: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            metadata: None,
            acquired_planes: crate::AcquiredPlanes::Unqualified,
            source: None,
            modality: Some(ArrayString::from("CT").expect("bounded modality")),
            patient_name: None,
            patient_id: None,
            study_date: None,
            series_description: None,
            series_time: None,
            patient_weight_kg: None,
            injected_dose_bq: None,
            radionuclide_half_life_s: None,
            radiopharmaceutical_start_time: None,
            decay_correction: None,
            padding: ritk_io::StoredPaddingMask::new(0),
        }
    }

    #[test]
    fn native_projection_matches_the_existing_ritk_mip_renderer() {
        let volume = scalar_volume();
        let mut app = SnapApp::default();
        app.load_volume(volume.clone(), "projection fixture".to_owned());
        let window_level = window_level_for_app(&app);
        let expected = render_mip_axial_rgba(&volume, window_level, app.colormap);
        let actual = render_projection(&app, ProjectionKind::Slab(ProjectionStatistic::Maximum))
            .expect("native MIP");
        let ([expected_width, expected_height], expected_rgba) = expected.into_parts();
        assert_eq!(
            actual.frame.width(),
            u32::try_from(expected_width).expect("width")
        );
        assert_eq!(
            actual.frame.height(),
            u32::try_from(expected_height).expect("height")
        );
        assert_eq!(actual.frame.rgba(), expected_rgba.as_ref());
        assert_eq!(actual.frame.display_spacing().values(), [1.5, 0.75]);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn registered_native_volume_opacity_changes_only_the_fourth_frame() -> Result<()> {
        use super::super::NativeViewerSession;
        use crate::launch::{NativePresentationMode, NativePresentationSelection};
        use crate::presentation::{PointerButton, PresentationEvent, PresentationModifiers};

        let mut app = SnapApp::default();
        let volume = scalar_volume();
        app.load_volume(volume.clone(), "opacity fixture".to_owned());
        let mut viewer = NativeViewerSession::new_with_browser(
            app,
            Arc::default(),
            false,
            NativePresentationSelection::Fixed(NativePresentationMode::OrthogonalWithVr),
            false,
            None,
            None,
        )?;
        let panes = viewer.views.each_ref().map(|view| view.frame.clone());
        let right = viewer.viewports[1].panel_rect()?;
        let bottom = viewer.viewports[2].panel_rect()?;
        let initial = viewer
            .projection
            .as_ref()
            .context("volume pane")?
            .frame
            .clone();
        for (column, alpha) in [(0, 0.03), (2, 0.12), (1, 0.06)] {
            let x = f64::from(right.x + right.width - 171 + 66 * column);
            let y = f64::from(bottom.y + 60);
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
            viewer.reduce_events(events.into_boxed_slice(), 0.)?;
            let expected = render_vr_axial_rgba(
                &volume,
                window_level_for_app(&viewer.app),
                viewer.app.colormap,
                alpha,
            );
            let frame = &viewer.projection.as_ref().context("volume pane")?.frame;
            assert_eq!(frame.rgba(), expected.pixels());
            assert_eq!(frame == &initial, column == 1);
            let capture = std::env::var_os("RITK_REGISTERED_CAPTURE_DIR");
            if let (2, Some(folder)) = (column, capture) {
                let folder = std::path::PathBuf::from(folder);
                std::fs::create_dir_all(&folder)?;
                let output = folder.join("volume-opacity.png");
                super::super::save_capture(&viewer.framebuffer, &output)?;
            }
            for (view, before) in viewer.views.iter().zip(&panes) {
                assert_eq!(&view.frame, before);
            }
        }
        Ok(())
    }

    #[test]
    fn native_volume_render_matches_the_existing_ritk_vr_renderer() {
        let volume = scalar_volume();
        let mut app = SnapApp::default();
        app.load_volume(volume.clone(), "projection fixture".to_owned());
        let window_level = window_level_for_app(&app);
        let expected = render_vr_axial_rgba(&volume, window_level, app.colormap, DEFAULT_VR_ALPHA);
        let actual =
            render_projection(&app, ProjectionKind::VolumeRender).expect("native volume render");
        let ([expected_width, expected_height], expected_rgba) = expected.into_parts();
        assert_eq!(
            actual.frame.width(),
            u32::try_from(expected_width).expect("width")
        );
        assert_eq!(
            actual.frame.height(),
            u32::try_from(expected_height).expect("height")
        );
        assert_eq!(actual.frame.rgba(), expected_rgba.as_ref());
        assert_eq!(actual.kind, ProjectionKind::VolumeRender);
        assert_eq!(actual.kind.label(), "VR");
        assert_eq!(actual.frame.display_spacing().values(), [1.5, 0.75]);
    }

    #[test]
    fn native_projection_rejects_color_volume() {
        let mut volume = scalar_volume();
        volume.channels = 3;
        volume.data = Arc::new(vec![0.0; 2 * 1 * 2 * 3]);
        let mut app = SnapApp::default();
        app.load_volume(volume, "color fixture".to_owned());
        let error = render_projection(&app, ProjectionKind::Slab(ProjectionStatistic::Maximum))
            .expect_err("color MIP");
        assert!(error.to_string().contains("scalar"));
    }

    #[test]
    fn native_volume_render_rejects_color_volume() {
        let mut volume = scalar_volume();
        volume.channels = 3;
        volume.data = Arc::new(vec![0.0; 2 * 1 * 2 * 3]);
        let mut app = SnapApp::default();
        app.load_volume(volume, "color fixture".to_owned());
        let error = render_projection(&app, ProjectionKind::VolumeRender).expect_err("color VR");
        assert!(error.to_string().contains("scalar"));
    }

    #[test]
    fn native_projection_reductions_use_the_typed_slab_contract() {
        let volume = scalar_volume();
        let mut app = SnapApp::default();
        app.load_volume(volume.clone(), "projection fixture".to_owned());
        let minimum = render_projection(&app, ProjectionKind::Slab(ProjectionStatistic::Minimum))
            .expect("native MinIP");
        let average = render_projection(&app, ProjectionKind::Slab(ProjectionStatistic::Average))
            .expect("native average");
        assert_eq!([minimum.frame.width(), minimum.frame.height()], [2, 1]);
        assert_eq!([average.frame.width(), average.frame.height()], [2, 1]);
        let request = SlabProjection::try_new(&volume, 0, 1, 1).expect("full-depth slab");
        let minimum_plane = request
            .compute(&volume, ProjectionStatistic::Minimum)
            .expect("minimum plane");
        let average_plane = request
            .compute(&volume, ProjectionStatistic::Average)
            .expect("average plane");
        assert_ne!(minimum_plane.pixels(), average_plane.pixels());
    }

    #[test]
    fn native_projection_even_depth_includes_last_plane() -> Result<()> {
        let mut volume = scalar_volume();
        volume.shape = [4, 1, 2];
        volume.data = Arc::new(vec![10., 1., 20., 2., 30., 3., 0., 9.]);
        let mut app = SnapApp::default();
        app.load_volume(volume, "even-depth projection fixture".to_owned());
        let mut scratch = ProjectionRenderScratch::default();
        let kind = ProjectionKind::Slab(ProjectionStatistic::Minimum);
        let mut projection = empty_projection(kind)?;
        render_projection_into(&app, kind, &mut projection, &mut scratch)?;
        assert_eq!(scratch.pixels, [0., 1.]);

        let kind = ProjectionKind::Slab(ProjectionStatistic::Average);
        render_projection_into(&app, kind, &mut projection, &mut scratch)?;
        assert_eq!(scratch.pixels, [15., 3.75]);
        assert_eq!(
            [projection.frame.width(), projection.frame.height()],
            [2, 1]
        );
        assert_eq!(projection.frame.display_spacing().values(), [1.5, 0.75]);
        Ok(())
    }

    #[test]
    fn native_projection_reuses_frame_and_scratch_storage_after_warmup() {
        let volume = scalar_volume();
        let mut app = SnapApp::default();
        app.load_volume(volume, "projection fixture".to_owned());
        let kind = ProjectionKind::Slab(ProjectionStatistic::Maximum);
        let expected = render_mip_axial_rgba(
            app.loaded.as_ref().expect("loaded volume"),
            window_level_for_app(&app),
            app.colormap,
        );
        let (_, expected_rgba) = expected.into_parts();
        let mut scratch = ProjectionRenderScratch::default();
        let mut projection = empty_projection(kind).expect("empty projection");
        render_projection_into(&app, kind, &mut projection, &mut scratch)
            .expect("first reusable projection");
        render_projection_into(&app, kind, &mut projection, &mut scratch)
            .expect("warm reusable projection");
        assert_eq!(projection.frame.rgba(), expected_rgba.as_ref());
        let frame_pointer = projection.frame.rgba().as_ptr();
        let scratch_pointer = scratch.rgba.as_ptr();

        render_projection_into(&app, kind, &mut projection, &mut scratch)
            .expect("steady-state reusable projection");
        assert_eq!(projection.frame.rgba(), expected_rgba.as_ref());
        assert_eq!(projection.frame.rgba().as_ptr(), scratch_pointer);
        assert_eq!(scratch.rgba.as_ptr(), frame_pointer);
    }

    #[test]
    fn native_projection_reuses_storage_when_statistic_changes() {
        let volume = scalar_volume();
        let mut app = SnapApp::default();
        app.load_volume(volume, "projection fixture".to_owned());
        let mut scratch = ProjectionRenderScratch::default();
        let mut projection = empty_projection(ProjectionKind::Slab(ProjectionStatistic::Maximum))
            .expect("empty projection");
        for kind in [
            ProjectionKind::Slab(ProjectionStatistic::Maximum),
            ProjectionKind::Slab(ProjectionStatistic::Minimum),
            ProjectionKind::Slab(ProjectionStatistic::Average),
            ProjectionKind::VolumeRender,
        ] {
            render_projection_into(&app, kind, &mut projection, &mut scratch)
                .expect("re-render projection kind");
            assert_eq!(projection.kind, kind);
            assert_eq!(
                [projection.frame.width(), projection.frame.height()],
                [2, 1]
            );
            assert_eq!(projection.frame.display_spacing().values(), [1.5, 0.75]);
        }
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod interactive_tests;
