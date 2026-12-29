//! Orthogonal slice rendering for the native viewer session.

use crate::app::SnapApp;
use crate::presentation::{PresentationFrame, PresentationSpacing};
use crate::render::grayscale::SliceVoi;
use crate::render::{FrameRenderScratch, WindowLevel};
use crate::ui::{RotationSteps, ViewTransform};
use crate::viewer::{DEFAULT_WINDOW_CENTER, DEFAULT_WINDOW_WIDTH};
use anyhow::{anyhow, bail, Context, Result};

/// One decoded and transformed orthogonal RITK view.
#[derive(Debug, Clone)]
pub(super) struct RenderedView {
    pub(super) axis: usize,
    pub(super) plane_name: &'static str,
    pub(super) slice_label: Option<&'static str>,
    pub(super) jpeg2000_sign_conflict: bool,
    /// Navigation slot for the visible image counter.
    pub(super) slice_index: usize,
    /// Canonical source sampled into this frame, also used for annotation ownership.
    pub(super) physical_plane: usize,
    pub(super) slice_count: usize,
    pub(super) window_level: WindowLevel,
    /// The plane shows its authored VOI LUT, so the window is not applied.
    pub(super) voi_table: bool,
    pub(super) registered: bool,
    #[cfg(not(target_arch = "wasm32"))]
    pub(super) pet_regions: crate::app::overlays::PetRegions,
    pub(super) frame: PresentationFrame,
    pub(super) source_size: [usize; 2],
    pub(super) transform: ViewTransform,
}

impl RenderedView {
    pub(super) const fn frame(&self) -> &PresentationFrame {
        &self.frame
    }
}

/// Render all three RITK orthogonal planes with shared display semantics.
pub(super) fn render_orthogonal_views(
    app: &SnapApp,
    scratch: &mut [FrameRenderScratch; 3],
) -> Result<[RenderedView; 3]> {
    let mut views = empty_orthogonal_views()?;
    render_orthogonal_views_into(app, [0, 1, 2], &mut views, scratch)?;
    Ok(views)
}

/// Re-render orthogonal views into retained frames and scratch storage.
pub(super) fn render_orthogonal_views_into(
    app: &SnapApp,
    axes: [usize; 3],
    views: &mut [RenderedView; 3],
    scratch: &mut [FrameRenderScratch; 3],
) -> Result<()> {
    for (axis, (view, scratch)) in axes
        .into_iter()
        .zip(views.iter_mut().zip(scratch.iter_mut()))
    {
        render_view_into(app, axis, view, scratch)?;
    }
    Ok(())
}

pub(super) fn empty_orthogonal_views() -> Result<[RenderedView; 3]> {
    let frame = empty_frame()?;
    Ok([
        empty_view(frame.clone(), 0, "Axial"),
        empty_view(frame.clone(), 1, "Coronal"),
        empty_view(frame, 2, "Sagittal"),
    ])
}

pub(super) fn empty_axial_view() -> Result<RenderedView> {
    Ok(empty_view(empty_frame()?, 0, "Axial"))
}

fn empty_frame() -> Result<PresentationFrame> {
    PresentationFrame::from_rgba_storage(1, 1, vec![0, 0, 0, 255])
        .context("construct empty native selection frame")
}

fn empty_view(frame: PresentationFrame, axis: usize, plane_name: &'static str) -> RenderedView {
    RenderedView {
        axis,
        plane_name,
        slice_label: None,
        jpeg2000_sign_conflict: false,
        slice_index: 0,
        physical_plane: 0,
        slice_count: 1,
        window_level: WindowLevel::new(
            f64::from(DEFAULT_WINDOW_CENTER),
            f64::from(DEFAULT_WINDOW_WIDTH),
        ),
        voi_table: false,
        registered: false,
        #[cfg(not(target_arch = "wasm32"))]
        pet_regions: crate::app::overlays::PetRegions::default(),
        frame,
        source_size: [1, 1],
        transform: ViewTransform::default(),
    }
}

pub(super) fn render_view_into(
    app: &SnapApp,
    axis: usize,
    view: &mut RenderedView,
    scratch: &mut FrameRenderScratch,
) -> Result<()> {
    let volume = app
        .loaded
        .as_ref()
        .ok_or_else(|| anyhow!("native viewer has no loaded RITK volume"))?;
    let (index, _) = app.axis_slice_info(axis);
    let sampled = app.displayed_plane(axis);
    let window_level = window_level_for_app(app);
    let table = app.followed_file_table(axis, sampled);
    let voi = table.map_or(SliceVoi::Window(window_level), SliceVoi::Table);
    view.frame
        .render_voi_slice_into(
            volume,
            (axis, sampled),
            voi,
            app.colormap,
            app.invert_display,
            app.show_graphic_overlays,
            scratch,
        )
        .context("render RITK slice into a bounded presentation frame")?;
    #[cfg(not(target_arch = "wasm32"))]
    let comparison = app
        .overlays
        .paint_comparison(volume, axis, sampled, &mut view.frame)?;
    #[cfg(not(target_arch = "wasm32"))]
    view.pet_regions
        .refresh(app, volume, axis, sampled, comparison)?;
    let editor = app.label_editor.as_ref();
    #[cfg(not(target_arch = "wasm32"))]
    let editor = {
        use crate::app::overlays::Comparison;
        match comparison {
            Comparison::Source => {
                app.overlays.paint(volume, axis, sampled, &mut view.frame)?;
                editor
            }
            Comparison::Matched(_) => editor,
            // Keep the editor and undo history. Only this frame has no image.
            Comparison::Unavailable => None,
        }
    };
    view.frame
        .overlay_labels(editor, volume.shape, axis, sampled)?;
    let transform = if volume
        .metadata
        .as_ref()
        .and_then(|m| m.slices.first())
        .and_then(|slice| slice.image_orientation_patient)
        .is_some()
        || volume.is_registration_preview()
        || (volume.metadata.is_none()
            && volume
                .source
                .as_deref()
                .and_then(crate::dicom::input_path::scalar_volume_format)
                == Some(ritk_io::ImageFormat::NIfTI))
    {
        crate::ui::coordinate_system::reading_orientation(
            axis,
            &volume.direction,
            app.view_transform,
        )
    } else {
        app.view_transform
    };
    let display_spacing = transformed_display_spacing(view.frame.display_spacing(), transform);
    let source_size = [
        usize::try_from(view.frame.width())
            .map_err(|_| anyhow!("native source width exceeds usize"))?,
        usize::try_from(view.frame.height())
            .map_err(|_| anyhow!("native source height exceeds usize"))?,
    ];
    view.frame
        .apply_view_transform(transform, display_spacing, scratch)
        .context("apply RITK viewport orientation to reusable RGBA storage")?;
    let output_size = transform.output_size(source_size);
    let frame_size = [
        usize::try_from(view.frame.width())
            .map_err(|_| anyhow!("native frame width exceeds usize"))?,
        usize::try_from(view.frame.height())
            .map_err(|_| anyhow!("native frame height exceeds usize"))?,
    ];
    if frame_size != output_size {
        bail!(
            "native frame dimensions {:?} do not match transformed slice {:?}",
            frame_size,
            output_size
        );
    }
    view.axis = axis;
    view.plane_name = crate::ui::anatomical_label_for_axis(Some(volume), axis);
    view.jpeg2000_sign_conflict = app.jpeg2000_sign_conflict;
    view.slice_label = volume.reconstructed_slice_label(axis, sampled);
    #[cfg(not(target_arch = "wasm32"))]
    {
        view.slice_label = comparison
            .label()
            .or(view.slice_label)
            .or_else(|| app.overlays.label());
    }
    view.slice_index = index;
    view.physical_plane = sampled;
    view.slice_count = app.axis_slice_info(axis).1;
    view.window_level = window_level;
    view.voi_table = table.is_some();
    view.registered = false;
    view.source_size = source_size;
    view.transform = transform;
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
pub(super) fn render_registered_view_into(
    app: &SnapApp,
    model: &crate::render::registered_slice::RegisteredViewer,
    pane: usize,
    axis: usize,
    view: &mut RenderedView,
    scratch: &mut FrameRenderScratch,
) -> Result<()> {
    let volume = model.workspace().primary();
    let sampled = app.displayed_plane(axis);
    let window = window_level_for_app(app);
    let (width, height) = crate::ui::axis_slice_dimensions(volume.shape, axis)
        .context("invalid registered slice axis")?;
    let display_window = model.display_window(pane, window)?;
    let transform = model.render_frame_into(
        [pane, axis, sampled],
        window,
        app.colormap,
        app.view_transform,
        &mut view.frame,
        scratch,
    )?;
    view.axis = axis;
    view.plane_name = crate::ui::anatomical_label_for_axis(Some(volume), axis);
    view.jpeg2000_sign_conflict = false;
    view.slice_label = Some("Registered | reference grid");
    view.slice_index = app.axis_slice_info(axis).0;
    view.physical_plane = sampled;
    view.slice_count = app.axis_slice_info(axis).1;
    view.window_level = display_window;
    view.voi_table = false;
    view.registered = true;
    view.source_size = [width, height];
    view.transform = transform;
    Ok(())
}

pub(super) fn window_level_for_app(app: &SnapApp) -> WindowLevel {
    app.viewer_state.window_level()
}

fn transformed_display_spacing(
    spacing: PresentationSpacing,
    transform: ViewTransform,
) -> PresentationSpacing {
    match transform.rotation {
        RotationSteps::Ninety | RotationSteps::TwoSeventy => spacing.swapped(),
        RotationSteps::Zero | RotationSteps::OneEighty => spacing,
    }
}

#[cfg(test)]
mod tests {
    use super::transformed_display_spacing;
    use crate::presentation::PresentationSpacing;
    use crate::ui::{RotationSteps, ViewTransform};

    fn assert_spacing(actual: [f64; 2], expected: [f64; 2]) {
        for (actual, expected) in actual.into_iter().zip(expected) {
            let bound = 2.0 * f64::EPSILON * expected.abs().max(1.0);
            assert!((actual - expected).abs() <= bound);
        }
    }

    #[test]
    fn transformed_spacing_follows_pixel_rotation() {
        let spacing = PresentationSpacing::try_new(2.0, 5.0).expect("spacing");
        assert_spacing(
            transformed_display_spacing(spacing, ViewTransform::default()).values(),
            [2.0, 5.0],
        );
        for rotation in [RotationSteps::Ninety, RotationSteps::TwoSeventy] {
            assert_spacing(
                transformed_display_spacing(
                    spacing,
                    ViewTransform {
                        rotation,
                        ..ViewTransform::default()
                    },
                )
                .values(),
                [5.0, 2.0],
            );
        }
    }
}
