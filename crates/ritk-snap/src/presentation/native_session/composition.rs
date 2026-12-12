//! Frame composition for the shared Métis session.

use super::frame::RenderedView;
use super::layout::{
    surface_frames, surface_frames_responsive, surface_frames_with_projection, NativeViewport,
    ViewportArea,
};
use super::projection::RenderedProjection;
use crate::launch::{NativePresentationMode, NativePresentationSelection};
use crate::presentation::PaneLayout;
use crate::tools::interaction::ViewportOffset;
use anyhow::{anyhow, Result};
use metis_platform::Framebuffer;

use super::layout::ClinicalOverlay;

pub(super) fn compose_frames(
    views: &[RenderedView; 3],
    projection: Option<&RenderedProjection>,
    presentation_mode: NativePresentationSelection,
    surface_width: u32,
    surface_height: u32,
    viewport_area: ViewportArea,
    zoom: f32,
    pan_offset: ViewportOffset,
    cine_enabled: bool,
    cine_fps: f32,
    show_application_overlay: bool,
    clinical: Option<&ClinicalOverlay<'_>>,
) -> Result<(Framebuffer, [NativeViewport; 3])> {
    match (presentation_mode, projection) {
        (NativePresentationSelection::Responsive, Some(projection)) => surface_frames_responsive(
            views,
            Some(projection),
            PaneLayout::responsive(viewport_area.width, viewport_area.height),
            surface_width,
            surface_height,
            viewport_area,
            zoom,
            pan_offset,
            cine_enabled,
            cine_fps,
            show_application_overlay,
            clinical,
        ),
        (NativePresentationSelection::Fixed(NativePresentationMode::Orthogonal), None) => {
            surface_frames(
                views,
                surface_width,
                surface_height,
                viewport_area,
                zoom,
                pan_offset,
                cine_enabled,
                cine_fps,
                show_application_overlay,
                clinical,
            )
        }
        (
            NativePresentationSelection::Fixed(NativePresentationMode::OrthogonalWithMip),
            Some(projection),
        )
        | (
            NativePresentationSelection::Fixed(NativePresentationMode::OrthogonalWithMinip),
            Some(projection),
        )
        | (
            NativePresentationSelection::Fixed(NativePresentationMode::OrthogonalWithAverage),
            Some(projection),
        )
        | (
            NativePresentationSelection::Fixed(NativePresentationMode::OrthogonalWithVr),
            Some(projection),
        ) => surface_frames_with_projection(
            views,
            projection,
            surface_width,
            surface_height,
            viewport_area,
            zoom,
            pan_offset,
            cine_enabled,
            cine_fps,
            show_application_overlay,
            clinical,
        ),
        (NativePresentationSelection::Fixed(NativePresentationMode::OrthogonalWithMip), None)
        | (NativePresentationSelection::Fixed(NativePresentationMode::OrthogonalWithMinip), None)
        | (
            NativePresentationSelection::Fixed(NativePresentationMode::OrthogonalWithAverage),
            None,
        )
        | (NativePresentationSelection::Fixed(NativePresentationMode::OrthogonalWithVr), None)
        | (NativePresentationSelection::Responsive, None) => Err(anyhow!(
            "native presentation mode and projection state disagree"
        )),
        (NativePresentationSelection::Fixed(NativePresentationMode::Orthogonal), Some(_)) => Err(
            anyhow!("native presentation mode and projection state disagree"),
        ),
    }
}
