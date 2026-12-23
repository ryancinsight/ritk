//! Shared physical reading orientation and native frame publication.

use super::{NamedColorMap, RegisteredViewer, WindowLevel};
use crate::render::FrameRenderScratch;
use anyhow::Result;

impl RegisteredViewer {
    /// Return a physically spaced, reading-oriented frame and the exact
    /// transform a host must use for cursor/annotation mapping. Hosts such as
    /// OpenSDT need not duplicate RITK's orientation and spacing policy.
    pub fn render_frame(
        &self,
        pane: usize,
        axis: usize,
        slice: usize,
        primary_window: WindowLevel,
        primary_colormap: NamedColorMap,
        user_transform: crate::ui::ViewTransform,
    ) -> Result<(
        crate::presentation::PresentationFrame,
        crate::ui::ViewTransform,
    )> {
        self.render_frame_with_scratch(
            [pane, axis, slice],
            primary_window,
            primary_colormap,
            user_transform,
            &mut FrameRenderScratch::default(),
        )
    }

    /// Native hosts retain orientation storage per pane, rather than allocating
    /// a new transformed pixel buffer at every refresh.
    pub(crate) fn render_frame_with_scratch(
        &self,
        selection: [usize; 3],
        primary_window: WindowLevel,
        primary_colormap: NamedColorMap,
        user_transform: crate::ui::ViewTransform,
        scratch: &mut FrameRenderScratch,
    ) -> Result<(
        crate::presentation::PresentationFrame,
        crate::ui::ViewTransform,
    )> {
        use crate::presentation::PresentationFrame;
        let [pane, axis, slice] = selection;
        let image = self.render(pane, axis, slice, primary_window, primary_colormap)?;
        let mut frame = PresentationFrame::from_rgba_image(image)?;
        let (transform, spacing) = self.frame_geometry(axis, user_transform)?;
        frame.apply_view_transform(transform, spacing, scratch)?;
        Ok((frame, transform))
    }

    /// Native refresh stages sampling in the existing scratch allocation,
    /// then publishes into the retained frame without a third RGBA buffer.
    pub(crate) fn render_frame_into(
        &self,
        selection: [usize; 3],
        primary_window: WindowLevel,
        primary_colormap: NamedColorMap,
        user_transform: crate::ui::ViewTransform,
        frame: &mut crate::presentation::PresentationFrame,
        scratch: &mut FrameRenderScratch,
    ) -> Result<crate::ui::ViewTransform> {
        let size = self.render_rgba_into(
            selection,
            primary_window,
            primary_colormap,
            &mut scratch.rgba,
        )?;
        let (transform, spacing) = self.frame_geometry(selection[1], user_transform)?;
        frame.replace_oriented_rgba_storage(size, transform, spacing, &mut scratch.rgba)?;
        Ok(transform)
    }

    fn frame_geometry(
        &self,
        axis: usize,
        user_transform: crate::ui::ViewTransform,
    ) -> Result<(
        crate::ui::ViewTransform,
        crate::presentation::PresentationSpacing,
    )> {
        use crate::presentation::PresentationSpacing;
        use crate::ui::RotationSteps;
        let primary = self.workspace.primary();
        let transform = crate::ui::coordinate_system::reading_orientation(
            axis,
            &primary.direction,
            user_transform,
        );
        let [dz, dy, dx] = primary.spacing;
        let [row, column] = match axis {
            0 => [dy, dx],
            1 => [dz, dx],
            2 => [dz, dy],
            _ => anyhow::bail!("unknown registered slice axis"),
        };
        let spacing = PresentationSpacing::try_new(row, column)?;
        let spacing = match transform.rotation {
            RotationSteps::Ninety | RotationSteps::TwoSeventy => spacing.swapped(),
            RotationSteps::Zero | RotationSteps::OneEighty => spacing,
        };
        Ok((transform, spacing))
    }
}
