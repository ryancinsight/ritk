//! Host-neutral registered viewport composition on the primary voxel lattice.
//!
//! The selected image changes the sampled values, never the reference geometry.
//! Secondary samples are pulled through the verified directed frame graph.
//! Canonical labels remain integers in the primary grid and are never resampled
//! through a floating-point image or cloned into editable per-pane maps.

use super::grayscale::opening_window;
use super::reslice::sampling::{sample_volume, validate_volume};
use super::{map_scalar_value, GrayscalePresentation, NamedColorMap, ResliceError};
use super::{ResliceInterpolation, RgbaImage, WindowLevel};
use crate::geometry::affine::AffineTransform;
use crate::session::workspace::{
    open_registered_workspace, OpenedWorkspace, PreparedReferenceToFrame,
};
use crate::ui::{axis_slice_dimensions, map_view_row_col_to_voxel, ViewTransform};
use crate::LoadedVolume;
use anyhow::{ensure, Context, Result};
use ritk_annotation::{LabelId, Visibility};
use std::{collections::HashMap, path::Path};

/// Asset selection by position in this admitted workspace, not by frame ID
/// (different acquisitions may share a physical frame).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RegisteredImage {
    Primary,
    Secondary(usize),
}

/// Independent visual state of one reference-grid pane. Changing this state
/// never changes the workspace graph, volume geometry or labels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RegisteredViewport {
    pub base: RegisteredImage,
    pub overlay: Option<RegisteredImage>,
    pub opacity: f32,
    pub labels_visible: bool,
    pub label_opacity: f32,
}

impl Default for RegisteredViewport {
    fn default() -> Self {
        Self {
            base: RegisteredImage::Primary,
            overlay: None,
            opacity: 0.5,
            labels_visible: true,
            label_opacity: 0.5,
        }
    }
}

struct PreparedImage {
    affine: AffineTransform,
    pull: PreparedReferenceToFrame,
    presentation: GrayscalePresentation,
    window: WindowLevel,
}

/// Shared subject restoration and three independent MPR viewports for native
/// viewer hosts. Asset admission and renderer preparation are transactional.
/// The source buffers remain owned by the admitted workspace.
pub struct RegisteredViewer {
    workspace: OpenedWorkspace,
    images: Vec<PreparedImage>,
    viewports: [RegisteredViewport; 3],
    palette: HashMap<LabelId, [u8; 4]>,
}

impl RegisteredViewer {
    pub fn open(path: &Path) -> Result<Self> {
        Self::from_workspace(open_registered_workspace(path)?)
    }

    pub fn from_workspace(workspace: OpenedWorkspace) -> Result<Self> {
        let graph = workspace
            .snapshot()
            .registered_workspace
            .as_ref()
            .context("missing registered workspace")?;
        let images = std::iter::once(workspace.primary())
            .chain(workspace.secondary())
            .zip(std::iter::once(&graph.primary).chain(&graph.secondary))
            .map(|(volume, reference)| {
                let protocol = crate::dicom::select_hanging_protocol(
                    volume.modality.as_deref(),
                    volume.series_description.as_deref(),
                    volume.shape,
                );
                let axis = protocol.preferred_axis.min(2);
                Ok(PreparedImage {
                    affine: validate_volume(volume)?,
                    pull: graph.prepare_reference_to_frame(&reference.frame)?,
                    presentation: GrayscalePresentation::for_volume(volume)?,
                    window: opening_window(volume, axis, volume.shape[axis] / 2, protocol)
                        .window_level(),
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let palette = workspace
            .labels()
            .table
            .entries()
            .iter()
            .filter(|entry| entry.id != LabelId::BACKGROUND && entry.visible == Visibility::Visible)
            .map(|entry| (entry.id, entry.color.0))
            .collect();
        Ok(Self {
            workspace,
            images,
            viewports: [RegisteredViewport::default(); 3],
            palette,
        })
    }

    /// Replace this subject only after all new assets have been admitted.
    pub fn restore(&mut self, path: &Path) -> Result<()> {
        let next = Self::open(path)?;
        *self = next;
        Ok(())
    }

    pub fn workspace(&self) -> &OpenedWorkspace {
        &self.workspace
    }

    pub fn image_count(&self) -> usize {
        self.images.len()
    }

    pub fn image_name(&self, index: usize) -> Option<String> {
        let graph = self.workspace.snapshot().registered_workspace.as_ref()?;
        let reference = if index == 0 {
            &graph.primary
        } else {
            graph.secondary.get(index - 1)?
        };
        let volume = self.volume(index)?;
        let name = volume
            .series_description
            .as_deref()
            .or(volume.modality.as_deref())
            .or_else(|| reference.revisions.first()?.path.file_name()?.to_str())
            .unwrap_or(reference.frame.as_str());
        Some(format!("{}: {name}", index + 1))
    }

    fn volume(&self, index: usize) -> Option<&LoadedVolume> {
        if index == 0 {
            Some(self.workspace.primary())
        } else {
            self.workspace.secondary().get(index - 1)
        }
    }

    fn image_index(&self, image: RegisteredImage) -> Result<usize> {
        let index = match image {
            RegisteredImage::Primary => 0,
            RegisteredImage::Secondary(index) => index.checked_add(1).context("invalid image")?,
        };
        ensure!(index < self.image_count(), "unknown registered image");
        Ok(index)
    }

    pub fn viewport(&self, pane: usize) -> Option<&RegisteredViewport> {
        self.viewports.get(pane)
    }

    pub fn set_viewport(&mut self, pane: usize, viewport: RegisteredViewport) -> Result<()> {
        self.image_index(viewport.base)?;
        if let Some(overlay) = viewport.overlay {
            self.image_index(overlay)?;
        }
        ensure!(
            (0.0..=1.0).contains(&viewport.opacity)
                && (0.0..=1.0).contains(&viewport.label_opacity),
            "opacity must be finite and within [0, 1]"
        );
        *self
            .viewports
            .get_mut(pane)
            .context("unknown registered pane")? = viewport;
        Ok(())
    }

    /// Render in acquisition order; hosts apply their normal reading orientation
    /// and physical display spacing exactly once. Nearest-neighbour intensity
    /// sampling intentionally matches the existing fusion path, with out-of-FOV
    /// and stored padding samples absent rather than clamped to the scan edge.
    pub fn render(
        &self,
        pane: usize,
        axis: usize,
        slice: usize,
        primary_window: WindowLevel,
        primary_colormap: NamedColorMap,
    ) -> Result<RgbaImage> {
        let mut rgba = Vec::new();
        let size = self.render_rgba_into(
            [pane, axis, slice],
            primary_window,
            primary_colormap,
            ViewTransform::default(),
            &mut rgba,
        )?;
        Ok(RgbaImage::new(size, rgba))
    }

    // Sample in display order into caller-owned staging storage. The same
    // source-coordinate, palette and blending kernel serves both hosts.
    fn render_rgba_into(
        &self,
        [pane, axis, slice]: [usize; 3],
        primary_window: WindowLevel,
        primary_colormap: NamedColorMap,
        transform: ViewTransform,
        rgba: &mut Vec<u8>,
    ) -> Result<[usize; 2]> {
        let view = self.viewport(pane).context("unknown registered pane")?;
        let shape = self.workspace.primary().shape;
        let (width, height) = axis_slice_dimensions(shape, axis).context("invalid slice axis")?;
        ensure!(slice < shape[axis], "slice outside reference grid");
        let count = width.checked_mul(height).context("slice size overflow")?;
        ensure!(
            count <= metis_platform::framebuffer::MAX_PIXELS,
            "slice too large"
        );
        ensure!(
            primary_window.center.is_finite()
                && primary_window.width.is_finite()
                && primary_window.width > 0.0,
            "invalid display window"
        );
        let base = self.image_index(view.base)?;
        let overlay = view
            .overlay
            .map(|image| self.image_index(image))
            .transpose()?;
        // Primary samples and canonical labels are already indexed on the reference
        // lattice. Only a visible secondary acquisition needs patient coordinates.
        let overlay = overlay.filter(|_| view.opacity > 0.0);
        let needs_reference = base != 0 || overlay.is_some_and(|index| index != 0);
        let bytes = count.checked_mul(4).context("RGBA size overflow")?;
        rgba.clear();
        rgba.try_reserve_exact(bytes)?;
        let source_size = [width, height];
        let [out_width, out_height] = transform.output_size(source_size);
        let identity = transform.is_identity();
        for row in 0..out_height {
            for col in 0..out_width {
                // The existing edge-coordinate transform maps pixel centres
                // exactly (integer dimensions and half-integer centres).
                let [source_col, source_row] = if identity {
                    [col, row]
                } else {
                    let [x, y] = transform.output_to_source_coordinates(
                        [col as f64 + 0.5, row as f64 + 0.5],
                        source_size,
                    );
                    [x as usize, y as usize]
                };
                let voxel = map_view_row_col_to_voxel(axis, slice, source_row, source_col);
                let reference = if needs_reference {
                    self.images[0]
                        .affine
                        .voxel_to_patient(voxel.map(|v| v as f64))
                } else {
                    [0.0; 3] // Unused by primary-image sampling.
                };
                let mut pixel = self
                    .pixel(base, voxel, reference, primary_window, primary_colormap)?
                    .unwrap_or([0, 0, 0, 255]);
                if let Some(index) = overlay
                    && let Some(mut color) =
                        self.pixel(index, voxel, reference, primary_window, primary_colormap)?
                {
                    color[3] = (view.opacity * 255.0).round() as u8;
                    crate::presentation::compose_label_pixel(&mut pixel, color);
                }
                if view.labels_visible && view.label_opacity > 0.0 {
                    let id = self.workspace.labels().label_at(voxel);
                    if let Some(&color) = self.palette.get(&id) {
                        let mut color = color;
                        color[3] = (f32::from(color[3]) * view.label_opacity).round() as u8;
                        crate::presentation::compose_label_pixel(&mut pixel, color);
                    }
                }
                rgba.extend_from_slice(&pixel);
            }
        }
        Ok([out_width, out_height])
    }

    /// The actual window used by the selected base image, for host readouts.
    pub fn display_window(&self, pane: usize, primary: WindowLevel) -> Result<WindowLevel> {
        let view = self.viewport(pane).context("unknown registered pane")?;
        let index = self.image_index(view.base)?;
        Ok(if index == 0 {
            primary
        } else {
            self.images[index].window
        })
    }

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
            &mut super::FrameRenderScratch::default(),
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
        scratch: &mut super::FrameRenderScratch,
    ) -> Result<(
        crate::presentation::PresentationFrame,
        crate::ui::ViewTransform,
    )> {
        use crate::presentation::PresentationFrame;
        let [pane, axis, slice] = selection;
        let image = self.render(pane, axis, slice, primary_window, primary_colormap)?;
        let mut frame = PresentationFrame::from_rgba_image(image)?;
        let (transform, spacing) = self.frame_orientation(axis, user_transform)?;
        frame.apply_view_transform(transform, spacing, scratch)?;
        Ok((frame, transform))
    }

    /// Render directly into the staging allocation and publish only after the
    /// entire frame succeeds, preserving the previous frame on failure.
    pub(crate) fn render_frame_into(
        &self,
        selection: [usize; 3],
        primary_window: WindowLevel,
        primary_colormap: NamedColorMap,
        user_transform: ViewTransform,
        frame: &mut crate::presentation::PresentationFrame,
        scratch: &mut super::FrameRenderScratch,
    ) -> Result<ViewTransform> {
        let (transform, spacing) = self.frame_orientation(selection[1], user_transform)?;
        let [width, height] = self.render_rgba_into(
            selection,
            primary_window,
            primary_colormap,
            transform,
            &mut scratch.rgba,
        )?;
        frame.replace_rgba_storage(
            width.try_into()?,
            height.try_into()?,
            spacing,
            &mut scratch.rgba,
        )?;
        Ok(transform)
    }

    fn frame_orientation(
        &self,
        axis: usize,
        user_transform: ViewTransform,
    ) -> Result<(ViewTransform, crate::presentation::PresentationSpacing)> {
        use crate::presentation::PresentationSpacing;
        use crate::ui::RotationSteps;
        ensure!(axis < 3, "unknown registered slice axis");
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

    fn pixel(
        &self,
        index: usize,
        primary_voxel: [usize; 3],
        reference: [f64; 3],
        primary_window: WindowLevel,
        primary_colormap: NamedColorMap,
    ) -> Result<Option<[u8; 4]>> {
        let volume = self.volume(index).context("unknown registered image")?;
        let image = &self.images[index];
        let (voxel, value) = if index == 0 {
            let [z, y, x] = primary_voxel;
            (primary_voxel, volume.pixel_at(z, y, x))
        } else {
            let coordinate = image
                .affine
                .patient_to_voxel(image.pull.map_point(reference)?);
            ensure!(
                coordinate.iter().all(|value| value.is_finite()),
                "non-finite registered voxel"
            );
            let value = match sample_volume(volume, coordinate, ResliceInterpolation::Nearest) {
                Ok(value) => value,
                Err(ResliceError::OutOfVolume { .. }) => return Ok(None),
                Err(error) => return Err(error.into()),
            };
            (coordinate.map(|v| v.round() as usize), value)
        };
        if !value.is_finite() || volume.is_padding_at(voxel) {
            return Ok(None);
        }
        let (window, colormap) = if index == 0 {
            (primary_window, primary_colormap)
        } else {
            (image.window, NamedColorMap::Grayscale)
        };
        Ok(Some(map_scalar_value(
            value,
            image.presentation,
            window,
            colormap,
        )))
    }
}

#[cfg(test)]
#[path = "tests_registered_slice.rs"]
mod tests;

#[cfg(test)]
#[path = "tests_registered_orientation_scratch.rs"]
mod tests_orientation_scratch;
