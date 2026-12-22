//! Host-neutral registered viewport composition on the primary voxel lattice.
//!
//! The selected image changes the sampled values, never the reference geometry.
//! Secondary samples are pulled through the verified directed frame graph.
//! Canonical labels remain integers in the primary grid and are never resampled
//! through a floating-point image or cloned into editable per-pane maps.

use super::fusion::DisplayValueTransform;
use super::grayscale::{map_display_value, opening_window};
use super::reslice::sampling::validate_volume;
use super::{map_scalar_value, GrayscalePresentation, NamedColorMap};
use super::{RgbaImage, WindowLevel};
use crate::geometry::affine::AffineTransform;
use crate::session::workspace::{
    open_registered_workspace, OpenedWorkspace, PreparedReferenceToFrame,
};
use crate::ui::{axis_slice_dimensions, map_view_row_col_to_voxel};
use crate::LoadedVolume;
use anyhow::{ensure, Context, Result};
use ritk_annotation::{LabelId, Visibility};
use std::{collections::HashMap, path::Path};

mod quantitative;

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
    suv: Option<DisplayValueTransform>,
}

// Only source-qualified PT data can enter the SUV display path. The
// reference (primary) image keeps its existing modality-window contract.
fn secondary_suv(volume: &LoadedVolume) -> Option<DisplayValueTransform> {
    if !volume
        .modality
        .as_deref()
        .is_some_and(|m| m.eq_ignore_ascii_case("PT"))
    {
        return None;
    }
    let transform = DisplayValueTransform::for_volume(volume);
    transform.is_suv().then_some(transform)
}

fn suv_window() -> WindowLevel {
    let preset = crate::ui::window_presets::WindowPreset::pt_presets()[0];
    WindowLevel::new(preset.center, preset.width)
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
            .enumerate()
            .map(|(index, (volume, reference))| {
                let protocol = crate::dicom::select_hanging_protocol(
                    volume.modality.as_deref(),
                    volume.series_description.as_deref(),
                    volume.shape,
                );
                let axis = protocol.preferred_axis.min(2);
                let suv = (index != 0).then(|| secondary_suv(volume)).flatten();
                let window = if suv.is_some() {
                    suv_window()
                } else {
                    opening_window(volume, axis, volume.shape[axis] / 2, protocol).window_level()
                };
                Ok(PreparedImage {
                    affine: validate_volume(volume)?,
                    pull: graph.prepare_reference_to_frame(&reference.frame)?,
                    presentation: GrayscalePresentation::for_volume(volume)?,
                    window,
                    suv,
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
        let unit = if self.image_uses_suv(index) {
            " SUVbw"
        } else {
            ""
        };
        Some(format!("{}{unit}: {name}", index + 1))
    }

    pub(crate) fn image_uses_suv(&self, index: usize) -> bool {
        self.images
            .get(index)
            .is_some_and(|image| image.suv.is_some())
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
            &mut rgba,
        )?;
        Ok(RgbaImage::new(size, rgba))
    }

    fn render_rgba_into(
        &self,
        [pane, axis, slice]: [usize; 3],
        primary_window: WindowLevel,
        primary_colormap: NamedColorMap,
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
        rgba.clear();
        rgba.try_reserve_exact(count.checked_mul(4).context("RGBA size overflow")?)?;
        for row in 0..height {
            for col in 0..width {
                let voxel = map_view_row_col_to_voxel(axis, slice, row, col);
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
                    // Background is excluded when constructing the palette.
                    if id != LabelId::BACKGROUND
                        && let Some(&color) = self.palette.get(&id)
                    {
                        let mut color = color;
                        color[3] = (f32::from(color[3]) * view.label_opacity).round() as u8;
                        crate::presentation::compose_label_pixel(&mut pixel, color);
                    }
                }
                rgba.extend_from_slice(&pixel);
            }
        }
        Ok([width, height])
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
        scratch: &mut super::FrameRenderScratch,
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

    // Keep the primary-only hot path independent of fallible registration and
    // PET calibration. A nearest-index change must not inflate its code path.
    #[inline]
    fn pixel(
        &self,
        index: usize,
        primary_voxel: [usize; 3],
        reference: [f64; 3],
        primary_window: WindowLevel,
        primary_colormap: NamedColorMap,
    ) -> Result<Option<[u8; 4]>> {
        if index == 0 {
            return Ok(self.primary_pixel(primary_voxel, primary_window, primary_colormap));
        }
        self.secondary_pixel(index, reference)
    }

    #[inline]
    fn primary_pixel(
        &self,
        voxel: [usize; 3],
        window: WindowLevel,
        colormap: NamedColorMap,
    ) -> Option<[u8; 4]> {
        let volume = self.workspace.primary();
        let [z, y, x] = voxel;
        let value = volume.pixel_at(z, y, x);
        if !value.is_finite() || volume.is_padding_at(voxel) {
            return None;
        }
        Some(map_scalar_value(
            value,
            self.images[0].presentation,
            window,
            colormap,
        ))
    }

    #[inline(never)]
    fn secondary_pixel(&self, index: usize, reference: [f64; 3]) -> Result<Option<[u8; 4]>> {
        let volume = self.volume(index).context("unknown registered image")?;
        let image = &self.images[index];
        let Some(voxel @ [z, y, x]) = image.nearest_source_voxel(volume, reference)? else {
            return Ok(None);
        };
        let value = volume.pixel_at(z, y, x);
        if !value.is_finite() || volume.is_padding_at(voxel) {
            return Ok(None);
        }
        if let Some(suv) = image.suv {
            return Ok(
                quantitative::finite_suv(suv, volume, voxel, value).map(|v| {
                    map_display_value(v, image.presentation, image.window, NamedColorMap::Hot)
                }),
            );
        }
        Ok(Some(map_scalar_value(
            value,
            image.presentation,
            image.window,
            NamedColorMap::Grayscale,
        )))
    }
}

#[cfg(test)]
#[path = "tests_registered_slice.rs"]
mod tests;

#[cfg(test)]
#[path = "tests_registered_orientation_scratch.rs"]
mod tests_orientation_scratch;
