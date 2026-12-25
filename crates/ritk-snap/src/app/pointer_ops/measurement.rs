//! Completed measurements and slice geometry.

use super::super::state::MeasurementSpacingState;
use super::SnapApp;
use crate::tools::interaction::ImageMeasurementScale;
use crate::tools::interaction::{
    Annotation, AnnotationLocation, ImagePoint, MeasurementError, PolygonKind, ToolState,
};
use metis_ui_lang::PathCapture;

impl SnapApp {
    pub(in crate::app) fn finish_pending_polygon(&mut self) -> bool {
        let ToolState::Polygon { points, kind } = &self.tool_state else {
            return false;
        };
        if self
            .pointer
            .pending_measurement_location
            .is_some_and(|location| location != self.annotation_location())
        {
            self.tool_state = ToolState::Idle;
            self.pointer.pending_measurement_location = None;
            return true;
        }
        let minimum = match kind {
            PolygonKind::Closed => 3,
            PolygonKind::Open => 2,
        };
        if points.as_slice().len() < minimum {
            self.status_message = format!("Polygon needs at least {minimum} points");
            return true;
        }
        if let ToolState::Polygon { points, kind } =
            std::mem::replace(&mut self.tool_state, ToolState::Idle)
        {
            self.finalise_polygon(points, kind);
        }
        self.pointer.pending_measurement_location = None;
        true
    }

    pub(super) fn finalise_polygon(&mut self, capture: PathCapture<ImagePoint>, kind: PolygonKind) {
        let spacing = match self
            .slice_plane_spacing()
            .and_then(Annotation::validate_spacing)
        {
            Ok(spacing) => spacing,
            Err(error) => {
                self.status_message = format!("Measurement rejected: {error}");
                return;
            }
        };
        let points: Vec<[f32; 2]> = capture
            .into_vec()
            .into_iter()
            .map(|point| [point.y(), point.x()])
            .collect();
        match kind {
            PolygonKind::Closed => {
                let area_mm2 = Annotation::compute_polygon_area(&points, spacing);
                let perimeter_mm = Annotation::compute_polygon_perimeter(&points, spacing);
                if !area_mm2.is_finite() || !perimeter_mm.is_finite() {
                    self.status_message = "Polygon measurement exceeds the supported range".into();
                    return;
                }
                self.push_annotation(Annotation::ClosedPolygon {
                    location: None,
                    points,
                    area_mm2,
                    perimeter_mm,
                });
            }
            PolygonKind::Open => {
                let polyline_mm = Annotation::compute_polyline_length(&points, spacing);
                if !polyline_mm.is_finite() {
                    self.status_message = "Polygon measurement exceeds the supported range".into();
                    return;
                }
                self.push_annotation(Annotation::OpenPolygon {
                    location: None,
                    points,
                    length_mm: polyline_mm,
                });
                self.status_message = format!("Open polygon: {polyline_mm:.2} mm");
            }
        }
    }

    pub(super) fn push_annotation(&mut self, annotation: Annotation) {
        self.annotations
            .push(annotation.with_location(self.annotation_location()));
    }

    pub(in crate::app) fn annotation_location(&self) -> AnnotationLocation {
        AnnotationLocation {
            plane: self.axis,
            slice: self.displayed_plane(self.axis),
        }
    }

    /// A navigation or sort can displace a gesture even if the slot is
    /// unchanged. Unrelated axes and adjustments on the same image keep it.
    pub(in crate::app) fn discard_displaced_measurements(&mut self, axis: usize) {
        let slice = self.displayed_plane(axis);
        let displaced =
            |location: AnnotationLocation| location.plane == axis && location.slice != slice;
        let pointer = &self.pointer;
        if pointer
            .pending_annotation_move
            .as_ref()
            .is_some_and(|edit| displaced(edit.source_location))
            || pointer.measurement_press.is_some_and(displaced)
        {
            self.on_drag_end(None);
        }
        if self
            .pointer
            .pending_measurement_location
            .is_some_and(displaced)
        {
            self.pointer.pending_measurement_location = None;
            self.pointer.suspended_measurement = None;
            if self.tool_state.is_pending_measurement() {
                self.tool_state = ToolState::Idle;
            }
        }
    }

    /// Record the physical length between two points on the current image.
    pub(super) fn record_length(&mut self, start: ImagePoint, end: ImagePoint) {
        let p1 = [start.y(), start.x()];
        let p2 = [end.y(), end.x()];
        let measured = self
            .slice_plane_spacing()
            .and_then(|spacing| Annotation::compute_length_checked(p1, p2, spacing));
        match measured {
            Ok(length_mm) => {
                self.push_annotation(Annotation::Length {
                    plane: self.axis,
                    location: None,
                    p1,
                    p2,
                    length_mm,
                });
                let length_mm =
                    ImageMeasurementScale::new(self.length_scale(Some(self.annotation_location())))
                        .length(length_mm);
                self.status_message = format!("Length: {length_mm:.2} mm");
            }
            Err(error) => {
                self.status_message = format!("Measurement rejected: {error}");
            }
        }
    }

    /// Record a one-drag deviation from the nearer image axis.
    pub(super) fn finalise_deviation(&mut self, start: ImagePoint, end: ImagePoint) {
        let spacing = match self
            .slice_plane_spacing()
            .and_then(Annotation::validate_spacing)
        {
            Ok(spacing) => spacing,
            Err(error) => {
                self.status_message = format!("Measurement rejected: {error}");
                return;
            }
        };
        let start = [start.y(), start.x()];
        let end = [end.y(), end.x()];
        let (reference, distance_mm, angle_deg) =
            match Annotation::compute_deviation_with_angle(start, end, spacing) {
                Ok(measured) => measured,
                Err(error) => {
                    self.status_message = format!("Measurement rejected: {error}");
                    return;
                }
            };
        self.push_annotation(Annotation::Deviation {
            location: None,
            start,
            end,
            reference,
            distance_mm,
            angle_deg,
        });
        self.status_message = format!("Deviation: {distance_mm:.2} mm at {angle_deg:.1} deg");
    }

    /// Shared ROI setup: validates plane spacing, extracts the current slice,
    /// and returns `(p1, p2, slice, pixels, width, height, spacing_f32)`.
    fn prepare_roi_slice(
        &mut self,
        start: ImagePoint,
        end: ImagePoint,
    ) -> Option<([f32; 2], [f32; 2], usize, Vec<f32>, usize, usize, [f32; 2])> {
        let spacing = match self.slice_plane_spacing() {
            Ok(spacing) => spacing,
            Err(error) => {
                self.status_message = format!("Measurement rejected: {error}");
                return None;
            }
        };
        let spacing_f32 = match Annotation::validate_spacing(spacing) {
            Ok(spacing) => spacing,
            Err(error) => {
                self.status_message = format!("Measurement rejected: {error}");
                return None;
            }
        };
        let vol = self.loaded.as_ref()?;
        let p1 = [start.y(), start.x()];
        let p2 = [end.y(), end.x()];
        let slice = self.displayed_plane(self.axis);
        let (pixels, width, height) = vol.extract_slice(self.axis, slice);
        Some((p1, p2, slice, pixels, width, height, spacing_f32))
    }

    fn roi_stats_finite(
        &mut self,
        mean: f32,
        std_dev: f32,
        min: f32,
        max: f32,
        area_mm2: f32,
        kind: &'static str,
    ) -> bool {
        if mean.is_finite()
            && std_dev.is_finite()
            && min.is_finite()
            && max.is_finite()
            && area_mm2.is_finite()
        {
            true
        } else {
            self.status_message = format!(
                "Measurement rejected: {}",
                MeasurementError::NonFiniteResult { kind }
            );
            false
        }
    }

    /// Compute ROI rect statistics for the pixel region between `start` and
    /// `end` (screen-space corners) on the current primary-axis slice.
    pub(super) fn finalise_roi_rect(&mut self, start: ImagePoint, end: ImagePoint) {
        let Some((p1, p2, slice, pixels, width, height, spacing_f32)) =
            self.prepare_roi_slice(start, end)
        else {
            return;
        };
        let Some(vol) = &self.loaded else { return };
        let stats = Annotation::compute_roi_rect_population(
            p1,
            p2,
            &pixels,
            width,
            height,
            spacing_f32,
            |index| vol.is_slice_sample_padding(self.axis, slice, width, index),
        );
        if !self.roi_stats_finite(
            stats.mean,
            stats.standard_deviation,
            stats.min,
            stats.max,
            stats.area_mm2,
            "rectangle ROI",
        ) {
            return;
        }
        let (mean, std_dev, min, max, area_mm2, excluded) = (
            stats.mean,
            stats.standard_deviation,
            stats.min,
            stats.max,
            stats.area_mm2,
            stats.excluded,
        );
        self.push_annotation(Annotation::RoiRect {
            location: None,
            top_left: [p1[0].min(p2[0]), p1[1].min(p2[1])],
            bottom_right: [p1[0].max(p2[0]), p1[1].max(p2[1])],
            mean,
            std_dev,
            min,
            max,
            area_mm2,
            excluded,
        });
        self.status_message = format!(
            "ROI: \u{03bc}={mean:.1} \u{03c3}={std_dev:.1} [{min:.0}, {max:.0}] {area_mm2:.1} mm\u{b2}{excl}",
            excl = exclusion_suffix(excluded)
        );
    }

    pub(super) fn finalise_roi_ellipse(&mut self, start: ImagePoint, end: ImagePoint) {
        let Some((p1, p2, slice, pixels, width, height, spacing_f32)) =
            self.prepare_roi_slice(start, end)
        else {
            return;
        };
        let Some(vol) = &self.loaded else { return };
        let (center, radii, stats) = Annotation::compute_roi_ellipse_population(
            p1,
            p2,
            &pixels,
            width,
            height,
            spacing_f32,
            |index| vol.is_slice_sample_padding(self.axis, slice, width, index),
        );
        if !self.roi_stats_finite(
            stats.mean,
            stats.standard_deviation,
            stats.min,
            stats.max,
            stats.area_mm2,
            "ellipse ROI",
        ) {
            return;
        }
        self.push_annotation(Annotation::RoiEllipse {
            location: None,
            center,
            radii,
            mean: stats.mean,
            std_dev: stats.standard_deviation,
            min: stats.min,
            max: stats.max,
            area_mm2: stats.area_mm2,
            excluded: stats.excluded,
        });
        self.status_message = format!(
            "Ellipse ROI: \u{03bc}={:.1} \u{03c3}={:.1} [{:.0}, {:.0}] {:.1} mm\u{b2}{}",
            stats.mean,
            stats.standard_deviation,
            stats.min,
            stats.max,
            stats.area_mm2,
            exclusion_suffix(stats.excluded)
        );
    }

    /// Per-axis 2-D pixel spacing `[row_spacing, col_spacing]` in mm/pixel.
    ///
    /// | axis | row spacing | col spacing |
    /// |------|-------------|-------------|
    /// | 0 axial   | dy | dx |
    /// | 1 coronal | dz | dx |
    /// | 2 sagittal| dz | dy |
    pub(crate) fn slice_plane_spacing(&self) -> Result<[f64; 2], MeasurementError> {
        let Some(vol) = &self.loaded else {
            return Err(MeasurementError::MissingVolume);
        };
        let (in_plane_spacing, slice_spacing) = match self.measurement_pixel_spacing {
            MeasurementSpacingState::Qualified { in_plane, slice } => (Some(in_plane), slice),
            MeasurementSpacingState::Unavailable => (None, None),
            MeasurementSpacingState::Uninitialized => vol
                .measurement_spacing()
                .map_or((None, None), |(in_plane, slice)| (Some(in_plane), slice)),
        };
        let in_plane = in_plane_spacing.ok_or(MeasurementError::MissingPhysicalSpacing)?;
        let row = match self.axis {
            0 => in_plane.row,
            _ => slice_spacing.ok_or(MeasurementError::MissingPhysicalSpacing)?,
        };
        let column = match self.axis {
            0 | 1 => in_plane.column,
            _ => in_plane.row,
        };
        // Annotation kernels still take millimetres. The row/column choice above
        // is named, so this pair cannot be assembled by swapping a `[f64; 2]`.
        let spacing = [
            crate::geometry::length_mm(row),
            crate::geometry::length_mm(column),
        ];
        Annotation::validate_spacing(spacing)?;
        Ok(spacing)
    }
}

fn exclusion_suffix(excluded: usize) -> String {
    if excluded == 0 {
        String::new()
    } else {
        format!(" excluded {excluded}")
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_sorted_browse_index_reads_the_displayed_physical_plane() {
        let _trace = crate::tests::trace();
        let mut app = tracing::info_span!("arrange").in_scope(|| {
            let mut app = super::SnapApp::default();
            app.load_volume(crate::app::tests::test_volume([3; 3]), String::new());
            app.install_image_order(vec![2, 0, 1]);
            app
        });
        for axis in 0..3 {
            for (slot, expected) in [2, 0, 1].into_iter().enumerate() {
                let plane = tracing::info_span!("act").in_scope(|| {
                    app.set_slice_for_axis(axis, slot);
                    app.displayed_plane(axis)
                });
                let _assert = tracing::info_span!("assert").entered();
                assert_eq!(plane, if axis == 0 { expected } else { slot });
                app.set_slice_for_axis(axis, (slot + 1) % 3);
                app.set_displayed_plane(axis, plane);
                assert_eq!(app.axis_slice_info(axis).0, slot);
            }
        }
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod padding;
