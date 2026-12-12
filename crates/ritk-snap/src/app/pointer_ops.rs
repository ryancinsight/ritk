mod cobb;
mod drag;
mod measurement;
mod pencil;

use super::state::SnapApp;
use crate::render::NamedColorMap;
#[cfg(all(not(target_arch = "wasm32"), feature = "eframe-shell"))]
use crate::tools::atlas_overlay::register_secondary_to_primary;
use crate::tools::interaction::{Annotation, ImagePoint, PolygonKind, RoiKind, ToolState};
use crate::tools::kind::ToolKind;
use crate::ui::{axis_for_plane_in_volume, AnatomicalPlane};
use crate::ui::{image_point_to_voxel, intensity_at_voxel};
use metis_ui_lang::{PathCapture, PathPush};

// ── Pointer / interaction event handlers ───────────────────────────────────

impl SnapApp {
    pub(crate) fn begin_display_drag(&mut self, tool: ToolKind, point: [f64; 2], units: [f64; 2]) {
        use eunomia::FloatElement;
        let Ok(capture) = metis_core::input::PointerDrag::try_new(point, units) else {
            return;
        };
        let origin = [point[0] * units[0], point[1] * units[1]];
        if origin.iter().any(|value| value.abs() > f64::from(f32::MAX)) {
            return;
        }
        let [x, y] = origin.map(f32::from_f64);
        self.on_drag_start(tool, Some(ImagePoint::new(x, y)));
        self.pointer.display_drag = Some(capture);
    }

    /// Begin the gesture `tool` performs from `pos`.
    ///
    /// A gesture started while a multi-click measurement is pending suspends
    /// that measurement, so a reader can adjust the display between anchors.
    pub(crate) fn on_drag_start(&mut self, tool: ToolKind, pos: Option<ImagePoint>) {
        let Some(pos) = pos else { return };
        let gesture = match tool {
            ToolKind::Pan => ToolState::Panning {
                start: pos,
                viewport_origin: self.pan_offset,
            },
            ToolKind::Zoom => ToolState::Zooming {
                start: pos,
                original_zoom: self.zoom,
            },
            ToolKind::WindowLevel => {
                let (center, width) = self.viewer_state.display_components();
                ToolState::WindowLevelDrag {
                    start: pos,
                    original_center: f64::from(center),
                    original_width: f64::from(width),
                }
            }
            ToolKind::RoiRect => ToolState::RoiDrag {
                start: pos,
                current: pos,
                kind: RoiKind::Rect,
            },
            ToolKind::RoiEllipse => ToolState::RoiDrag {
                start: pos,
                current: pos,
                kind: RoiKind::Ellipse,
            },
            ToolKind::MeasureLength => ToolState::LengthDrag {
                start: pos,
                current: pos,
            },
            ToolKind::MeasureDeviation => ToolState::DeviationDrag {
                start: pos,
                current: pos,
            },
            ToolKind::Arrow => ToolState::ArrowDrag {
                start: pos,
                current: pos,
            },
            ToolKind::Pencil => self.pencil_start(pos),
            ToolKind::MeasureCobb => ToolState::CobbDrag {
                first: match self.tool_state {
                    ToolState::CobbPending { segment }
                        if self.cobb_location() == Some(self.annotation_location()) =>
                    {
                        Some(segment)
                    }
                    _ => None,
                },
                start: pos,
                current: pos,
            },
            _ => return,
        };
        if self.tool_state.is_pending_measurement() {
            self.pointer.suspended_measurement = Some(self.tool_state.clone());
        }
        self.pointer.drag_measurement_location = matches!(
            gesture,
            ToolState::LengthDrag { .. }
                | ToolState::DeviationDrag { .. }
                | ToolState::ArrowDrag { .. }
                | ToolState::PencilDrag { .. }
                | ToolState::CobbDrag { .. }
                | ToolState::RoiDrag { .. }
        )
        .then(|| self.annotation_location());
        self.tool_state = gesture;
    }

    pub(crate) fn on_drag_end(&mut self, pos: Option<ImagePoint>) {
        if pos.is_none() {
            self.pointer.pending_annotation_move = None;
            if self.cobb_location().is_some() {
                self.pointer.suspended_measurement = None;
                self.pointer.pending_measurement_location = None;
                self.tool_state = ToolState::Idle;
            }
        }
        let recorded = self.pointer.drag_measurement_location.take();
        if pos.is_some() && recorded.is_none_or(|location| location == self.annotation_location()) {
            // Only a measurement consumes a mapped image point on release.
            // Display gestures have already consumed the host coordinates.
            if matches!(
                self.tool_state,
                ToolState::RoiDrag { .. }
                    | ToolState::LengthDrag { .. }
                    | ToolState::DeviationDrag { .. }
                    | ToolState::ArrowDrag { .. }
                    | ToolState::PencilDrag { .. }
                    | ToolState::CobbDrag { .. }
            ) {
                self.on_drag(pos);
            }
            match self.tool_state.clone() {
                ToolState::RoiDrag {
                    start,
                    current,
                    kind: RoiKind::Rect,
                } => {
                    self.finalise_roi_rect(start, current);
                }
                ToolState::RoiDrag {
                    start,
                    current,
                    kind: RoiKind::Ellipse,
                } => {
                    self.finalise_roi_ellipse(start, current);
                }
                ToolState::LengthDrag { start, current } if start != current => {
                    self.record_length(start, current);
                }
                ToolState::DeviationDrag { start, current } if start != current => {
                    self.finalise_deviation(start, current);
                }
                ToolState::ArrowDrag { start, current } if start != current => {
                    self.push_annotation(Annotation::Arrow {
                        location: recorded,
                        tail: [start.y(), start.x()],
                        head: [current.y(), current.x()],
                    });
                }
                ToolState::PencilDrag { .. } => self.finish_pencil(recorded),
                ToolState::CobbDrag {
                    first,
                    start,
                    current,
                } if start != current => self.finish_cobb(first, [start, current], recorded),
                _ => {}
            }
        }
        self.finish_gesture();
    }

    /// Release the gesture owner and return to any suspended measurement.
    ///
    /// State that no drag owns, such as a waiting measurement anchor, stays.
    fn finish_gesture(&mut self) {
        self.pointer.owner = None;
        self.pointer.display_drag = None;
        if self.tool_state.is_drag_gesture() {
            self.tool_state = self
                .pointer
                .suspended_measurement
                .take()
                .unwrap_or(ToolState::Idle);
        }
    }

    /// End a click without discarding a multi-click measurement anchor.
    ///
    /// A click is also the release of a press that may have initialized a
    /// transient drag state. Measurement tools use the release itself to
    /// advance their anchors, so they must be allowed to observe their prior
    /// state before the transient gesture is cleared.
    pub(crate) fn on_click_end(&mut self) {
        if self.tool_state.is_drag_gesture() {
            self.finish_gesture();
        } else {
            self.pointer.owner = None;
            self.pointer.display_drag = None;
            self.pointer.suspended_measurement = None;
        }
    }

    pub(crate) fn on_click(&mut self, pos: Option<ImagePoint>) {
        let Some(pos) = pos else { return };
        let location = self.annotation_location();
        if self.tool_state.is_pending_measurement()
            && self
                .pointer
                .pending_measurement_location
                .is_some_and(|anchor| anchor != location)
        {
            self.tool_state = ToolState::Idle;
        }
        match self.active_tool {
            ToolKind::MeasureLength => match self.tool_state.clone() {
                ToolState::MeasureLength1 { p1 } => {
                    self.record_length(p1, pos);
                    self.tool_state = ToolState::Idle;
                }
                _ => {
                    self.tool_state = ToolState::MeasureLength1 { p1: pos };
                }
            },
            ToolKind::MeasureAngle => match self.tool_state.clone() {
                ToolState::MeasureAngle2 { p1, p2 } => {
                    let a = [p1.y(), p1.x()];
                    let b = [p2.y(), p2.x()];
                    let c = [pos.y(), pos.x()];
                    let angle_deg = match self
                        .slice_plane_spacing()
                        .and_then(Annotation::validate_spacing)
                    {
                        Ok(spacing) => Annotation::compute_angle_with_spacing(a, b, c, spacing),
                        Err(error) => {
                            self.status_message = format!("Measurement rejected: {error}");
                            self.tool_state = ToolState::Idle;
                            return;
                        }
                    };
                    self.push_annotation(Annotation::Angle {
                        location: None,
                        p1: a,
                        p2: b,
                        p3: c,
                        angle_deg,
                    });
                    self.tool_state = ToolState::Idle;
                }
                ToolState::MeasureLength1 { p1 } => {
                    self.tool_state = ToolState::MeasureAngle2 { p1, p2: pos };
                }
                _ => {
                    self.tool_state = ToolState::MeasureLength1 { p1: pos };
                }
            },
            ToolKind::RoiClosedPolygon | ToolKind::RoiOpenPolygon => {
                if let ToolState::Polygon { points, kind } = &mut self.tool_state {
                    let samples = points.as_slice();
                    let closes = *kind == PolygonKind::Closed
                        && samples.len() >= 3
                        && samples.first().is_some_and(|point| {
                            let dx = f64::from(point.x()) - f64::from(pos.x());
                            let dy = f64::from(point.y()) - f64::from(pos.y());
                            dx.hypot(dy) <= 6.0
                        });
                    if closes {
                        self.finish_pending_polygon();
                    } else if matches!(points.push(pos), PathPush::Full) {
                        self.status_message = "Polygon sample limit reached".to_owned();
                    }
                } else {
                    self.tool_state = ToolState::Polygon {
                        points: PathCapture::new(pos),
                        kind: if self.active_tool == ToolKind::RoiOpenPolygon {
                            PolygonKind::Open
                        } else {
                            PolygonKind::Closed
                        },
                    };
                }
            }
            ToolKind::PointHu => {
                if let Some(vol) = &self.loaded {
                    let Some(voxel) =
                        image_point_to_voxel(vol.shape, self.axis, location.slice, pos)
                    else {
                        return;
                    };
                    let value = intensity_at_voxel(vol, voxel);
                    let stored = vol.exact_stored_value(voxel);
                    self.push_annotation(Annotation::HuPoint {
                        location: None,
                        pos: [pos.y(), pos.x()],
                        value,
                    });
                    let [depth, row, col] = voxel;
                    self.status_message = match stored {
                        Some(raw) => {
                            format!("Value at [{depth},{row},{col}]: {value}; stored: {raw}")
                        }
                        None => format!("Value at [{depth},{row},{col}]: {value:.0}"),
                    };
                }
            }
            ToolKind::LabelPaint | ToolKind::LabelErase => {}
            #[cfg(all(not(target_arch = "wasm32"), feature = "eframe-shell"))]
            ToolKind::AtlasOverlay => {
                match (&self.loaded, &self.loaded_secondary) {
                    (Some(primary), Some(secondary)) => {
                        // Coarse-grid budget keeps the click responsive; the
                        // same routine backs the atlas_overlay example.
                        match register_secondary_to_primary(primary, secondary, 8) {
                            Ok(outcome) => {
                                self.loaded_secondary = Some(outcome.resampled);
                                self.compare_fused_overlay = true;
                                self.status_message = format!(
                                    "Atlas overlay registered: MI {:.4} -> {:.4} ({} iterations). Compare slot replaced; reload the file to restore it.",
                                    outcome.mi_before,
                                    outcome.mi_after,
                                    outcome.iterations
                                );
                            }
                            Err(error) => {
                                self.status_message = format!("Atlas overlay failed: {error:#}");
                            }
                        }
                    }
                    _ => {
                        self.status_message =
                            "Atlas overlay needs a primary volume and a loaded compare volume."
                                .to_owned();
                    }
                }
                self.tool_state = ToolState::Idle;
            }
            _ => {}
        }
        self.pointer.pending_measurement_location =
            self.tool_state.is_pending_measurement().then_some(location);
    }

    pub(crate) fn apply_label_at_pointer(&mut self, axis: usize, pos: Option<ImagePoint>) {
        let Some(point) = pos else { return };
        let Some(volume) = &self.loaded else { return };
        let Some(voxel) =
            image_point_to_voxel(volume.shape, axis, self.axis_slice_info(axis).0, point)
        else {
            return;
        };
        let result = match self.active_tool {
            ToolKind::LabelPaint => self
                .label_editor
                .get_or_insert_with(|| crate::label::LabelEditor::new(volume.shape))
                .paint_sphere(voxel, self.label_brush_radius),
            ToolKind::LabelErase => {
                let Some(editor) = self.label_editor.as_mut() else {
                    // An unmaterialized label map is entirely background.
                    return;
                };
                editor.erase_sphere(voxel, self.label_brush_radius)
            }
            _ => return,
        };
        match result {
            Ok(changed) if changed > 0 => {
                self.status_message = format!(
                    "Label edit axis={} voxel=[{},{},{}] changed {} voxels",
                    axis, voxel[0], voxel[1], voxel[2], changed
                );
            }
            Ok(_) => {}
            Err(e) => {
                self.status_message = format!("Label edit failed: {e}");
            }
        }
    }

    pub(crate) fn update_linked_cursor_from_pointer(
        &mut self,
        axis: usize,
        pos: Option<ImagePoint>,
    ) {
        let Some(point) = pos else { return };
        let slice_index =
            crate::volume::physical_plane(&self.image_browse, axis, self.axis_slice_info(axis).0);
        let Some(volume) = &self.loaded else { return };
        let Some(cursor) = self.linked_cursor.as_mut() else {
            return;
        };
        let Some(voxel) = cursor.update_from_image_point(volume.shape, axis, slice_index, point)
        else {
            return;
        };
        let browse_depth = crate::volume::browse_index(&self.image_browse, voxel[0]);
        let depth_changed = browse_depth != self.viewer_state.slice_index;
        self.viewer_state.slice_index = browse_depth;
        self.coronal_slice = voxel[1];
        self.sagittal_slice = voxel[2];
        if depth_changed {
            self.apply_followed_file_window();
        }
        self.axis = axis.min(2);
        self.bump_visual_revision();
        self.status_message = format!(
            "Linked cursor axis={} voxel=[{},{},{}]",
            axis, voxel[0], voxel[1], voxel[2]
        );
    }

    pub(crate) fn update_pointer_intensity(&mut self, axis: usize, pos: Option<ImagePoint>) {
        let Some(point) = pos else {
            self.pointer_intensity = 0.0;
            self.pointer_suv = None;
            return;
        };
        let Some(volume) = &self.loaded else {
            self.pointer_intensity = 0.0;
            self.pointer_suv = None;
            return;
        };
        let slice_index =
            crate::volume::physical_plane(&self.image_browse, axis, self.axis_slice_info(axis).0);
        let Some(voxel) = image_point_to_voxel(volume.shape, axis, slice_index, point) else {
            self.pointer_intensity = 0.0;
            self.pointer_suv = None;
            return;
        };
        self.pointer_intensity = intensity_at_voxel(volume, voxel);
        self.pointer_suv = Self::suv_at_voxel(volume, voxel, f64::from(self.pointer_intensity));
    }

    /// Select the default colormap for a modality string.
    ///
    /// PT → `NamedColorMap::Hot` (standard PET display); all others → `NamedColorMap::Grayscale`.
    pub(crate) fn colormap_for_modality(modality: Option<&str>) -> NamedColorMap {
        if modality == Some("PT") {
            NamedColorMap::Hot
        } else {
            NamedColorMap::Grayscale
        }
    }

    /// Return available classic PET SUVbw within the pointer readout range.
    pub(crate) fn compute_suv_from_volume(vol: &crate::LoadedVolume, pixel: f64) -> Option<f32> {
        let suv = crate::dicom::pet::ClassicPetDisplay::for_volume(vol)?.suvbw(pixel)? as f32;
        suv.is_finite().then_some(suv)
    }

    fn suv_at_voxel(volume: &crate::LoadedVolume, voxel: [usize; 3], raw: f64) -> Option<f32> {
        if volume
            .metadata
            .as_ref()
            .is_some_and(|meta| meta.enhanced_pet_suv.is_some())
        {
            return volume.enhanced_pet_suv_at(voxel).map(|value| value as f32);
        }
        Self::compute_suv_from_volume(volume, raw)
    }

    /// Compute SUVbw at the linked-cursor voxel position, if available.
    ///
    /// Consumed by the overlay renderer for PET/CT SUV workflow (GAP-176-RAD-02).
    #[cfg(not(target_arch = "wasm32"))]
    #[cfg(feature = "eframe-shell")]
    pub(crate) fn current_cursor_suv(&self) -> Option<f32> {
        let volume = self.loaded.as_ref()?;
        let cursor = self.linked_cursor?;
        let [z, y, x] = cursor.voxel();
        let pixel = volume.pixel_at(z, y, x) as f64;
        Self::suv_at_voxel(volume, [z, y, x], pixel)
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[cfg(feature = "eframe-shell")]
    pub(crate) fn current_cursor_value(&self) -> Option<f32> {
        let volume = self.loaded.as_ref()?;
        let cursor = self.linked_cursor?;
        let [z, y, x] = cursor.voxel();
        Some(volume.pixel_at(z, y, x))
    }

    pub(crate) fn axis_for_plane(&self, plane: AnatomicalPlane) -> usize {
        axis_for_plane_in_volume(self.loaded.as_ref(), plane)
    }

    #[cfg(any(target_arch = "wasm32", feature = "eframe-shell"))]
    pub(crate) fn axis_label(&self, axis: usize) -> &'static str {
        crate::ui::anatomical_label_for_axis(self.loaded.as_ref(), axis)
    }
}
