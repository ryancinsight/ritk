use crate::ui::advance_wrapped;
use crate::ui::{axis_total, clamp_index, step_clamped};

use super::state::SnapApp;

/// RadiAnt's documented Page Up/Down stride in the active image series.
const PAGE_NAVIGATION_STEP: i32 = 10;

/// Host-neutral result of one cine timing sample.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CineTick {
    /// Playback is disabled or no study is loaded.
    Inactive,
    /// Playback remains active but has not reached its next frame boundary.
    Waiting,
    /// Playback advanced by the reported number of slices.
    Advanced(u32),
}

impl SnapApp {
    /// Toggle active-axis cine playback without binding the viewer to a host
    /// clock. The next native or browser tick establishes its own timestamp.
    pub(crate) fn toggle_cine(&mut self) -> bool {
        if self.loaded.is_none() {
            self.cine.stop();
            return false;
        }
        let enabled = self.cine.toggle();
        self.status_message = if enabled {
            "Cine playback started.".to_owned()
        } else {
            "Cine playback stopped.".to_owned()
        };
        enabled
    }

    /// Adjust the bounded cine playback rate for the loaded study.
    pub(crate) fn adjust_cine_fps(&mut self, delta: f32) -> bool {
        if self.loaded.is_none() || !delta.is_finite() {
            return false;
        }
        let next = (self.cine.fps + delta).clamp(1.0, 60.0);
        if self.cine.fps.to_bits() == next.to_bits() {
            return false;
        }
        self.cine.set_fps(next);
        self.status_message = format!("Cine playback rate: {next:.0} FPS.");
        true
    }

    // ── Slice navigation ──────────────────────────────────────────────────────

    /// Geometry and pixels use canonical planes. Only the acquired axis has
    /// a browse permutation P. Reformatted rows retain their physical order.
    pub(crate) fn displayed_plane(&self, axis: usize) -> usize {
        crate::volume::physical_plane(&self.image_browse, axis, self.axis_slice_info(axis).0)
    }

    /// Patient-space operations return a target plane p. Navigating to its
    /// unique slot P⁻¹(p) displays P(P⁻¹(p)) = p, even for non-reversing sorts.
    pub(crate) fn set_displayed_plane(&mut self, axis: usize, plane: usize) {
        let slot = if axis == 0 {
            crate::volume::browse_index(&self.image_browse, plane)
        } else {
            plane
        };
        self.set_slice_for_axis(axis, slot);
    }

    /// Inspect the installed permutation independently of the displayed pixels.
    #[cfg(test)]
    pub(crate) fn image_order(&self) -> &[usize] {
        &self.image_browse
    }

    /// Install a validated permutation without moving the scrollbar. An
    /// unchanged slot can now refer to a different file, voxel and window.
    pub(crate) fn install_image_order(&mut self, order: Vec<usize>) {
        let previous = self.displayed_plane(0);
        self.image_browse = order;
        if self.displayed_plane(0) != previous {
            self.refresh_acquired_plane();
        }
    }

    fn refresh_acquired_plane(&mut self) {
        self.apply_followed_file_window();
        self.bump_visual_revision();
        let depth = self.displayed_plane(0);
        if let (Some(vol), Some(cursor)) = (&self.loaded, self.linked_cursor.as_mut()) {
            cursor.set_axis_slice(vol.shape, 0, depth);
        }
    }

    /// Return the browse slot and count for navigation and UI counters.
    /// Use `displayed_plane` to address voxels or patient geometry.
    pub(crate) fn axis_slice_info(&self, axis: usize) -> (usize, usize) {
        let total = self
            .loaded
            .as_ref()
            .map(|v| axis_total(v.shape, axis))
            .unwrap_or(1);
        match axis {
            0 => (self.viewer_state.slice_index, total),
            1 => (self.coronal_slice, total),
            _ => (self.sagittal_slice, total),
        }
    }

    /// Select a browse slot, clamped to the valid range.
    ///
    /// Advances the visual revision when the index changes.
    pub(crate) fn set_slice_for_axis(&mut self, axis: usize, index: usize) {
        let total = self
            .loaded
            .as_ref()
            .map(|v| axis_total(v.shape, axis))
            .unwrap_or(1);
        let next = clamp_index(index, total);
        let source = self
            .pointer
            .pending_annotation_move
            .as_ref()
            .map(|edit| edit.source_location)
            .or_else(|| self.cobb_location());
        if source.is_some_and(|source| source.plane == axis && source.slice != next) {
            self.on_drag_end(None);
        }
        match axis {
            0 => {
                if next != self.viewer_state.slice_index {
                    self.viewer_state.slice_index = next;
                    self.refresh_acquired_plane();
                }
            }
            1 => {
                if next != self.coronal_slice {
                    self.coronal_slice = next;
                    self.bump_visual_revision();
                    if let (Some(vol), Some(cursor)) = (&self.loaded, self.linked_cursor.as_mut()) {
                        cursor.set_axis_slice(vol.shape, 1, next);
                    }
                }
            }
            _ => {
                if next != self.sagittal_slice {
                    self.sagittal_slice = next;
                    self.bump_visual_revision();
                    if let (Some(vol), Some(cursor)) = (&self.loaded, self.linked_cursor.as_mut()) {
                        cursor.set_axis_slice(vol.shape, 2, next);
                    }
                }
            }
        }
    }

    /// Step the slice for `axis` by `delta`, clamped to the valid range.
    ///
    /// Advances the visual revision when the index changes.
    pub(crate) fn step_slice_for_axis(&mut self, axis: usize, delta: i32) {
        let (current, total) = self.axis_slice_info(axis);
        let next = step_clamped(current, total, delta);
        self.set_slice_for_axis(axis, next);
    }

    /// Step the primary-axis slice by `delta`. Delegates to
    /// [`step_slice_for_axis`] using `self.axis`.
    ///
    /// [`step_slice_for_axis`]: SnapApp::step_slice_for_axis
    pub(crate) fn step_slice(&mut self, delta: i32) {
        self.step_slice_for_axis(self.axis, delta);
    }

    /// Apply the keyboard navigation transitions shared by native and browser hosts.
    pub(crate) fn apply_slice_navigation_shortcuts(
        &mut self,
        arrow_up: bool,
        arrow_down: bool,
        page_up: bool,
        page_down: bool,
        home: bool,
        end: bool,
    ) {
        if arrow_up {
            self.step_slice(-1);
        } else if page_up {
            self.step_slice(-PAGE_NAVIGATION_STEP);
        } else if arrow_down {
            self.step_slice(1);
        } else if page_down {
            self.step_slice(PAGE_NAVIGATION_STEP);
        } else if home {
            self.jump_active_axis_slice_boundary(false);
        } else if end {
            self.jump_active_axis_slice_boundary(true);
        }
    }

    fn jump_active_axis_slice_boundary(&mut self, end: bool) {
        let (_, total) = self.axis_slice_info(self.axis);
        let target = if end { total.saturating_sub(1) } else { 0 };
        self.set_slice_for_axis(self.axis, target);
    }

    /// Advance `axis` by `steps` with wrap-around.
    ///
    /// Delegates the actual write to [`set_slice_for_axis`] so visual revision,
    /// linked-cursor synchronisation, and the no-change guard are all applied
    /// through the shared state path.
    pub(crate) fn advance_slice_for_axis_loop(&mut self, axis: usize, steps: u32) {
        if steps == 0 {
            return;
        }
        let total = self
            .loaded
            .as_ref()
            .map(|v| axis_total(v.shape, axis))
            .unwrap_or(1);
        if total == 0 {
            return;
        }
        let current = match axis {
            0 => self.viewer_state.slice_index,
            1 => self.coronal_slice,
            _ => self.sagittal_slice,
        };
        let next = advance_wrapped(current, total, steps);
        self.set_slice_for_axis(axis, next);
    }

    /// Advance cine playback for the active axis at a host-provided time.
    pub(crate) fn tick_cine_at(&mut self, now_seconds: f64) -> CineTick {
        if self.loaded.is_none() {
            self.cine.stop();
            return CineTick::Inactive;
        }
        if !self.cine.enabled {
            return CineTick::Inactive;
        }
        let steps = self.cine.consume_steps(now_seconds);
        if steps > 0 {
            self.advance_slice_for_axis_loop(self.axis, steps);
            CineTick::Advanced(steps)
        } else {
            CineTick::Waiting
        }
    }
}
