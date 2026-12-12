//! Horizontal motion changes width, upward motion raises the center.
//! The drag uses the initial visible range throughout the gesture, so
//! event coalescing cannot change the result. A positive slope and
//! saturation at the display limits preserve monotonicity.

/// Default drag sensitivity: HU per screen pixel.
///
/// Chosen to match ITK-SNAP interactive behaviour: 4 HU of adjustment per
/// pixel of pointer displacement.
pub const WINDOW_LEVEL_SENSITIVITY: f64 = 4.0;

/// Smallest positive width representable in the viewer's binary32 state.
///
/// Guaranteed by [`clamp_window_width`]; passed through by
/// [`window_level_from_drag_delta`].
pub const MIN_WINDOW_WIDTH: f64 = f32::from_bits(1) as f64;

/// Limit a pixel of motion to one percent of the visible interval.
/// The 400-unit reference window at 4 units/pixel spans 100 pixels.
/// Scaling the slope with narrower windows gives the same control in
/// calibrated units without scanning the volume on every pointer event.
#[cfg(any(windows, target_arch = "wasm32", test))]
pub(crate) fn drag_sensitivity(width: f64) -> f64 {
    WINDOW_LEVEL_SENSITIVITY.min(width / 100.0)
}

// ── Core SSOT functions ────────────────────────────────────────────────────────

/// Saturate to the finite positive range of the viewer storage type.
///
/// The renderer divides by `width`; zero or negative widths are invalid and
/// must never reach the pixel pipeline.
#[inline]
pub fn clamp_window_width(width: f64) -> f64 {
    width.clamp(MIN_WINDOW_WIDTH, f64::from(f32::MAX))
}

/// Compute updated `(center, width)` from a drag delta `(dx, dy)`.
///
/// `dx` is the screen-space horizontal displacement (positive = right).
/// `dy` is the screen-space vertical displacement (positive = down).
/// The y-axis is inverted so dragging **up** increases center.
///
/// `sensitivity` controls HU adjustment per pixel; use
/// [`WINDOW_LEVEL_SENSITIVITY`] for the default.
///
/// # Arguments
/// - `original_center` — W/L center at drag start (HU or normalised units).
/// - `original_width`  — W/L width at drag start; must be ≥ [`MIN_WINDOW_WIDTH`].
/// - `dx`              — Horizontal drag displacement in screen pixels.
/// - `dy`              — Vertical drag displacement in screen pixels.
/// - `sensitivity`     — HU per pixel (positive).
///
/// # Returns
/// `(new_center, new_width)` with `new_width ≥ MIN_WINDOW_WIDTH`.
#[inline]
pub fn window_level_from_drag_delta(
    original_center: f64,
    original_width: f64,
    dx: f32,
    dy: f32,
    sensitivity: f64,
) -> (f64, f64) {
    // For relative displacement t, continue 1+t by -1/(4t) below
    // t=-1/2. Both value (1/2) and derivative (1) agree at the join.
    // A long left drag can thus narrow the interval without trapping
    // the next gesture at the smallest representable width.
    let delta = f64::from(dx) * sensitivity;
    let width = if delta < -0.5 * original_width {
        original_width / (-4.0 * (delta / original_width))
    } else {
        original_width + delta
    };
    let new_width = clamp_window_width(width);
    let new_center = original_center - f64::from(dy) * sensitivity;
    (new_center, new_width)
}

#[cfg(test)]
#[path = "tests_window_level.rs"]
mod tests;
