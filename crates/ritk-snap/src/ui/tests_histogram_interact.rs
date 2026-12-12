use super::*;

// ── x_to_intensity ──────────────────────────────────────────────────────────

/// Left edge of canvas maps to hist_min.
#[test]
fn x_to_intensity_left_edge_returns_hist_min() {
    let v = x_to_intensity(10.0, -1000.0, 3000.0, 10.0, 210.0);
    assert_eq!(v, -1000.0);
}

/// Right edge of canvas maps to hist_max.
#[test]
fn x_to_intensity_right_edge_returns_hist_max() {
    let v = x_to_intensity(210.0, -1000.0, 3000.0, 10.0, 210.0);
    assert_eq!(v, 3000.0);
}

/// Midpoint of canvas maps to midpoint of intensity range.
///
/// Analytical: t = 0.5, v = -1000 + 0.5 × 4000 = 1000.
#[test]
fn x_to_intensity_midpoint_maps_analytically() {
    let v = x_to_intensity(110.0, -1000.0, 3000.0, 10.0, 210.0);
    let expected = -1000.0_f32 + 0.5 * 4000.0_f32;
    assert!((v - expected).abs() < 1e-3, "got {v}, expected {expected}");
}

/// x below x_left clamps to hist_min.
#[test]
fn x_to_intensity_below_left_clamps_to_min() {
    let v = x_to_intensity(0.0, -1000.0, 3000.0, 10.0, 210.0);
    assert_eq!(v, -1000.0);
}

/// x above x_right clamps to hist_max.
#[test]
fn x_to_intensity_above_right_clamps_to_max() {
    let v = x_to_intensity(999.0, -1000.0, 3000.0, 10.0, 210.0);
    assert_eq!(v, 3000.0);
}

/// Degenerate canvas (x_left == x_right) returns hist_min.
#[test]
fn x_to_intensity_degenerate_canvas_returns_min() {
    let v = x_to_intensity(50.0, -500.0, 500.0, 50.0, 50.0);
    assert_eq!(v, -500.0);
}

/// Degenerate intensity span (min == max) returns hist_min.
#[test]
fn x_to_intensity_degenerate_span_returns_min() {
    let v = x_to_intensity(100.0, 500.0, 500.0, 0.0, 200.0);
    assert_eq!(v, 500.0);
}

// ── wl_from_histogram_drag ──────────────────────────────────────────────────

/// Zero drag delta leaves center and width unchanged.
#[test]
fn wl_from_drag_zero_delta_identity() {
    let (c, w) = wl_from_histogram_drag(
        0.0,
        0.0,
        HistogramCanvasGeometry {
            canvas_width: 200.0,
            canvas_height: 80.0,
            hist_min: -1000.0,
            hist_max: 3000.0,
        },
        40.0,
        400.0,
    );
    assert_eq!(c, 40.0);
    assert_eq!(w, 400.0);
}

/// Rightward drag (dx = canvas_width/2) shifts center by span/2.
///
/// Analytical: Δcenter = (100/200) × 4000 = 2000; new center = 40 + 2000 = 2040.
#[test]
fn wl_from_drag_rightward_shifts_center() {
    let (c, _) = wl_from_histogram_drag(
        100.0,
        0.0,
        HistogramCanvasGeometry {
            canvas_width: 200.0,
            canvas_height: 80.0,
            hist_min: -1000.0,
            hist_max: 3000.0,
        },
        40.0,
        400.0,
    );
    let expected = 40.0_f32 + 0.5 * 4000.0_f32;
    assert!((c - expected).abs() < 1e-3, "got {c}, expected {expected}");
}

/// Leftward drag shifts center toward lower intensity.
#[test]
fn wl_from_drag_leftward_shifts_center_negative() {
    let (c, _) = wl_from_histogram_drag(
        -200.0,
        0.0,
        HistogramCanvasGeometry {
            canvas_width: 200.0,
            canvas_height: 80.0,
            hist_min: -1000.0,
            hist_max: 3000.0,
        },
        40.0,
        400.0,
    );
    // Δcenter = (-200/200) × 4000 = -4000; new center = 40 - 4000 = -3960
    let expected = 40.0_f32 - 4000.0_f32;
    assert!((c - expected).abs() < 1e-3, "got {c}, expected {expected}");
}

/// Upward drag (dy < 0) narrows the window width (#1256).
///
/// Analytical: scale = exp(-40/80) = e^-0.5 ≈ 0.6065; new_width ≈ 242.6.
#[test]
fn wl_from_drag_upward_narrows_width() {
    let (_, w) = wl_from_histogram_drag(0.0, -40.0, geometry(), 40.0, 400.0);
    let expected = 400.0_f32 * (-0.5_f32).exp();
    assert!(w < 400.0, "upward drag must narrow, got {w}");
    assert!((w - expected).abs() < 1e-3, "got {w}, expected {expected}");
}

/// Downward drag (dy > 0) widens the window width (#1256).
///
/// Analytical: scale = exp(80/80) = e; new_width = 400 e ≈ 1087.3. A full
/// canvas-height drag no longer collapses the width to the floor.
#[test]
fn wl_from_drag_downward_widens_width() {
    let (_, w) = wl_from_histogram_drag(0.0, 80.0, geometry(), 40.0, 400.0);
    let expected = 400.0_f32 * 1.0_f32.exp();
    assert!(w > 400.0, "downward drag must widen, got {w}");
    assert!((w - expected).abs() < 1e-2, "got {w}, expected {expected}");
}

/// Dragging down then back up by the same distance restores the width.
#[test]
fn wl_from_drag_vertical_round_trip_is_reversible() {
    let (_, down) = wl_from_histogram_drag(0.0, 40.0, geometry(), 40.0, 400.0);
    let (_, back) = wl_from_histogram_drag(0.0, -40.0, geometry(), 40.0, down);
    assert!((back - 400.0).abs() < 1e-3, "round trip gave {back}");
}

fn geometry() -> HistogramCanvasGeometry {
    HistogramCanvasGeometry {
        canvas_width: 200.0,
        canvas_height: 80.0,
        hist_min: -1000.0,
        hist_max: 3000.0,
    }
}

/// Degenerate canvas_width returns input unchanged.
#[test]
fn wl_from_drag_degenerate_canvas_width_identity() {
    let (c, w) = wl_from_histogram_drag(
        10.0,
        5.0,
        HistogramCanvasGeometry {
            canvas_width: 0.0,
            canvas_height: 80.0,
            hist_min: -1000.0,
            hist_max: 3000.0,
        },
        40.0,
        400.0,
    );
    assert_eq!(c, 40.0);
    assert_eq!(w, 400.0);
}

/// Degenerate intensity span (hist_min == hist_max) returns input unchanged.
#[test]
fn wl_from_drag_degenerate_span_identity() {
    let (c, w) = wl_from_histogram_drag(
        50.0,
        20.0,
        HistogramCanvasGeometry {
            canvas_width: 200.0,
            canvas_height: 80.0,
            hist_min: 1000.0,
            hist_max: 1000.0,
        },
        40.0,
        400.0,
    );
    assert_eq!(c, 40.0);
    assert_eq!(w, 400.0);
}

// ── wl_center_from_click ─────────────────────────────────────────────────

/// Click at canvas left gives hist_min.
#[test]
fn wl_center_from_click_left_returns_min() {
    let c = wl_center_from_click(0.0, -500.0, 500.0, 0.0, 100.0);
    assert_eq!(c, -500.0);
}

/// Click at canvas right gives hist_max.
#[test]
fn wl_center_from_click_right_returns_max() {
    let c = wl_center_from_click(100.0, -500.0, 500.0, 0.0, 100.0);
    assert_eq!(c, 500.0);
}

/// Click at canvas midpoint gives intensity midpoint.
#[test]
fn wl_center_from_click_midpoint_analytical() {
    let c = wl_center_from_click(50.0, -500.0, 500.0, 0.0, 100.0);
    assert!((c - 0.0_f32).abs() < 1e-3, "got {c}, expected 0.0");
}

#[test]
fn fractional_histogram_width_tracks_the_relative_drag() {
    let _trace = crate::tests::trace();
    let canvas = tracing::info_span!("arrange").in_scope(geometry);
    let width = 1.0 / 512.0;
    let (still, narrowed) = tracing::info_span!("act").in_scope(|| {
        (
            wl_from_histogram_drag(0.0, 0.0, canvas, 0.0, width),
            wl_from_histogram_drag(0.0, -canvas.canvas_height, canvas, 0.0, width),
        )
    });
    tracing::info_span!("assert").in_scope(|| {
        assert_eq!(still, (0.0, width));
        assert_eq!(narrowed, (0.0, width * (-1.0_f32).exp()));
    });
}

#[test]
fn histogram_scale_coordinates_and_clicks() {
    use crate::render::histogram::{measured_histogram, wl_to_x};
    let _trace = crate::tests::trace();
    // Halving is exact for each endpoint including the selected subnormal.
    for hi in [
        1.0,
        1e-9,
        f32::EPSILON.next_down(),
        f32::EPSILON,
        f32::EPSILON.next_up(),
        f32::from_bits(4),
    ] {
        let h = tracing::info_span!("arrange", hi).in_scope(|| {
            measured_histogram([0.0, hi / 2.0, hi].into_iter(), 256).expect("three ordered samples")
        });
        tracing::info_span!("assert", hi).in_scope(|| {
            if hi == f32::from_bits(4) {
                // (128.5 / 256) * 4 = 2.0078125 subnormal steps rounds to two.
                assert_eq!(
                    crate::render::histogram::histogram_bin_center(&h, 128),
                    hi / 2.0
                );
            }
            assert_eq!(
                (h.counts[0], h.counts[128], h.counts[255]),
                (1, 1, 1),
                "endpoint {hi:e}"
            );
        });
        for (v, x) in [(0.0, 16.0), (hi / 2.0, 144.0), (hi, 272.0)] {
            let (mapped, clicked) = tracing::info_span!("act", v, x).in_scope(|| {
                (
                    wl_to_x(v, h.min(), h.max(), 16.0, 272.0),
                    wl_center_from_click(x, h.min(), h.max(), 16.0, 272.0),
                )
            });
            let _check = tracing::info_span!("assert", hi).entered();
            assert_eq!(mapped, x, "endpoint {hi:e}");
            assert_eq!(clicked, v, "endpoint {hi:e}");
        }
    }
}

#[test]
fn histogram_scale_invalid_geometry() {
    use crate::render::histogram::wl_to_x;
    let _trace = crate::tests::trace();
    let ends = tracing::info_span!("arrange").in_scope(|| [2.0, 1.0, f32::INFINITY, f32::NAN]);
    for end in ends {
        let actual = tracing::info_span!("act", end).in_scope(|| {
            (
                wl_to_x(1.5, 2.0, end, 10.0, 110.0),
                wl_center_from_click(60.0, 2.0, end, 10.0, 110.0),
                wl_center_from_click(1.5, 10.0, 110.0, 2.0, end),
            )
        });
        let _check = tracing::info_span!("assert", end).entered();
        assert_eq!(actual, (10.0, 2.0, 10.0));
    }
}
