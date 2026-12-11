use super::*;

/// L virtual key maps to MeasureLength.
#[test]
fn l_key_selects_measure_length() {
    assert_eq!(
        tool_kind_for_virtual_key(VIRTUAL_KEY_MEASURE_LENGTH),
        Some(ToolKind::MeasureLength)
    );
}

/// A virtual key maps to MeasureAngle.
#[test]
fn a_key_selects_measure_angle() {
    assert_eq!(
        tool_kind_for_virtual_key(VIRTUAL_KEY_MEASURE_ANGLE),
        Some(ToolKind::MeasureAngle)
    );
}

/// D virtual key maps to MeasureDeviation.
#[test]
fn d_key_selects_measure_deviation() {
    assert_eq!(
        tool_kind_for_virtual_key(VIRTUAL_KEY_MEASURE_DEVIATION),
        Some(ToolKind::MeasureDeviation)
    );
}

/// Y virtual key maps to Arrow.
#[test]
fn y_key_selects_arrow() {
    assert_eq!(
        tool_kind_for_virtual_key(VIRTUAL_KEY_ARROW),
        Some(ToolKind::Arrow)
    );
}

/// R virtual key maps to RoiRect.
#[test]
fn r_key_selects_roi_rect() {
    assert_eq!(
        tool_kind_for_virtual_key(VIRTUAL_KEY_ROI_RECT),
        Some(ToolKind::RoiRect)
    );
}

/// E virtual key maps to RoiEllipse.
#[test]
fn e_key_selects_roi_ellipse() {
    assert_eq!(
        tool_kind_for_virtual_key(VIRTUAL_KEY_ROI_ELLIPSE),
        Some(ToolKind::RoiEllipse)
    );
}

/// H virtual key maps to PointHu.
#[test]
fn h_key_selects_hu_point() {
    assert_eq!(
        tool_kind_for_virtual_key(VIRTUAL_KEY_HU_POINT),
        Some(ToolKind::PointHu)
    );
}

/// M virtual key maps to Pan.
#[test]
fn m_key_selects_pan() {
    assert_eq!(
        tool_kind_for_virtual_key(VIRTUAL_KEY_PAN),
        Some(ToolKind::Pan)
    );
}

/// P virtual key maps to Pencil.
#[test]
fn p_key_selects_pencil() {
    assert_eq!(
        tool_kind_for_virtual_key(VIRTUAL_KEY_PENCIL),
        Some(ToolKind::Pencil)
    );
}

/// Z virtual key maps to Zoom.
#[test]
fn z_key_selects_zoom() {
    assert_eq!(
        tool_kind_for_virtual_key(VIRTUAL_KEY_ZOOM),
        Some(ToolKind::Zoom)
    );
}

/// W virtual key maps to WindowLevel.
#[test]
fn w_key_selects_window_level() {
    assert_eq!(
        tool_kind_for_virtual_key(VIRTUAL_KEY_WINDOW_LEVEL),
        Some(ToolKind::WindowLevel)
    );
}

/// B virtual key maps to LabelPaint.
#[test]
fn b_key_selects_label_paint() {
    assert_eq!(
        tool_kind_for_virtual_key(VIRTUAL_KEY_LABEL_PAINT),
        Some(ToolKind::LabelPaint)
    );
}

/// O virtual key maps to RoiOpenPolygon.
#[test]
fn o_key_selects_roi_open_polygon() {
    assert_eq!(
        tool_kind_for_virtual_key(VIRTUAL_KEY_ROI_OPEN_POLYGON),
        Some(ToolKind::RoiOpenPolygon)
    );
}

/// G virtual key maps to AtlasOverlay.
#[test]
fn g_key_selects_atlas_overlay() {
    assert_eq!(
        tool_kind_for_virtual_key(VIRTUAL_KEY_ATLAS_OVERLAY),
        Some(ToolKind::AtlasOverlay)
    );
}

/// Unmapped virtual keys select no tool (Q and X have no binding).
#[test]
fn unmapped_virtual_keys_select_no_tool() {
    assert_eq!(tool_kind_for_virtual_key(0x51), None); // Q
    assert_eq!(tool_kind_for_virtual_key(0x58), None); // X
    assert_eq!(tool_kind_for_virtual_key(0), None);
}

/// All mapped shortcuts are distinct (no accidental duplication).
#[test]
fn all_shortcuts_distinct() {
    let keys = [
        VIRTUAL_KEY_MEASURE_LENGTH,
        VIRTUAL_KEY_MEASURE_ANGLE,
        VIRTUAL_KEY_MEASURE_DEVIATION,
        VIRTUAL_KEY_ARROW,
        VIRTUAL_KEY_ROI_RECT,
        VIRTUAL_KEY_ROI_ELLIPSE,
        VIRTUAL_KEY_HU_POINT,
        VIRTUAL_KEY_PAN,
        VIRTUAL_KEY_PENCIL,
        VIRTUAL_KEY_ZOOM,
        VIRTUAL_KEY_WINDOW_LEVEL,
        VIRTUAL_KEY_LABEL_PAINT,
        VIRTUAL_KEY_ROI_OPEN_POLYGON,
        VIRTUAL_KEY_ATLAS_OVERLAY,
    ];
    let mut mapped = vec![];
    for k in &keys {
        if let Some(tool) = tool_kind_for_virtual_key(*k) {
            mapped.push(tool);
        }
    }
    // If there were duplicates, this would fail (we'd see fewer unique tools than keys).
    assert_eq!(mapped.len(), 14);
    let mut unique = mapped.clone();
    unique.sort_by_key(|tool| format!("{tool:?}"));
    unique.dedup_by(|a, b| format!("{a:?}") == format!("{b:?}"));
    assert_eq!(unique.len(), 14, "shortcut tools must be pairwise distinct");
}
