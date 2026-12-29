//! Pan selects the topmost region on the active plane. A selected corner
//! takes priority over an overlapping interior. Shift+drag remains pan.
use super::super::{
    pointer_bindings::AnnotationMoveKind, polygon_selection::PICK_RADIUS_PIXELS,
    viewer_viewport::ViewerViewport,
};
use crate::tools::interaction::{Annotation, AnnotationLocation, ImagePoint, RoiShape};
use crate::{app::SnapApp, presentation::ViewportPoint, LoadedVolume};

impl RoiShape {
    pub(crate) fn handles(self) -> [[f32; 2]; 4] {
        let ([r, c], [y, x]) = match self {
            Self::Rect(a, b) => (a, b),
            Self::Ellipse([r, c], [a, b]) => ([r - a, c - b], [r + a, c + b]),
        };
        [[r, c], [r, x], [y, x], [y, c]]
    }
}

pub(super) fn corner(
    roi: RoiShape,
    viewport: ViewerViewport,
    screen: ViewportPoint,
) -> Option<usize> {
    roi.handles()
        .into_iter()
        .enumerate()
        .map(|(i, p)| {
            let [x, y] = viewport.project(p);
            (i, (x - screen.x()).hypot(y - screen.y()))
        })
        .filter(|(_, d)| *d <= PICK_RADIUS_PIXELS)
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(i, _)| i)
}

pub(super) fn pick(
    roi: RoiShape,
    viewport: ViewerViewport,
    screen: ViewportPoint,
    p: ImagePoint,
) -> Option<AnnotationMoveKind> {
    if let Some(index) = corner(roi, viewport, screen) {
        return Some(AnnotationMoveKind::Region(Some(index)));
    }
    let (r, c) = (p.y(), p.x());
    let inside = match roi {
        RoiShape::Rect(a, b) => r >= a[0] && r <= b[0] && c >= a[1] && c <= b[1],
        RoiShape::Ellipse([y, x], [a, b]) => ((r - y) / a).powi(2) + ((c - x) / b).powi(2) <= 1.,
    };
    inside.then_some(AnnotationMoveKind::Region(None))
}

pub(super) fn candidate(
    volume: &LoadedVolume,
    pending: &super::PendingAnnotationMove,
    corner: Option<usize>,
    point: ImagePoint,
    spacing: [f64; 2],
) -> Option<Annotation> {
    let shape = RoiShape::retained(&pending.original)?;
    let location = pending.source_location;
    let (w, h) = volume.slice_dimensions(location.plane);
    let dy = point.y() - pending.start.y();
    let dx = point.x() - pending.start.x();
    if dy == 0. && dx == 0. {
        return Some(pending.original.clone());
    }
    let moved = match corner {
        Some(i) => {
            let corners = shape.handles();
            let a = corners[(i + 2) % 4];
            let b = [corners[i][0] + dy, corners[i][1] + dx];
            if a[0] == b[0] || a[1] == b[1] {
                return None;
            }
            match shape {
                RoiShape::Rect(..) => RoiShape::Rect(
                    [a[0].min(b[0]), a[1].min(b[1])],
                    [a[0].max(b[0]), a[1].max(b[1])],
                ),
                RoiShape::Ellipse(..) => RoiShape::ellipse(a, b),
            }
        }
        None => match shape {
            RoiShape::Rect(a, b) => RoiShape::Rect([a[0] + dy, a[1] + dx], [b[0] + dy, b[1] + dx]),
            RoiShape::Ellipse([y, x], radii) => RoiShape::Ellipse([y + dy, x + dx], radii),
        },
    };
    if !moved
        .handles()
        .iter()
        .all(|&[r, c]| (0.0..=h as f32).contains(&r) && (0.0..=w as f32).contains(&c))
    {
        return None;
    }
    let stats = moved
        .measure(
            volume,
            location,
            Annotation::validate_spacing(spacing).ok()?,
        )
        .ok()?;
    Some(moved.measured(location, stats))
}

/// One geometry-only undo. Re-read the active phase even after a phase switch.
pub(crate) struct Undo {
    pub(crate) index: usize,
    pub(super) location: AnnotationLocation,
    pub(super) before: RoiShape,
    pub(super) after: RoiShape,
}

impl SnapApp {
    pub(crate) fn undo_region(&mut self) -> bool {
        let Some(undo) = &self.roi_undo else {
            return false;
        };
        if self.pointer.owner.is_some()
            || !self.tool_state.is_idle()
            || self.pointer.selected_annotation != Some(undo.index)
            || self.annotation_location() != undo.location
        {
            return false;
        }
        let Some(current) = self.annotations.get(undo.index) else {
            return false;
        };
        if current.location() != Some(undo.location)
            || RoiShape::retained(current) != Some(undo.after)
        {
            return false;
        }
        let Some(volume) = &self.loaded else {
            return false;
        };
        let Ok(spacing) = self
            .slice_plane_spacing()
            .and_then(Annotation::validate_spacing)
        else {
            return false;
        };
        let Ok(stats) = undo.before.measure(volume, undo.location, spacing) else {
            return false;
        };
        self.annotations[undo.index] = undo.before.measured(undo.location, stats);
        self.roi_undo = None;
        self.status_message = "ROI edit undone".into();
        self.bump_visual_revision();
        true
    }
}
