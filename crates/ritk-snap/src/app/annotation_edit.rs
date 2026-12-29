use super::pointer_bindings::{AnnotationMoveKind, PendingAnnotationMove};
use super::state::SnapApp;
use super::viewer_viewport::ViewerViewport;
use crate::presentation::ViewportPoint;
use crate::tools::interaction::{ImagePoint, RoiShape};
use crate::tools::kind::ToolKind;

mod length;
mod polygon;
pub(super) mod region;

impl SnapApp {
    pub(crate) fn begin_annotation_move(
        &mut self,
        viewport: ViewerViewport,
        screen: ViewportPoint,
        point: ImagePoint,
        tool: ToolKind,
    ) -> bool {
        if !matches!(tool, ToolKind::Pan | ToolKind::MeasureLength) {
            return false;
        }
        if viewport.axis() != self.axis {
            return false;
        }
        let selected = self.pointer.selected_annotation;
        let location = self.annotation_location();
        let spacing = self.slice_plane_spacing().ok();
        let handle = selected.filter(|&i| {
            tool == ToolKind::Pan
                && self.annotations.get(i).is_some_and(|a| {
                    a.location() == Some(location)
                        && RoiShape::retained(a)
                            .and_then(|r| region::corner(r, viewport, screen))
                            .is_some()
                })
        });
        let pending = handle
            .into_iter()
            .chain(
                (0..self.annotations.len())
                    .rev()
                    .filter(|&i| Some(i) != handle),
            )
            .map(|i| (i, &self.annotations[i]))
            .filter(|(_, annotation)| annotation.location() == Some(location))
            .find_map(|(annotation_index, original)| {
                let (kind, candidate) = if let Some(mode) = length::pick(original, viewport, screen)
                {
                    (AnnotationMoveKind::Length(mode), original.clone())
                } else if tool == ToolKind::Pan {
                    if let Some(roi) = RoiShape::retained(original) {
                        (
                            region::pick(roi, viewport, screen, point)?,
                            original.clone(),
                        )
                    } else if let Some(node_index) =
                        polygon::nearest_node(original, viewport, screen)
                    {
                        (
                            AnnotationMoveKind::Polygon {
                                node_index,
                                inserted: false,
                            },
                            original.clone(),
                        )
                    } else {
                        let (edge, fraction) = polygon::nearest_edge(original, viewport, screen)?;
                        if selected != Some(annotation_index) {
                            return Some(None);
                        }
                        let spacing = spacing?;
                        let candidate = polygon::insert_node(original, edge, fraction, spacing)?;
                        (
                            AnnotationMoveKind::Polygon {
                                node_index: edge + 1,
                                inserted: true,
                            },
                            candidate,
                        )
                    }
                } else {
                    return None;
                };
                Some(Some(PendingAnnotationMove {
                    annotation_index,
                    source_location: location,
                    original: original.clone(),
                    kind,
                    start: point,
                    current: point,
                    candidate,
                }))
            })
            .flatten();
        let Some(pending) = pending else {
            return false;
        };
        self.pointer.selected_annotation = Some(pending.annotation_index);
        self.pointer.pending_annotation_move = Some(pending);
        true
    }

    pub(crate) fn preview_annotation_move(&mut self, point: ImagePoint) -> bool {
        let location = self.annotation_location();
        let Ok(spacing) = self.slice_plane_spacing() else {
            return false;
        };
        let Some(pending) = self.pointer.pending_annotation_move.as_mut() else {
            return false;
        };
        if pending.source_location != location {
            self.on_drag_end(None);
            return false;
        }
        // Release often repeats the final drag event. Its candidate already
        // contains this exact population. Gate changes cancel the gesture.
        if matches!(pending.kind, AnnotationMoveKind::Region(_)) && pending.current == point {
            return true;
        }
        let Some(candidate) = (match pending.kind {
            AnnotationMoveKind::Region(corner) => self
                .loaded
                .as_ref()
                .and_then(|volume| region::candidate(volume, pending, corner, point, spacing)),
            AnnotationMoveKind::Length(mode) => {
                length::move_candidate(&pending.original, mode, pending.start, point, spacing)
            }
            AnnotationMoveKind::Polygon {
                node_index,
                inserted,
            } => {
                let source = if inserted {
                    &pending.candidate
                } else {
                    &pending.original
                };
                polygon::move_node(source, node_index, point, spacing)
            }
        }) else {
            return false;
        };
        pending.current = point;
        pending.candidate = candidate;
        true
    }

    pub(super) fn commit_annotation_move(&mut self) {
        let Some(pending) = self.pointer.pending_annotation_move.take() else {
            return;
        };
        if pending.source_location == self.annotation_location()
            && let Some(annotation) = self.annotations.get_mut(pending.annotation_index)
            && *annotation == pending.original
        {
            self.pointer.selected_annotation = Some(pending.annotation_index);
            if matches!(
                pending.kind,
                AnnotationMoveKind::Polygon { inserted: true, .. }
            ) || pending.start != pending.current
            {
                if let (Some(before), Some(after)) = (
                    RoiShape::retained(annotation),
                    RoiShape::retained(&pending.candidate),
                ) {
                    self.roi_undo = Some(region::Undo {
                        index: pending.annotation_index,
                        location: pending.source_location,
                        before,
                        after,
                    });
                    self.status_message = "ROI updated. Backspace undoes this edit.".into();
                }
                *annotation = pending.candidate;
                self.bump_visual_revision();
            }
        }
    }
}
