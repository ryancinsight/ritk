use super::super::text::{text_command, TextStyle, DICOM_ANNOTATION_SIZE};
use super::{
    screen_coordinate, text_style, Label, Pane, LABEL_OFFSET, LENGTH_LABEL_OFFSET,
    MEASUREMENT_COLOR, PANEL_DETAIL_SIZE,
};
use crate::presentation::native_session::layout::OverlayCommands;
use anyhow::{anyhow, Result};
use metis_platform::Rect;
use metis_ui_lang::{PlacementObstacle, PlacementRegion};

impl Pane<'_> {
    pub(super) fn label(
        &self,
        labels: &mut Vec<Label>,
        anchor: [f64; 2],
        text: String,
    ) -> Result<()> {
        labels.push(Label {
            text,
            origin: self.label_origin(anchor)?,
            detail: None,
        });
        Ok(())
    }

    fn label_origin(&self, anchor: [f64; 2]) -> Result<(i32, i32)> {
        let (x, y) = self.point(anchor)?;
        Ok((
            x.saturating_add(LABEL_OFFSET),
            y.saturating_add(LABEL_OFFSET),
        ))
    }

    pub(super) fn length_label(
        &self,
        labels: &mut Vec<Label>,
        a: [f64; 2],
        b: [f64; 2],
        text: String,
    ) -> Result<()> {
        let (start, end) = (self.point(a)?, self.point(b)?);
        let (x0, y0) = (f64::from(start.0), f64::from(start.1));
        let (x1, y1) = (f64::from(end.0), f64::from(end.1));
        let (dx, dy) = (x1 - x0, y1 - y0);
        let norm = dx.hypot(dy);
        let (ox, oy) = if norm == 0.0 {
            (0.0, -LENGTH_LABEL_OFFSET)
        } else {
            (
                -dy / norm * LENGTH_LABEL_OFFSET,
                dx / norm * LENGTH_LABEL_OFFSET,
            )
        };
        let x = screen_coordinate((x0 + x1) * 0.5 + ox, "length label x")?;
        let y = screen_coordinate((y0 + y1) * 0.5 + oy, "length label y")?;
        labels.push(Label {
            text,
            origin: (x, y),
            detail: None,
        });
        Ok(())
    }

    pub(super) fn draw_label(
        &self,
        overlay: &mut OverlayCommands,
        label: Label,
        frame: Rect,
        reserved: &[PlacementObstacle],
    ) -> Result<()> {
        let panel = self.viewport.panel_rect()?;
        let bounds = OverlayCommands::measurement_label_bounds(panel, LABEL_OFFSET);
        let Label {
            text,
            origin,
            detail,
        } = label;
        if let Some(second) = &detail {
            // Place both PET statistics together. A greedy first line can
            // consume the only free strip that admits two compact rows.
            // Keep the existing viewer's 10 px detail and 9 px header
            // styles as the lower bounds for crowded comparison panes.
            for size in [PANEL_DETAIL_SIZE, DICOM_ANNOTATION_SIZE, 10, 9] {
                if overlay.push_lines_inside(
                    &[&text, second],
                    text_style(MEASUREMENT_COLOR, size)?,
                    origin,
                    bounds,
                    frame,
                    reserved,
                )? {
                    return Ok(());
                }
            }
        }
        // Disconnected free space can still fit each line separately.
        for line in std::iter::once(text.as_str()).chain(detail.as_deref()) {
            let mut placed = false;
            for size in [PANEL_DETAIL_SIZE, DICOM_ANNOTATION_SIZE] {
                if overlay.push_lines_inside(
                    &[line],
                    text_style(MEASUREMENT_COLOR, size)?,
                    origin,
                    bounds,
                    frame,
                    reserved,
                )? {
                    placed = true;
                    break;
                }
            }
            if !placed {
                let style = text_style(MEASUREMENT_COLOR, DICOM_ANNOTATION_SIZE)?;
                let rows = wrap_label(line, style, bounds.width)?;
                if rows.len() > 1 {
                    overlay.push_lines_inside(&rows, style, origin, bounds, frame, reserved)?;
                }
            }
        }
        Ok(())
    }
}

/// Split only between words. Of the fitting prefixes, choose the one
/// minimizing the wider of the two parts. If more rows are needed this
/// consumes the longest fitting prefix, then balances the remaining rows.
fn wrap_label(mut text: &str, style: TextStyle, width: i32) -> Result<Vec<&str>> {
    let mut rows = Vec::new();
    let extent = |run| style.extent(0, 0, run).map_or(0, |rect| rect.width);
    if extent(text) <= width {
        return Ok(rows);
    }
    rows.try_reserve(text.split_ascii_whitespace().count())
        .map_err(|_| anyhow!("measurement label row allocation failed"))?;
    while extent(text) > width {
        let split = text
            .match_indices(' ')
            .map(|(index, _)| (&text[..index], &text[index + 1..]))
            .take_while(|(left, _)| extent(left) <= width)
            .min_by_key(|(left, right)| extent(left).max(extent(right)));
        let Some((left, right)) = split else {
            // A single token is wider than the pane. Never show a partial value.
            return Ok(Vec::new());
        };
        rows.push(left);
        text = right;
    }
    rows.push(text);
    Ok(rows)
}

impl OverlayCommands {
    /// Place the entire label as one obstacle-free rectangle. The font's
    /// extent has a common origin and height for every nonempty run at this
    /// style, so stacking by that height covers all antialiased glyphs.
    pub(in crate::presentation::native_session) fn push_lines_inside(
        &mut self,
        rows: &[&str],
        style: TextStyle,
        origin: (i32, i32),
        bounds: Rect,
        frame: Rect,
        reserved: &[PlacementObstacle],
    ) -> Result<bool> {
        let Some(mut block) = rows
            .iter()
            .filter_map(|row| style.extent(0, 0, row))
            .max_by_key(|rect| rect.width)
        else {
            return Ok(false);
        };
        let step = block.height;
        block.height = step
            .checked_mul(i32::try_from(rows.len())?)
            .ok_or_else(|| anyhow!("measurement label height overflow"))?;
        if block.width > bounds.width || block.height > bounds.height {
            return Ok(false);
        }
        let obstacles = self.placement_obstacles(frame, reserved)?;
        let region = PlacementRegion::new(block, bounds, &obstacles)?;
        let Some(clear) = region.place(origin)? else {
            return Ok(false);
        };
        for (row, offset) in rows.iter().zip(0..) {
            self.push(text_command(
                *row,
                clear.x - block.x,
                clear.y - block.y + offset * step,
                style,
            ));
        }
        Ok(true)
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl Pane<'_> {
    pub(super) fn pet_labels(
        &self,
        labels: &mut Vec<Label>,
        annotation: &super::Annotation,
        regions: [Option<crate::render::fusion::quantitative::SuvbwRegion>; 2],
    ) -> Result<()> {
        use super::{image_point, Annotation};
        use crate::render::fusion::quantitative::SuvbwRegion;
        use aequitas::systems::si::units::GramPerCubicCentimeter;
        let anchor = match annotation {
            Annotation::RoiRect { bottom_right, .. } => image_point(*bottom_right),
            Annotation::RoiEllipse { center, .. } => image_point(*center),
            _ => return Ok(()),
        };
        for (source, region) in ["Primary", "Fused"].into_iter().zip(regions) {
            match region {
                None => {}
                Some(SuvbwRegion::Unavailable) => {
                    self.label(labels, anchor, format!("{source} SUVbw unavailable"))?;
                }
                Some(SuvbwRegion::Measured {
                    mean,
                    maximum,
                    count,
                    selected,
                }) => {
                    labels.push(Label {
                        origin: self.label_origin(anchor)?,
                        text: format!(
                            "{source} SUVbw mean {:.3} g/mL",
                            mean.in_unit::<GramPerCubicCentimeter>()
                        ),
                        detail: Some(format!(
                            "{source} SUVbw max {:.3} n={count}/{selected}",
                            maximum.in_unit::<GramPerCubicCentimeter>()
                        )),
                    });
                }
            }
        }
        Ok(())
    }
}
