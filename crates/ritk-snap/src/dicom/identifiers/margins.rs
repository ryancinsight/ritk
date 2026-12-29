//! Restrict only the extra padding of a recognized radiograph line.
//!
//! Let C be the unpadded OCR rectangle and P its former padded rectangle.
//! For the protected samples S in P, use P ∩ dilate₁(bbox(C ∪ S)). Therefore
//! C and S remain covered, each protected sample has its one-sample guard
//! inside P, and the result never writes a position outside P. Keeping the
//! rectangle solid avoids encoding the lettering in the shape of the mask.
//! This bounds the geometry. It cannot prove that OCR located every glyph.

use super::MaskRect;

/// Display samples are rounded to the nearest integer. A step greater than
/// one quarter of the native range (the minimum contrast of the line
/// detector's three-band jump) maps to at least floor(255 / 4). Protect
/// both ends, including the darker one, even for disconnected punctuation.
fn has_edge(pixels: &[u8], width: usize, x: usize, y: usize) -> bool {
    let i = y * width + x;
    let step = |j: usize| pixels[i].abs_diff(pixels[j]) >= u8::MAX / 4;
    (x > 0 && step(i - 1))
        || (x + 1 < width && step(i + 1))
        || (y > 0 && step(i - width))
        || (i + width < pixels.len() && step(i + width))
}

/// Refinement is reserved for repeated white print spanning the OCR line.
/// Use the model's original display polarity and full-frame normalization.
/// A weak, isolated or clipped response retains the full search rectangle.
pub(super) fn refine(core: MaskRect, padded: MaskRect, pixels: &[u8], width: usize) -> MaskRect {
    let em = core.bottom - core.top;
    let mut bounds = core;
    let mut occupied = 0;
    let mut runs = 0;
    let mut gap = 0;
    let mut first = core.bottom;
    let mut end = core.top;
    for x in padded.left..padded.right {
        let mut bright = false;
        for y in padded.top..padded.bottom {
            let peak = pixels[y * width + x] == u8::MAX;
            if peak
                && (x == padded.left
                    || x + 1 == padded.right
                    || y == padded.top
                    || y + 1 == padded.bottom)
            {
                return padded;
            }
            if peak && (core.left..core.right).contains(&x) && (core.top..core.bottom).contains(&y)
            {
                bright = true;
                first = first.min(y);
                end = end.max(y + 1);
            }
            if peak || has_edge(pixels, width, x, y) {
                bounds.left = bounds.left.min(x);
                bounds.right = bounds.right.max(x + 1);
                bounds.top = bounds.top.min(y);
                bounds.bottom = bounds.bottom.max(y + 1);
            }
        }
        if (core.left..core.right).contains(&x) {
            if bright {
                if gap > em || (runs == 0 && gap > em.div_ceil(2)) {
                    return padded;
                }
                runs += usize::from(occupied == 0 || gap > 0);
                occupied += 1;
                gap = 0;
            } else {
                gap += 1;
            }
        }
    }
    // As for the stroke detector, require at least three separate runs and
    // allow a word space of at most one em. Require the bright population
    // to span a majority of the height and cover a majority of the columns.
    // A half-em gap at either end could hide a full terminal character.
    if runs < 3
        || occupied * 2 <= core.right - core.left
        || end.saturating_sub(first) * 2 <= em
        || gap > em.div_ceil(2)
    {
        return padded;
    }
    MaskRect {
        left: bounds.left.saturating_sub(1).max(padded.left),
        right: (bounds.right + 1).min(padded.right),
        top: bounds.top.saturating_sub(1).max(padded.top),
        bottom: (bounds.bottom + 1).min(padded.bottom),
    }
}

#[cfg(test)]
mod tests;
