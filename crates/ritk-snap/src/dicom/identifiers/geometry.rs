//! Project recognized fields onto original pixels, preserving separate lines.
use super::{classify::Kind, MaskRect};

pub(super) struct Field {
    pub bounds: MaskRect,
    pub kind: Kind,
    pub characters: usize,
}
pub(super) fn bounds(r: rten_imageproc::Rect, w: usize, h: usize) -> Option<MaskRect> {
    let limit = |x: i32, n: usize| usize::try_from(x).unwrap_or_default().min(n);
    let left = limit(r.left(), w);
    let right = limit(r.right(), w);
    let top = limit(r.top(), h);
    let bottom = limit(r.bottom(), h);
    (right > left && bottom > top).then_some(MaskRect {
        left,
        top,
        right,
        bottom,
    })
}

fn height(a: MaskRect) -> usize {
    a.bottom - a.top
}
fn overlaps(a: MaskRect, b: MaskRect) -> bool {
    a.left < b.right && b.left < a.right && a.top < b.bottom && b.top < a.bottom
}

fn nearby(a: MaskRect, b: MaskRect) -> bool {
    let em = height(a).max(height(b));
    let gap = a.top.max(b.top).saturating_sub(a.bottom.min(b.bottom));
    let dx = a.left.max(b.left).saturating_sub(a.right.min(b.right));
    gap <= em && dx <= em * 2 && height(a).min(height(b)) * 2 >= em
}

pub(super) fn regions(
    fields: &[Field],
    proposals: &[MaskRect],
    frame: super::MaskFrame<'_>,
    pixels: &[u8],
) -> Vec<MaskRect> {
    let w = frame.width;
    let h = pixels.len() / w;
    let refine = !frame.flagged && matches!(frame.modality, "CR" | "DX");
    let mut cores = Vec::new();
    let mut out = Vec::new();
    for field in fields {
        let mut r = field.bounds;
        let em = height(r);
        let identified = field.kind == Kind::Identifier
            || (field.kind == Kind::Name
                && fields
                    .iter()
                    .any(|a| a.kind == Kind::Identifier && nearby(a.bounds, r)));
        if !identified {
            continue;
        }
        // OCR can join distant words in a row. A text box wider than one
        // square em per recognized character may include a long empty gap.
        // Prefer a matching line of strokes spanning at least half the
        // character count in em units, when one exists.
        if r.right - r.left > em * field.characters
            && let Some(stroke) = proposals
                .iter()
                .filter(|&&s| overlaps(s, r) && (s.right - s.left) * 2 >= em * field.characters)
                .max_by_key(|s| s.right - s.left)
        {
            r.left = r.left.max(stroke.left);
            r.right = r.right.min(stroke.right);
        }
        // Half an em horizontally covers a clipped terminal glyph. A quarter
        // vertically covers ascenders, descenders and antialiased edges.
        let dx = em.div_ceil(2);
        let dy = em.div_ceil(4);
        if refine {
            cores.push(r);
        }
        out.push(MaskRect {
            left: r.left.saturating_sub(dx),
            right: w.min(r.right + dx),
            top: r.top.saturating_sub(dy),
            bottom: h.min(r.bottom + dy),
        });
    }
    // A 3x5 or 5x7 bitmap stamp is below reliable OCR resolution. Retain
    // the original tight candidates unless OCR positively identifies a
    // clinical annotation. Each has at most two pixels of padding per side.
    for &r in proposals {
        if height(r) <= 7 + 2 * 2
            && isolated_stamp(r, pixels, w)
            && !fields
                .iter()
                .any(|f| f.kind == Kind::Clinical && overlaps(f.bounds, r))
            && !out.iter().any(|&s| overlaps(s, r))
        {
            out.push(r);
        }
    }
    // Finish selecting bitmap stamps using the same padded regions as
    // before. Only the OCR prefix has a corresponding unpadded core.
    for (rect, core) in out.iter_mut().zip(cores) {
        *rect = super::margins::refine(core, *rect, pixels, w);
    }
    out
}

// Legacy bitmap fonts can be too small for the model. Require an isolated
// stroke color on a quiet background. Fragments cut out of a larger word
// have ink crossing the padding. Use the midpoint of the local range for
// both polarities and require one exact ink level (unblended bitmap).
fn isolated_stamp(r: MaskRect, pixels: &[u8], width: usize) -> bool {
    let values = (r.top..r.bottom).flat_map(|y| {
        pixels[y * width + r.left..y * width + r.right]
            .iter()
            .copied()
    });
    let (lo, hi) = values.fold((u8::MAX, 0), |(lo, hi), v| (lo.min(v), hi.max(v)));
    if lo == hi {
        return false;
    }
    let mid = u8::midpoint(lo, hi);
    let dark = pixels[r.top * width + r.left] > mid;
    for y in r.top..r.bottom {
        for x in r.left..r.right {
            let v = pixels[y * width + x];
            if (v <= mid) == dark
                && (v != if dark { lo } else { hi }
                    || x == r.left
                    || x + 1 == r.right
                    || y == r.top
                    || y + 1 == r.bottom)
            {
                return false;
            }
        }
    }
    true
}
