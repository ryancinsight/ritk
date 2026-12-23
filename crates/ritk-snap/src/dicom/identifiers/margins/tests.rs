//! Geometric contract in the display domain, independent of OCR inference.
use super::{refine, MaskRect};

const CORE: MaskRect = MaskRect {
    left: 8,
    top: 4,
    right: 26,
    bottom: 20,
};
const PAD: MaskRect = MaskRect {
    left: 0,
    top: 0,
    right: 34,
    bottom: 24,
};

fn line(peak: u8, runs: usize) -> Vec<u8> {
    let mut pixels = vec![0; PAD.right * PAD.bottom];
    for y in CORE.top..CORE.bottom {
        for x in CORE.left..CORE.right {
            // Three stem groups, each four columns wide with two blank columns.
            let offset = x - CORE.left;
            if offset / 6 < runs && offset % 6 < 4 {
                pixels[y * PAD.right + x] = peak;
            }
        }
    }
    pixels
}

#[test]
fn weak_isolated_and_clipped_lines_keep_padding() {
    let _trace = crate::tests::trace();
    let arrange = tracing::info_span!("arrange").entered();
    let mut clipped = line(255, 3);
    clipped[0] = 255;
    let mut sparse = line(255, 3);
    sparse[PAD.right * 11..].fill(0);
    let cases = [line(254, 3), line(255, 1), line(255, 2), clipped, sparse];
    drop(arrange);
    let act = tracing::info_span!("act").entered();
    let output = cases.map(|p| refine(CORE, PAD, &p, PAD.right));
    drop(act);
    let _check = tracing::info_span!("assert").entered();
    assert_eq!(output, [PAD; 5]);
}

#[test]
fn detached_marks_protect_both_endpoints_and_diagonal_guard() {
    let _trace = crate::tests::trace();
    let arrange = tracing::info_span!("arrange").entered();
    let printed = line(255, 3);
    // Each stem reaches the top and bottom of CORE. Its outer step and
    // one extra guard extend two rows. The last two columns are blank.
    let plain = MaskRect {
        left: 6,
        top: 2,
        right: 27,
        bottom: 22,
    };
    drop(arrange);
    for y in 0..PAD.bottom {
        for x in 0..PAD.right {
            if (CORE.left..CORE.right).contains(&x) && (CORE.top..CORE.bottom).contains(&y) {
                continue;
            }
            for level in [62, 63, 64, 255] {
                let act = tracing::info_span!("act", x, y, level).entered();
                let mut pixels = printed.clone();
                pixels[y * PAD.right + x] = level;
                let r = refine(CORE, PAD, &pixels, PAD.right);
                drop(act);
                let _check = tracing::info_span!("assert", x, y, level).entered();
                // For isolated marks, the independent closed form is a
                // two-pixel expansion (step endpoint plus guard), clipped
                // to the image. A peak on the border disables refinement.
                let border = x == 0 || x + 1 == PAD.right || y == 0 || y + 1 == PAD.bottom;
                let expected = if border && level == 255 {
                    PAD
                } else if level < 63 {
                    plain
                } else {
                    MaskRect {
                        left: plain.left.min(x.saturating_sub(2)),
                        top: plain.top.min(y.saturating_sub(2)),
                        right: plain.right.max((x + 3).min(PAD.right)),
                        bottom: plain.bottom.max((y + 3).min(PAD.bottom)),
                    }
                };
                assert_eq!(r, expected, "mark {level} at {x},{y}");
            }
        }
    }
}
