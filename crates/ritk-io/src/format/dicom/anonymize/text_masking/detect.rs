//! Locate lines of high-contrast text. All geometry uses half-open image coordinates.
//! This is a detector for repeated strokes, not an identifier classifier.
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
/// Half-open rectangle in the original frame, with an upper-left origin.
pub struct MaskRect {
    /// First column coordinate.
    pub left: usize,
    /// First row coordinate.
    pub top: usize,
    /// Exclusive end column coordinate.
    pub right: usize,
    /// Exclusive end row coordinate.
    pub bottom: usize,
}

impl MaskRect {
    fn height(self) -> usize {
        self.bottom - self.top
    }

    fn include(&mut self, other: Self) {
        self.left = self.left.min(other.left);
        self.top = self.top.min(other.top);
        self.right = self.right.max(other.right);
        self.bottom = self.bottom.max(other.bottom);
    }

    fn padded(self, width: usize, height: usize) -> Self {
        // Include a quarter of the line height for punctuation and edge blending.
        let pad = self.height().div_ceil(4);
        Self {
            left: self.left.saturating_sub(pad),
            top: self.top.saturating_sub(pad),
            right: (self.right + pad).min(width),
            bottom: (self.bottom + pad).min(height),
        }
    }
}

struct Glyph {
    rect: MaskRect,
    band: u8,
    shaped: bool,
}

struct Line {
    rect: MaskRect,
    glyphs: usize,
    shaped: usize,
}

impl Line {
    fn accepts(&self, next: MaskRect) -> bool {
        let h = self.rect.height().max(next.height());
        // Allow joined letters, descenders, mixed case and one em of whitespace.
        self.rect.right <= next.left
            && next.left - self.rect.right <= h
            && self.rect.height().min(next.height()) * 2 >= h
            && self.rect.bottom.abs_diff(next.bottom) * 3 <= h
    }
}

/// Sweep left to right. A matching baseline differs by at most two thirds of the
/// incoming height, since h <= 2 * incoming and the allowed drift is h/3.
/// Keep baselines in separate intensity bands to avoid joining anatomy and ink.
fn lines(mut glyphs: Vec<Glyph>, width: usize, height: usize) -> Vec<MaskRect> {
    glyphs.sort_unstable_by_key(|g| g.rect.left);
    let mut pending = BTreeMap::<(u8, usize), Line>::new();
    let mut regions = Vec::new();
    let mut finish = |line: Line| {
        // Three aligned components, two with stroke structure. Repeated
        // solid bars alone (rulers, calibration steps) are not text evidence.
        if line.glyphs >= 3 && line.shaped >= 2 {
            regions.push(line.rect.padded(width, height));
        }
    };
    for Glyph { rect, band, shaped } in glyphs {
        let drift = 2 * rect.height() / 3;
        let lo = (band, rect.bottom.saturating_sub(drift));
        let hi = (band, rect.bottom + drift);
        let best = pending
            .range(lo..=hi)
            .filter(|(_, line)| line.accepts(rect))
            .min_by_key(|(_, line)| {
                (
                    line.rect.bottom.abs_diff(rect.bottom),
                    rect.left - line.rect.right,
                )
            })
            .map(|(key, _)| *key);
        let mut line = best.and_then(|key| pending.remove(&key)).unwrap_or(Line {
            rect,
            glyphs: 0,
            shaped: 0,
        });
        line.rect.include(rect);
        line.glyphs += 1;
        line.shaped += usize::from(shaped);
        if let Some(previous) = pending.insert((band, line.rect.bottom), line) {
            finish(previous);
        }
    }
    pending.into_values().for_each(finish);
    regions
}

// Eight equally wide intensity bands. A jump of at least three band indices
// separates values by more than two band widths (one quarter of frame range).
// Bit 7 records visitation without changing the band used for edge comparisons.
const VISITED: u8 = 1 << 7;
const BANDS: u32 = 8;
const MIN_JUMP: u8 = 3;

struct Raster {
    width: usize,
    height: usize,
    bands: Vec<u8>,
    stack: Vec<usize>,
}

impl Raster {
    fn band(&self, i: usize) -> u8 {
        self.bands[i] & !VISITED
    }

    // Flood horizontal spans instead of keeping one work item per background
    // pixel. Adjacent rows touch over [left-1, right+1) for 8-connectivity.
    fn component(&mut self, seed: usize) -> Option<Glyph> {
        let band = self.band(seed);
        let mut area = 0;
        let mut edges = 0;
        let mut strong = 0;
        let w = self.width;
        let mut rect = MaskRect {
            left: w,
            top: self.height,
            right: 0,
            bottom: 0,
        };
        self.stack.push(seed);
        while let Some(i) = self.stack.pop() {
            if self.bands[i] != band {
                continue;
            }
            let y = i / w;
            let row = y * w;
            let mut left = i - row;
            let mut right = left + 1;
            while left > 0 && self.bands[row + left - 1] == band {
                left -= 1;
            }
            while right < w && self.bands[row + right] == band {
                right += 1;
            }
            self.bands[row + left..row + right].fill(band | VISITED);
            area += right - left;
            rect.include(MaskRect {
                left,
                top: y,
                right,
                bottom: y + 1,
            });
            // Count the two horizontal stroke boundaries, excluding the image edge.
            if left > 0 {
                edges += 1;
                strong += usize::from(band.abs_diff(self.band(row + left - 1)) >= MIN_JUMP);
            }
            if right < w {
                edges += 1;
                strong += usize::from(band.abs_diff(self.band(row + right)) >= MIN_JUMP);
            }
            for next in [y.checked_sub(1), (y + 1 < self.height).then_some(y + 1)]
                .into_iter()
                .flatten()
            {
                let mut inside = false;
                let start = next * w + left.saturating_sub(1);
                let end = next * w + (right + 1).min(w);
                for j in start..end {
                    let hit = self.bands[j] == band;
                    if hit && !inside {
                        self.stack.push(j);
                    }
                    inside = hit;
                }
            }
        }
        let height = rect.height();
        let width = rect.right - rect.left;
        // A 3x5 digit is the minimum target. Permit up to four joined
        // square glyphs. Require a majority of abrupt stroke boundaries.
        (height >= 5 && width <= 4 * height && strong > edges / 2).then_some(Glyph {
            rect,
            band,
            shaped: area < width * height,
        })
    }
}

pub(super) fn detect(samples: &[u16], width: usize) -> Vec<MaskRect> {
    let (low, high) = samples
        .iter()
        .copied()
        .fold((u16::MAX, 0), |(lo, hi), v| (lo.min(v), hi.max(v)));
    if high <= low {
        return Vec::new();
    }
    let range = u32::from(high - low) + 1;
    // At most 65535*8, exactly representable in u32. The quotient is in 0..8.
    let bands = samples
        .iter()
        .map(|&v| (u32::from(v - low) * BANDS / range) as u8)
        .collect();
    let height = samples.len() / width;
    let mut image = Raster {
        width,
        height,
        bands,
        stack: Vec::new(),
    };
    let mut glyphs = Vec::new();
    // Every accepted component has at least one strong horizontal edge.
    // Seeding both sides includes inverse-polarity labels on the outer border.
    for y in 0..height {
        for i in y * width + 1..(y + 1) * width {
            if image.band(i - 1).abs_diff(image.band(i)) >= MIN_JUMP {
                for seed in [i - 1, i] {
                    if image.bands[seed] & VISITED == 0
                        && let Some(glyph) = image.component(seed)
                    {
                        glyphs.push(glyph);
                    }
                }
            }
        }
    }
    lines(glyphs, width, height)
}
