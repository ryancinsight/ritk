//! Draw on the canonical, unrotated slice before display transforms.
use super::TractOverlay;

impl TractOverlay {
    pub(crate) fn paint(&self, pixels: &mut [u8], width: usize, axis: usize, slice: usize) {
        let (y, x) = match axis {
            0 => (1, 2),
            1 => (0, 2),
            2 => (0, 1),
            _ => return,
        };
        if width == 0 || pixels.len() / 4 < width {
            return;
        }
        let height = pixels.len() / 4 / width;
        for (a, b) in self.segments(axis, slice) {
            let dx = b[x] - a[x];
            let dy = b[y] - a[y];
            let steps = dx.abs().max(dy.abs()).ceil() as usize;
            // A normal crossing projects to one pixel.
            let scale = 1. / steps.max(1) as f32;
            for i in 0..=steps {
                let t = i as f32 * scale;
                let col = (dx.mul_add(t, a[x]).round() as usize).min(width - 1);
                let row = (dy.mul_add(t, a[y]).round() as usize).min(height - 1);
                let offset = 4 * (row * width + col);
                // Use the opaque frame's alpha byte as a temporary coverage
                // bit so dense bundles preserve the underlying anatomy.
                let pixel = &mut pixels[offset..offset + 4];
                if pixel[3] != 254 {
                    for (channel, tint) in pixel[..3].iter_mut().zip([0u8, 235, 198]) {
                        *channel = (*channel >> 1) + (tint >> 1);
                    }
                    pixel[3] = 254;
                }
            }
        }
        for alpha in pixels.iter_mut().skip(3).step_by(4) {
            if *alpha == 254 {
                *alpha = 255;
            }
        }
    }
}
