//! Pure-Atlas 2D raster buffers, resampling filters, EXIF orientation, and PNG encoding.
//!
//! Backed by `consus-raster` (EXIF orientation geometry) and `consus-compression`
//! (RFC 1950 zlib deflate + IEEE CRC-32) with zero dependency on the external `image` crate.
#![forbid(unsafe_code)]

use consus_raster_camera::exif::{Coord, Extent, Orientation};

/// Packed 8-bit RGB raster (`width * height * 3` bytes, row-major).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RgbImage {
    width: u32,
    height: u32,
    data: Vec<u8>,
}

/// Packed 8-bit grayscale raster (`width * height` bytes, row-major).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GrayImage {
    width: u32,
    height: u32,
    data: Vec<u8>,
}

impl RgbImage {
    /// Transfer the packed RGB8 storage to an application image buffer.
    pub fn into_raw(self) -> Vec<u8> {
        self.data
    }

    /// Allocate a zero-initialized RGB image of dimensions `(width, height)`.
    pub fn new(width: u32, height: u32) -> Self {
        let len = (width as usize)
            .checked_mul(height as usize)
            .and_then(|n| n.checked_mul(3))
            .expect("RgbImage dimensions overflow usize");
        Self {
            width,
            height,
            data: vec![0; len],
        }
    }

    /// Allocate an RGB image filled with `pixel`.
    pub fn from_pixel(width: u32, height: u32, pixel: [u8; 3]) -> Self {
        let n = (width as usize)
            .checked_mul(height as usize)
            .expect("RgbImage dimensions overflow usize");
        let mut data = Vec::with_capacity(n.checked_mul(3).expect("RgbImage bytes overflow"));
        for _ in 0..n {
            data.extend_from_slice(&pixel);
        }
        Self {
            width,
            height,
            data,
        }
    }

    /// Construct an RGB image by evaluating `f(x, y)` for every pixel in row-major order.
    pub fn from_fn(width: u32, height: u32, mut f: impl FnMut(u32, u32) -> [u8; 3]) -> Self {
        let n = (width as usize)
            .checked_mul(height as usize)
            .expect("RgbImage dimensions overflow usize");
        let mut data = Vec::with_capacity(n.checked_mul(3).expect("RgbImage bytes overflow"));
        for y in 0..height {
            for x in 0..width {
                data.extend_from_slice(&f(x, y));
            }
        }
        Self {
            width,
            height,
            data,
        }
    }

    /// Wrap an existing packed RGB8 buffer if its length equals `width * height * 3`.
    pub fn from_raw(width: u32, height: u32, data: Vec<u8>) -> Option<Self> {
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|n| n.checked_mul(3))?;
        (data.len() == expected).then_some(Self {
            width,
            height,
            data,
        })
    }

    /// Image width in pixels.
    #[inline]
    pub const fn width(&self) -> u32 {
        self.width
    }

    /// Image height in pixels.
    #[inline]
    pub const fn height(&self) -> u32 {
        self.height
    }

    /// Image dimensions `(width, height)` in pixels.
    #[inline]
    pub const fn dimensions(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// Raw packed RGB byte buffer.
    #[inline]
    pub fn as_raw(&self) -> &[u8] {
        &self.data
    }

    /// Mutable raw packed RGB byte buffer.
    #[inline]
    pub fn as_raw_mut(&mut self) -> &mut [u8] {
        &mut self.data
    }

    /// Return the RGB pixel at `(x, y)`.
    #[inline]
    pub fn get_pixel(&self, x: u32, y: u32) -> [u8; 3] {
        let off = (y as usize * self.width as usize + x as usize) * 3;
        [self.data[off], self.data[off + 1], self.data[off + 2]]
    }

    /// Set the RGB pixel at `(x, y)`.
    #[inline]
    pub fn put_pixel(&mut self, x: u32, y: u32, pixel: [u8; 3]) {
        let off = (y as usize * self.width as usize + x as usize) * 3;
        self.data[off..off + 3].copy_from_slice(&pixel);
    }

    /// Iterate over RGB pixels in row-major order.
    #[inline]
    pub fn pixels(&self) -> impl ExactSizeIterator<Item = [u8; 3]> + '_ {
        self.data.chunks_exact(3).map(|c| [c[0], c[1], c[2]])
    }

    /// Convert to 8-bit grayscale using Rec. 709 luma weights (matches `image::imageops::grayscale`).
    pub fn to_gray(&self) -> GrayImage {
        let mut out = Vec::with_capacity(self.width as usize * self.height as usize);
        for c in self.data.chunks_exact(3) {
            let luma = (2126_u32 * u32::from(c[0])
                + 7152_u32 * u32::from(c[1])
                + 722_u32 * u32::from(c[2])
                + 5000)
                / 10_000;
            out.push(luma.min(255) as u8);
        }
        GrayImage {
            width: self.width,
            height: self.height,
            data: out,
        }
    }

    /// Return a copy transformed according to an EXIF display orientation.
    pub fn apply_orientation(&self, orientation: Orientation) -> Self {
        if orientation == Orientation::Normal {
            return self.clone();
        }
        let extent = Extent {
            width: self.width,
            height: self.height,
        };
        let (out_w, out_h) = if orientation.swaps_axes() {
            (self.height, self.width)
        } else {
            (self.width, self.height)
        };
        let mut out = Self::new(out_w, out_h);
        for y in 0..out_h {
            for x in 0..out_w {
                let src = orientation
                    .source_coordinate(extent, Coord { x, y })
                    .expect("valid output coordinate for non-empty image");
                out.put_pixel(x, y, self.get_pixel(src.x, src.y));
            }
        }
        out
    }

    /// Resize to `(new_w, new_h)` using a two-pass separable triangle/tent filter.
    pub fn resize_triangle(&self, new_w: u32, new_h: u32) -> Self {
        if new_w == self.width && new_h == self.height {
            return self.clone();
        }
        if self.width == 0 || self.height == 0 || new_w == 0 || new_h == 0 {
            return Self::new(new_w, new_h);
        }
        let data = resize_triangle_channels(&self.data, self.width, self.height, new_w, new_h, 3);
        Self {
            width: new_w,
            height: new_h,
            data,
        }
    }

    /// Resize to `(new_w, new_h)` using exact box-area averaging.
    pub fn resize_area(&self, new_w: u32, new_h: u32) -> Self {
        if new_w == self.width && new_h == self.height {
            return self.clone();
        }
        if self.width == 0 || self.height == 0 || new_w == 0 || new_h == 0 {
            return Self::new(new_w, new_h);
        }
        let sx = self.width as f64 / new_w as f64;
        let sy = self.height as f64 / new_h as f64;
        let mut out = Self::new(new_w, new_h);
        for y in 0..new_h {
            let y0 = y as f64 * sy;
            let y1 = y0 + sy;
            let iy0 = y0.floor() as u32;
            let iy1 = (y1.ceil() as u32).min(self.height);
            for x in 0..new_w {
                let x0 = x as f64 * sx;
                let x1 = x0 + sx;
                let ix0 = x0.floor() as u32;
                let ix1 = (x1.ceil() as u32).min(self.width);
                let mut sum = [0.0_f64; 3];
                let mut area = 0.0_f64;
                for j in iy0..iy1 {
                    let wy = (y1.min(j as f64 + 1.0) - y0.max(j as f64)).max(0.0);
                    for i in ix0..ix1 {
                        let wx = (x1.min(i as f64 + 1.0) - x0.max(i as f64)).max(0.0);
                        let wt = wx * wy;
                        let p = self.get_pixel(i, j);
                        sum[0] += f64::from(p[0]) * wt;
                        sum[1] += f64::from(p[1]) * wt;
                        sum[2] += f64::from(p[2]) * wt;
                        area += wt;
                    }
                }
                let inv = if area > 0.0 { 1.0 / area } else { 0.0 };
                out.put_pixel(
                    x,
                    y,
                    [
                        (sum[0] * inv).round().clamp(0.0, 255.0) as u8,
                        (sum[1] * inv).round().clamp(0.0, 255.0) as u8,
                        (sum[2] * inv).round().clamp(0.0, 255.0) as u8,
                    ],
                );
            }
        }
        out
    }

    /// Encode this RGB8 raster as an RFC 2083 PNG stream using `consus-raster`.
    pub fn encode_png(&self) -> Vec<u8> {
        consus_raster_camera::png::encode_rgb(&self.data, self.width, self.height)
            .expect("consus-raster PNG encoding of valid RgbImage")
    }
}

impl GrayImage {
    /// Allocate a zero-initialized grayscale image of dimensions `(width, height)`.
    pub fn new(width: u32, height: u32) -> Self {
        let len = (width as usize)
            .checked_mul(height as usize)
            .expect("GrayImage dimensions overflow usize");
        Self {
            width,
            height,
            data: vec![0; len],
        }
    }

    /// Allocate a grayscale image filled with `pixel`.
    pub fn from_pixel(width: u32, height: u32, pixel: u8) -> Self {
        let len = (width as usize)
            .checked_mul(height as usize)
            .expect("GrayImage dimensions overflow usize");
        Self {
            width,
            height,
            data: vec![pixel; len],
        }
    }

    /// Construct a grayscale image by evaluating `f(x, y)` for every pixel in row-major order.
    pub fn from_fn(width: u32, height: u32, mut f: impl FnMut(u32, u32) -> u8) -> Self {
        let len = (width as usize)
            .checked_mul(height as usize)
            .expect("GrayImage dimensions overflow usize");
        let mut data = Vec::with_capacity(len);
        for y in 0..height {
            for x in 0..width {
                data.push(f(x, y));
            }
        }
        Self {
            width,
            height,
            data,
        }
    }

    /// Wrap an existing packed L8 buffer if its length equals `width * height`.
    pub fn from_raw(width: u32, height: u32, data: Vec<u8>) -> Option<Self> {
        let expected = (width as usize).checked_mul(height as usize)?;
        (data.len() == expected).then_some(Self {
            width,
            height,
            data,
        })
    }

    /// Image width in pixels.
    #[inline]
    pub const fn width(&self) -> u32 {
        self.width
    }

    /// Image height in pixels.
    #[inline]
    pub const fn height(&self) -> u32 {
        self.height
    }

    /// Image dimensions `(width, height)` in pixels.
    #[inline]
    pub const fn dimensions(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// Raw packed grayscale byte buffer.
    #[inline]
    pub fn as_raw(&self) -> &[u8] {
        &self.data
    }

    /// Mutable raw packed grayscale byte buffer.
    #[inline]
    pub fn as_raw_mut(&mut self) -> &mut [u8] {
        &mut self.data
    }

    /// Return the grayscale intensity at `(x, y)`.
    #[inline]
    pub fn get_pixel(&self, x: u32, y: u32) -> u8 {
        self.data[y as usize * self.width as usize + x as usize]
    }

    /// Set the grayscale intensity at `(x, y)`.
    #[inline]
    pub fn put_pixel(&mut self, x: u32, y: u32, pixel: u8) {
        self.data[y as usize * self.width as usize + x as usize] = pixel;
    }

    /// Resize to `(new_w, new_h)` using a two-pass separable triangle/tent filter.
    pub fn resize_triangle(&self, new_w: u32, new_h: u32) -> Self {
        if new_w == self.width && new_h == self.height {
            return self.clone();
        }
        if self.width == 0 || self.height == 0 || new_w == 0 || new_h == 0 {
            return Self::new(new_w, new_h);
        }
        let data = resize_triangle_channels(&self.data, self.width, self.height, new_w, new_h, 1);
        Self {
            width: new_w,
            height: new_h,
            data,
        }
    }
}

fn build_triangle_taps(src_len: usize, dst_len: usize) -> (Vec<(usize, Vec<f32>)>, Vec<f32>) {
    let scale = src_len as f32 / dst_len as f32;
    let kscale = scale.max(1.0);
    let support = kscale;
    let mut table = Vec::with_capacity(dst_len);
    let mut scratch = Vec::new();
    for i in 0..dst_len {
        let center = (i as f32 + 0.5) * scale - 0.5;
        let lo = (center - support).floor().max(0.0) as isize;
        let hi = (center + support).ceil().min((src_len - 1) as f32) as isize;
        let mut weights = Vec::with_capacity((hi - lo + 1).max(1) as usize);
        let mut sum = 0.0_f32;
        for s in lo..=hi {
            let x = (s as f32 - center).abs() / kscale;
            let w = (1.0 - x).max(0.0);
            weights.push(w);
            sum += w;
        }
        if sum > 0.0 {
            let inv = 1.0 / sum;
            for w in &mut weights {
                *w *= inv;
            }
        } else {
            weights.clear();
            weights.push(1.0);
            table.push((
                center.round().clamp(0.0, (src_len - 1) as f32) as usize,
                weights,
            ));
            continue;
        }
        table.push((lo as usize, weights));
    }
    scratch.clear();
    (table, scratch)
}

fn resize_triangle_channels(
    src: &[u8],
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
    channels: usize,
) -> Vec<u8> {
    let sw = src_w as usize;
    let sh = src_h as usize;
    let dw = dst_w as usize;
    let dh = dst_h as usize;

    let (x_taps, _) = build_triangle_taps(sw, dw);
    let (y_taps, _) = build_triangle_taps(sh, dh);

    // Horizontal pass into f32 scratch buffer.
    let mut horiz = vec![0.0_f32; sh * dw * channels];
    for y in 0..sh {
        let srow = y * sw * channels;
        let hrow = y * dw * channels;
        for (x, (start, weights)) in x_taps.iter().enumerate() {
            let mut acc = [0.0_f32; 3];
            for (k, &w) in weights.iter().enumerate() {
                let off = srow + (start + k) * channels;
                for c in 0..channels {
                    acc[c] += f32::from(src[off + c]) * w;
                }
            }
            let out_off = hrow + x * channels;
            horiz[out_off..(channels + out_off)].copy_from_slice(&acc[..channels]);
        }
    }

    // Vertical pass directly into u8 destination.
    let mut out = vec![0_u8; dh * dw * channels];
    for (y, (start, weights)) in y_taps.iter().enumerate() {
        let orow = y * dw * channels;
        for x in 0..dw {
            let mut acc = [0.0_f32; 3];
            for (k, &w) in weights.iter().enumerate() {
                let off = ((start + k) * dw + x) * channels;
                for c in 0..channels {
                    acc[c] += horiz[off + c] * w;
                }
            }
            let out_off = orow + x * channels;
            for c in 0..channels {
                out[out_off + c] = acc[c].round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests;
