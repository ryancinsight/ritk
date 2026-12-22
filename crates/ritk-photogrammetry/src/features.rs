//! Correspondences for a handheld orbit around a moving subject.
//! Coarse, contrast-normalised gradient descriptors bridge revisits. A
//! bidirectional pyramid tracker fills in short baselines between them.
use crate::raster::RgbImage;
use moirai_parallel::{map_collect_with, Parallel};
type Pixel = [f64; 2];
/// Ordered sequence of `(view_index, pixel)` observations forming a feature track.
pub type Track = Vec<(usize, Pixel)>;
struct Plane {
    w: usize,
    h: usize,
    v: Vec<f32>,
}
impl Plane {
    fn at(&self, x: usize, y: usize) -> f32 {
        self.v[y * self.w + x]
    }
    #[inline]
    fn interp(&self, x: f32, y: f32) -> f32 {
        let i = x as usize;
        let j = y as usize;
        let a = x - i as f32;
        let b = y - j as f32;
        (self.at(i, j) * (1. - a) + self.at(i + 1, j) * a) * (1. - b)
            + (self.at(i, j + 1) * (1. - a) + self.at(i + 1, j + 1) * a) * b
    }
    fn half(&self) -> Self {
        let w = self.w / 2;
        let h = self.h / 2;
        let mut v = vec![0.; w * h];
        for y in 1..h - 1 {
            for x in 1..w - 1 {
                let mut sum = 0.;
                for dy in 0..3 {
                    let i = (2 * y + dy - 1) * self.w + 2 * x;
                    sum += (self.v[i - 1] + self.v[i] * 2. + self.v[i + 1])
                        * if dy == 1 { 2. } else { 1. };
                }
                v[y * w + x] = sum / 16.;
            }
        }
        Self { w, h, v }
    }
}
struct Key {
    p: Pixel,
    d: [u8; 128],
    score: f32,
}
struct FrameKeys {
    keys: Vec<Key>,
}
fn region(x: f64, y: f64) -> bool {
    ((x - 0.5) / 0.306).powi(2) + ((y - 0.468) / 0.256).powi(2) < 1. && y < 0.674
}
fn descriptor(a: &Plane, x: usize, y: usize) -> [u8; 128] {
    let mut d = [0f32; 128];
    for j in 0..20 {
        for i in 0..20 {
            let xx = x + i - 10;
            let yy = y + j - 10;
            let dx = a.at(xx + 1, yy) - a.at(xx - 1, yy);
            let dy = a.at(xx, yy + 1) - a.at(xx, yy - 1);
            let u = (dy.atan2(dx) * 4. / std::f32::consts::PI) + 4.;
            let bin = u as usize;
            let t = u - bin as f32;
            let r = (i as f32 - 9.5).powi(2) + (j as f32 - 9.5).powi(2);
            let m = (dx * dx + dy * dy).sqrt() / (64. + r);
            let cell = ((j / 5) * 4 + i / 5) * 8;
            d[cell + (bin & 7)] += m * (1. - t);
            d[cell + ((bin + 1) & 7)] += m * t;
        }
    }
    let sum = d.iter().sum::<f32>().max(1e-8);
    d.map(|v| ((v / sum).sqrt() * 400.).round() as u8)
}
// Keep the same f32 luminance and downsampling in both passes. Descriptor
// matching uses four levels, while the flow tracker can use a fifth.
fn pyramid(im: &RgbImage, count: usize) -> Vec<Plane> {
    let mut levels = Vec::with_capacity(count);
    levels.push(Plane {
        w: im.width() as usize,
        h: im.height() as usize,
        v: im
            .pixels()
            .map(|p| (p[0] as f32 + 2. * p[1] as f32 + p[2] as f32) * 0.25)
            .collect(),
    });
    for _ in 1..count {
        levels.push(levels.last().expect("pyramid has base level").half());
    }
    levels
}
impl FrameKeys {
    fn new(im: &RgbImage) -> Self {
        let levels = pyramid(im, 4);
        let mut keys = vec![];
        for (oct, a) in levels.iter().enumerate() {
            let mut peaks = Vec::new();
            let scale = (1 << oct) as f64;
            let pitch = if oct == 0 { 13 } else { 9 };
            for y0 in (12..a.h - 12).step_by(pitch) {
                for x0 in (12..a.w - 12).step_by(pitch) {
                    if !region(x0 as f64 / a.w as f64, y0 as f64 / a.h as f64) {
                        continue;
                    }
                    let mut best = (12f32, 0, 0);
                    for y in (y0..(y0 + pitch).min(a.h - 12)).step_by(2) {
                        for x in (x0..(x0 + pitch).min(a.w - 12)).step_by(2) {
                            let (mut xx, mut xy, mut yy) = (0., 0., 0.);
                            for j in y - 2..=y + 2 {
                                for i in x - 2..=x + 2 {
                                    let u = a.at(i + 1, j) - a.at(i - 1, j);
                                    let v = a.at(i, j + 1) - a.at(i, j - 1);
                                    xx += u * u;
                                    xy += u * v;
                                    yy += v * v;
                                }
                            }
                            let score = (xx * yy - xy * xy) / (xx + yy + 0.01);
                            if score > best.0 {
                                best = (score, x, y);
                            }
                        }
                    }
                    if best.1 != 0 {
                        peaks.push(best);
                    }
                }
            }
            peaks.sort_by(|a, b| b.0.total_cmp(&a.0));
            let mut counts = [0; 80];
            for (score, x, y) in peaks {
                let n = &mut counts[(y * 8 / a.h) * 10 + x * 10 / a.w];
                if *n >= [18, 14, 8, 5][oct] {
                    continue;
                }
                *n += 1;
                keys.push(Key {
                    p: [x as f64 * scale, y as f64 * scale],
                    d: descriptor(a, x, y),
                    score,
                });
            }
        }
        Self { keys }
    }
}
fn sq(a: Pixel, b: Pixel) -> f64 {
    (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)
}
fn shift(a: Pixel, b: Pixel) -> Pixel {
    [b[0] - a[0], b[1] - a[1]]
}
type Pair = (usize, usize, u32);
fn pair(a: &FrameKeys, b: &FrameKeys, distant: bool) -> Vec<Pair> {
    let mut rows = vec![];
    let mut cols = vec![(u32::MAX, 0); b.keys.len()];
    for (i, p) in a.keys.iter().enumerate() {
        let (mut best, mut idx, mut second) = (u32::MAX, 0, u32::MAX);
        for (j, q) in b.keys.iter().enumerate() {
            if !distant && sq(p.p, q.p) > 380. * 380. {
                continue;
            }
            let limit = second.max(cols[j].0);
            let mut d = 0u32;
            let mut aborted = false;
            for blk in 0..4 {
                let off = blk * 32;
                let mut s = 0u32;
                for m in 0..32 {
                    s += p.d[off + m].abs_diff(q.d[off + m]) as u32;
                }
                d += s;
                if d >= limit {
                    aborted = true;
                    break;
                }
            }
            if aborted {
                continue;
            }
            if d < best {
                second = best;
                best = d;
                idx = j;
            } else if d < second {
                second = d;
            }
            if d < cols[j].0 {
                cols[j] = (d, i);
            }
        }
        if best < 1450 && (best as f32) < (if distant { 0.84 } else { 0.91 }) * second as f32 {
            rows.push((i, idx, best));
        }
    }
    rows.retain(|&(i, j, _)| cols[j].1 == i);
    let coherent = |i: usize, j: usize| {
        let p = a.keys[i].p;
        let q = b.keys[j].p;
        let v = shift(p, q);
        rows.iter()
            .filter(|&&(s, t, _)| {
                let u = a.keys[s].p;
                let dist = sq(p, u);
                dist < 180. * 180.
                    && dist > 16.
                    && sq(v, shift(u, b.keys[t].p)) < 100. + dist * 0.14
            })
            .take(3)
            .count()
            >= if distant { 3 } else { 2 }
    };
    let out: Vec<_> = rows
        .iter()
        .copied()
        .filter(|&(i, j, _)| coherent(i, j))
        .collect();
    if distant && out.len() < 14 {
        vec![]
    } else {
        out
    }
}
// Inverse compositional Lucas-Kanade, subtracting local mean to tolerate
// exposure changes. Reject aperture-problem patches and unstable updates.
fn follow(a: &[Plane], b: &[Plane], p: Pixel, seed: Pixel, max: usize) -> Option<Pixel> {
    let mut q = seed;
    for l in (0..=max).rev() {
        let (src, dst) = (&a[l], &b[l]);
        let s = (1 << l) as f64;
        let (x, y) = ((p[0] / s) as f32, (p[1] / s) as f32);
        let (mut u, mut v) = ((q[0] / s) as f32, (q[1] / s) as f32);
        let inside =
            |x: f32, y: f32| x >= 7. && y >= 7. && x < src.w as f32 - 8. && y < src.h as f32 - 8.;
        if !inside(x, y) || !inside(u, v) {
            if l == 0 {
                return None;
            }
            continue;
        }
        let mut buf = [[0f32; 3]; 121];
        let (mut sx, mut sy, mut xx, mut yy, mut xy) = (0., 0., 0., 0., 0.);
        for (k, r) in buf.iter_mut().enumerate() {
            let i = x + (k % 11) as f32 - 5.;
            let j = y + (k / 11) as f32 - 5.;
            let gx = (src.interp(i + 1., j) - src.interp(i - 1., j)) * 0.5;
            let gy = (src.interp(i, j + 1.) - src.interp(i, j - 1.)) * 0.5;
            *r = [src.interp(i, j), gx, gy];
            sx += gx;
            sy += gy;
            xx += gx * gx;
            yy += gy * gy;
            xy += gx * gy;
        }
        xx -= sx * sx / 121.;
        yy -= sy * sy / 121.;
        xy -= sx * sy / 121.;
        let det = xx * yy - xy * xy;
        if det < 3. * (xx + yy) + 0.1 {
            if l == 0 {
                return None;
            }
            continue;
        }
        for _ in 0..12 {
            if !inside(u, v) {
                return None;
            }
            let (mut dx, mut dy, mut total, mut err) = (0., 0., 0., 0.);
            for (k, &[z, gx, gy]) in buf.iter().enumerate() {
                let val = z - dst.interp(u + (k % 11) as f32 - 5., v + (k / 11) as f32 - 5.);
                dx += gx * val;
                dy += gy * val;
                total += val;
                err += val * val;
            }
            dx -= sx * total / 121.;
            dy -= sy * total / 121.;
            let du = (yy * dx - xy * dy) / det;
            let dv = (xx * dy - xy * dx) / det;
            if du * du + dv * dv > 36. {
                return None;
            }
            u += du;
            v += dv;
            if du * du + dv * dv < 0.0025 {
                if l == 0 && err - total * total / 121. > 121. * 81. {
                    return None;
                }
                break;
            }
        }
        q = [u as f64 * s, v as f64 * s];
    }
    Some(q)
}
/// Match and track features across an ordered sequence of orbit images.
pub fn match_orbit(
    images: &[RgbImage],
    cancel: &(dyn Fn() -> bool + Sync),
    progress: &dyn Fn(&str),
) -> Result<Vec<Track>, String> {
    match_with_flow(images, cancel, progress, |i| pyramid(&images[i], 5))
}

fn match_with_flow<P: AsRef<[Plane]>>(
    images: &[RgbImage],
    cancel: &(dyn Fn() -> bool + Sync),
    progress: &dyn Fn(&str),
    flow_levels: impl Fn(usize) -> P,
) -> Result<Vec<Track>, String> {
    let Some(first) = images.first() else {
        return Err("Empty orbit".into());
    };
    let (w, h) = first.dimensions();
    if w.min(h) < 192 || images.iter().any(|im| im.dimensions() != (w, h)) {
        return Err("Need a common camera grid of at least 192 pixels".into());
    }
    progress("Extracting multiscale corner descriptors");
    let frames: Vec<_> = map_collect_with::<Parallel, _, _, _>(images, |im| {
        if cancel() {
            Err("Cancelled")
        } else {
            Ok(FrameKeys::new(im))
        }
    })
    .into_iter()
    .collect::<Result<_, _>>()?;
    let n = frames.len();
    progress("Matching overlapping views and revisits");
    let jobs: Vec<_> = (0..n)
        .flat_map(|i| {
            (i + 1..n)
                .filter(move |&j| j - i <= 4 || (j - i >= 10 && i % 2 == 0 && j % 2 == 0))
                .map(move |j| (i, j))
        })
        .collect();
    let pairs: Vec<_> = map_collect_with::<Parallel, _, _, _>(&jobs, |&(i, j)| {
        if cancel() {
            Err("Cancelled")
        } else {
            Ok(pair(&frames[i], &frames[j], j - i > 5))
        }
    })
    .into_iter()
    .collect::<Result<_, _>>()?;
    let mut links = vec![];
    let mut nearby = vec![vec![]; n];
    for ((i, j), edges) in jobs.into_iter().zip(pairs) {
        for (u, v, d) in edges {
            links.push((i, u, j, v, d));
            if j == i + 1 {
                nearby[i].push((frames[i].keys[u].p, frames[j].keys[v].p));
            }
        }
    }
    let sizes: Vec<_> = frames.iter().map(|f| f.keys.len()).collect();
    let mut out: Vec<Track> = crate::tracks::build_tracks(&sizes, &links, 3)
        .into_iter()
        .map(|t| {
            t.into_iter()
                .map(|(i, k)| (i, frames[i].keys[k].p))
                .collect()
        })
        .collect();
    drop(links);
    if n < 2 {
        return Ok(out);
    }
    if cancel() {
        return Err("Cancelled".into());
    }
    // Adjacent frames alone need intensities. Rebuild each pyramid exactly
    // once during tracking and retain just the two in the current pair.
    let mut previous = flow_levels(0);
    let mut active: Vec<Track> = vec![];
    for (i, frame) in frames.into_iter().take(n - 1).enumerate() {
        if cancel() {
            return Err("Cancelled".into());
        }
        if i % 10 == 0 {
            progress(&format!("Tracking subject in view {} of {n}", i + 1));
        }
        let current = flow_levels(i + 1);
        let (a, b) = (previous.as_ref(), current.as_ref());
        let mut used = vec![false; (w as usize / 13 + 1) * (h as usize / 13 + 1)];
        let bin = |p: Pixel| (p[1] as usize / 13) * (w as usize / 13 + 1) + (p[0] as usize / 13);
        for t in &active {
            used[bin(t.last().expect("active track is non-empty").1)] = true;
        }
        for key in &frame.keys {
            if key.score > 20. && !std::mem::replace(&mut used[bin(key.p)], true) {
                active.push(vec![(i, key.p)]);
            }
        }
        let next: Vec<_> = map_collect_with::<Parallel, _, _, _>(&active, |track| {
            let p = track.last().expect("active track is non-empty").1;
            let close = nearby[i]
                .iter()
                .min_by(|a, b| sq(a.0, p).total_cmp(&sq(b.0, p)));
            let (seed, l) = if let Some(&(x, y)) = close.filter(|(x, _)| sq(*x, p) < 14400.) {
                let d = shift(x, y);
                (
                    [p[0] + d[0], p[1] + d[1]],
                    if sq(x, p) < 81. { 1 } else { 3 },
                )
            } else {
                (p, 4)
            };
            let q = follow(a, b, p, seed, l)?;
            if !region(q[0] / w as f64, q[1] / h as f64) {
                return None;
            }
            let back = follow(b, a, q, p, 1)?;
            (sq(back, p) < 1.45).then_some((p, q))
        });
        let mut keep = vec![];
        for (mut t, candidate) in active.into_iter().zip(&next) {
            if let Some((p, q)) = candidate {
                let d = shift(*p, *q);
                if next
                    .iter()
                    .flatten()
                    .filter(|&&(x, y)| {
                        let r = sq(*p, x);
                        r > 16. && r < 9000. && sq(d, shift(x, y)) < 36. + r * 0.18
                    })
                    .take(2)
                    .count()
                    == 2
                {
                    t.push((i + 1, *q));
                    keep.push(t);
                    continue;
                }
            }
            if t.len() >= 3 {
                out.push(t);
            }
        }
        active = keep;
        previous = current;
    }
    out.extend(active.into_iter().filter(|t| t.len() >= 3));
    Ok(out)
}

#[cfg(test)]
mod tests;
