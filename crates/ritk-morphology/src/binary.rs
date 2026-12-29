//! Binary volume operations on dense [x, y, z] arrays with contiguous z.
//! Radii are in native voxels, independent of physical voxel spacing.

fn count(d: [usize; 3]) -> Option<usize> {
    d.into_iter()
        .try_fold(1usize, usize::checked_mul)
        .filter(|&n| n > 0)
}

/// Keep the largest 26-connected component of the requested label. The return
/// mask uses one for members. Equal sizes resolve to the earliest flat index.
/// Scan whole runs along z, avoiding a work item per voxel on solid objects.
pub fn largest_26(input: &[u8], dims: [usize; 3], label: u8) -> Option<Vec<u8>> {
    if count(dims)? != input.len() {
        return None;
    }
    let [nx, ny, nz] = dims;
    let mut seen = vec![false; input.len()];
    let mut best = Vec::new();
    let mut largest = 0;
    let mut runs = Vec::new();
    for i in 0..input.len() {
        if seen[i] || input[i] != label {
            continue;
        }
        runs.clear();
        let grow = |p: usize, seen: &mut [bool]| {
            let row = p / nz * nz;
            let mut start = p;
            while start > row && input[start - 1] == label {
                start -= 1;
            }
            let mut end = p + 1;
            while end < row + nz && input[end] == label {
                end += 1;
            }
            seen[start..end].fill(true);
            (start, end)
        };
        runs.push(grow(i, &mut seen));
        let mut size = 0;
        let mut cursor = 0;
        while cursor < runs.len() {
            let (a, b) = runs[cursor];
            cursor += 1;
            size += b - a;
            let x = a / nz / ny;
            let y = a / nz % ny;
            let left = (a % nz).saturating_sub(1);
            let right = (b - a / nz * nz + 1).min(nz);
            for u in x.saturating_sub(1)..=(x + 1).min(nx - 1) {
                for v in y.saturating_sub(1)..=(y + 1).min(ny - 1) {
                    if (u, v) == (x, y) {
                        continue;
                    }
                    let row = (u * ny + v) * nz;
                    let mut p = row + left;
                    while p < row + right {
                        if !seen[p] && input[p] == label {
                            let run = grow(p, &mut seen);
                            runs.push(run);
                            p = run.1;
                        } else {
                            p += 1;
                        }
                    }
                }
            }
        }
        if size > largest {
            largest = size;
            core::mem::swap(&mut runs, &mut best);
        }
    }
    let mut out = vec![0; input.len()];
    for (a, b) in best {
        out[a..b].fill(1);
    }
    Some(out)
}

// Separable 1D squared Euclidean distance transform (Felzenszwalb &
// Huttenlocher parabolic lower envelope). Exact for all values < 255; values
// saturated at 255 stay >= 255 because `square <= 225 < 255` for radius <= 15.
fn edt_1d_sat(f: &[u8], out: &mut [u8], v: &mut [usize], z: &mut [f64]) {
    let n = f.len();
    if n == 0 {
        return;
    }
    let mut k = 0usize;
    let mut have = false;
    for q in 0..n {
        let fq = f[q];
        if fq == u8::MAX {
            continue;
        }
        if !have {
            v[0] = q;
            z[0] = f64::NEG_INFINITY;
            z[1] = f64::INFINITY;
            k = 0;
            have = true;
            continue;
        }
        let fq64 = fq as f64;
        let q64 = q as f64;
        let mut s;
        loop {
            let p = v[k];
            let fp64 = f[p] as f64;
            let p64 = p as f64;
            s = ((fq64 + q64 * q64) - (fp64 + p64 * p64)) / (2.0 * (q64 - p64));
            if s > z[k] || k == 0 {
                break;
            }
            k -= 1;
        }
        if s > z[k] {
            k += 1;
            v[k] = q;
            z[k] = s;
            z[k + 1] = f64::INFINITY;
        } else {
            v[0] = q;
            z[0] = f64::NEG_INFINITY;
            z[1] = f64::INFINITY;
        }
    }
    if !have {
        out.fill(u8::MAX);
        return;
    }
    let mut idx = 0usize;
    for (q, dst) in out.iter_mut().enumerate() {
        let q64 = q as f64;
        while z[idx + 1] < q64 {
            idx += 1;
        }
        let p = v[idx];
        let diff = q as i64 - p as i64;
        let val = f[p] as i64 + diff * diff;
        *dst = val.min(u8::MAX as i64) as u8;
    }
}

// Both passes start from binary costs (zero or infinity). The first axis
// needs only the nearest seed in each direction. Saturating distances above
// 255 cannot affect any result because the largest supported radius is 15.
fn binary_line(row: &mut [u8]) {
    let mut distance = u8::MAX;
    for value in row.iter_mut() {
        distance = if *value == 0 {
            0
        } else {
            distance.saturating_add(1)
        };
        *value = distance;
    }
    distance = u8::MAX;
    for value in row.iter_mut().rev() {
        distance = (*value).min(distance.saturating_add(1));
        *value = distance.saturating_mul(distance);
    }
}

// Only the strided Y axis needs per-shard heap scratch.
struct Scratch {
    lines: Vec<u8>,
    sites: Vec<usize>,
    breaks: Vec<f64>,
}

impl Scratch {
    fn new(n: usize) -> Self {
        Self {
            lines: vec![0; 2 * n],
            sites: vec![0; n],
            breaks: vec![0.0; n + 1],
        }
    }

    fn plane(&mut self, plane: &mut [u8], ny: usize, nz: usize) {
        let (line_in, line_out) = self.lines.split_at_mut(ny);
        let v = self.sites.as_mut_slice();
        let z = self.breaks.as_mut_slice();
        // Z axis (contiguous rows)
        for row in plane.chunks_exact_mut(nz) {
            if row.iter().all(|&x| x == u8::MAX) {
                continue;
            }
            binary_line(row);
        }
        // Y axis (stride nz)
        for k in 0..nz {
            let mut any = false;
            for j in 0..ny {
                let val = plane[j * nz + k];
                line_in[j] = val;
                if val != u8::MAX {
                    any = true;
                }
            }
            if !any {
                continue;
            }
            edt_1d_sat(&line_in[..ny], &mut line_out[..ny], v, z);
            for j in 0..ny {
                plane[j * nz + k] = line_out[j];
            }
        }
    }
}

type PlanePass = fn(&mut [u8], usize, usize);

#[cfg(not(feature = "parallel"))]
fn serial_planes(data: &mut [u8], ny: usize, nz: usize) {
    let mut scratch = Scratch::new(ny);
    for plane in data.chunks_exact_mut(ny * nz) {
        scratch.plane(plane, ny, nz);
    }
}

#[cfg(feature = "parallel")]
fn planes_with<P: moirai_parallel::ExecutionPolicy>(data: &mut [u8], ny: usize, nz: usize) {
    moirai_parallel::for_each_chunk_mut_with_state::<P, _, _, _, _>(
        data,
        ny * nz,
        || Scratch::new(ny),
        |state, plane| state.plane(plane, ny, nz),
    );
}

// Each YZ cost c covers the interval |dx|² <= square - c on the last
// axis. Store reach plus one so zero denotes an empty interval. A forward
// sweep marks hits in bit 7 and keeps the local reach (at most 16) below it
// for the reverse sweep. No X-line transposes or volume-sized hit mask.
fn finish_x(data: &mut [u8], stride: usize, square: u8, hit: u8, miss: u8) {
    const TILE: usize = 2048;
    const HIT: u8 = 0x80;
    let mut reach = [0u8; 256];
    for dx in 0..=15u8 {
        let Some(limit) = square.checked_sub(dx * dx) else {
            break;
        };
        reach[..=usize::from(limit)].fill(dx + 1);
    }

    // Adjacent columns share cache lines. Each tile reuses this bounded
    // array, independent of the number of X planes.
    let mut carry = [0u8; TILE];
    for start in (0..stride).step_by(TILE) {
        let width = TILE.min(stride - start);
        let active = &mut carry[..width];
        active.fill(0);
        for plane in data.chunks_exact_mut(stride) {
            for (state, cost) in active.iter_mut().zip(&mut plane[start..][..width]) {
                let local = reach[usize::from(*cost)];
                *state = state.saturating_sub(1).max(local);
                *cost = local | (u8::from(*state != 0) << 7);
            }
        }
        active.fill(0);
        for plane in data.chunks_exact_mut(stride).rev() {
            for (state, cost) in active.iter_mut().zip(&mut plane[start..][..width]) {
                *state = state.saturating_sub(1).max(*cost & !HIT);
                *cost = if (*cost & HIT) | *state != 0 {
                    hit
                } else {
                    miss
                };
            }
        }
    }
}

/// Padded spherical closing. An open erosion ball excludes points *exactly*
/// on the radius, as in the Registered 1.13 labelmap convention. A closed
/// erosion ball gives the usual symmetric closing. Valid radii are 1..=15.
pub fn close_ball(
    input: &[u8],
    dims: [usize; 3],
    radius: usize,
    open_erosion: bool,
) -> Option<Vec<u8>> {
    #[cfg(feature = "parallel")]
    {
        // Keep the existing crossover in padded voxels for legacy callers.
        close_ball_with::<moirai_parallel::AdaptiveWithThreshold<131_072>>(
            input,
            dims,
            radius,
            open_erosion,
        )
    }
    #[cfg(not(feature = "parallel"))]
    {
        close_ball_impl(input, dims, radius, open_erosion, serial_planes)
    }
}

/// Like [`close_ball`], with a caller-selected Moirai policy for the Y/Z passes.
///
/// Enabled by the default `parallel` feature. Use `moirai_parallel::Sequential`
/// to avoid nested dispatch in an already parallel batch. Browser Wasm always
/// executes inline, even if the requested policy would start workers.
#[cfg(feature = "parallel")]
pub fn close_ball_with<P: moirai_parallel::ExecutionPolicy>(
    input: &[u8],
    dims: [usize; 3],
    radius: usize,
    open_erosion: bool,
) -> Option<Vec<u8>> {
    let planes: PlanePass = if cfg!(all(target_family = "wasm", target_os = "unknown")) {
        planes_with::<moirai_parallel::Sequential>
    } else {
        planes_with::<P>
    };
    close_ball_impl(input, dims, radius, open_erosion, planes)
}

fn close_ball_impl(
    input: &[u8],
    dims: [usize; 3],
    radius: usize,
    open_erosion: bool,
    planes: PlanePass,
) -> Option<Vec<u8>> {
    if !(1..=15).contains(&radius) || count(dims)? != input.len() {
        return None;
    }
    let [x, y, z] = dims;
    let padded = [
        x.checked_add(2 * radius)?,
        y.checked_add(2 * radius)?,
        z.checked_add(2 * radius)?,
    ];
    let mut d = vec![255; count(padded)?];
    let row = |i: usize| ((i / y + radius) * padded[1] + (i % y + radius)) * padded[2] + radius;
    for (i, line) in input.chunks_exact(z).enumerate() {
        for (&val, dist) in line.iter().zip(&mut d[row(i)..][..z]) {
            if val != 0 {
                *dist = 0;
            }
        }
    }
    let sq = (radius * radius) as u8;
    let [_, ny, nz] = padded;
    // Each synchronous plane pass joins before X reads across planes.
    // Dilation hits become infinite costs for the background transform.
    planes(&mut d, ny, nz);
    finish_x(&mut d, ny * nz, sq, 255, 0);
    planes(&mut d, ny, nz);
    let erosion = sq - u8::from(open_erosion);
    finish_x(&mut d, ny * nz, erosion, 0, 1);

    // Each destination ends before the next source row. Compact in place
    // and release the halo, especially for thin inputs with large radii.
    for i in 0..x * y {
        let start = row(i);
        d.copy_within(start..start + z, i * z);
    }
    d.truncate(input.len());
    d.shrink_to_fit();
    Some(d)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn runs_connect_diagonals_but_do_not_wrap() {
        let mut input = vec![0; 64];
        for i in [0, 21, 42, 43, 15] {
            input[i] = 1;
        }
        let out = largest_26(&input, [4, 4, 4], 1).expect("valid dimensions");
        assert_eq!(out.iter().sum::<u8>(), 4);
        assert_eq!(out[15], 0);
        assert!(largest_26(&input, [4, 4, 5], 1).is_none());
    }
    #[test]
    fn ball_closes_holes_without_losing_cropped_planes() {
        let mut m = vec![1; 7 * 7 * 7];
        m[171] = 0;
        let out = close_ball(&m, [7; 3], 2, false).expect("valid radius");
        assert!(out.iter().all(|&v| v == 1));
        m.fill(0);
        m[171] = 1;
        assert_eq!(close_ball(&m, [7; 3], 2, false).expect("valid radius"), m);
        assert!(close_ball(&m, [7; 3], 16, true).is_none());
        assert_eq!(
            close_ball(&m, [7; 3], 1, true)
                .expect("valid radius")
                .iter()
                .sum::<u8>(),
            7
        );
    }

    #[test]
    fn binary_distances_saturate_across_long_seedless_runs() {
        let mut row = [255; 600];
        row[7] = 0;
        row[590] = 0;
        binary_line(&mut row);
        for (i, &value) in row.iter().enumerate() {
            let distance = i.abs_diff(7).min(i.abs_diff(590));
            assert_eq!(value, (distance * distance).min(255) as u8);
        }
    }

    #[test]
    fn final_axis_matches_direct_search_across_partial_tiles() {
        let stride = 4099;
        let nx = 37usize;
        let costs: Vec<u8> = (0..nx * stride)
            .map(|i| ((i * 73 + i / 11) % 256) as u8)
            .collect();
        for square in [0, 1, 8, 9, 224, 225] {
            let mut result = costs.clone();
            finish_x(&mut result, stride, square, 1, 0);
            for (i, &actual) in result.iter().enumerate() {
                let expected = (0..nx).any(|x| {
                    let dx = x.abs_diff(i / stride);
                    let cost = costs[x * stride + i % stride];
                    dx * dx + usize::from(cost) <= usize::from(square)
                });
                assert_eq!(actual, u8::from(expected), "index={i}, square={square}");
            }
        }
    }

    fn within_ref(mut d: Vec<u8>, dims: [usize; 3], radius: usize, square: u8) -> Vec<u8> {
        let mut next = vec![255; d.len()];
        let mut stride = 1;
        for n in dims.into_iter().rev() {
            let block = n * stride;
            next.copy_from_slice(&d);
            for k in 1..=radius.min(n - 1) {
                let cost = (k * k) as u8;
                for (src, dst) in d.chunks_exact(block).zip(next.chunks_exact_mut(block)) {
                    let shift = k * stride;
                    let length = block - shift;
                    for (s, t) in src[shift..].iter().zip(&mut dst[..length]) {
                        *t = (*t).min(s.saturating_add(cost));
                    }
                    for (s, t) in src[..length].iter().zip(&mut dst[shift..]) {
                        *t = (*t).min(s.saturating_add(cost));
                    }
                }
            }
            core::mem::swap(&mut d, &mut next);
            stride = block;
        }
        for x in &mut d {
            *x = u8::from(*x <= square);
        }
        d
    }

    fn close_ball_ref(
        input: &[u8],
        dims: [usize; 3],
        radius: usize,
        open_erosion: bool,
    ) -> Vec<u8> {
        let [x, y, z] = dims;
        let padded = [x + 2 * radius, y + 2 * radius, z + 2 * radius];
        let mut d = vec![255; padded[0] * padded[1] * padded[2]];
        let row = |i: usize| ((i / y + radius) * padded[1] + (i % y + radius)) * padded[2] + radius;
        for (i, line) in input.chunks_exact(z).enumerate() {
            for (&val, dist) in line.iter().zip(&mut d[row(i)..][..z]) {
                if val != 0 {
                    *dist = 0;
                }
            }
        }
        let sq = (radius * radius) as u8;
        let mut expanded = within_ref(d, padded, radius, sq);
        for v in &mut expanded {
            *v = if *v == 0 { 0 } else { 255 };
        }
        let border = within_ref(expanded, padded, radius, sq - u8::from(open_erosion));
        let mut output = Vec::with_capacity(input.len());
        for i in 0..x * y {
            output.extend(border[row(i)..][..z].iter().map(|v| 1 - v));
        }
        output
    }

    #[test]
    fn edt_close_ball_matches_reference_all_radii() {
        let dims = [9, 11, 13];
        let mut seed = 0x1234_5678_9abc_def0u64;
        let input: Vec<u8> = (0..dims[0] * dims[1] * dims[2])
            .map(|_| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                u8::from((seed >> 60) < 3)
            })
            .collect();
        for radius in 1..=15 {
            for open_erosion in [false, true] {
                let got = close_ball(&input, dims, radius, open_erosion).expect("valid radius");
                let exp = close_ball_ref(&input, dims, radius, open_erosion);
                assert_eq!(
                    got, exp,
                    "mismatch for radius={radius} open_erosion={open_erosion}"
                );
            }
        }
    }
}
