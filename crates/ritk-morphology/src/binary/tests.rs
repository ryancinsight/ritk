use super::{binary_line, close_ball, finish_x, largest_26};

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

fn close_ball_shift_reference(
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
            let exp = close_ball_shift_reference(&input, dims, radius, open_erosion);
            assert_eq!(
                got, exp,
                "mismatch for radius={radius} open_erosion={open_erosion}"
            );
        }
    }
}
