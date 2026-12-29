//! Direct lattice-ball oracle independent of the separable EDT and its padding.
use ritk_morphology::binary::close_ball;
use std::collections::HashSet;

fn ball(r: i32, open: bool) -> Vec<[i32; 3]> {
    let mut offsets = Vec::new();
    for x in -r..=r {
        for y in -r..=r {
            for z in -r..=r {
                let squared = x * x + y * y + z * z;
                if squared < r * r || (!open && squared == r * r) {
                    offsets.push([x, y, z]);
                }
            }
        }
    }
    offsets
}

fn direct(input: &[u8], [_, y, z]: [usize; 3], r: usize, open: bool) -> Vec<u8> {
    let point = |i: usize| [(i / y / z) as i32, (i / z % y) as i32, (i % z) as i32];
    let add = |[a, b, c]: [i32; 3], [u, v, w]: [i32; 3]| [a + u, b + v, c + w];
    let mut expanded = HashSet::new();
    let dilation = ball(r as i32, false);
    for (i, &value) in input.iter().enumerate() {
        if value != 0 {
            expanded.extend(dilation.iter().map(|&delta| add(point(i), delta)));
        }
    }
    let erosion = ball(r as i32, open);
    (0..input.len())
        .map(|i| u8::from(erosion.iter().all(|&d| expanded.contains(&add(point(i), d)))))
        .collect()
}

fn check(input: &[u8], dims: [usize; 3], radius: usize) {
    for open in [false, true] {
        let expected = direct(input, dims, radius, open);
        assert_eq!(
            close_ball(input, dims, radius, open).as_deref(),
            Some(expected.as_slice()),
            "{dims:?}, r={radius}, open={open}"
        );
    }
}

#[test]
fn every_two_cube_mask_and_all_radii_on_a_thin_domain() {
    for bits in 0..=u8::MAX {
        let input: [u8; 8] = std::array::from_fn(|i| (bits >> i) & 1);
        check(&input, [2; 3], 1);
        check(&input, [2; 3], 2);
    }
    for r in 1..=15 {
        check(&[7, 0, 0, 255, 0, 1], [1, 2, 3], r);
    }
}

#[test]
fn invalid_inputs_still_return_none() {
    for (dims, r) in [([0, 1, 1], 1), ([usize::MAX, 2, 1], 1), ([1; 3], 1)] {
        assert!(close_ball(&[], dims, r, false).is_none());
    }
    for r in [0, 16, usize::MAX] {
        assert!(close_ball(&[1], [1; 3], r, true).is_none());
    }
}
