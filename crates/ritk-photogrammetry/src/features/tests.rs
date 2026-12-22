use super::*;
use std::cell::Cell;

#[test]
fn rolling_flow_matches_retained_pyramids_and_holds_only_one_pair() {
    struct Tracked<'a> {
        levels: &'a [Plane],
        live: &'a Cell<usize>,
    }
    impl AsRef<[Plane]> for Tracked<'_> {
        fn as_ref(&self) -> &[Plane] {
            self.levels
        }
    }
    impl Drop for Tracked<'_> {
        fn drop(&mut self) {
            self.live.set(self.live.get() - 1);
        }
    }
    // Odd dimensions exercise each half-resolution rounding step. The
    // last image revisits the first, exercising nonadjacent matching.
    let images: Vec<_> = (0u32..=10)
        .map(|i| {
            let offset = i.min(10 - i);
            RgbImage::from_fn(225, 235, |x, y| {
                let (x, y) = (x + 10 - 2 * offset, y + 5 - offset);
                let v = ((x * x + 7 * y * y) % 253) as u8;
                [v, v / 2, v]
            })
        })
        .collect();
    let retained: Vec<_> = images.iter().map(|im| pyramid(im, 5)).collect();
    let live = Cell::new(0usize);
    let calls = Cell::new(0usize);
    let eager = match_with_flow(&images, &|| false, &|_| {}, |i| {
        assert_eq!(calls.get(), i);
        calls.set(i + 1);
        live.set(live.get() + 1);
        assert!(live.get() <= 2);
        Tracked {
            levels: &retained[i],
            live: &live,
        }
    })
    .expect("rolling tracking succeeds");
    assert_eq!(live.get(), 0);
    assert_eq!(calls.get(), images.len());
    assert!(!eager.is_empty());
    let rolling = match_orbit(&images, &|| false, &|_| {}).expect("match_orbit succeeds");
    assert_eq!(rolling, eager);
}

#[test]
fn translation() {
    let mut a = RgbImage::new(224, 224);
    let mut b = a.clone();
    for x in 0..210 {
        for y in 0..210 {
            let p = [((x * x + 7 * y * y) % 253) as u8; 3];
            a.put_pixel(x, y, p);
            b.put_pixel(x + 5, y + 3, p);
        }
    }
    let q = follow(
        &pyramid(&a, 5),
        &pyramid(&b, 5),
        [90., 104.],
        [95., 107.],
        1,
    )
    .expect("translation follow succeeds");
    assert!(sq(q, [95., 107.]) < 0.01);
}
