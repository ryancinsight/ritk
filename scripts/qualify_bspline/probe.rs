//! Standalone qualification driver linked to the release RITK library.
use consus_io::MemCursor;
use ritk_spatial::Direction;
use ritk_subject::{Curation, Grid, Subject, Target};
use ritk_transform::{
    CompositeTransform, ItkTransformFile, LiveComposite, TransformDescription as R,
};
use std::cell::RefCell;
use std::hint::black_box;

#[cfg(not(target_arch = "wasm32"))]
mod memory;

fn planes(d: usize, n: usize) -> Vec<Vec<f64>> {
    (0..d)
        .rev()
        .map(|c| {
            (0..n)
                .map(|i| {
                    (f64::from(u8::try_from((i * 37 + c * 17) % 251).expect("modulo 251")) - 125.)
                        / 1024.
                })
                .collect()
        })
        .collect()
}
fn build(mode: u32) -> LiveComposite<3> {
    let mut chain = CompositeTransform::new(3);
    let mut dirs = vec![];
    if mode == 1 {
        chain.push(R::Affine {
            matrix: vec![
                1., 0.015625, 0., 0.0625, 0., 1., 0., -0.03125, 0., 0., 1., 0.125, 0., 0., 0., 1.,
            ],
        });
        chain.push(R::DisplacementField {
            dims: vec![6, 7, 8],
            origin: vec![0., -6., 0.],
            spacing: vec![3., 2., 2.],
            components: planes(3, 336),
        });
        dirs.extend([None, None]);
    }
    let dims = if mode == 2 {
        vec![64; 3]
    } else {
        vec![6, 7, 8]
    };
    chain.push(R::BSpline {
        components: planes(3, dims.iter().product()),
        grid_dims: dims,
        grid_origin: vec![10., -4., 3.],
        grid_spacing: vec![2., 1., 0.5],
    });
    dirs.push(Some(Direction::from_rows([
        [0., -1., 0.],
        [0., 0., 1.],
        [1., 0., 0.],
    ])));
    LiveComposite::with_directions(chain, &dirs).expect("fixture")
}
// Verify the actual Consus writer and reader in both runtimes. Use the
// reloaded map for the independent oracle and subsequent timed batches.
fn reload(map: LiveComposite<3>) -> LiveComposite<3> {
    let mut subject = Subject::new("synthetic").expect("subject");
    subject.add_agent("analyst", "reader").expect("agent");
    for id in ["before", "after"] {
        subject.add_timepoint(id, id).expect("timepoint");
        subject
            .add_grid(
                id,
                Grid {
                    frame: id.into(),
                    timepoint: id.into(),
                    dims: vec![6, 7, 8],
                    origin: vec![0., -6., 0.],
                    spacing: vec![3., 2., 2.],
                    direction: Direction::from_rows([[0., 0., 1.], [0., 1., 0.], [1., 0., 0.]]),
                },
            )
            .expect("grid");
        subject.add_image(id, id, vec![1.; 336]).expect("image");
    }
    subject
        .add_mapping("chain", "before", "after", map.clone())
        .expect("mapping");
    subject
        .add_points("mark", "before", "analyst", vec![6., -3., 6.])
        .expect("points");
    subject
        .record(Curation {
            agent: "analyst".into(),
            target: Target::Mapping("chain".into()),
            action: "reviewed".into(),
        })
        .expect("curation");
    let encoded = subject.write(MemCursor::new()).expect("encode subject");
    let decoded = Subject::<3>::read(encoded, 1 << 20).expect("decode subject");
    assert!(subject.timepoints().eq(decoded.timepoints()));
    assert_eq!(subject.agent("analyst"), decoded.agent("analyst"));
    assert_eq!(subject.points("mark"), decoded.points("mark"));
    assert_eq!(subject.history(), decoded.history());
    let edge = decoded.mapping("chain").expect("edge");
    assert_eq!((edge.from.as_str(), edge.to.as_str()), ("before", "after"));
    for id in ["before", "after"] {
        assert_eq!(subject.image(id), decoded.image(id));
        assert_eq!(
            subject.grid(id).expect("source grid"),
            decoded.grid(id).expect("decoded grid")
        );
    }
    // Exercise standalone ITK codecs in both targets, outside the timed loop.
    let file = ItkTransformFile::from_live(&edge.map).expect("ITK records");
    let bytes = file.write_h5(MemCursor::new()).expect("ITK HDF5");
    let raw = ItkTransformFile::read_h5(bytes, 4096).expect("read ITK HDF5");
    assert_eq!(raw, file);
    let text = raw.to_tfm_string();
    let parsed = ItkTransformFile::from_tfm_str(&text).expect("read TFM");
    assert_eq!(parsed, file);
    let imported = parsed.into_live::<3>().expect("ITK evaluation");
    let planar = ItkTransformFile::from_live(&planar()).expect("2D B-spline");
    let mut mat = Vec::new();
    planar.write_mat(&mut mat).expect("MAT v4");
    assert_eq!(
        ItkTransformFile::from_mat(&mat).expect("read MAT v4"),
        planar
    );
    for i in 0..1024 {
        let p = [
            6. + f64::from(i % 17) / 8.,
            -3. + f64::from(i % 19) / 16.,
            6. + f64::from(i % 23) / 8.,
        ];
        assert_eq!(
            map.map_point(p).map(f64::to_bits),
            imported.map_point(p).map(f64::to_bits)
        );
        assert_eq!(
            map.map_point(p).map(f64::to_bits),
            edge.map.map_point(p).map(f64::to_bits)
        );
    }
    edge.map.clone()
}

fn planar() -> LiveComposite<2> {
    let mut c = CompositeTransform::new(2);
    c.push(R::BSpline {
        grid_dims: vec![7, 8],
        grid_origin: vec![0., 0.],
        grid_spacing: vec![1., 1.],
        components: planes(2, 56),
    });
    c.into_live().expect("planar")
}
thread_local! {
    static T:RefCell<Option<LiveComposite<3>>>=const{RefCell::new(None)};
    static P:LiveComposite<2>=planar();
}
#[unsafe(no_mangle)]
pub extern "C" fn setup(mode: u32) {
    let map = build(mode);
    T.with(|t| *t.borrow_mut() = Some(if mode == 1 { reload(map) } else { map }))
}
#[unsafe(no_mangle)]
pub extern "C" fn coord(axis: usize, x: f64, y: f64, z: f64) -> f64 {
    T.with(|t| t.borrow().as_ref().expect("setup").map_point([x, y, z])[axis])
}
#[unsafe(no_mangle)]
pub extern "C" fn xy(axis: usize, x: f64, y: f64) -> f64 {
    P.with(|p| p.map_point([x, y])[axis])
}
#[unsafe(no_mangle)]
pub extern "C" fn run(n: u32, mode: u32) -> f64 {
    T.with(|t| {
        let t = t.borrow();
        let map = t.as_ref().expect("setup");
        let mut sum = 0.;
        for i in 0..n {
            let f = |k: u32| f64::from(i.wrapping_mul(k) % 65536) / 65536.;
            let span = if mode == 2 { 60. } else { 2.5 };
            let q = black_box(map.map_point(black_box([
                8.75 - span * f(4931),
                -3.375 + 0.5 * span * f(7919),
                5.5 + 2. * span * f(3079),
            ])));
            sum += q[0] + q[1] + q[2];
        }
        sum
    })
}
#[cfg(not(target_arch = "wasm32"))]
fn main() -> std::io::Result<()> {
    use memory::{CALLS, LIVE, PEAK};
    use std::io::Write;
    use std::{sync::atomic::Ordering::Relaxed, time::Instant};
    let mut out = std::io::stdout().lock();
    if let Some(path) = std::env::args().nth(1) {
        let rows = std::fs::read_to_string(path).expect("oracle file");
        let mut last = 99;
        for line in rows.lines() {
            let mut fields = line.split_whitespace();
            let mode: u32 = fields.next().expect("mode").parse().expect("integer mode");
            let [x, y, z] = std::array::from_fn(|_| {
                fields
                    .next()
                    .expect("coordinate")
                    .parse::<f64>()
                    .expect("number")
            });
            assert!(fields.next().is_none());
            if last != mode {
                setup(mode);
                last = mode;
            }
            if mode == 3 {
                writeln!(out, "{} {} 0", xy(0, x, y), xy(1, x, y))?;
            } else {
                writeln!(
                    out,
                    "{} {} {}",
                    coord(0, x, y, z),
                    coord(1, x, y, z),
                    coord(2, x, y, z)
                )?;
            }
        }
        return out.flush();
    }
    for mode in 0..3 {
        T.with(|t| *t.borrow_mut() = None);
        let before = LIVE.load(Relaxed);
        PEAK.store(before, Relaxed);
        setup(mode);
        let retained = LIVE.load(Relaxed) - before;
        let peak = PEAK.load(Relaxed) - before;
        let n = 200000;
        let sum = run(n, mode);
        let mut samples = [0.; 11];
        let calls = CALLS.load(Relaxed);
        for ns in &mut samples {
            let start = Instant::now();
            let result = run(n, mode);
            *ns = start.elapsed().as_secs_f64() * 1e9 / f64::from(n);
            assert_eq!(sum.to_bits(), result.to_bits());
        }
        let allocs = CALLS.load(Relaxed) - calls;
        writeln!(out, "mode={mode} n={n} checksum={sum} peak_bytes={peak} retained_bytes={retained} calls={allocs} ns_per_point={samples:?}")?;
        assert_eq!(allocs, 0);
    }
    out.flush()
}
