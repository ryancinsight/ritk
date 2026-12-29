// The paired source snapshots include production re-exports and error
// variants beyond the benchmark. Keep diagnostics on the driver itself.
#[expect(
    unused_imports,
    dead_code,
    reason = "extracted baseline registration modules"
)]
mod base;
#[expect(
    unused_imports,
    dead_code,
    reason = "extracted candidate registration modules"
)]
mod classical;
pub mod types;
use leto::Array2;
#[cfg(feature = "count")]
use std::alloc::{GlobalAlloc, Layout, System};
use std::{
    hint::black_box as bb,
    io::{self, Write},
    sync::atomic::{AtomicUsize, Ordering::Relaxed},
    time::Instant,
};
static CALLS: AtomicUsize = AtomicUsize::new(0);
static BYTES: AtomicUsize = AtomicUsize::new(0);
#[cfg(feature = "count")]
struct Counting;
#[cfg(feature = "count")]
// SAFETY: Relaxed atomic increments allocate nothing. The exact pointer and
// layout are forwarded to the same system allocator for both operations.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        CALLS.fetch_add(1, Relaxed);
        BYTES.fetch_add(l.size(), Relaxed);
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) }
    }
}
#[cfg(feature = "count")]
#[global_allocator]
static HEAP: Counting = Counting;
fn measure<T>(f: &impl Fn() -> T, n: usize) -> (f64, usize, usize) {
    bb(f());
    CALLS.store(0, Relaxed);
    BYTES.store(0, Relaxed);
    let start = Instant::now();
    for _ in 0..n {
        bb(f());
    }
    (
        start.elapsed().as_nanos() as f64 / n as f64,
        CALLS.load(Relaxed).div_ceil(n),
        BYTES.load(Relaxed).div_ceil(n),
    )
}
fn compare<T>(
    rows: &mut impl Write,
    kind: &str,
    n: usize,
    a: impl Fn() -> T,
    b: impl Fn() -> T,
) -> io::Result<()> {
    let reps = if cfg!(feature = "count") {
        3
    } else {
        match kind {
            "mean" => 100_000,
            "symmetric" => 6,
            _ => (70000 / n).clamp(40, 1800),
        }
    };
    for trial in 0..if cfg!(feature = "count") { 1 } else { 15 } {
        let (x, y) = if trial % 2 == 0 {
            (measure(&a, reps), measure(&b, reps))
        } else {
            let y = measure(&b, reps);
            (measure(&a, reps), y)
        };
        writeln!(
            rows,
            "{kind},{n},{trial},{reps},{:.3},{},{},{:.3},{},{}",
            x.0, x.1, x.2, y.0, y.1, y.2
        )?;
        if cfg!(feature = "count") && kind == "symmetric" {
            assert!(y.1 < x.1 && y.2 < x.2);
        }
        if cfg!(feature = "count") && kind != "symmetric" {
            assert_eq!(y.1, 0);
            assert_eq!(y.2, 0);
        }
    }
    Ok(())
}
fn main() -> io::Result<()> {
    let mut rows = io::BufWriter::new(io::stdout().lock());
    writeln!(
        rows,
        "case,n,trial,reps,base_ns,base_calls,base_bytes,new_ns,new_calls,new_bytes"
    )?;
    macro_rules! typed_pairs {
        ($path:ident,$x:expr,$y:expr) => {{
            use $path::robust_rigid::*;
            let forward: Vec<_> = $x
                .iter()
                .zip(&$y)
                .map(|(&s, &t)| FixedToMovingCorrespondence::try_new(s, t).expect("pair"))
                .collect();
            let reverse: Vec<_> = $x
                .iter()
                .zip(&$y)
                .map(|(&s, &t)| MovingToFixedCorrespondence::try_new(t, s).expect("pair"))
                .collect();
            move || {
                fit_symmetric_trimmed_rigid(bb(&forward), bb(&reverse))
                    .expect("valid")
                    .transform
            }
        }};
    }
    for n in [3, 12, 32, 256, 4096] {
        let x: Vec<_> = (0..n)
            .map(|i| {
                let t = i as f64;
                [t.sin() * 12., (t * 1.3).cos() * 14., (t * 0.21).sin() * 17.]
            })
            .collect();
        let y: Vec<_> = x
            .iter()
            .map(|[x, y, z]| [0.8 * x - 0.6 * y + 3., 0.6 * x + 0.8 * y - 2., z + 1.])
            .collect();
        if n == 12 {
            let old = typed_pairs!(base, x, y);
            let new = typed_pairs!(classical, x, y);
            for (u, v) in old().0.into_iter().zip(new().0) {
                assert!((u - v).abs() < 1e-10);
            }
            compare(&mut rows, "symmetric", n, old, new)?;
            continue;
        }
        let arr =
            |v: &[[f64; 3]]| Array2::from_vec([n, 3], v.as_flattened().to_vec()).expect("array");
        let (fixed, moving) = (arr(&y), arr(&x));
        let ao = base::robust_rigid::data(&x, &y);
        let an = classical::robust_rigid::data(&x, &y);
        let idx: Vec<_> = (0..n).collect();
        let (a, fre) = classical::landmarks(&fixed, &moving).expect("valid");
        assert!(fre < 1e-10);
        let old = base::landmarks(&fixed, &moving).expect("valid");
        assert!(old.1 < 1e-10);
        for (u, v) in old.0 .0.into_iter().zip(a.0) {
            assert!((u - v).abs() < 1e-10);
        }
        if cfg!(feature = "count") {
            let fit = measure(
                &|| leto_ops_rigid::umeyama_similarity_arrays(bb(&x), bb(&y)).expect("valid"),
                1,
            );
            assert_eq!(fit.1, 0);
            assert_eq!(fit.2, 0, "Umeyama requested bytes for {n} points");
        }
        let b = base::landmarks(&moving, &fixed).expect("valid").0;
        if n == 3 {
            compare(
                &mut rows,
                "mean",
                1,
                || base::robust_rigid::avg(bb(&a), bb(&b)),
                || classical::robust_rigid::avg(bb(&a), bb(&b)),
            )?;
        }
        compare(
            &mut rows,
            "landmarks",
            n,
            || base::landmarks(bb(&fixed), bb(&moving)).expect("valid"),
            || classical::landmarks(bb(&fixed), bb(&moving)).expect("valid"),
        )?;
        compare(
            &mut rows,
            "refit",
            n,
            || base::refit(bb(&ao), bb(&idx)),
            || classical::refit(bb(&an), bb(&idx)),
        )?;
    }
    rows.flush()
}
