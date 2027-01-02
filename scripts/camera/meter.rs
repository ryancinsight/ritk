pub mod capture;
pub mod raster;
#[cfg(feature = "meter")]
use std::alloc::{GlobalAlloc, Layout, System};
use std::{
    sync::atomic::{AtomicUsize, Ordering::Relaxed},
    time::Instant,
};
#[cfg(feature = "meter")]
struct Meter;
static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);
static TOTAL: AtomicUsize = AtomicUsize::new(0);
static CALLS: AtomicUsize = AtomicUsize::new(0);
#[cfg(feature = "meter")]
// SAFETY: forward pointers, sizes and layouts unchanged to System. Only
// count successful allocations and sample counters in a serial probe.
unsafe impl GlobalAlloc for Meter {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        let p = unsafe { System.alloc(l) };
        if !p.is_null() {
            PEAK.fetch_max(LIVE.fetch_add(l.size(), Relaxed) + l.size(), Relaxed);
            TOTAL.fetch_add(l.size(), Relaxed);
            CALLS.fetch_add(1, Relaxed);
        }
        p
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        LIVE.fetch_sub(l.size(), Relaxed);
        unsafe { System.dealloc(p, l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        let q = unsafe { System.realloc(p, l, n) };
        if !q.is_null() {
            LIVE.fetch_sub(l.size(), Relaxed);
            PEAK.fetch_max(LIVE.fetch_add(n, Relaxed) + n, Relaxed);
            TOTAL.fetch_add(n, Relaxed);
            CALLS.fetch_add(1, Relaxed);
        }
        q
    }
}
#[cfg(feature = "meter")]
#[global_allocator]
static M: Meter = Meter;
fn main() {
    let a: Vec<_> = std::env::args().collect();
    let path = std::path::Path::new(&a[1]);
    let width: u32 = a[2].parse().unwrap();
    let run = || {
        if a[3] == "read" {
            let p = capture::Photo::read(path, width).unwrap();
            let f = p.focal_estimate();
            (p.rgb, p.model, p.focal_mm, p.equivalent_mm, f)
        } else {
            (
                capture::Photo::read_oriented_clamped(path, width, 64, 64).unwrap(),
                None,
                None,
                None,
                0.,
            )
        }
    };
    drop(run());
    let start = LIVE.load(Relaxed);
    PEAK.store(start, Relaxed);
    TOTAL.store(0, Relaxed);
    CALLS.store(0, Relaxed);
    let t = Instant::now();
    let (rgb, m, f, e, px) = run();
    let dt = t.elapsed().as_nanos();
    #[cfg(not(feature = "meter"))]
    let stats = (-1, -1, -1);
    #[cfg(feature = "meter")]
    let stats = (
        PEAK.load(Relaxed) - start,
        TOTAL.load(Relaxed),
        CALLS.load(Relaxed),
    );
    std::fs::write(&a[4], rgb.as_raw()).unwrap();
    println!(
        "{} {} {} {} {:?} {:?} {:?} {:?} {:?}",
        dt,
        stats.0,
        stats.1,
        stats.2,
        rgb.dimensions(),
        m,
        f,
        e,
        px
    );
}
