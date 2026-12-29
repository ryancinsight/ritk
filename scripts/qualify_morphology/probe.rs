// Standalone qualification binary interface. Keep accounting out of timing builds.
use std::cell::RefCell;
use std::hint::black_box;

#[cfg(account)]
mod heap {
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

    pub static CALLS: AtomicUsize = AtomicUsize::new(0);
    pub static LIVE: AtomicUsize = AtomicUsize::new(0);
    pub static PEAK: AtomicUsize = AtomicUsize::new(0);
    static BASE: AtomicUsize = AtomicUsize::new(0);
    struct Meter;

    fn add(n: usize) {
        CALLS.fetch_add(1, Relaxed);
        PEAK.fetch_max(LIVE.fetch_add(n, Relaxed) + n, Relaxed);
    }

    // SAFETY: every operation forwards the original pointer and layout to System.
    // Counters are allocation-free. Only successful allocations are recorded.
    unsafe impl GlobalAlloc for Meter {
        unsafe fn alloc(&self, l: Layout) -> *mut u8 {
            let p = unsafe { System.alloc(l) };
            if !p.is_null() {
                add(l.size());
            }
            p
        }
        unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
            let p = unsafe { System.alloc_zeroed(l) };
            if !p.is_null() {
                add(l.size());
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
                add(n);
            }
            q
        }
    }

    #[global_allocator]
    static METER: Meter = Meter;

    #[unsafe(no_mangle)]
    pub extern "C" fn reset_counts() {
        let base = LIVE.load(Relaxed);
        BASE.store(base, Relaxed);
        PEAK.store(base, Relaxed);
        CALLS.store(0, Relaxed);
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn peak_delta() -> usize {
        PEAK.load(Relaxed).saturating_sub(BASE.load(Relaxed))
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn calls() -> usize {
        CALLS.load(Relaxed)
    }
}

thread_local! {
    static INPUT: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
    static OUTPUT: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

#[unsafe(no_mangle)]
pub extern "C" fn prepare(n: usize) {
    INPUT.with(|m| {
        *m.borrow_mut() = (0..n)
            .map(|i| if (13 * i) % 97 < 7 { 11 } else { 0 })
            .collect();
    });
    clear_result();
}

#[unsafe(no_mangle)]
pub extern "C" fn clear_result() {
    OUTPUT.with(|out| *out.borrow_mut() = Vec::new());
}

#[unsafe(no_mangle)]
pub extern "C" fn run(x: usize, y: usize, z: usize, r: usize, open: u32, reps: usize) -> *const u8 {
    INPUT.with(|input| {
        let input = input.borrow();
        let mut ptr = std::ptr::null();
        for _ in 0..reps {
            clear_result();
            #[cfg(force_parallel)]
            let close = ritk_morphology::binary::close_ball_with::<moirai_parallel::Parallel>;
            #[cfg(not(force_parallel))]
            let close = ritk_morphology::binary::close_ball;
            let result = black_box(close(&input, [x, y, z], r, open != 0).expect("valid input"));
            ptr = result.as_ptr();
            OUTPUT.with(|out| *out.borrow_mut() = result);
        }
        // Valid until this thread calls run, prepare or clear_result again.
        ptr
    })
}
