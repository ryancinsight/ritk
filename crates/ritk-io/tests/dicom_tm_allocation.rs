//! Native, thread-scoped allocation evidence for compatible DICOM TM parsing.
//! The baseline reproduces the pre-#1408 fractional-string implementation on
//! ordinary valid inputs. Timings are reported, not used as noisy CI thresholds.
#![expect(clippy::print_stdout, reason = "measurement is the test's output")]

use aequitas::systems::si::quantities::Time;
use ritk_io::format::dicom::parse_dicom_time_of_day;
use ritk_io::format::dicom::repair::repair_values_with_report;
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::time::{Duration, Instant};

use ritk_dicom::dataset::{DataElement, Dataset, DicomTag, PrimitiveValue, VR};

thread_local! {
    static EVENTS: Cell<Option<usize>> = const { Cell::new(None) };
}

fn event() {
    let _ = EVENTS.try_with(|counter| {
        if let Some(count) = counter.get() {
            counter.set(Some(count + 1));
        }
    });
}

struct Counting;

// SAFETY: forwards exactly the given layout and pointer to System. The
// const-initialized thread-local counter does not allocate or call the allocator.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        event();
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        event();
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        event();
        unsafe { System.realloc(ptr, layout, size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

fn measure<T>(body: impl FnOnce() -> T) -> (usize, Duration, T) {
    let start = Instant::now();
    EVENTS.with(|counter| counter.set(Some(0)));
    let value = body();
    let count = EVENTS.with(|counter| counter.take().expect("measurement active"));
    (count, start.elapsed(), value)
}

// Exact pre-#1408 arithmetic and allocation path for the valid fixture inputs.
fn prior_fractional_parser(text: &str) -> Option<Time> {
    let (digits, fraction) = text.split_once('.')?;
    let hour: u32 = digits.get(..2)?.parse().ok()?;
    let minute: u32 = digits.get(2..4)?.parse().ok()?;
    let second: u32 = digits.get(4..6)?.parse().ok()?;
    let mut padded = fraction.to_owned();
    padded.extend(std::iter::repeat_n('0', 6 - fraction.len()));
    let micros: u32 = padded.parse().ok()?;
    Some(Time::from_base(
        f64::from(hour) * 3_600.0
            + f64::from(minute) * 60.0
            + f64::from(second)
            + f64::from(micros) / 1_000_000.0,
    ))
}

#[test]
fn compatible_tm_parser_allocates_nothing_and_repair_does_not_copy_valid_values() {
    const ROUNDS: usize = 50_000;
    const INPUTS: [&str; 6] = [
        "000000.1",
        "010203.12",
        "102030.123",
        "123456.1234",
        "190000.12345",
        "235959.123456",
    ];

    for input in INPUTS {
        let _ = black_box(prior_fractional_parser(black_box(input)));
        let _ = black_box(parse_dicom_time_of_day(black_box(input)));
    }
    let (old_count, old_time, ()) = measure(|| {
        for _ in 0..ROUNDS {
            for input in INPUTS {
                let _ = black_box(prior_fractional_parser(black_box(input)));
            }
        }
    });
    let (new_count, new_time, ()) = measure(|| {
        for _ in 0..ROUNDS {
            for input in INPUTS {
                let _ = black_box(parse_dicom_time_of_day(black_box(input)));
            }
        }
    });
    assert!(old_count >= ROUNDS * INPUTS.len(), "baseline must allocate");
    assert_eq!(new_count, 0, "ordinary TM parsing must not allocate");

    let (legacy_count, _, ()) = measure(|| {
        for _ in 0..ROUNDS {
            for input in ["1:2:3.5", "125960", "102030.123456789", "1020.5"] {
                let _ = black_box(parse_dicom_time_of_day(black_box(input)));
            }
        }
    });
    assert_eq!(legacy_count, 0, "compatible TM parsing must not allocate");

    let mut data = Dataset::new();
    let joined = vec!["102030.123456"; 1_000].join("\\");
    data.put(DataElement::new(
        DicomTag::new(0x0008, 0x0030),
        VR::TM,
        PrimitiveValue::from(joined),
    ));
    let (repair_count, _, report) = measure(|| repair_values_with_report(&mut data));
    assert_eq!(report.expect("repair result"), Default::default());
    // The traversal's depth preflight can allocate, but not once per value.
    assert!(
        repair_count <= 2,
        "valid joined values were copied: {repair_count}"
    );

    println!(
        "{} ordinary parses: old={old_count} allocations/{old_time:?}; new={new_count} allocations/{new_time:?}; legacy={legacy_count} allocations; 1000 valid repair values={repair_count} allocations",
        ROUNDS * INPUTS.len()
    );
}
