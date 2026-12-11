//! Layout-only native comparison; full file I/O and rendering are qualified separately.
use criterion::{criterion_group, criterion_main, Criterion};
use gaia::domain::topology::{PackedRows, PackedRowsBuilder};
use std::hint::black_box;

fn source(n: usize) -> Vec<u32> {
    let mut data = Vec::with_capacity(n * 5);
    for i in 0..n {
        let k = 3 + i % 2;
        data.push(k as u32);
        data.extend((0..k).map(|j| ((i * 3 + j) % 400_003) as u32));
    }
    data
}

fn rows(raw: &[u32]) -> impl Iterator<Item = &[u32]> {
    let mut tail = raw;
    std::iter::from_fn(move || {
        let (&len, rest) = tail.split_first()?;
        let (row, next) = rest.split_at(len as usize);
        tail = next;
        Some(row)
    })
}

fn fan<'a>(rows: impl Iterator<Item = &'a [u32]>, capacity: usize) -> Vec<u32> {
    let mut out = Vec::with_capacity(capacity);
    for cell in rows {
        for i in 1..cell.len().saturating_sub(1) {
            out.extend_from_slice(&[cell[0], cell[i], cell[i + 1]]);
        }
    }
    out
}

fn compare(c: &mut Criterion) {
    let n = 1_000_000usize;
    let raw = source(n);
    let nested = || {
        let mut out = Vec::with_capacity(n);
        out.extend(rows(&raw).map(<[u32]>::to_vec));
        out
    };
    let flat = || {
        let mut out = PackedRowsBuilder::try_with_capacity(n, raw.len() - n).expect("reserve");
        for row in rows(&raw) {
            out.try_push_slice(row).expect("row");
        }
        out.finish()
    };
    let a = nested();
    let b: PackedRows<u32> = flat();
    assert!(a.iter().map(Vec::as_slice).eq(b.iter()));
    let cap = 4_500_000;
    assert_eq!(fan(a.iter().map(Vec::as_slice), cap), fan(b.iter(), cap));
    let mut g = c.benchmark_group("mixed_arity_million_cells");
    g.bench_function("nested_parse", |it| it.iter(|| black_box(nested())));
    g.bench_function("packed_parse", |it| it.iter(|| black_box(flat())));
    g.bench_function("nested_fan", |it| {
        it.iter(|| black_box(fan(a.iter().map(Vec::as_slice), cap)))
    });
    g.bench_function("packed_fan", |it| it.iter(|| black_box(fan(b.iter(), cap))));
    g.finish();
}

criterion_group!(benches, compare);
criterion_main!(benches);
