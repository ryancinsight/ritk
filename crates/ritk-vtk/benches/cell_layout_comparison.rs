//! Comparison benchmark: nested `Vec<Vec<u32>>` cells vs the flat
//! [`CellArray`] (offsets + connectivity) for mesh reading and for the
//! RITK-SNAP fan triangulation (ritk#1358).
//!
//! The "nested" side re-implements the pre-conversion code paths, because
//! the conversion deletes them from the crate; this bench is the retained
//! comparison instrument:
//!
//! - `parse_legacy`: VTK legacy `[n, i0, …]` records decoded into one heap
//!   allocation per cell (the old `parse_cells_from_ints`) vs appended to
//!   the flat connectivity.
//! - `parse_v51`: VTK 5.1 / XML `OFFSETS` + `CONNECTIVITY` expanded into
//!   per-cell vectors (the old `read_cells_v51` / `decode_cells`) vs taken
//!   as-is by [`CellArray::from_offsets_connectivity`].
//! - `read_file`: the real `read_vtk_polydata` on a large binary legacy file,
//!   the end-to-end number for the flat layout.
//! - `triangulate`: `ritk-snap`'s `build_mesh_cpu` fan triangulation of
//!   polygons over both layouts.
//!
//! # Measured performance (release build, x86-64, 4 cores, 2026-12-12)
//!
//! Median times for mixed triangle/quad/pentagon cells:
//!
//! | group | cells | nested | flat | flat speed-up |
//! | --- | --- | --- | --- | --- |
//! | `parse_legacy` | 10 000 | 249 µs | 32.1 µs | 7.8× |
//! | `parse_legacy` | 1 000 000 | 65.2 ms | 4.05 ms | 16× |
//! | `parse_v51` | 10 000 | 416 µs | 8.85 µs | 47× |
//! | `parse_v51` | 1 000 000 | 67.4 ms | 2.34 ms | 29× |
//! | `triangulate` | 10 000 | 37.7–38.5 µs | 39.8–40.5 µs | 0.95× |
//! | `triangulate` | 1 000 000 | 5.78–5.79 ms | 4.74–4.90 ms | 1.2× |
//!
//! `read_file` (200 000 cells, ASCII legacy file) reads in
//! about 38.6 ms end to end.
//!
//! # Regression sentinel
//!
//! Both parse groups must stay well ahead of the nested path: the flat
//! layout does one allocation per buffer instead of one per cell. Fan
//! triangulation is dominated by pushing output triangles, so the layouts
//! sit within a few percent while the cells fit in cache, and the flat
//! layout pulls ahead once they do not. A flat parse slower than the nested
//! one, or a large-mesh triangulation slower than nested, is a layout
//! defect.
use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use ritk_vtk::domain::vtk_data_object::{CellArray, VtkPolyData};
use ritk_vtk::io::{read_vtk_polydata, write_vtk_polydata};
use std::hint::black_box;

/// Mixed-size polygon soup: triangles, quads and pentagons in rotation,
/// `n` cells over `n + 4` points.
fn mixed_cells(n: usize) -> CellArray {
    let mut cells = CellArray::with_capacity(n, 4 * n);
    for i in 0..n {
        let size = 3 + i % 3;
        cells.push_iter(
            (0..size).map(|k| u32::try_from(i + k).expect("benchmark point index fits u32")),
        );
    }
    cells
}

/// The legacy `[n, i0, …, n, j0, …]` buffer for `cells`.
fn legacy_ints(cells: &CellArray) -> Vec<i32> {
    let mut raw = Vec::with_capacity(cells.connectivity().len() + cells.len());
    for cell in cells {
        raw.push(i32::try_from(cell.len()).expect("benchmark cell size fits i32"));
        raw.extend(
            cell.iter()
                .map(|&i| i32::try_from(i).expect("benchmark point index fits legacy i32")),
        );
    }
    raw
}

/// Pre-conversion legacy decode: one `Vec` per cell.
fn parse_legacy_nested(raw: &[i32], n_cells: usize) -> Vec<Vec<u32>> {
    let mut cells = Vec::with_capacity(n_cells);
    let mut pos = 0;
    for _ in 0..n_cells {
        let count =
            usize::try_from(raw[pos].cast_unsigned()).expect("benchmark cell size fits usize");
        pos += 1;
        cells.push(
            raw[pos..pos + count]
                .iter()
                .copied()
                .map(i32::cast_unsigned)
                .collect(),
        );
        pos += count;
    }
    cells
}

/// Post-conversion legacy decode: append to the flat connectivity.
fn parse_legacy_flat(raw: &[i32], n_cells: usize) -> CellArray {
    let mut cells = CellArray::with_capacity(n_cells, raw.len() - n_cells);
    let mut pos = 0;
    for _ in 0..n_cells {
        let count =
            usize::try_from(raw[pos].cast_unsigned()).expect("benchmark cell size fits usize");
        pos += 1;
        cells.push_iter(
            raw[pos..pos + count]
                .iter()
                .copied()
                .map(i32::cast_unsigned),
        );
        pos += count;
    }
    cells
}

/// Pre-conversion 5.1 / XML decode: expand each offsets window to a `Vec`.
fn parse_v51_nested(offsets: &[usize], conn: &[u32]) -> Vec<Vec<u32>> {
    offsets
        .windows(2)
        .map(|w| conn[w[0]..w[1]].to_vec())
        .collect()
}

/// Pre-conversion fan triangulation over nested cells.
fn triangulate_nested(polygons: &[Vec<u32>]) -> Vec<[u32; 3]> {
    let mut tris = Vec::new();
    for poly in polygons {
        for i in 1..poly.len().saturating_sub(1) {
            tris.push([poly[0], poly[i], poly[i + 1]]);
        }
    }
    tris
}

/// The same fan triangulation over the flat layout, as `build_mesh_cpu` runs it.
fn triangulate_flat(polygons: &CellArray) -> Vec<[u32; 3]> {
    let mut tris = Vec::new();
    for poly in polygons {
        for i in 1..poly.len().saturating_sub(1) {
            tris.push([poly[0], poly[i], poly[i + 1]]);
        }
    }
    tris
}

const SIZES: [usize; 2] = [10_000, 1_000_000];

fn bench_parse_legacy(c: &mut Criterion) {
    let mut group = c.benchmark_group("cell_layout/parse_legacy");
    for n in SIZES {
        let raw = legacy_ints(&mixed_cells(n));
        group.throughput(Throughput::Elements(
            u64::try_from(n).expect("benchmark cell count fits u64"),
        ));
        group.bench_with_input(BenchmarkId::new("nested", n), &raw, |b, raw| {
            b.iter(|| black_box(parse_legacy_nested(black_box(raw), n)));
        });
        group.bench_with_input(BenchmarkId::new("flat", n), &raw, |b, raw| {
            b.iter(|| black_box(parse_legacy_flat(black_box(raw), n)));
        });
    }
    group.finish();
}

fn bench_parse_v51(c: &mut Criterion) {
    let mut group = c.benchmark_group("cell_layout/parse_v51");
    for n in SIZES {
        let (offsets, conn) = mixed_cells(n).into_parts();
        group.throughput(Throughput::Elements(
            u64::try_from(n).expect("benchmark cell count fits u64"),
        ));
        group.bench_function(BenchmarkId::new("nested", n), |b| {
            b.iter(|| black_box(parse_v51_nested(black_box(&offsets), black_box(&conn))));
        });
        // The readers own the decoded buffers, so the flat side moves clones
        // in; the nested side pays the same copy inside `to_vec`.
        group.bench_function(BenchmarkId::new("flat", n), |b| {
            b.iter(|| {
                black_box(
                    CellArray::from_offsets_connectivity(offsets.clone(), conn.clone())
                        .expect("valid buffers"),
                )
            });
        });
    }
    group.finish();
}

fn bench_read_file(c: &mut Criterion) {
    let dir = tempfile::TempDir::new().expect("tempdir");
    let n = 200_000;
    let path = dir.path().join("large.vtk");
    let mesh = VtkPolyData {
        // These consecutive coordinates are exact in f32: n + 4 < 2^24.
        points: std::iter::successors(Some(0.0_f32), |i| Some(i + 1.0))
            .take(n + 4)
            .map(|i| [i, 0.0, 0.0])
            .collect(),
        polygons: mixed_cells(n),
        ..Default::default()
    };
    write_vtk_polydata(&path, &mesh).expect("write large mesh");
    let mut group = c.benchmark_group("cell_layout/read_file");
    group.sample_size(10);
    group.throughput(Throughput::Elements(
        u64::try_from(n).expect("benchmark cell count fits u64"),
    ));
    group.bench_function(BenchmarkId::new("flat", n), |b| {
        b.iter(|| black_box(read_vtk_polydata(&path).expect("read large mesh")));
    });
    group.finish();
}

fn bench_triangulate(c: &mut Criterion) {
    let mut group = c.benchmark_group("cell_layout/triangulate");
    for n in SIZES {
        let flat = mixed_cells(n);
        let nested: Vec<Vec<u32>> = flat.iter().map(<[u32]>::to_vec).collect();
        group.throughput(Throughput::Elements(
            u64::try_from(n).expect("benchmark cell count fits u64"),
        ));
        group.bench_function(BenchmarkId::new("nested", n), |b| {
            b.iter(|| black_box(triangulate_nested(black_box(&nested))));
        });
        group.bench_function(BenchmarkId::new("flat", n), |b| {
            b.iter(|| black_box(triangulate_flat(black_box(&flat))));
        });
    }
    group.finish();
}

criterion_group!(
    benches,
    bench_parse_legacy,
    bench_parse_v51,
    bench_read_file,
    bench_triangulate
);
criterion_main!(benches);
