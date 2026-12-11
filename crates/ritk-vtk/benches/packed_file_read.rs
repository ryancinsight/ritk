//! Native end-to-end legacy POLYDATA read benchmark, usable on both layouts.
use criterion::{criterion_group, criterion_main, Criterion, Throughput};
use ritk_vtk::read_vtk_polydata;
use std::hint::black_box;
use std::io::{BufWriter, Write};
use std::path::Path;

const N: usize = 250_000;
const SIZE: usize = N * 9 / 2;

fn fixture(path: &Path, binary: bool) {
    let mut w = BufWriter::new(std::fs::File::create(path).expect("fixture"));
    let encoding = if binary { "BINARY" } else { "ASCII" };
    writeln!(
        w,
        "# vtk DataFile Version 4.2\npacked cell benchmark\n{encoding}\nDATASET POLYDATA\nPOINTS 4 float"
    )
    .expect("header");
    let coordinates = [0.0_f32, 0., 0., 1., 0., 0., 1., 1., 0., 0., 1., 0.];
    if binary {
        for v in coordinates {
            w.write_all(&v.to_be_bytes()).expect("point");
        }
        writeln!(w).expect("separator");
    } else {
        writeln!(w, "0 0 0 1 0 0 1 1 0 0 1 0").expect("points");
    }
    writeln!(w, "POLYGONS {N} {SIZE}").expect("cells header");
    for i in 0..N {
        let row: &[i32] = if i % 2 == 0 {
            &[3, 0, 1, 2]
        } else {
            &[4, 0, 1, 2, 3]
        };
        if binary {
            for id in row {
                w.write_all(&id.to_be_bytes()).expect("cell");
            }
        } else if i % 2 == 0 {
            writeln!(w, "3 0 1 2").expect("triangle");
        } else {
            writeln!(w, "4 0 1 2 3").expect("quad");
        }
    }
    if binary {
        writeln!(w).expect("separator");
    }
    w.flush().expect("fixture flush");
}

fn bench(c: &mut Criterion) {
    let dir = tempfile::tempdir().expect("fixture directory");
    let mut group = c.benchmark_group("legacy_polydata_file_read");
    group.throughput(Throughput::Elements(N as u64));
    for (name, binary) in [("ascii", false), ("binary", true)] {
        let path = dir.path().join(format!("{name}.vtk"));
        fixture(&path, binary);
        let mesh = read_vtk_polydata(&path).expect("read fixture");
        assert_eq!(mesh.num_cells(), N);
        assert_eq!(mesh.points.len(), 4);
        for (i, row) in mesh.polygons.iter().enumerate() {
            let expected: &[u32] = if i % 2 == 0 {
                &[0, 1, 2]
            } else {
                &[0, 1, 2, 3]
            };
            assert_eq!(row, expected);
        }
        group.bench_function(name, |b| {
            b.iter(|| black_box(read_vtk_polydata(black_box(&path)).expect("read fixture")))
        });
    }
    group.finish();
}

criterion_group!(benches, bench);
criterion_main!(benches);
