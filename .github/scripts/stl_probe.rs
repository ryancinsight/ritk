//! Isolated comparison against the two unmodified pre-migration adapters.
//! The workflow installs the baseline modules next to this integration test.
use ritk_core::alloc_probe::{allocations_during, peak_bytes_during, PeakTrackingAllocator};
use ritk_vtk::{domain, VtkPolyData};
use std::{fs, hint::black_box, io::Write, path::Path, time::Instant};

#[path = "stl_base/reader.rs"]
mod original_read;
#[path = "stl_base/writer.rs"]
mod original_write;

#[path = "stl_base/stl_fidelity.rs"]
mod stl_fidelity;

#[global_allocator]
static HEAP: PeakTrackingAllocator = PeakTrackingAllocator;

fn fixture(path: &Path, n: u32) -> anyhow::Result<()> {
    let mut out = std::io::BufWriter::new(fs::File::create(path)?);
    out.write_all(&[0; 80])?;
    out.write_all(&n.to_le_bytes())?;
    for i in 0..n {
        let x = (i % 256) as f32;
        let y = (i / 256) as f32;
        for v in [-2.0, -0.0, 4.0, x, y, 0.0, x + 1.0, y, 0.0, x, y + 1.0, 0.0] {
            out.write_all(&v.to_le_bytes())?;
        }
        out.write_all(&[0; 2])?;
    }
    out.flush()?;
    Ok(())
}

fn measure<T>(
    report: &mut impl Write,
    label: &str,
    n: u32,
    f: impl Fn(bool) -> anyhow::Result<T>,
) -> anyhow::Result<()> {
    let mut peaks = [0; 2];
    let mut calls = [0; 2];
    for i in 0..2 {
        let (_, idle) = peak_bytes_during(|| ());
        let ((result, count), peak) = peak_bytes_during(|| allocations_during(|| f(i == 1)));
        black_box(result?);
        peaks[i] = peak.saturating_sub(idle);
        calls[i] = count;
    }
    let mut times = [[0u128; 31]; 2];
    for round in 0..31 {
        for i in [round % 2, 1 - round % 2] {
            let begin = Instant::now();
            let result = f(i == 1)?;
            times[i][round] = begin.elapsed().as_nanos();
            black_box(result);
        }
    }
    for row in &mut times {
        row.sort_unstable();
    }
    let median = times.map(|v| v[15]);
    writeln!(report, "STL {label} n={n} baseline/candidate median_ns={median:?} peak_bytes={peaks:?} allocations={calls:?}")?;
    if label.ends_with("read") {
        assert!(peaks[1] < peaks[0], "streaming must reduce read peak");
        assert!(calls[1] <= calls[0], "read allocation regression");
    } else {
        assert!(
            peaks[1] <= 65536 && calls[1] <= 1,
            "writer exceeded its buffer"
        );
    }
    Ok(())
}

#[test]
fn binary_stl() -> anyhow::Result<()> {
    let mut report = fs::File::create(std::env::var("STL_REPORT")?)?;
    stl_fidelity::verify(&mut report)?;
    let temp = tempfile::tempdir()?;
    let src = temp.path().join("source.stl");
    let dest = temp.path().join("result.stl");
    for n in [1024, 65536] {
        fixture(&src, n)?;
        welded(&mut report, &src, &dest, n)?;
        let read = |new| {
            if new {
                ritk_vtk::read_stl_mesh(&src)
            } else {
                original_read::read_stl_mesh(&src)
            }
        };
        let mut mesh: VtkPolyData = read(true)?;
        mesh.validate().map_err(anyhow::Error::msg)?;
        assert_eq!(mesh.points.len(), n as usize * 3);
        assert_eq!(mesh.polygons.len(), n as usize);
        measure(&mut report, "read", n, read)?;
        if n == 1024 {
            original_write::write_stl_ascii(&dest, &mesh)?;
            let original = fs::read(&dest)?;
            ritk_vtk::write_stl_ascii(&dest, &mesh)?;
            assert!(fs::read(&dest)? == original, "ASCII output changed");
        }
        let write = |mesh: &VtkPolyData, new| {
            if new {
                ritk_vtk::write_stl_binary(&dest, mesh)
            } else {
                original_write::write_stl_binary(&dest, mesh)
            }
        };
        write(&mesh, false)?;
        let expected = fs::read(&dest)?;
        write(&mesh, true)?;
        assert_eq!(fs::read(&dest)?, expected);
        assert_eq!(&expected[80..], &fs::read(&src)?[80..]);
        measure(&mut report, "write", n, |new| write(&mesh, new))?;

        // Same facets on a shared grid. All output bytes must still match.
        mesh.points = (0..(n / 256 + 1) * 257)
            .map(|i| [(i % 257) as f32, (i / 257) as f32, 0.0])
            .collect();
        let indices = (0..n)
            .flat_map(|i| {
                let a = i + i / 256;
                [a, a + 1, a + 257]
            })
            .collect();
        mesh.polygons = gaia::domain::topology::PackedRows::try_from_parts(
            mesh.polygons.offsets().to_vec(),
            indices,
        )?;
        for new in [false, true] {
            write(&mesh, new)?;
            assert!(fs::read(&dest)? == expected);
        }
        measure(&mut report, "indexed-write", n, |new| write(&mesh, new))?;
    }
    Ok(())
}

// The previous archive is linked into this disposable test alone. The
// production graph continues to contain a single registry Gaia identity.
fn welded(report: &mut impl Write, src: &Path, dest: &Path, n: u32) -> anyhow::Result<()> {
    use previous::infrastructure::io::stl as old;
    let baseline = old::read_stl(fs::File::open(src)?)?;
    let candidate = ritk_vtk::read_stl_indexed(src)?;
    assert_eq!(baseline.face_count(), n as usize);
    assert_eq!(candidate.face_count(), baseline.face_count());
    assert_eq!(candidate.vertex_count(), baseline.vertex_count());
    let write = |new| -> anyhow::Result<()> {
        if new {
            ritk_vtk::write_indexed_stl_binary(dest, &candidate)?;
        } else {
            let mut out = std::io::BufWriter::new(fs::File::create(dest)?);
            old::write_stl_binary(&mut out, &baseline)?;
            out.flush()?;
        }
        Ok(())
    };
    write(false)?;
    let expected = fs::read(dest)?;
    write(true)?;
    assert!(fs::read(dest)? == expected);
    measure(report, "gaia-read", n, |new| {
        if new {
            Ok((None, Some(ritk_vtk::read_stl_indexed(src)?)))
        } else {
            Ok((Some(old::read_stl(fs::File::open(src)?)?), None))
        }
    })?;
    measure(report, "gaia-write", n, write)
}
