//! Run a single export in a fresh Linux process. See verify_minc_stream.py.
use anyhow::{Context, Result};
use coeus_core::SequentialBackend;
use ritk_image::Image;
use ritk_spatial::{Direction, Point, Spacing};
use std::io::{self, Write};
use std::time::Instant;

fn memory_kib(field: &str) -> Result<u64> {
    let status = std::fs::read_to_string("/proc/self/status")?;
    Ok(status
        .lines()
        .find_map(|line| line.strip_prefix(field))
        .and_then(|line| line.split_whitespace().next())
        .context("missing Linux process memory counter")?
        .parse()?)
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let path = args.next().context("output path")?;
    let mut shape = [0_usize; 3];
    for n in &mut shape {
        *n = args.next().context("provide nz ny nx")?.parse()?;
    }
    let mode = args.next().context("flat or strided")?;
    let count = shape
        .into_iter()
        .try_fold(1_usize, usize::checked_mul)
        .context("shape overflow")?;
    // Exact multiples of 1/8 and special bit patterns at a 1 MiB boundary.
    let mut data: Vec<f32> = (0..count)
        .map(|i| ((i % 65521) as f32 - 32000.0) * 0.125)
        .collect();
    for (index, bits) in [
        (0, 0x80000000),
        (262143, 0x7fc01234),
        (262144, 1),
        (262145, 0xff800000),
    ] {
        if let Some(slot) = data.get_mut(index) {
            *slot = f32::from_bits(bits);
        }
    }
    let backend = SequentialBackend;
    let origin = Point::new([13.25, -7.5, 101.0]);
    let spacing = Spacing::new([2.5, 0.625, 1.125]);
    let direction = Direction::from_rows([[0.0, -0.6, 0.8], [0.0, 0.8, 0.6], [1.0, 0.0, 0.0]]);
    let source = Image::from_flat_on(data, shape, origin, spacing, direction, &backend)?;
    let image = match mode.as_str() {
        "flat" => source,
        "strided" => Image::new(
            source.data().permute(&[0, 2, 1]),
            origin,
            spacing,
            direction,
        )?,
        _ => anyhow::bail!("unknown mode"),
    };
    // Clear the initialization high-water mark in this process only.
    std::fs::write("/proc/self/clear_refs", "5")?;
    let rss = memory_kib("VmRSS:")?;
    let before = memory_kib("VmHWM:")?;
    let start = Instant::now();
    ritk_minc::write_minc(&image, &path, &backend)?;
    let seconds = start.elapsed().as_secs_f64();
    let peak = memory_kib("VmHWM:")?;
    writeln!(
        io::stdout().lock(),
        "{seconds:.9} {rss} {before} {peak} {}",
        std::fs::metadata(path)?.len()
    )?;
    Ok(())
}
