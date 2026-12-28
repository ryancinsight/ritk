//! Measure incremental Rust heap after payload construction or verified open.
mod memory;
use memory::{LIVE, PEAK};
use ritk_spatial::Direction;
use ritk_subject::{Grid, Published, Subject};
use std::{fs::File, io::Write, path::PathBuf, sync::atomic::Ordering::Relaxed, time::Instant};

fn measure<T>(op: impl FnOnce() -> T) -> (T, f64, usize) {
    let start = LIVE.load(Relaxed);
    PEAK.store(start, Relaxed);
    let time = Instant::now();
    let result = op();
    let elapsed = time.elapsed().as_secs_f64();
    (result, elapsed, PEAK.load(Relaxed) - start)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = PathBuf::from(std::env::args_os().nth(1).expect("scratch directory"));
    let mut log = std::io::stdout().lock();
    for depth in [4, 64] {
        let n = depth * 512 * 512;
        let path = dir.join(format!("committed-{depth}.h5"));
        let raw = dir.join("raw.h5");
        for round in 0..5 {
            let mut s = Subject::<3>::new("synthetic")?;
            s.add_grid(
                "g",
                Grid {
                    timepoint: "tp".into(),
                    frame: "f".into(),
                    dims: vec![depth, 512, 512],
                    origin: vec![0.; 3],
                    spacing: vec![1.; 3],
                    direction: Direction::identity(),
                },
            )?;
            s.add_image("a", "g", (0..n).map(|i| (i % 8192) as f32).collect())?;

            let (result, raw_s, raw_extra) = measure(|| {
                let file = s.write(File::create(&raw)?)?;
                file.sync_all()?;
                Ok::<_, Box<dyn std::error::Error>>(())
            });
            result?;
            std::fs::remove_file(&raw)?;
            let (result, create_s, create_extra) = measure(|| s.create(&path));
            assert!(matches!(result?, Published::Synced | Published::FileOnly));
            drop(s);
            let (edit, open_s, open_peak) = measure(|| Subject::<3>::amend(&path, n * 4 + 65536));
            let mut edit = edit?;
            edit.subject_mut().add_agent("observer", "synthetic")?;
            let (result, amend_s, amend_extra) = measure(|| edit.commit());
            assert!(matches!(result?, Published::Synced | Published::FileOnly));
            writeln!(log, "mib={depth} round={round} raw_s={raw_s:.6} create_s={create_s:.6} open_s={open_s:.6} amend_s={amend_s:.6} raw_extra={raw_extra} create_extra={create_extra} open_peak={open_peak} amend_extra={amend_extra}")?;
            assert!(create_extra < 1 << 20 && amend_extra < 1 << 20);
            assert!(open_peak < n * 4 + (1 << 20));
            let checked = Subject::<3>::open_verified(&path, n * 4 + 65536)?;
            assert_eq!(checked.agent("observer"), Some("synthetic"));
            assert_eq!(checked.image("a").expect("image").1.len(), n);
            drop(checked);
            if round != 4 {
                std::fs::remove_file(&path)?;
            }
        }
    }
    Ok(())
}
