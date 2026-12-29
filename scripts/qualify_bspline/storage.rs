//! Native staging-sink and decode allocation probe, kept outside the library.
mod memory;
use memory::{LIVE, PEAK};
use ritk_spatial::Direction;
use ritk_subject::{Curation, Grid, Subject, Target};
use ritk_transform::{BSplineTransform, TransformDescription as R};
use std::{fs::File, io::Write, sync::atomic::Ordering::Relaxed};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::args_os().nth(1).expect("fresh scratch directory");
    let mut out = std::io::stdout().lock();
    for size in [16usize, 64, 96] {
        let mut s = Subject::new("synthetic")?;
        s.add_agent("user", "reader")?;
        s.add_timepoint("a", "baseline")?;
        s.add_timepoint("b", "follow-up")?;
        for id in ["a", "b"] {
            s.add_grid(
                id,
                Grid::<3> {
                    timepoint: id.into(),
                    frame: id.into(),
                    origin: vec![0.; 3],
                    spacing: vec![1.; 3],
                    dims: vec![4; 3],
                    direction: Direction::identity(),
                },
            )?;
            s.add_image(id, id, vec![1.; 64])?;
        }
        let n = size.pow(3);
        let map = BSplineTransform::new(R::BSpline {
            grid_dims: vec![size; 3],
            grid_origin: vec![0.; 3],
            grid_spacing: vec![1.; 3],
            components: (0..3).map(|c| vec![f64::from(c) + 0.125; n]).collect(),
        })?
        .into_composite();
        let p = [3.125, 4.5, 2.375];
        let expected = map.map_point(p);
        s.add_mapping("field", "a", "b", map)?;
        s.add_points("tip", "a", "user", p.to_vec())?;
        s.record(Curation {
            agent: "user".into(),
            target: Target::Mapping("field".into()),
            action: "review".into(),
        })?;
        let path = std::path::Path::new(&dir).join(format!("synthetic-{size}.h5"));
        let f = File::create_new(&path)?;
        let before = LIVE.load(Relaxed);
        PEAK.store(before, Relaxed);
        let f = s.write(f)?;
        let write_extra = PEAK.load(Relaxed) - before;
        let bytes = f.metadata()?.len();
        drop((s, f));
        let before = LIVE.load(Relaxed);
        PEAK.store(before, Relaxed);
        let back = Subject::<3>::read(File::open(path)?, usize::try_from(bytes)?)?;
        let read_peak = PEAK.load(Relaxed) - before;
        let retained = LIVE.load(Relaxed) - before;
        assert_eq!(
            expected.map(f64::to_bits),
            back.mapping("field")
                .expect("mapping")
                .map
                .map_point(p)
                .map(f64::to_bits)
        );
        let payload = n * 24;
        writeln!(out, "side={size} coefficients={payload} file={bytes} write_extra={write_extra} read_peak={read_peak} retained={retained}")?;
        assert!(write_extra < 1024 * 1024 && read_peak < payload + 1024 * 1024);
    }
    out.flush()?;
    Ok(())
}
