//! Re-encode an independent ITK file and emit mapped probe coordinates.
use anyhow::{ensure, Result};
use ritk_transform::ItkTransformFile;
use std::{
    fs::{self, File},
    io::{BufRead, BufWriter, Write},
    path::Path,
};
fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().collect();
    ensure!(args.len() == 3, "expected source path and output prefix");
    let path = Path::new(&args[1]);
    let output = &args[2];
    let file = match path.extension().and_then(|x| x.to_str()) {
        Some("h5") => ItkTransformFile::read_h5(File::open(path)?, 1 << 27)?,
        Some("mat") => ItkTransformFile::from_mat(&fs::read(path)?)?,
        _ => ItkTransformFile::from_tfm_str(&fs::read_to_string(path)?)?,
    };
    fs::write(format!("{output}.tfm"), file.to_tfm_string())?;
    file.write_h5(File::create_new(format!("{output}.h5"))?)?;
    if file.blocks().len() == 1 {
        file.write_mat(BufWriter::new(File::create_new(format!("{output}.mat"))?))?;
    }
    match file.dimensionality() {
        2 => map::<2>(file, output),
        _ => map::<3>(file, output),
    }
}
fn map<const D: usize>(file: ItkTransformFile, output: &str) -> Result<()> {
    let live = file.into_live::<D>()?;
    let rebuilt = ItkTransformFile::from_live(&live)?;
    rebuilt.write_h5(File::create_new(format!("{output}.live.h5"))?)?;
    let back = rebuilt.into_live::<D>()?;
    let mut out = std::io::stdout().lock();
    for line in std::io::stdin().lock().lines() {
        let coords = line?
            .split_whitespace()
            .map(str::parse)
            .collect::<Result<Vec<f64>, _>>()?;
        let p = coords.as_slice().try_into()?;
        let q = live.map_point(p);
        ensure!(
            q.map(f64::to_bits) == back.map_point(p).map(f64::to_bits),
            "live mapping changed"
        );
        for x in q {
            write!(out, "{x} ")?;
        }
        writeln!(out)?;
    }
    Ok(())
}
