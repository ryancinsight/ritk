"""Pair private RITK hot paths in a temporary release binary. Run at repo root."""
import csv
import io
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from statistics import median

REGISTRATION = Path("crates/ritk-registration/src")


def expose(tree, dest, original):
    """Copy method bodies verbatim. Expose the private functions to one driver."""
    src = tree / REGISTRATION / "classical"
    shutil.copytree(src / "robust_rigid", dest / "robust_rigid")
    shutil.copy(src / "error.rs", dest)
    shutil.copy(src / "robust_rigid_tests.rs", dest)
    shutil.copytree(src / "spatial", dest / "spatial")
    # Each module needs its own visibility boundary in the paired crate.
    for file in dest.rglob("*.rs"):
        file.write_text(file.read_text().replace("pub(in crate::classical)", "pub(crate)"))
    engine = (src / "engine/registration.rs").read_text()
    body = engine[engine.index("        if fixed.shape()"):engine.index("        Ok(RegistrationResult")]
    (dest / "mod.rs").write_text("""
pub mod robust_rigid;
pub mod spatial;
pub mod error;
use spatial::*;
use leto::Array2;
use error::{RegistrationError,Result};
use crate::types::AffineTransform;
type Matrix3=leto::FixedMatrix<f64,3,3>;
pub fn landmarks(fixed:&Array2<f64>,moving:&Array2<f64>)->Result<(AffineTransform,f64)>{
""" + body + """
    Ok((transform,fre))
}
pub fn refit(x:&[robust_rigid::RigidCorrespondence],indices:&[usize])->AffineTransform {
    robust_rigid::fit_indices(x,indices).expect("refit")
}
""")
    # Exclude unrelated volume resampling and its execution backend.
    spatial = dest / "spatial/mod.rs"
    spatial.write_text("\n".join(
        line for line in spatial.read_text().splitlines()
        if not line.startswith(("mod volume;", "mod linear;", "mod rigid;", "pub use volume::",
                                "pub use linear::", "pub(crate) use linear::", "pub(crate) use rigid::"))
    ))
    mean = ('lie::log_euclidean_mean(a,&lie::invert_rigid(b).expect("inverse"))'
            if original else 'lie::symmetric_mean(a,b)')
    with (dest / "robust_rigid/mod.rs").open("a") as file:
        file.write("""
pub fn data(x:&[[f64;3]],y:&[[f64;3]])->Vec<RigidCorrespondence>{
    x.iter().zip(y).map(|(&source_mm,&target_mm)|RigidCorrespondence{source_mm,target_mm}).collect()
}
pub fn avg(a:&crate::types::AffineTransform,b:&crate::types::AffineTransform)->crate::types::AffineTransform {
""" + mean + '.expect("mean")\n}\n')


def prepare(root, baseline):
    src = root / "src"
    src.mkdir()
    expose(baseline, src / "base", True)
    expose(Path.cwd(), src / "classical", False)
    shutil.copy(REGISTRATION / "types/affine_transform.rs", src / "types.rs")
    shutil.copy(Path(__file__).with_name("rigid.rs"), src / "main.rs")
    shutil.copy("Cargo.lock", root)
    deps = [line for line in Path("Cargo.toml").read_text().splitlines()
            if line.partition(" = ")[0] in ("leto", "leto-ops", "leto-rigid", "leto-ops-rigid")]
    assert len(deps) == 4
    (root / "Cargo.toml").write_text("""
[workspace]
[package]
name = "rigid-cost"
version = "0.0.0"
edition = "2024"
publish = false
[features]
count = []
# The production AffineTransform has optional serialization derives.
[lints.rust]
unexpected_cfgs = { level = "warn", check-cfg = ['cfg(feature, values("serde"))'] }
[dependencies]
thiserror = "2"
""" + "\n".join(deps) + "\n")


def qualify(root):
    # Never include instrumentation in timed trials.
    subprocess.run(["cargo", "test", "--release", "--quiet"], check=True, cwd=root)
    for flags in (["--features", "count"], []):
        result = subprocess.run(["cargo", "run", "--release", "--locked", *flags],
                                cwd=root, check=True, text=True, stdout=subprocess.PIPE)
        print(result.stdout, flush=True)
    groups = defaultdict(list)
    for row in csv.DictReader(io.StringIO(result.stdout)):
        groups[row["case"], row["n"]].append((float(row["base_ns"]), float(row["new_ns"])))
    assert len(groups) == 10 and ("mean", "1") in groups
    for key, pairs in groups.items():
        assert len(pairs) == 15
        ratio = median(b / a for a, b in pairs)
        a, b = map(median, zip(*pairs))
        print(*key, f"baseline {a:.2f} ns, candidate {b:.2f} ns, paired ratio {ratio:.3f}")
        if ratio > 1.0:
            raise RuntimeError(f"median slowdown for {key}")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        prepare(root, Path(sys.argv[1]))
        qualify(root)
