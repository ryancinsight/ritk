"""Compile a separate client against the packaged public geometry types."""

import json
import os
from pathlib import Path
import subprocess
import tarfile
import tempfile

CLIENT = """
use aequitas::systems::si::quantities::Length;

pub fn grid(spacing: [Length<f64>; 3], origin: [Length<f64>; 3]) {
    ritk_parcellation::ParcellationGrid::try_new_typed(
        [2; 3], spacing, origin, [1., 0., 0., 0., 1., 0., 0., 0., 1.],
    ).unwrap();
}

pub fn eigen<T: eunomia::RealField>(m: [[T; 3]; 3]) {
    let _ = ritk_spatial::symmetric_eigen_3x3(m);
}

pub fn direction(bvec: &str) -> ritk_spatial::Vector<3> {
    ritk_diffusion_scheme::parse_fsl_bvec(bvec).unwrap()[0]
}
"""


def main():
    metadata = json.loads(subprocess.check_output(
        ["cargo", "metadata", "--locked", "--no-deps", "--format-version", "1"]
    ))
    target = Path(metadata["target_directory"])
    pending = set(os.environ["PENDING"].split(","))
    versions = {p["name"]: p["version"] for p in metadata["packages"]}
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        deps = ['aequitas = "0.11"', 'eunomia = "0.13.5"']
        patches = []
        for name in ("ritk-spatial", "ritk-annotation", "ritk-parcellation",
                     "ritk-diffusion-scheme"):
            version = versions[name]
            deps.append(f'{name} = "={version}"')
            if name in pending:
                folder = f"{name}-{version}"
                with tarfile.open(target / "package" / f"{folder}.crate") as archive:
                    archive.extractall(root, filter="data")
                patches.append(f'{name} = {{ path = "{folder}" }}')
        manifest = ['[package]', 'name = "geometry-consumer"', 'version = "0.1.0"',
                    'edition = "2024"', '[dependencies]', *deps, '[patch.crates-io]', *patches]
        (root / "Cargo.toml").write_text("\n".join(manifest) + "\n", encoding="utf8")
        (root / "src").mkdir()
        (root / "src/lib.rs").write_text(CLIENT, encoding="utf8")
        subprocess.run(["cargo", "check", "--lib"], cwd=root, check=True)


if __name__ == "__main__":
    main()
