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


# The published graph is an independent compatibility check while the next
# spatial API and its public consumers are held outside automatic publication.
PUBLISHED = {
    "ritk-spatial": "0.9.0",
    "ritk-annotation": "0.8.0",
    "ritk-parcellation": "0.6.0",
    "ritk-diffusion-scheme": "0.8.0",
}

TYPED_CLIENT = """
pub fn voxel(grid: &ritk_spatial::CartesianGridGeometry<3>) -> ritk_spatial::Point<3> {
    grid.point(ritk_spatial::ContinuousIndex::new([2., 1., 4.]))
}
"""


def main():
    metadata = json.loads(subprocess.check_output(
        ["cargo", "metadata", "--locked", "--no-deps", "--format-version", "1"]
    ))
    target = Path(metadata["target_directory"])
    pending = set(os.environ["PENDING"].split(","))
    versions = {p["name"]: p["version"] for p in metadata["packages"]
                if p["name"] in PUBLISHED}
    check_client(PUBLISHED, target, set(), CLIENT)
    # Keep any pending archives exactly as produced by the release planner.
    if pending.intersection(PUBLISHED):
        check_client(versions, target, pending, CLIENT + TYPED_CLIENT)
    # Package the complete graph together, including deliberately held versions.
    # A published direction vector must have the same spatial type as the client.
    packages = [arg for name in PUBLISHED for arg in ("-p", name)]
    subprocess.run(["cargo", "package", "--locked", *packages], check=True)
    check_client(versions, target, set(PUBLISHED), CLIENT + TYPED_CLIENT)


def check_client(versions, target, archives, code):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        deps = ['aequitas = "0.12"', 'eunomia = "0.13.5"']
        patches = []
        for name in PUBLISHED:
            version = versions[name]
            deps.append(f'{name} = "={version}"')
            if name in archives:
                folder = f"{name}-{version}"
                with tarfile.open(target / "package" / f"{folder}.crate") as archive:
                    archive.extractall(root, filter="data")
                patches.append(f'{name} = {{ path = "{folder}" }}')
        manifest = ['[package]', 'name = "geometry-consumer"', 'version = "0.1.0"',
                    'edition = "2024"', '[dependencies]', *deps]
        if patches:
            manifest.extend(["[patch.crates-io]", *patches])
        (root / "Cargo.toml").write_text("\n".join(manifest) + "\n", encoding="utf8")
        (root / "src").mkdir()
        (root / "src/lib.rs").write_text(code, encoding="utf8")
        subprocess.run(["cargo", "check", "--lib"], cwd=root, check=True)


if __name__ == "__main__":
    main()
