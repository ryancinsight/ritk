"""Compile independent consumers against published and candidate RITK packages."""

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


# Keep the last pre-typed-index graph as a separate, registry-only control.
PUBLISHED = {
    "ritk-spatial": "0.9.0",
    "ritk-annotation": "0.8.0",
    "ritk-parcellation": "0.6.0",
    "ritk-diffusion-scheme": "0.8.0",
}

# Preserve the last reviewed releases in the external consumer after the
# workspace manifests advance. These versions are never publication inputs.
REGISTRY_ONLY = {
    "ritk-codecs": "0.10.1",
    "ritk-dicom": "0.10.0",
    "ritk-filter": "0.10.0",
    "ritk-image": "0.10.1",
    "ritk-interpolation": "0.10.0",
    "ritk-io": "0.20.0",
    "ritk-metaimage": "0.7.0",
    "ritk-mif": "0.8.0",
    "ritk-model": "0.7.1",
    "ritk-nrrd": "0.8.0",
    "ritk-registration": "0.61.0",
    "ritk-spatial": "0.10.0",
    "ritk-statistics": "0.11.1",
    "ritk-tensor-ops": "0.8.0",
    "ritk-tiff": "0.7.0",
}

TYPED_CLIENT = """
pub fn voxel(grid: &ritk_spatial::CartesianGridGeometry<3>) -> ritk_spatial::Point<3> {
    grid.point(ritk_spatial::ContinuousIndex::new([2., 1., 4.]))
}
"""


EXPORT_CLIENT = """
use ritk_io::format::dicom::anonymize::{
    CodedExportError, CodedStudyExport, CodedStudyFiles, CodedStudyProfile,
};

pub fn coded(
    profile: CodedStudyProfile,
    files: Vec<(&std::path::Path, &[u8])>,
) -> Result<CodedStudyExport<CodedStudyFiles>, CodedExportError> {
    let CodedStudyExport { output, clock } = profile.export_buffers(files)?;
    Ok(CodedStudyExport { output, clock })
}
"""


def main():
    metadata = json.loads(subprocess.check_output(
        ["cargo", "metadata", "--locked", "--no-deps", "--format-version", "1"]
    ))
    target = Path(metadata["target_directory"])
    pending = set(filter(None, os.environ["PENDING"].split(",")))
    cohort = json.loads(os.environ["COHORT"])
    versions = {p["name"]: p["version"] for p in metadata["packages"]
                if p["name"] in PUBLISHED}
    check_client(PUBLISHED, target, set(), CLIENT, ['aequitas = "0.12"', 'eunomia = "0.13.5"'])
    # Use the planner's exact archives. A dependency omitted from the plan
    # must already resolve at its reviewed version from the public index.
    if not pending <= cohort.keys():
        raise ValueError("Planner selected a package outside the reviewed release")
    # A newly reviewed cohort supersedes the corresponding registry versions.
    check_client(REGISTRY_ONLY | cohort, target, pending, CLIENT + TYPED_CLIENT + EXPORT_CLIENT, ['aequitas = "0.12"', 'eunomia = "0.14.1"'])
    # Package the complete geometry graph together as an independent check.
    # A published direction vector must have the same spatial type as the client.
    packages = [arg for name in PUBLISHED for arg in ("-p", name)]
    subprocess.run(["cargo", "package", "--locked", *packages], check=True)
    check_client(versions, target, set(PUBLISHED), CLIENT + TYPED_CLIENT, ['aequitas = "0.12"', 'eunomia = "0.14.1"'])


def check_client(versions, target, archives, code, deps):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        deps = list(deps)
        patches = []
        for name, version in versions.items():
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
        graph = json.loads(subprocess.check_output(
            ["cargo", "metadata", "--locked", "--format-version", "1"], cwd=root
        ))
        for name, expected in versions.items():
            resolved = [p["version"] for p in graph["packages"] if p["name"] == name]
            if resolved != [expected]:
                raise ValueError(f"{name} must resolve only to {expected}, got {resolved}")


if __name__ == "__main__":
    main()
