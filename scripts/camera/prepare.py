"""Build an isolated probe with each checkout's real camera sources and locked providers."""

import shutil
import sys
import tomllib
from pathlib import Path

side, source = sys.argv[1:]
source = Path(source)
target = Path(side)
(target / "src").mkdir(parents=True, exist_ok=True)
for name in ["capture.rs", "raster.rs"]:
    shutil.copyfile(
        source / "crates/ritk-photogrammetry/src" / name, target / "src" / name
    )
shutil.copyfile(Path(__file__).with_name("meter.rs"), target / "src/main.rs")
packages = tomllib.loads((source / "Cargo.lock").read_text())["package"]
(camera,) = [p for p in packages if p["name"] == "theia-camera"]
(raster,) = [
    p
    for p in packages
    if p["name"] == "consus-raster" and p["source"].startswith("registry+")
]
revision = camera["source"].split("#")[1]
print(side, revision, raster["version"], flush=True)
(target / "Cargo.toml").write_text(f'''[package]
name = "camera-{side}"
version = "0.0.0"
edition = "2024"
publish = false
[features]
meter = []
[dependencies]
theia-camera = {{ git = "https://github.com/ryancinsight/theia.git", rev = "{revision}" }}
consus-raster = "={raster["version"]}"
''')
shutil.copyfile(source / "Cargo.lock", target / "Cargo.lock")
