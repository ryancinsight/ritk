"""Build both probes against the exact locked registration artifacts."""
import json
import pathlib
import subprocess
import tomllib

root = pathlib.Path(__file__).parent
lock = tomllib.loads(pathlib.Path("Cargo.lock").read_text())
provider, = [p for p in lock["package"] if p["name"] == "daedalus-optim"]
print("Daedalus dependency", provider, flush=True)
fixture = pathlib.Path("crates/ritk-registration/tests/elastix_lbfgs.rs").read_text()
prefix = fixture.split("#[test]", 1)[0]
for kind in ("measure", "browser"):
    opts = []
    link = []
    if kind == "browser":
        opts = ["--target", "wasm32-unknown-unknown"]
        link = ["--crate-type=cdylib", "-Ldependency=target/release/deps"]
    records = subprocess.check_output([
        "cargo", "build", "--locked", "--release", "-p", "ritk-registration",
        "--message-format=json-render-diagnostics", *opts,
    ], text=True)
    artifacts = [json.loads(line) for line in records.splitlines()]
    def library(name, package):
        paths = {pathlib.Path(f) for a in artifacts if a["reason"] == "compiler-artifact"
                 and a["target"]["name"] == name and package in a["package_id"]
                 for f in a["filenames"] if f.endswith(".rlib")}
        result, = paths
        return result
    reg = library("ritk_registration", "ritk-registration")
    leto = library("leto", "leto@0.55.2")
    source = pathlib.Path("target") / (kind + ".rs")
    source.write_text(prefix + (root / "allocator.rs").read_text() + (root / source.name).read_text())
    subprocess.run([
        "rustc", "--edition=2024", "-O", *opts, *link, str(source),
        f"-Ldependency={leto.parent}", "--extern", f"ritk_registration={reg}",
        "--extern", f"leto={leto}", "-o", "target/" + ("test.wasm" if opts else "measure")
    ], check=True)
