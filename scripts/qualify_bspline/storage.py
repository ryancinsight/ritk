"""Link the allocation probe against the same libraries as the integration tests."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

here = Path(__file__).resolve().parent
cmd = ["cargo", "test", "--locked", "--release", "-p", "ritk-transform", "-p", "ritk-subject",
       "--tests", "--no-run", "--message-format=json"]
artifacts = [json.loads(line) for line in subprocess.check_output(cmd, text=True).splitlines()]
args = []
for name in ("ritk_subject", "ritk_transform", "ritk_spatial"):
    archive, = [Path(f) for item in artifacts if item.get("target", {}).get("name") == name
                for f in item.get("filenames", []) if f.endswith(".rlib")]
    args += ["--extern", f"{name}={archive}"]
with tempfile.TemporaryDirectory() as d:
    exe = Path(d)/"storage"
    subprocess.run(["rustc", "-O", "--edition=2024", here/"storage.rs",
                    "-L", f"dependency={archive.parent}", *args, "-o", exe], check=True)
    subprocess.run([exe, d], check=True)
    subprocess.run([sys.executable, here/"check_storage.py", d], check=True)
    subprocess.run(["rustc", "-O", "--edition=2024", here/"publication.rs",
                    "-L", f"dependency={archive.parent}", *args, "-o", exe], check=True)
    subprocess.run([exe, d], check=True)
    subprocess.run([sys.executable, here/"check_publication.py", d], check=True)
