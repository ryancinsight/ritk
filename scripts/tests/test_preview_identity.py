"""The release branch, workspace manifests and Git-pinned packager must agree."""
from pathlib import Path
import json
import sys
import tomllib
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import preview_identity as identity


class PreviewIdentity(unittest.TestCase):
    def test_checked_in_package_and_framework(self):
        manifest = json.loads((ROOT / "metis.json").read_bytes())
        lock = tomllib.loads((ROOT / "Cargo.lock").read_text())
        metis = next(p["source"] for p in lock["package"] if p["name"] == "metis-web")
        revision = metis.split("#")[1]
        self.assertEqual(identity.validate(ROOT, revision), manifest["version"])
        other = next(p["source"] for p in lock["package"]
                     if p.get("source", "").startswith("git+") and "metis.git" not in p["source"])
        for invalid in (other.split("#")[1], revision.upper(), revision + "\n", revision[:12]):
            with self.subTest(revision=invalid), self.assertRaises(ValueError):
                identity.validate(ROOT, invalid)

    def test_exact_preview_branch(self):
        ref = "refs/heads/release/asterslice-0.18.0"
        identity.check_ref(ref, "0.18.0")
        for invalid in ("refs/tags/asterslice-v0.18.0", ref + "-rc", ref.replace("18", "17")):
            with self.subTest(ref=invalid), self.assertRaises(ValueError):
                identity.check_ref(invalid, "0.18.0")
        for invalid in ("../main", "0.18", "0.018.0", "0.18.0; echo unexpected", "0.18.0\n"):
            with self.subTest(version=invalid), self.assertRaises(ValueError):
                identity.check_ref("refs/heads/release/asterslice-" + invalid, invalid)
