"""Keep the installed application and its Cargo-built executable in sync."""

import json
from pathlib import Path
import tomllib
import unittest


class AsterPackage(unittest.TestCase):
    def test_installer_matches_binary(self):
        root = Path(__file__).resolve().parents[2]
        package = json.loads((root / "metis.json").read_text(encoding="utf-8"))
        with (root / "crates/ritk-snap/Cargo.toml").open("rb") as source:
            manifest = tomllib.load(source)
        # The CLI's --version is derived from this crate by clap.
        entry = package["entry"]
        self.assertEqual(package["version"], manifest["package"]["version"])
        self.assertEqual(package["binaries"], [{"package": manifest["package"]["name"], "bin": entry}])
        self.assertIn(entry, [target["name"] for target in manifest["bin"]])
