"""Standalone qualification tests; no native compiler, network, or Atlas checkout."""

from __future__ import annotations

import hashlib
import json
from contextlib import contextmanager
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from PIL import Image

from scripts import capture_source, qualify_manual_capture as qualify
from scripts import standalone_capture_runtime as runtime


PASS = (
    f"running 1 test\ntest {qualify.TEST} ... ok\n\n"
    "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; "
    "42 filtered out; finished in 0.10s\n"
)


class StandaloneQualificationTests(unittest.TestCase):
    def test_exact_named_pass_and_crlf(self):
        self.assertTrue(qualify.exactly_one_pass(PASS))
        self.assertTrue(qualify.exactly_one_pass(PASS.replace("\n", "\r\n")))

    def test_wrong_count_name_or_result_is_rejected(self):
        for output in (
            "", PASS.replace("running 1 test", "running 0 tests"),
            PASS.replace(qualify.TEST, "unrelated"), PASS + PASS,
            PASS.replace("0 ignored", "1 ignored"), PASS.replace("... ok", "... FAILED"),
        ):
            with self.subTest(output=output):
                self.assertFalse(qualify.exactly_one_pass(output))

    def test_exact_libtest_command_uses_locked_workspace(self):
        command = qualify.capture_command(Path("source"))
        self.assertIn("--locked", command)
        self.assertEqual(command[-5:], ["--lib", qualify.TEST, "--", "--exact", "--test-threads=1"])

    def test_hashes_are_verified_before_import(self):
        payload = b"verified bytes"
        with patch.dict(runtime.SHA256, {"process_tree.py": hashlib.sha256(payload).hexdigest()}):
            self.assertEqual(runtime.verified_module("process_tree.py", payload), payload)
            with self.assertRaises(capture_source.CaptureSourceError):
                runtime.verified_module("process_tree.py", payload + b"!")
            with self.assertRaises(capture_source.CaptureSourceError):
                runtime.verified_module("other.py", payload)

    def test_corrupt_offline_bundle_never_imports(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in runtime.SHA256:
                (root / name).write_bytes(b"corrupt")
            with patch.object(capture_source, "load_process_tree") as load:
                with self.assertRaises(capture_source.CaptureSourceError):
                    with runtime.process_runner(root):
                        self.fail("invalid bundle loaded")
                load.assert_not_called()

    def test_source_snapshot_ignores_untracked_build_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("Cargo.toml", "Cargo.lock", "rust-toolchain.toml"):
                (root / name).write_text(name, encoding="utf-8")
            (root / "target").mkdir()
            (root / "target" / "Cargo.toml").write_text("build output", encoding="utf-8")
            runner = SimpleNamespace(run=lambda *a, **k: SimpleNamespace(
                returncode=0, stdout=b"Cargo.toml\0Cargo.lock\0rust-toolchain.toml\0",
            ))
            snapshot = qualify.source_snapshot(runner, root, {})
            self.assertEqual(set(snapshot), {"Cargo.toml", "Cargo.lock", "rust-toolchain.toml"})

    def test_end_to_end_admission_checks_frames_and_exact_test(self):
        class FakeRunner:
            class ProcessTreeTimeout(Exception):
                pass

            class ProcessTreeOutputLimit(Exception):
                pass

            class ProcessTreeCleanupError(Exception):
                pass

            def __init__(self, output, missing):
                self.output = output
                self.missing = missing

            def run(self, command, **kwargs):
                if command[0] == "cargo" and command[1] == "test":
                    root = Path(kwargs["env"]["RITK_MANUAL_CAPTURE_DIR"])
                    names = capture_source.CAPTURE_FRAME_STEMS
                    for stem in names[:3] if self.missing else names:
                        Image.new("RGBA", capture_source.FRAME_SIZE, (7, 11, 13, 255)).save(
                            root / f"{stem}.png"
                        )
                    return SimpleNamespace(
                        returncode=0, stdout=self.output.encode("utf-8"), stderr=b"",
                    )
                if "ls-files" in command:
                    return SimpleNamespace(
                        returncode=0, stdout=b"Cargo.toml\0Cargo.lock\0rust-toolchain.toml\0",
                        stderr=b"",
                    )
                return SimpleNamespace(returncode=0, stdout=b"fixture\n", stderr=b"")

        for output, missing, accepted in ((PASS, False, True), ("", False, False),
                                          (PASS, True, False)):
            with self.subTest(missing=missing, accepted=accepted):
                with tempfile.TemporaryDirectory() as directory:
                    root = Path(directory)
                    (root / ".git").mkdir()
                    (root / "Cargo.toml").write_text("[workspace]\n", encoding="utf-8")
                    (root / "Cargo.lock").write_text("lock\n", encoding="utf-8")
                    (root / "rust-toolchain.toml").write_text(
                        '[toolchain]\nchannel = "stable"\n', encoding="utf-8",
                    )
                    args = SimpleNamespace(
                        source_root=root, repository=root, capture_root=root / "frames",
                        capture_record=root / "record.json", study=None, runtime_root=None,
                    )
                    runner = FakeRunner(output, missing)

                    @contextmanager
                    def fake_runtime(_root):
                        yield runner

                    with patch.object(runtime, "process_runner", fake_runtime):
                        if accepted:
                            qualify.run_capture(args)
                        else:
                            with self.assertRaises(capture_source.CaptureSourceError):
                                qualify.run_capture(args)
                    record = json.loads(args.capture_record.read_text("utf-8"))
                    self.assertEqual(record["qualification"]["status"],
                                     "accepted" if accepted else "rejected")
                    self.assertFalse(record["publication_admission"])
                    with self.assertRaises(capture_source.CaptureSourceError):
                        capture_source.load_stage(
                            args.capture_record.read_bytes(), args.capture_root,
                        )


if __name__ == "__main__":
    unittest.main()
