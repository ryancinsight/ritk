"""Release admission rejects artifacts from a different source, run or digest."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import sys
import unittest
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import preview_stage as stage


class Admission(unittest.TestCase):
    # Public 0.16.0 package run, with its actual release branch and source SHA.
    build = "52052464612"
    verify = "52057744650"
    sha = "f5076db6d05bdb948c9b64014dc0fa064f742499"
    branch = "release/asterslice-016-privacy"

    def test_only_completed_in_repo_build_on_this_commit(self):
        run = dict(id=int(self.build), head_repository={"full_name": "ryancinsight/ritk"},
                   event="workflow_dispatch", status="completed", conclusion="success",
                   path=".github/workflows/metis-package.yml", head_sha=self.sha,
                   head_branch=self.branch)
        stage.check_run(run, self.build, self.sha, self.branch)
        for key, wrong in dict(head_sha="ee79aec7330dc43142c90756e0de1d98102e705a",
                               head_branch="main", id=int(self.verify), event="pull_request",
                               path=".github/workflows/release.yml", status="queued",
                               conclusion="failure", head_repository={"full_name": "fork/ritk"}).items():
            with self.subTest(key=key), self.assertRaises(ValueError):
                stage.check_run({**run, key: wrong}, self.build, self.sha, self.branch)

    def test_verified_receipt_binds_both_runs_and_portable_bytes(self):
        digest = "ace031172efa2bb15b5fe31507886307b3213bfc218b68d7e997e20ab455d8db"
        metis = "9dfc483fb274394124ac8aea510f90e96ba9e7c3"
        receipt = dict(sha=self.sha, build=self.build, verify=self.verify, exe=digest, metis=metis)
        stage.check_receipt(receipt, self.sha, self.build, self.verify, digest, metis)
        for key in receipt:
            with self.subTest(key=key), self.assertRaises(ValueError):
                stage.check_receipt({**receipt, key: receipt[key][:-1]},
                                    self.sha, self.build, self.verify, digest, metis)

    def test_digest_precedes_archive_reads_and_missing_members_fail(self):
        notice = ROOT / "crates/ritk-snap/models/README.md"
        data = BytesIO()
        with ZipFile(data, "w") as archive:
            archive.write(notice, "OCR.md")
        blob = data.getvalue()
        digest = "sha256:" + sha256(blob).hexdigest()
        self.assertEqual(stage.unpack(blob, digest, ["OCR.md"]), [notice.read_bytes()])
        with self.assertRaisesRegex(ValueError, "digest"):
            stage.unpack(blob + b"extra", digest, ["OCR.md"])
        with self.assertRaisesRegex(ValueError, "member"):
            stage.unpack(blob, digest, ["unknown"])

    def test_attribution_matches_both_shipped_models(self):
        self.assertEqual(stage.attribution(ROOT), (ROOT / "crates/ritk-snap/models/README.md").read_bytes())
