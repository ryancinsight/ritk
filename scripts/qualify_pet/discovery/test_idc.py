"""Regression checks using the live, versioned instance table and exact DICOM UIDs."""

import unittest
from collections import Counter
from dataclasses import replace

import pyarrow as pa

from audit_idc import (
    V26,
    aggregate,
    count_classes,
    inventory,
    pet_counts,
    read_shard,
    summarize,
)


class Discovery(unittest.TestCase):
    def test_exact_classes(self):
        # PS3.4 B.5. A detector based on prefix, suffix or modality fails here.
        root = "1.2.840.10008.5.1.4.1.1."
        classes = pa.chunked_array(
            [
                [root + "128", root + "128.1", root + "128.1"],
                [root + "130"] * 3 + [root + "130.1", "1.2.130"],
            ]
        )
        self.assertEqual(
            pet_counts(count_classes(classes)),
            {"classic": 1, "legacy_converted": 2, "enhanced": 3},
        )

    def test_open_research_export_is_a_candidate_only(self):
        # Zenodo 3968290, members 0 and 2. A real .130 and a classic CT.
        rows = [
            ("0", 252828948, Counter(["1.2.840.10008.5.1.4.1.1.130"])),
            ("2", 252178206, Counter(["1.2.840.10008.5.1.4.1.1.2"])),
        ]
        report = aggregate(rows)
        self.assertEqual(report["enhanced_pet_shards"], ["0"])
        self.assertEqual(report["pet"]["enhanced"], 1)
        self.assertIn("unverified", report["scope"])

    def test_missing_class_invalidates_scan(self):
        for missing in (None, "", " ", "1.2.840..130", "1.2.0130", "1.02.3"):
            with self.subTest(missing=missing), self.assertRaises(ValueError):
                count_classes(
                    pa.chunked_array([["1.2.840.10008.5.1.4.1.1.128", missing]])
                )

    def test_multigroup_shard_and_coverage(self):
        objects = inventory(V26)
        self.assertEqual(len(objects), 2388)
        # Independent HTTP range read of this two-group shard. One Enhanced CT
        # among 20,000 objects detects accidental row-group or rare-class loss.
        shard = objects[642]
        classes = read_shard(shard)
        self.assertEqual(classes.total(), 20_000)
        self.assertEqual(classes["1.2.840.10008.5.1.4.1.1.2.1"], 1)
        self.assertEqual(classes["1.2.840.10008.5.1.4.1.1.2"], 11_037)
        self.assertEqual(
            pet_counts(classes), {"classic": 648, "legacy_converted": 0, "enhanced": 0}
        )
        partial = replace(
            V26,
            shards=1,
            instances=20_000,
            digest="55cef1d565cc3ce6d68750c911dcf847aa026e78645539cf4a1156f51c045faf",
        )
        output = summarize(partial, [shard], [classes])
        self.assertEqual(output["instances"], 20_000)
        self.assertEqual(output["enhanced_pet_shards"], [])
        self.assertEqual(output["pet"], pet_counts(classes))
        with self.assertRaisesRegex(ValueError, "shard count"):
            summarize(V26, [shard], [classes])
        with self.assertRaises(ValueError):
            summarize(partial, [shard], [])
        with self.assertRaisesRegex(ValueError, "instance count"):
            summarize(
                partial, [shard], [classes - Counter({"1.2.840.10008.5.1.4.1.1.2": 1})]
            )
        with self.assertRaisesRegex(ValueError, "digest"):
            summarize(replace(partial, digest=V26.digest), [shard], [classes])


if __name__ == "__main__":
    unittest.main()
