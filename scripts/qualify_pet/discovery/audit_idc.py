"""Count top-level DICOM SOP classes across IDC instance metadata.

A series label is a lossy projection. Count each top-level value once, even
in mixed series. A match identifies a shard for provenance review only.
"""

import hashlib
import json
import logging
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from pyarrow import fs, parquet


@dataclass(frozen=True)
class Snapshot:
    version: int
    shards: int
    instances: int
    digest: str

    @property
    def prefix(self):
        return f"idc-open-metadata/bigquery_export/idc_v{self.version}/dicom_metadata"


V26 = Snapshot(
    26,
    2388,
    58_908_561,
    "d3e607d4b5258b951c10344fc92ab6aa3199583d5d180a42fc329ddf3ae1aaa0",
)
# DICOM PS3.4 Table B.5-1
PET = {
    "classic": "1.2.840.10008.5.1.4.1.1.128",
    "legacy_converted": "1.2.840.10008.5.1.4.1.1.128.1",
    "enhanced": "1.2.840.10008.5.1.4.1.1.130",
}
STORE = fs.S3FileSystem(
    anonymous=True, region="us-east-1", connect_timeout=10, request_timeout=30
)


def inventory(snapshot):
    prefix = snapshot.prefix
    files = sorted(STORE.get_file_info(fs.FileSelector(prefix)), key=lambda f: f.path)
    if len(files) != snapshot.shards:
        raise ValueError("unexpected shard count")
    for index, info in enumerate(files):
        if (
            info.path != f"{prefix}/{index:012d}.parquet"
            or not info.is_file
            or info.size <= 0
        ):
            raise ValueError(f"invalid or missing shard {index}")
    return files


def count_classes(column):
    """Count all classes, including rare classes in the last row group."""
    counts = Counter()
    for item in column.value_counts().to_pylist():
        uid = item["values"]
        if (
            not uid
            or len(uid) > 64
            or not re.fullmatch(r"(?:0|[1-9][0-9]*)(?:\.(?:0|[1-9][0-9]*))+", uid)
        ):
            raise ValueError("missing or malformed SOP Class UID")
        counts[uid] += item["counts"]
    return counts


def read_shard(info):
    # Read only the root column. Nested ReferencedSOPClassUIDs describe
    # other objects. No modality or series predicate is valid here.
    with parquet.ParquetFile(info.path, filesystem=STORE, pre_buffer=False) as source:
        column = source.read(columns=["SOPClassUID"], use_threads=False).column(
            "SOPClassUID"
        )
        counts = count_classes(column)
        if not counts or counts.total() != source.metadata.num_rows:
            raise ValueError(f"incomplete instance count in {info.path}")
        return counts


def pet_counts(classes):
    return {name: classes[uid] for name, uid in PET.items()}


def aggregate(records):
    """Hash the ordered class histograms, including non-PET classes."""
    digest = hashlib.sha256()
    total = Counter()
    candidates = []
    for key, size, counts in records:
        digest.update(
            json.dumps([key, size, counts], sort_keys=True).encode("ascii") + b"\n"
        )
        total.update(counts)
        if counts[PET["enhanced"]]:
            candidates.append(key)
    return {
        "instances": total.total(),
        "class_inventory_sha256": digest.hexdigest(),
        "sop_classes": dict(total),
        "pet": pet_counts(total),
        "enhanced_pet_shards": candidates,
        "scope": "Instance metadata only. Scanner provenance and fusion remain unverified.",
    }


def summarize(snapshot, files, observations):
    def records():
        for i, (info, counts) in enumerate(zip(files, observations, strict=True), 1):
            yield info.path.split("/", 1)[1], info.size, counts
            if i % 100 == 0 or i == snapshot.shards:
                logging.getLogger(__name__).info(
                    "Read %d/%d shards", i, snapshot.shards
                )

    if len(files) != snapshot.shards:
        raise ValueError("unexpected shard count")
    report = aggregate(records())
    if report["instances"] != snapshot.instances:
        raise ValueError("unexpected instance count")
    if report["class_inventory_sha256"] != snapshot.digest:
        raise ValueError("class inventory digest mismatch")
    return dict(report, source="s3://" + snapshot.prefix + "/", shards=len(files))


def scan(snapshot):
    files = inventory(snapshot)
    with ThreadPoolExecutor(max_workers=6) as pool:
        return summarize(snapshot, files, pool.map(read_shard, files))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    print(json.dumps(scan(V26), indent=2, sort_keys=True))
