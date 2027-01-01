"""Linux stress check for two overlapping CT-first desktop imports. No identifiers in output."""

from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile
from time import monotonic, sleep
from zipfile import ZipFile
import argparse
import hashlib
import json
import subprocess

from verify import ARCHIVE, MEMBERS, check_refusal, command, extract, require, verify_hash


def rss_kib(pid):
    try:
        lines = Path(f"/proc/{pid}/status").read_text().splitlines()
    except (FileNotFoundError, ProcessLookupError):
        return 0
    return next((int(line.split()[1]) for line in lines if line.startswith("VmRSS:")), 0)


def run(binary, source):
    with TemporaryDirectory() as root, ExitStack() as cleanup:
        cases = []
        for depth, ct, pt in [(1078, 2, 0), (1180, 4, 3)]:
            folder = Path(root) / str(depth) / "study"
            folder.mkdir(parents=True)
            first = extract(source, ct, folder / "a.dcm")
            second = extract(source, pt, folder / "b.dcm")
            require(first.Modality == "CT" and second.Modality == "PT", "order")
            cases.append((depth, folder, first, second, ct, pt))

        jobs = []
        start = monotonic()
        try:
            for _, folder, first, second, _, _ in cases:
                out = cleanup.enter_context(TemporaryFile())
                err = cleanup.enter_context(TemporaryFile())
                proc = subprocess.Popen(command(binary, folder, first, second), stdout=out, stderr=err)
                jobs.append((proc, out, err))
            overlap = 0
            peak = 0
            peaks = [0, 0]
            at_peak = [0, 0]
            peak_time = 0.0
            previous_time = 0.0
            previous_total = 0
            kib_seconds = 0.0
            elapsed = [None, None]
            while None in elapsed:
                now = monotonic() - start
                require(now < 300, "concurrent import timed out")
                rss = []
                for index, (proc, _, _) in enumerate(jobs):
                    if proc.poll() is not None and elapsed[index] is None:
                        elapsed[index] = round(now, 3)
                    rss.append(rss_kib(proc.pid) if elapsed[index] is None else 0)
                    peaks[index] = max(peaks[index], rss[index])
                # Sample spacing varies under pressure. Integrate using the
                # measured interval and keep only the last sample and maximum.
                total = sum(rss)
                kib_seconds += (now - previous_time) * (previous_total + total) / 2
                previous_time, previous_total = now, total
                if total > peak:
                    peak, at_peak, peak_time = total, rss, now
                overlap += int(min(rss) > 64 * 1024)
                sleep(0.05)
        finally:
            for proc, _, _ in jobs:
                if proc.poll() is None:
                    proc.kill()
                proc.wait()

        report = dict(frames=[1078, 1180], seconds=elapsed, peak_kib=peaks,
                      combined_peak_kib=peak, overlap_samples=overlap,
                      rss_at_combined_peak_kib=at_peak, peak_seconds=round(peak_time, 3),
                      combined_mib_seconds=round(kib_seconds / 1024, 3))
        print(json.dumps(report), flush=True)
        for (depth, folder, first, _, ct, pt), (proc, out, err) in zip(cases, jobs, strict=True):
            out.seek(0)
            err.seek(0)
            result = subprocess.CompletedProcess([], proc.returncode, out.read().decode(), err.read().decode())
            check_refusal(result, folder, first, depth)
            verify_hash(folder / "a.dcm", MEMBERS[ct])
            verify_hash(folder / "b.dcm", MEMBERS[pt])
        require(overlap > 0, "both viewers must have resident image data concurrently")
        require(peak <= 3 * 1024 * 1024, "combined sampled RSS exceeded 3 GiB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    with args.archive.open("rb") as data:
        require(hashlib.file_digest(data, "sha256").hexdigest() == ARCHIVE, "archive digest")
        data.seek(0)
        with ZipFile(data) as archive:
            run(args.binary.resolve(), archive)
