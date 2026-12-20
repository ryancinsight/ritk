"""Run identical public-interface memory harnesses as isolated processes."""
import os
import subprocess
import sys

MIB = 1024 * 1024
MODES = ("none", "large", "many")
FIELDS = ("input", "document_peak", "document_allocs", "clone_peak",
          "clone_allocs", "metadata_peak", "metadata_allocs", "pair_peak",
          "pair_allocs", "median_ns")


def run(binary, mode):
    result = subprocess.run(
        [binary, "--ignored", "--exact", "extension_memory", "--nocapture"],
        check=True,
        env={**os.environ, "NIFTI_EXTENSION_MODE": mode},
        capture_output=True,
        text=True,
    )
    line, = [s for s in result.stdout.splitlines()
             if s.startswith("EXTENSION_MEMORY ")]
    tag, workload, *values = line.split()
    assert tag == "EXTENSION_MEMORY" and workload == mode
    return dict(zip(FIELDS, map(int, values), strict=True))


def main():
    before, after = sys.argv[1:]
    for mode in MODES:
        old, new = run(before, mode), run(after, mode)
        print(mode, "predecessor", old, "candidate", new, flush=True)
        assert old["input"] == new["input"]
        # A borrowed input requires one owned copy, plus small header and
        # descriptor allocations. Large opaque payloads must not be copied.
        if mode == "large":
            assert old["document_peak"] - new["document_peak"] >= 31 * MIB
            assert new["document_peak"] <= new["input"] + MIB
            assert old["clone_peak"] - new["clone_peak"] >= 35 * MIB
            assert new["clone_peak"] < MIB
            # Standalone metadata must own payloads but not clone the volume.
            assert new["metadata_peak"] <= 33 * MIB
            # Pair publication changes only two fixed-header framing
            # fields; stream extension bytes instead of copying the prefix.
            assert old["pair_peak"] - new["pair_peak"] >= 31 * MIB
            assert new["pair_peak"] < MIB
        elif mode == "many":
            # No per-extension payload allocation in the document parser.
            assert new["document_allocs"] * 10 < old["document_allocs"]
            assert new["clone_peak"] <= 2 * MIB
        else:
            assert new["document_peak"] <= old["document_peak"] + 4096
            assert new["clone_peak"] <= 4096
        # Generous same-runner timing gate to tolerate host noise. Memory
        # gates are deterministic requested allocation bytes, not RSS.
        assert new["median_ns"] <= old["median_ns"] * 1.35, mode


if __name__ == "__main__":
    main()
