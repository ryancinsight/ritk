"""Cross two independent decoder implementations with both 9/7 rounding policies."""

import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pydicom
from pydicom.encaps import get_frame

from .reference.verify import verify


def require(condition, message):
    if not condition:
        raise ValueError(message)


def integral(path):
    decoded = np.fromfile(path, dtype="<f4").reshape(512, 512)
    require(
        np.isfinite(decoded).all()
        and decoded.min() >= -32768
        and decoded.max() <= 32767,
        "range",
    )
    stored = decoded.astype("<i2")
    require(np.array_equal(stored, decoded), "fractional stored pixel")
    return stored


def exact(a, b, label):
    require(a.dtype == b.dtype == np.dtype("<i2") and a.shape == b.shape, "layout")
    differences = int(np.count_nonzero(a != b))
    if differences:
        row, col = map(int, np.argwhere(a != b)[0])
        raise ValueError(
            f"{label} pixel ({row},{col}) differs by {int(a[row, col]) - int(b[row, col])}"
        )

    return differences


def reject_mutation(a, b, copy, compare, instance):
    # Change one word of the reopened DICOM in memory only. Where possible,
    # choose the alternate decoder's actual result, not an arbitrary new code.
    where = np.flatnonzero(a != b)
    changed = a.copy()
    index = int(where[0]) if where.size else 0
    changed.flat[index] = b.flat[index] if where.size else int(a.flat[index]) ^ 1
    copy.PixelData = changed.tobytes()
    try:
        compare(a, copy, instance)
    except RuntimeError as exc:
        require("1 different samples, peak 1" in str(exc), "wrong rejection")
        return index
    raise ValueError("a one-unit corruption in the reopened DICOM was accepted")


def crosscheck(bin_dir, inputs, decoded, summary, copies, compare):
    bin_dir = bin_dir.resolve()
    name = summary["modality"] + "-" + summary["mode"]
    expected = json.loads(Path(__file__).with_name("windows.json").read_text())[name]
    total = summary["images"]
    paths = sorted(inputs.glob("*.dcm"))
    require(total == len(paths) == expected["images"], "membership")
    require(
        summary["output_sha256"] == summary["decoded_sha256"] == expected["ritk"],
        "release output changed",
    )
    for codec in ("imagecodecs", "pylibjpeg"):
        require(
            summary[codec]["decoded_sha256"] == expected["separate"],
            "packaged OpenJPEG changed",
        )
    ext = ".exe" if sys.platform == "win32" else ""
    with tempfile.TemporaryDirectory() as work:
        temp = Path(work)
        framed = temp / "streams.bin"
        with framed.open("xb") as f:
            for path in paths:
                obj = pydicom.dcmread(path)
                require(
                    path.stem == f"{int(obj.InstanceNumber):06}"
                    and obj.Modality == summary["modality"],
                    "ordering",
                )
                stream = get_frame(obj.PixelData, 0)
                f.write(len(stream).to_bytes(8, "little"))
                f.write(stream)
        digest = hashlib.sha256(framed.read_bytes()).hexdigest()
        require(
            digest == summary["compressed_sha256"] == expected["input"],
            "encoded input changed",
        )
        split = temp / "split"
        subprocess.run(
            [bin_dir / ("ritk-split" + ext), inputs, split], check=True, timeout=60
        )
        lossy = summary["mode"] in {"j2k-lossy", "j2k-detail"}
        require(lossy == ("reference" in expected), "reference coverage")
        observations = temp / "bands.bin"
        volumes = []
        for kind in ["openjpeg-split", "openjpeg-fused"]:
            raw = temp / (kind + ".bin")
            command = [bin_dir / (kind + ext), framed, raw, str(total)]
            if lossy and kind == "openjpeg-split":
                command.append(observations)
            subprocess.run(
                command,
                cwd=temp,
                check=True,
                timeout=60,
            )
            require(raw.stat().st_size == total * 512 * 512 * 2, "incomplete decode")
            volumes.append(np.fromfile(raw, dtype="<i2").reshape(total, 512, 512))
        differences = peak = frames = 0
        native_errors = split_errors = export_errors = 0
        mutation = None
        for i, path in enumerate(paths):
            native = integral(decoded / path.name)
            separate = integral(split / path.name)
            instance = int(path.stem)
            copy = pydicom.dcmread(copies[instance])
            native_errors += exact(native, volumes[1][i], f"{name}/{i} fused")
            mismatch, _ = compare(volumes[1][i], copy, instance)
            export_errors += mismatch
            split_errors += exact(separate, volumes[0][i], f"{name}/{i} split")
            distance = np.abs(native.astype(np.int32) - separate.astype(np.int32))
            count = int(np.count_nonzero(distance))
            if (not differences and count) or (i == 0 and not expected["different"]):
                index = reject_mutation(native, separate, copy, compare, instance)
                mutation = {
                    "instance": instance,
                    "row": index // 512,
                    "column": index % 512,
                    "expected": int(native.flat[index]),
                    "rejected": int(copy.pixel_array.flat[index]),
                }
            differences += count
            peak = max(peak, int(distance.max()))
            frames += int(count != 0)
        require(mutation is not None, "missing corruption control")
        first, second = (hashlib.sha256(x).hexdigest() for x in volumes)
        require(
            first == expected["separate"] and second == expected["ritk"],
            "independent reconstruction mismatch",
        )
        require(
            differences
            == expected["different"]
            == summary["imagecodecs"]["unequal_samples"]
            and peak == int(differences > 0),
            "rounding signature changed",
        )
        # Both reader arrays were checked word by word above. Compare the
        # mathematical reconstruction separately so it can never relax export equality.
        result = {
            "images": total,
            "disputed_images": frames,
            "samples": total * 512 * 512,
            "arithmetic_differences": differences,
            "peak": peak,
            "fused_mismatches": native_errors,
            "export_mismatches": export_errors,
            "separate_mismatches": split_errors,
            "fused_sha256": second,
            "separate_sha256": first,
            "rejected_mutation": mutation,
        }
        if lossy:
            result["reference"] = verify(
                framed, observations, volumes[1], volumes[0], expected
            )
        return result
