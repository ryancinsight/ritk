"""Qualify the unmodified Windows release using only the public MRI-DIR volumes."""

import hashlib
import json
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import imagecodecs as codecs
import numpy as np
import openjpeg
import pydicom
from coded import CODE, CT, LEFT, MR, TOP, exercise, files
from PIL import Image
from pydicom.encaps import encapsulate, generate_frames
from pydicom.uid import (
    JPEG2000,
    ExplicitVRLittleEndian,
    JPEG2000Lossless,
    JPEGLSNearLossless,
)
from viewer import launch, require

EXE_DIGEST = "ace031172efa2bb15b5fe31507886307b3213bfc218b68d7e997e20ab455d8db"
MODES = {
    "j2k-lossless": JPEG2000Lossless,
    "j2k-lossy": JPEG2000,
    "j2k-detail": JPEG2000,
    "jpeg-ls-near": JPEGLSNearLossless,
}
FIELDS = (
    "SOPClassUID",
    "SeriesNumber",
    "InstanceNumber",
    "Modality",
    "Rows",
    "Columns",
    "SamplesPerPixel",
    "PhotometricInterpretation",
    "BitsAllocated",
    "BitsStored",
    "HighBit",
    "PixelRepresentation",
    "ImagePositionPatient",
    "ImageOrientationPatient",
    "PixelSpacing",
    "SliceThickness",
    "RescaleSlope",
    "RescaleIntercept",
    "WindowCenter",
    "WindowWidth",
    "StudyDate",
    "StudyTime",
    "LossyImageCompression",
    "LossyImageCompressionMethod",
    "LossyImageCompressionRatio",
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def encode(original, pixels, uid, level):
    require(pixels.dtype == np.int16 and pixels.shape == (512, 512), "source layout")
    require(original.BitsStored == original.BitsAllocated == 16, "source precision")
    if uid == JPEGLSNearLossless:
        # CharLS operates on stored 16-bit codes, without a modality transform.
        frame = codecs.jpegls_encode(pixels.view(np.uint16), level=2)
        method = "ISO_14495_1"
    else:
        frame = codecs.jpeg2k_encode(
            pixels,
            reversible=uid == JPEG2000Lossless,
            codecformat="J2K",
            bitspersample=16,
            numthreads=1,
            **({"level": level} if uid == JPEG2000 else {}),
        )
        method = "ISO_15444_1"
    original.file_meta.TransferSyntaxUID = uid
    original.PixelData = encapsulate([frame])
    original["PixelData"].VR = "OB"
    original["PixelData"].is_undefined_length = True
    if uid != JPEG2000Lossless:
        original.LossyImageCompression = "01"
        original.LossyImageCompressionMethod = method
        original.LossyImageCompressionRatio = format(pixels.nbytes / len(frame), ".8g")


def reference(source, uid):
    require(source.file_meta.TransferSyntaxUID == uid, "unexpected input syntax")
    (frame,) = generate_frames(source.PixelData, number_of_frames=1)
    if uid == JPEGLSNearLossless:
        decoded = codecs.jpegls_decode(frame).view(np.int16)
    else:
        decoded = codecs.jpeg2k_decode(frame, numthreads=1)
    require(decoded.dtype == np.int16 and decoded.shape == (512, 512), "decoder layout")
    return decoded


def compare(expected, copy, instance):
    require(
        copy.file_meta.TransferSyntaxUID == ExplicitVRLittleEndian, "non-native output"
    )
    require(
        copy["PixelData"].VR == "OW" and not copy["PixelData"].is_undefined_length,
        "expected OW",
    )
    actual = copy.pixel_array
    require(
        expected.dtype == actual.dtype and expected.shape == actual.shape,
        "layout mismatch",
    )
    delta = np.abs(actual.astype(np.int32) - expected.astype(np.int32))
    differences = int(np.count_nonzero(delta))
    peak = int(delta.max())
    require(
        differences == 0,
        f"instance {instance}, {differences} different samples, peak {peak}",
    )
    require(
        copy.PixelData == expected.astype("<i2", copy=False).tobytes(),
        "stored words differ",
    )
    return differences, peak


class DecoderComparison:
    """Record all sample differences without imposing a lossy decoder tolerance."""

    def __init__(self):
        self.sha = hashlib.sha256()
        self.different_images = self.different_samples = self.peak = 0

    def add(self, decoded, output):
        require(
            decoded.shape == output.shape and decoded.dtype == output.dtype,
            "decoder layout",
        )
        self.sha.update(decoded.tobytes())
        # The exact distance between two signed 16-bit words can reach 65535.
        delta = np.abs(decoded.astype(np.int32) - output.astype(np.int32))
        changed = int(np.count_nonzero(delta))
        self.different_images += int(changed > 0)
        self.different_samples += changed
        self.peak = max(self.peak, int(delta.max()))

    def report(self):
        return {
            "decoded_sha256": self.sha.hexdigest(),
            "unequal_samples": self.different_samples,
            "different_images": self.different_images,
            "maximum_absolute_error": self.peak,
        }


def inspect(source_dir, inputs, saved, count, uid, hashes, decoded):
    originals, encoded, copies = (
        files(folder, count) for folder in (source_dir, inputs, saved)
    )
    require(originals.keys() == encoded.keys() == copies.keys(), "study membership")
    source_uids, studies, series, instances = set(), set(), set(), set()
    expected_hash, saved_hash = hashlib.sha256(), hashlib.sha256()
    streams = hashlib.sha256()
    external = DecoderComparison()
    second_build = DecoderComparison() if uid != JPEGLSNearLossless else None
    changed = samples = differences = peak = warnings = flat = 0
    for number in sorted(encoded):
        path = encoded[number]
        require(digest(path) == hashes[path.name], "app altered source file")
        source = pydicom.dcmread(path)
        require(
            source.Rows == source.Columns == 512
            and source.PixelRepresentation == 1
            and source.BitsStored == source.BitsAllocated == 16
            and source.HighBit == 15
            and source.SamplesPerPixel == 1
            and int(source.get("NumberOfFrames", 1)) == 1,
            "source layout",
        )
        (frame,) = generate_frames(source.PixelData, number_of_frames=1)
        streams.update(len(frame).to_bytes(8, "little"))
        streams.update(frame)
        # This file contains the decoder's full binary32 results, before the
        # anonymizer could round, rescale, clamp, mask, or serialize anything.
        native = np.fromfile(decoded / path.name, dtype="<f4").reshape(512, 512)
        expected = native.astype("<i2")
        require(np.array_equal(native, expected), "non-integral or out-of-range sample")
        flat += int(expected.max() == expected.min())
        original = pydicom.dcmread(originals[number]).pixel_array
        changed += int(np.count_nonzero(original != expected))
        copy = pydicom.dcmread(copies[number])
        for field in FIELDS:
            require(
                (field in source) == (field in copy)
                and source.get(field) == copy.get(field),
                f"instance {number} changed {field}",
            )
        require(copy.PatientID == str(copy.PatientName) == CODE, "wrong assigned code")
        require(
            not any(e.tag.is_private for e in copy.iterall()),
            "private element retained",
        )
        require(
            copy.SOPInstanceUID == copy.file_meta.MediaStorageSOPInstanceUID,
            "UID mismatch",
        )
        flagged = "review only" in copy.get("DerivationDescription", "").lower()
        require(flagged == (uid != JPEG2000Lossless), "review flag")
        warnings += int(flagged)
        if flagged:
            require(copy.LossyImageCompression == "01", "missing loss history")
        external.add(reference(source, uid), copy.pixel_array)
        if second_build:
            second_build.add(openjpeg.decode(frame), copy.pixel_array)
        mismatch, maximum = compare(expected, copy, number)
        differences += mismatch
        peak = max(peak, maximum)
        samples += expected.size
        expected_hash.update(expected.astype("<i2", copy=False).tobytes())
        saved_hash.update(copy.PixelData)
        source_uids.update(
            [source.StudyInstanceUID, source.SeriesInstanceUID, source.SOPInstanceUID]
        )
        studies.add(copy.StudyInstanceUID)
        series.add(copy.SeriesInstanceUID)
        instances.add(copy.SOPInstanceUID)
    require(
        len(studies) == len(series) == 1 and len(instances) == count, "UID grouping"
    )
    renewed = studies | series | instances
    require(
        len(renewed) == count + 2 and renewed.isdisjoint(source_uids),
        "original UID persisted",
    )
    require(
        (changed > 0) == (uid != JPEG2000Lossless), "non-discriminating compression"
    )
    require(samples == count * 512 * 512, "incomplete study")
    require(saved_hash.digest() == expected_hash.digest(), "volume digest")
    return {
        "images": len(copies),
        "samples": samples,
        "constant_images": flat,
        "acquisition_changes": changed,
        "unequal_samples": differences,
        "maximum_absolute_error": peak,
        "review_images": warnings,
        "compressed_sha256": streams.hexdigest(),
        "imagecodecs": external.report(),
        "pylibjpeg": second_build.report() if second_build else None,
        "decoded_sha256": expected_hash.hexdigest(),
        "output_sha256": saved_hash.hexdigest(),
        "source_syntax": str(uid),
        "output_syntax": str(ExplicitVRLittleEndian),
    }


def run_case(exe, reader, evidence, root, count, mode):
    uid = MODES[mode]
    level = 90 if mode == "j2k-detail" else 25
    evidence.mkdir(parents=True)
    with tempfile.TemporaryDirectory() as temp:
        inputs, saved = Path(temp) / "input", Path(temp) / "output"
        inputs.mkdir()
        saved.mkdir()
        hashes = {}
        streams = bytearray()
        for number, path in sorted(files(root, count).items()):
            obj = pydicom.dcmread(path)
            encode(obj, obj.pixel_array, uid, level)
            if mode == "j2k-detail":
                # The public phantom's bare codestreams allow exact replay on other
                # CPUs without re-encoding or including DICOM headers.
                (frame,) = generate_frames(obj.PixelData, number_of_frames=1)
                streams.extend(len(frame).to_bytes(8, "little"))
                streams.extend(frame)
            target = inputs / f"{number:06}.dcm"
            obj.save_as(target, enforce_file_format=True)
            hashes[target.name] = digest(target)
        start = time.monotonic()
        with tempfile.TemporaryDirectory() as local:
            # The release's Win32 harness clicks Anonymize study, confirms the code,
            # saves the copy and checks three rendered planes after reopening.
            frames = Path(local)
            launch(exe, exercise, (saved, frames, count, "off"), paths=(inputs,))
            elapsed = time.monotonic() - start
            events = json.loads((frames / "events.json").read_text())
            require(events["phase"] == "reopened", "reopen not confirmed")
            with Image.open(frames / "report.png") as image:
                image.crop((LEFT, TOP, LEFT + 520, TOP + 282)).save(
                    evidence / "report.png"
                )
        decoded = Path(temp) / "decoded"
        subprocess.run([reader, inputs, decoded], check=True, timeout=60)
        result = inspect(root, inputs, saved, count, uid, hashes, decoded)
        result.update(
            mode=mode,
            jpeg2000_level=level if uid == JPEG2000 else None,
            modality=pydicom.dcmread(
                next(inputs.glob("*.dcm")), stop_before_pixels=True
            ).Modality,
            reopened=True,
            mask=False,
            gui_seconds=round(elapsed, 3),
            exe_sha256=digest(exe),
        )
        if mode == "j2k-detail":
            require(result["constant_images"] == 0, "detail fixture collapsed")
            require(
                hashlib.sha256(streams).hexdigest() == result["compressed_sha256"],
                "replay frame mismatch",
            )
            (evidence / "streams.bin").write_bytes(streams)
        (evidence / "verified.json").write_text(json.dumps(result, indent=2))
        print(json.dumps(result), flush=True)
        # The uncompressed export must always equal the native decoded source
        # exactly. Separately check both lossless and integer JPEG-LS decoders.
        for decoder in ("imagecodecs", "pylibjpeg"):
            check = result[decoder]
            if check and check["unequal_samples"]:
                print(
                    f"::warning::{mode} {result['modality']} {decoder} differs on {check['unequal_samples']} samples, maximum {check['maximum_absolute_error']}",
                    flush=True,
                )
                require(uid == JPEG2000, "integer decoder mismatch")


def main(exe, folder, reader):
    require(sys.platform == "win32", "requires the Windows desktop")
    require(digest(exe) == EXE_DIGEST, "release executable mismatch")
    version = subprocess.check_output([exe, "--version"], text=True, timeout=20).strip()
    require(version == "asterslice 0.16.0", "unexpected executable version")
    folder.mkdir()
    host = {
        "version": version,
        "sha256": digest(exe),
        "os": platform.platform(),
        "windows": platform.win32_edition(),
        "openjpeg": codecs.jpeg2k_version(),
        "pylibjpeg_openjpeg": openjpeg.__version__,
        "second_openjpeg": openjpeg.utils.get_openjpeg_version(),
        "reader_sha256": digest(reader),
        "charls": codecs.jpegls_version(),
        "numpy": np.__version__,
        "pydicom": pydicom.__version__,
    }
    (folder / "platform.json").write_text(json.dumps(host, indent=2))
    print(json.dumps(host), flush=True)
    errors = []
    (folder / "fixture.txt").write_text(
        "TCIA MRI-DIR public phantom, Ger et al., https://doi.org/10.7937/K9/TCIA.2018.3f08iejt\n"
        "CC BY 4.0 https://creativecommons.org/licenses/by/4.0/\n"
        "Changed to lossy JPEG 2000 level 90. Each frame starts with its 8-byte little-endian length.\n"
    )
    for mode in MODES:
        for root, n, name in [(MR, 94, "MR"), (CT, 409, "CT")]:
            print("Starting", name, mode, flush=True)
            try:
                run_case(exe, reader, folder / name / mode, root, n, mode)
            except (
                RuntimeError,
                ValueError,
                OSError,
                KeyError,
                AttributeError,
                subprocess.SubprocessError,
            ) as exc:
                exc.add_note(f"{name} {mode}")
                errors.append(exc)
    require(digest(exe) == EXE_DIGEST, "release executable changed")
    if errors:
        raise ExceptionGroup("Windows pixel verification", errors)


if __name__ == "__main__":
    main(
        Path(sys.argv[1]).resolve(strict=True),
        Path(sys.argv[2]).resolve(),
        Path(sys.argv[3]).resolve(strict=True),
    )
