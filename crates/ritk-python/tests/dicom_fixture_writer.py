"""Part 10 fixture writer shared by the pydicom 2.4 and 3.x test lanes."""

from inspect import signature

from pydicom.filebase import DicomBytesIO
from pydicom.filewriter import dcmwrite, write_dataset, write_file_meta_info


_ENFORCE_FILE_FORMAT = "enforce_file_format" in signature(dcmwrite).parameters
_HTJ2K_SYNTAXES = frozenset(f"1.2.840.10008.1.2.4.{suffix}" for suffix in (201, 202, 203))


def write_part10_fixture(path, dataset):
    if _ENFORCE_FILE_FORMAT:
        dcmwrite(path, dataset, enforce_file_format=True)
        return

    syntax = dataset.file_meta.TransferSyntaxUID
    if syntax in _HTJ2K_SYNTAXES:
        # pydicom 2.4 cannot classify these UIDs. The fixture already has
        # encapsulated pixels; serialize the actual UID and wire encoding.
        stream = DicomBytesIO()
        stream.is_implicit_VR = False
        stream.is_little_endian = True
        stream.write(bytes(128) + b"DICM")
        write_file_meta_info(stream, dataset.file_meta, enforce_standard=True)
        dataset["PixelData"].is_undefined_length = True
        write_dataset(stream, dataset)
        path.write_bytes(stream.getvalue())
        return

    # Constructed datasets default to implicit VR in pydicom 2.4.
    dataset.is_implicit_VR = syntax.is_implicit_VR
    dataset.is_little_endian = syntax.is_little_endian
    dcmwrite(path, dataset, write_like_original=False)
