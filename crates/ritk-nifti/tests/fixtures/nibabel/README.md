# Independent NiBabel header/extension fixtures

These eight cases (twelve members, 4,480 bytes total) are synthetic and contain
no patient data. NiBabel 5.3.2 with NumPy 2.2.6 writes them directly. They cross
NIfTI-1/NIfTI-2, little/big endian, and single-file/paired framing. Every case
contains 24 int16 samples, non-identity linear calibration, qform and sform,
spatial and temporal units, intent, acquisition axes and timing, display and
text fields, a comment extension, and an unknown extension with binary data,
embedded NUL bytes and padding.

The normal Rust test reads these fixtures without optional Python dependencies.
Transport must preserve the exact uncompressed single-file or paired member
bytes for both endiannesses; reconstruction via stored series canonicalizes
output to little endian. The test also edits and reorders extensions after the
source document has been dropped and verifies the new offset and samples.

Reproduce or check the fixture files from the repository root:

```sh
python3 -m pip install nibabel==5.3.2 numpy==2.2.6
python3 crates/ritk-nifti/tests/fixtures/nibabel/generate.py --check
```

Omit `--check` to regenerate. The hosted NIfTI interoperability workflow
requires the byte-for-byte reproducibility check and runs the offline Rust test;
the dynamic NiBabel oracle independently exercises a larger matrix.
