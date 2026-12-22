# Masking burned-in text in selected DICOM copies

AsterSlice enables masking for coded studies, Basic and Strict and independently of
the on-screen patient overlay. Use one opt-in operation on the admitted object
before serialization for both destinations. Keep the existing export functions,
options, whole-image erasure, profile exclusions, verification and rollback.
The original file, loaded volume and viewer window never supply replacement
pixels. A display shutter or hiding the overlay leaves the data recoverable.

The target is high-contrast horizontal lettering. Locate likely text without
transcribing strings, sending images off-device or consulting a PHI dictionary.
This masks dates and unknown names, and can also obscure measurement labels or
anatomy. The alternative of matching OCR against headers misses values absent
from metadata. Work on every frame even for an absent or negative annotation
flag. Strict and coded export keep their blocking rule. Basic with masking rejects invalid flags
and a positive flag with no detections. Never issue a new clean-pixel assertion.
A zero count requires the same visual review as a positive count.
See [DICOM PS3.15 E.3.1](https://dicom.nema.org/medical/dicom/current/output/chtml/part15/sect_e.3.html).

Check native pixel framing before detection. For a b-bit sample use the low
endpoint for MONOCHROME2, the high endpoint for MONOCHROME1 and all channels
zero for RGB. Endpoints are 0 and 2^b − 1 for unsigned, −2^(b−1) and
2^(b−1) − 1 for signed. Windowing and presentation transforms can change
apparent shade. The overwrite is independent of the original value. A selected
sample occupies exactly one cell per channel at its original frame offset.
Keep all other stored values, including frame boundaries before final padding.
Reject unsupported encodings and interrupted runs via the export transaction.

Desktop masking runs on a worker. Only publish a reopen target after verification
and while the source is current. Report counts without paths or recognized text.
The browser uses the same in-memory operation before ZIP creation. Exercise a
real menu click and read back complete instances, including multiple frames,
both polarities, color, malformed input, cancellation and unchanged controls.
