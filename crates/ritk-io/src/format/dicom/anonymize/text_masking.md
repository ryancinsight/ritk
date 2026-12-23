# Masking burned-in text in selected DICOM copies

AsterSlice enables masking for coded studies, Basic and Strict and independently of
the on-screen patient overlay. Use one opt-in operation on the admitted object
before serialization for both destinations. Keep the existing export functions,
options, whole-image erasure, profile exclusions, verification and rollback.
The original file, loaded volume and viewer window never supply replacement
pixels. A display shutter or hiding the overlay leaves the data recoverable.

The general line detector targets high-contrast horizontal lettering without
transcribing strings, sending images off-device or consulting a PHI dictionary.
It can mask dates, unknown names, measurement labels or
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

## Local OCR and human review

Keep the stroke detector for general text removal. AsterSlice selects an
identifier policy through a per-frame editor in the same transaction. Pass
only the source raster, dimensions, modality and proposals. Never serialize
recognized strings. A failed editor or invalid rectangle aborts the selection.
Every approved rectangle is a half-open subset of that frame. Overlap is
idempotent because all writes use the same stored endpoint. Each disjoint
sample outside the union is copied exactly. Approval applies only to this
frame and export. Cancelling discards pending changes.

Recognize text locally using embedded weights, including an independent
localization pass for projection images. Prefer identifying context such as
a patient field, date or record number over indiscriminate deletion of text.
Expand a patient block over adjacent fields while protecting unrelated
measurement, laterality and position labels. Short, faint and misread marks
remain review risks. Check complete field removal and collateral changes
against the same source images, including images with no proposed mask.

The application uses [Ocrs weights](../../../../../ritk-snap/models/README.md)
and ephemeral grayscale inputs. CT, MR, PT and US without a positive flag or
stroke proposals skip OCR. Projection images run localization even without
proposals. Group nearby name-like fields with an identifier. Split columns
separated by over two line heights before recognition. A small isolated
bitmap may be unreadable by the model and still merit masking. These are
heuristics, with no guarantee of recall or label preservation.

On desktop, a worker waits for one reviewed frame at a time. Dropping the
viewer, changing the source or cancelling interrupts the transaction. In the
browser, collect previews before creating any ZIP. Replay approved bounds only
for the same scope, profile and ordered SHA-256 input fingerprint. Reject any
frame count mismatch. This retains previews in memory for the review. The first
pass can reject an unscannable or positively flagged input before review.

## Reducing excess margins on projection images

AsterSlice can restrict the automatic margin around a recognized line on
unflagged CR and DX. A uniformly smaller margin can clip terminal letters.
Masking just the foreground strokes leaves readable silhouettes.
Keep a solid rectangle, preserving the original OCR core, brightest display
samples and high-contrast edges in its search area. Protect one adjacent
sample in each direction and clip to the prior rectangle. Require a repeated
bright pattern spanning the line. Keep the previous rectangle when evidence
is insufficient. Select all lines and tiny stamps before refining any margin
so refining one line cannot admit or suppress another. Do not alter manual
masks, flagged objects, other modalities or the general line detector.

Check that every replacement is a subset of its predecessor and contains the
protected samples. Inspect both polarities, antialiased edges, low contrast,
disconnected punctuation, clipped lines and actual output pixels. Measure the
number of recovered source positions separately from visible tissue overlap.
Reference edit masks include surrounding background and sometimes other text.
A difference from that mask alone cannot tell us whether a name is readable.
