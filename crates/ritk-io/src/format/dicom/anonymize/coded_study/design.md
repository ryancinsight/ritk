# One coded study per export

**Decision for ritk-io 0.16.0.** The operator supplies one site-assigned code.
The caller supplies every selected image in a single study. The receiver and
the site retain responsibility for compatibility, authorization and pixel review.
No release of the earlier CT-specific Rust type reached the registry.

## Policy

- Match the dataset SOP class, media storage class and modality before applying
  the image rules. One audit spans every series in the selection. Reject a change
  of modality, study, patient identity or study clock. Validate every instance
  even when the dialog already identified the active series.
- CT follows the v1.0 field checks with the explicit clock exception below. Classic MR uses the same privacy
  policy. [PS3.3 C.8.3](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_C.8.3.html)
  describes MR image attributes. A missing default character set, absent window
  pair and absent rescale pair can be preserved for MR. Reject a half pair.
  Never infer CT attenuation units for MR. These are acceptance rules for this
  exporter, not a general IOD validator or a claim of MR trial qualification.
- Basic retains additional dates and Strict clears the required clock. Use the
  Enhanced walk with a narrowly scoped exception for the original top-level
  Study Date and Study Time. Neither descriptions nor alternative event times
  can replace the [original study start](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_C.7.2.html).
  Apply the same populated, empty and removed attributes across modalities.
  Per-series menus cannot opt out of those protections within a coded export.
- Match every retained value and the payload on strict readback, including the
  absence of optional fields. Compare against the original encoding
  and payload for accepted syntaxes or the verified native words after
  [conversion](#lossless-inputs-and-receiver-output). Check new study and series UID
  consistency across the copy. Reject incomplete results and quarantine any
  output that the destination cannot clean up.

## Decision on incomplete study timing

PS3.3 C.7.2 defines two Type 2 attributes. The receiver asks for original
timing. A local compatibility copy may need populated values even if this
requirement cannot be satisfied. Use one per-field rule, independently for
date and time. Given a consistent nonempty valid field, retain it exactly.
Given an absent or empty field on every image, supply 19000101 or 000000,
mark the instance MODIFIED and expose the decision in the export result.
These constants are valid DA and TM representations. They are neither
recovered values nor a DICOM requirement. Do not infer a study start from
another event or allow an operator to enter a guessed value.

Compare the normalized original fields before substitution. Equality to
the first image implies pairwise equality by transitivity, so the decision
is independent of iteration order. A true midnight and unknown time remain
distinct. If any image disagrees, reject the set and roll back written files.
Read back both fields, their representations and the temporal marker on
each copy. Retain prior MODIFIED or REMOVED warnings across re-export.
Discard UNMODIFIED because Enhanced can clear other timestamps. The global
marker cannot identify which field changed. Report the filled fields to the
caller and flag the browser archive so the operator can preserve that context.
See the [manual](../../../../../../../docs/manual/dicom-workflow.md#standards-and-guidelines-behind-the-checks)
for the applicable clauses and why original-time use still requires a new source.

## Source defects

Given a structurally valid Part 10 input with one invalid top-level age, when
strict parsing fails, the bounded scanner must locate the unique four-byte AS
field. [PS3.5 §6.2](https://dicom.nema.org/medical/dicom/current/output/chtml/part05/sect_6.2.html)
limits AS to the default repertoire. Only a non-ASCII value with an exact
header and no dependent group length qualifies. Strictly reparse the remaining
bytes. No text replacement or byte-pattern search is safe in pixel data or
nested elements. The original input remains the source of every later export.

Given a standalone overlay with explicit zero frames, one allocated bit,
bit position zero and no payload, the viewer has no plane to display. Omit
its descriptors from the temporary import object. Missing frame declarations,
truncated payloads and embedded planes remain subject to the regular decoder.
The coded export removes the overlay module and preserves stored samples by default.

## Verification

[File and memory tests](../../../../../tests/coded_study.rs) exercise two
modalities, malformed age framing, overlay declaration boundaries and a
decoded memory ceiling. Direct reconstruction returns the source vector by
move. For depth D and samples per plane P, budget DP samples once, D plane
handles and D result handles. When padded, allow D independently rounded
plane masks plus the rounded DP mask. Transformed paths retain a separate
workspace. Exact-bound and one-byte-below tests protect the ceiling.

The [browser tests](../../../../../../../scripts/browser_anonymization.py)
exercise editing, confirmation, cancellation, readback, substitution, conflicting clock rejection
and source preservation. Use the [manual](../../../../../../../docs/manual/dicom-workflow.md)
to verify whole-study counts on the target host.

## Optional pixel redaction in ritk-io 0.17.0

The default contract above still requires the original pixels. The explicit
[masking operation](../text_masking.md) creates a modified review copy. Do
not use that operation for a receiver requiring the original pixel payload.
Admit the original study and check annotation flags before any edits. Apply
only the detected rectangles to the in-memory pixel element, freeze that
expected payload, then apply the ordinary metadata policy and compare *all*
retained attributes and bytes on readback. Never exempt Pixel Data from the
comparison. Reject flagged images even with masking enabled. Failure,
cancellation and cleanup follow the same transaction for the entire study.

## Lossless inputs and receiver output

**Decision for ritk-io 0.19.0.** The existing coded command selects the
destination per instance. General profiles retain their own policy. The
[receiver list](https://github.com/ryancinsight/ritk/issues/1337) constrains
what can leave the writer. Rejecting all other sources excludes reversible
images. Merely allowing their UIDs would send incompatible files.

1. Keep the five receiver encodings and their payloads. Convert other supported
   lossless-only encodings to Explicit VR Little Endian. Reject unknown,
   mixed-mode and lossy syntaxes and evidence of prior lossy compression.
   The same admission checks apply to CT and MR. No fallback after decode errors.
2. Decode with identity rescale and without suppressing padding. For the
   admitted 12–16 stored bits every integer is exact in binary32. Require an
   exact round trip through the declared signed or unsigned stored field.
   Encode one little-endian OW word per sample and remove encapsulation indices.
3. Check every decoded sample against the native words before any intentional
   text edits. Freeze the resulting expectation and compare the serialized
   copy against it, including its transfer syntax, complete pixel value, bit
   layout, geometry and rescale. Without masking this proves sample equality
   by transitivity. Masking is a separate explicit edit and cannot establish
   preservation in the edited regions. A mismatch aborts the entire export.
4. Exercise actual Part 10 files in memory and on disk with known signed and
   unsigned rasters, mixed encodings, malformed headers and a failing second
   image. The receiver still needs independent workstation qualification.

The conversion count belongs to the completed transaction. The UI cannot infer
it from the destination alone because a native input and a converted input
can have the same output syntax. Reopening the source to count conversions
would duplicate admission and could count a different set of files. Return the
count in a non-exhaustive `CodedStudyReport<T>` only after successful
verification. Adding it directly to `CodedStudyExport<T>` broke two-field
literals and exhaustive patterns in the desktop preview source. Both existing
and reporting methods complete the same transaction. Existing callers keep
its `export` value. Disk and browser clients use `converted` on the report,
including when a local editor supplies masks. A failed or cancelled operation
yields no report. The public regression converts a known JPEG 2000 raster,
destructures and constructs the two-field result, then checks every word.

## Local review after compression

The delivery contract above stays strict. AsterSlice 0.16 uses
`CodedStudyProfile::for_local_review` to permit review without selecting
a codec by hand. A successful decode proves neither losslessness nor fitness
for planning. Each affected image carries a fresh Derivation Description.
Any positive `review_only` count restricts the whole selection. The coded
delivery API and SUNRISE-II verifier also recognize the notice on re-entry.

Preserve valid loss history per [PS3.3 C.7.6.1.1.5](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_C.7.6.html#sect_C.7.6.1.1.5).
Irreversible coding implies loss history. A reversible transform alone
cannot exclude truncation. Never infer losslessness from a mixed-mode UID.
With masks off, every stored output sample must equal the decoder result
before padding substitution or rescale. No tolerance or recovery of lost
precision is implied. A failed check aborts both disk and memory delivery.
