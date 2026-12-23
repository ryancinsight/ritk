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
- Basic retains descriptions and Strict clears the required clock. Use the
  Enhanced walk with a narrowly scoped exception for the original top-level
  Study Date and Study Time. Neither descriptions nor alternative event times
  can replace the [original study start](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_C.7.2.html).
  Apply the same populated, empty and removed attributes across modalities.
  Per-series menus cannot opt out of those protections within a coded export.
- Match every retained value and the payload on strict readback, including the
  absence of optional fields. The same transfer syntax, bit layout, payload and
  rescale imply identical decoded samples. Check new study and series UID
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
The coded export removes the overlay module and requires unchanged pixel bytes.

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
