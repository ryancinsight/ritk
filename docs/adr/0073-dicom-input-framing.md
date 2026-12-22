# 0073 — Retain the source framing of imported DICOM images

Status: Accepted

The owner accepted this decision on 2026-12-13.

## Scope

[Ordinary import](https://github.com/ryancinsight/ritk/pull/1443)
accepts native datasets with unambiguous encoding and valid SOP identities.
[Explicit repair](https://github.com/ryancinsight/ritk/pull/1440) can write
a new file, while import must leave the input untouched. A decoder that
receives a synthesized Part 10 envelope cannot infer the original framing
from that envelope. The provenance must outlive the decode buffer.

## Contract

Store `DicomSourceFraming` on each slice's `DicomPreservationSet` in
ritk-io 0.11.0. Use `OriginalPart10` for intact framing, `RestoredPreamble`
when only the preamble was restored, and `ReconstructedPart10` for a
recovered native dataset or a received C-STORE dataset wrapped in memory.
Reserve `Unspecified` for metadata built without
an admitted source. Keep the enum non-exhaustive. A mixed series needs a
decision for each instance even after reordering or releasing its bytes.

Use the existing bounded native detector. A native source must have a
unique qualifying syntax and valid SOP identifiers. An explicit Part 10
prefix commits the parser to the framed path. A corrupt framed file must
fail there. Preserve strict named Part 10 scans and file anonymization.
Require explicit repair for fixable invalid identities. A browser export
requires original file meta for every selected instance. Admit an intact
source or a restored preamble. Reject a reconstructed or unknown source
and invalidate the previous copy on rejection.

## Alternatives and migration

A series flag loses information when only one instance lacks a preamble.
Retaining a second complete source just to identify its framing doubles
the encoded storage for that instance. A map keyed by path would fail for
renamed and pathless inputs. A required field keeps the evidence with the
metadata it describes.

The public struct in 0.10.0 permits exhaustive construction. A warning
cannot supply a missing field. This is a breaking pre-1.0 migration.
[Update struct literals and patterns](../../CHANGELOG.md) as part of the
0.11.0 change. Keep publication separate from this decision.

## Verification

Check each native transfer syntax with signed words and nonuniform geometry,
then check mixed and framed sources, invalid identities, truncation, bad
framing and both sides of the byte limit. Compare retained dataset bytes,
SOP identities, per-instance provenance after decode, the displayed status
and the series values read by the installed Python package. Existing
[retention accounting](0055-dicom-metadata-retention-inventory.md) and the
[native dataset contract](0063-native-dicom-dataset.md) still apply.
