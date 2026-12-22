# 0072 — Migrate the DICOM frame and transfer syntax contracts

Status: Accepted

The owner approved the source migration for [AsterSlice](https://github.com/ryancinsight/ritk/pull/1444). Keep ritk-codecs 0.9.0 and ritk-dicom 0.7.0 out of automatic publication pending coordinated release approval. [#1505](https://github.com/ryancinsight/ritk/pull/1505) enrolls the coordinated cohort; merging it is that approval.

## Problem

Consumers can construct `DecodeFrameRequest` and `DecodedFrame` with struct literals and match `TransferSyntaxKind` exhaustively. The registry version lacks the padding fields and five transfer syntax variants already present in the repository. A source-compatible update cannot require those members. Adding a deprecation warning to existing fields cannot supply a missing field or match arm.

## Decision

Treat 0.7.0 as a breaking pre-1.0 release. Keep one frame contract for owned and destination-based decoding. Padding is a predicate of the stored integer before the modality transform. A mask has one logical bit per sample even when an all-valid mask has no allocated words. Classifying rescaled values loses information when distinct stored integers round to the same value.

Callers must supply the source padding range when declared, propagate the mask through sampling, and explicitly handle every newly recognized transfer syntax or reject it. Unknown syntax handling must remain explicit. See the [migration guide](../../CHANGELOG.md#ritk-dicom-070-unreleased).

Keeping the 0.6.0 literal shape and discarding classifications would include padding in statistics. Maintaining duplicate frame and syntax types would separate validation from the decoder that uses it. Neither alternative preserves a single checked representation.

## Verification and release order

1. Compare the candidate against 0.6.0 with `cargo semver-checks check-release -p ritk-dicom --baseline-version 0.6.0 --release-type minor`. Confirm the two incompatible change classes in the migration guide. Repeat against the main source before the destination API to isolate any further changes.
2. Verify signed and unsigned stored fields, inclusive ranges, calibrated values, transferred masks and unsupported syntax rejection. Compare owned and caller-provided outputs with the same inputs.
3. Coordinate the codec provider, DICOM, I/O and downstream bindings in dependency order. Verify each published version with a fresh registry-only consumer before releasing dependents. The 2026-12-13 cohort ([#1505](https://github.com/ryancinsight/ritk/pull/1505)) published in one dependency-ordered `cargo publish` instead, so one clean consumer of the whole cohort replaces the per-version check; the [qualification checklist](../ritk-stable-qualification.md) tracks it.

Re-enroll providers only after release approval and verification of downstream dependencies.
