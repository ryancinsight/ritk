# AsterSlice 0.16.0 · DICOM export qualification

- [x] [minor] 0.16.0 — Compare locally decoded review copies on disk and in memory. Reopen a signed, irreversibly compressed CT in the native viewer. Verify the [Chrome ZIP and Mac app](../docs/ritk-stable-qualification.md#asterslice-0160-desktop-preview) on both full studies. Keep treatment delivery separate.
- [x] [patch] Verify the [five public 0.13.1 downloads](../docs/ritk-stable-qualification.md#asterslice-0131-desktop-preview) against the tested files and GitHub SHA-256 digests. Repeat the unmarked CT and MRI exports in all three mask modes on Windows Server 2025.
- [x] [minor] Add local OCR and per-frame edits to coded and Advanced exports. Verify cancellation, clock warnings, delivery, reopen and unchanged pixels outside selected regions on macOS and Chrome.
- [x] [minor] Inspect all changed regions for missed identifiers, damaged labels and tissue overlap in the paired [MIDI-B benchmark](../docs/manual/development.md#midi-b-results). Automatic OCR obscured the three scored fields in all 24 returned patient blocks.
- [x] [patch] Tighten automatic CR and DX margins and [document the validation sets](../docs/manual/dicom-workflow.md#datasets-and-validation). Repeat all 644 MIDI-B series and inspect the 13 overlaps. Preserve all 72 previously obscured fields.
- [ ] [minor] Assess short codes and isolated names on independent examples and obtain qualified review of underlying anatomy. Confirm results against official keys when available.
- [ ] [minor] Keep trial qualification CT-specific. Verify CT values, MRI signal, geometry, temporal ordering and study membership with separate nonclinical imports on the receiving system.
- [x] [minor] Verify [automatic conversion](../docs/manual/dicom-workflow.md#automatic-conversion-to-uncompressed-dicom) on disk and in memory. Independently check the Chrome ZIP and reopen all 503 public JPEG 2000 images. Require identical samples with masking off.
- [ ] [patch] Confirm site authorization and independent pixel and header review before using any coded copy. Use the [import checklist](../docs/manual/dicom-workflow.md#check-the-copy-before-import).
- [ ] [patch] Repeat the browser download and extracted-folder reopen on Safari with a redistributable DICOM study.
- [x] [patch] Verify [ritk-io 0.19.0](https://github.com/ryancinsight/ritk/releases/tag/ritk-io-v0.19.0) and its coordinated dependencies from crates.io without overrides. All 24 coded study tests pass again from the registry. See the [release checks](../docs/ritk-stable-qualification.md).

[Export evidence](../gap_audit.md#coded-export-qualification) · [Basic and Strict](../gap_audit.md#asterslice-040-export-evidence)
