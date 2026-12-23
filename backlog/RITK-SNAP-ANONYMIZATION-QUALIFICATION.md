# AsterSlice 0.12.1 and ritk-io 0.18.0 · DICOM export qualification

- [x] [minor] Mask detected text in the coded study dialog and Advanced exports. Check cancellation, clock warnings, reopen and pixel preservation outside selected regions.
- [x] [minor] Measure missed identifiers, damaged labels and anatomy overlap on [MIDI-B](../docs/manual/development.md#midi-b-results).
- [x] [minor] Run the embedded OCR locally, allow manual per-frame corrections and verify cancellation and delivery on macOS and Chrome.
- [x] [minor] Repeat the paired benchmark and inspect all changed regions. Automatic OCR hides the three scored fields in 24/24 returned patient blocks.
- [x] [patch] Tighten automatic CR and DX margins and [document the validation sets](../docs/manual/dicom-workflow.md#datasets-and-validation). Repeat all 644 MIDI-B series and inspect the 13 overlaps. Preserve all 72 previously obscured fields.
- [ ] [minor] Assess short codes and isolated names on independent examples and obtain qualified review of underlying anatomy. Confirm results against official keys when available.
- [ ] [minor] Test the Windows picker. Keep trial qualification CT-specific. Verify CT values, MRI signal, geometry, temporal ordering and study membership with separate nonclinical imports on the receiving system.
- [ ] [patch] Confirm site authorization and independent pixel and header review before using any coded copy. Verify locally with the [anonymization manual](../docs/manual/dicom-workflow.md).
- [ ] [patch] Repeat the browser download and extracted-folder reopen on Safari with a redistributable DICOM study.
- [ ] [patch] Complete [release checks](../docs/ritk-stable-qualification.md) and independent consumer resolution before distribution.

[Export evidence](../gap_audit.md#coded-export-qualification) · [Basic and Strict](../gap_audit.md#asterslice-040-export-evidence)
