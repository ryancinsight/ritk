# AsterSlice 0.12.1 and ritk-io 0.18.0 · DICOM export qualification

- [x] [minor] Mask detected text in the coded study dialog and Advanced exports. Check cancellation, clock warnings, reopen and pixel preservation outside selected regions.
- [x] [minor] Measure missed identifiers, damaged labels and anatomy overlap on [MIDI-B](../docs/manual/development.md#midi-b-results).
- [x] [minor] Run the embedded OCR locally, allow manual per-frame corrections and verify cancellation and delivery on macOS and Chrome.
- [x] [minor] Repeat the paired benchmark and inspect all changed regions. Automatic OCR hides the three scored fields in 24/24 returned patient blocks.
- [x] [patch] Tighten automatic CR and DX margins and [document the validation sets](../docs/manual/dicom-workflow.md#datasets-and-validation). Repeat all 644 MIDI-B series and inspect the 13 overlaps. Preserve all 72 previously obscured fields.
- [ ] [minor] Assess short codes and isolated names on independent examples and obtain qualified review of underlying anatomy. Confirm results against official keys when available.
- [x] [minor] Exercise the 0.10.0 Windows folder picker and reopen the coded CT and MR copies with the [portable executable](https://github.com/ryancinsight/ritk/actions/runs/51228987538) on Windows Server 2025.
- [ ] [minor] Keep trial qualification CT-specific. Verify CT values, MRI signal, geometry, temporal ordering and study membership with separate nonclinical imports on the receiving system.
- [x] [patch] Align the [Windows qualification script](../scripts/qualify_study/coded.py) with the 0.12.1 dialog. Check masking defaults, automatic export and per-frame confirmation against the public CT and MR phantoms.
- [ ] [patch] Exercise the 0.12.1 Windows picker with masking off, automatic masks and manual frame review. Reopen the copies and compare every frame.
- [ ] [patch] Confirm site authorization and independent pixel and header review before using any coded copy. Verify locally with the [anonymization manual](../docs/manual/dicom-workflow.md).
- [ ] [patch] Repeat the browser download and extracted-folder reopen on Safari with a redistributable DICOM study.
- [ ] [patch] Verify independent registry resolution before distributing ritk-io 0.16.0 or 0.18.0. See the [desktop checks](../docs/ritk-stable-qualification.md).

[Export evidence](../gap_audit.md#coded-export-qualification) · [Basic and Strict](../gap_audit.md#asterslice-040-export-evidence)
