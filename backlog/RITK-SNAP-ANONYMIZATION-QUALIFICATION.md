# AsterSlice 0.13.1 and ritk-io 0.19.0 · DICOM export qualification

- [x] [patch] Match 0.13.1 desktop and Cargo versions. Check all published RITK dependencies against the registry and document the [JPEG 2000 decision](../docs/manual/dicom-workflow.md#if-the-image-opens-but-the-coded-export-stops).
- [ ] [patch] Verify packaged 0.13.1 downloads and compare SHA-256 checksums after publication.
- [x] [minor] Add local OCR and per-frame edits to coded and Advanced exports. Verify cancellation, clock warnings, delivery, reopen and unchanged pixels outside selected regions on macOS and Chrome.
- [x] [minor] Inspect all changed regions for missed identifiers, damaged labels and tissue overlap in the paired [MIDI-B benchmark](../docs/manual/development.md#midi-b-results). Automatic OCR obscured the three scored fields in all 24 returned patient blocks.
- [x] [patch] Tighten automatic CR and DX margins and [document the validation sets](../docs/manual/dicom-workflow.md#datasets-and-validation). Repeat all 644 MIDI-B series and inspect the 13 overlaps. Preserve all 72 previously obscured fields.
- [ ] [minor] Assess short codes and isolated names on independent examples and obtain qualified review of underlying anatomy. Confirm results against official keys when available.
- [x] [minor] Exercise the 0.10.0 Windows folder picker and reopen the coded CT and MR copies with the [portable executable](https://github.com/ryancinsight/ritk/actions/runs/51228987538) on Windows Server 2025.
- [ ] [minor] Keep trial qualification CT-specific. Verify CT values, MRI signal, geometry, temporal ordering and study membership with separate nonclinical imports on the receiving system.
- [x] [minor] Verify [automatic conversion](../docs/manual/dicom-workflow.md#automatic-lossless-conversion) on disk and in memory. Independently check the Chrome ZIP and reopen all 503 public JPEG 2000 images. Require identical samples with masking off.
- [x] [minor] Verify all five [0.13.0 downloads](https://github.com/ryancinsight/ritk/releases/tag/asterslice-v0.13.0) against the tested files. The [portable app](https://github.com/ryancinsight/ritk/actions/runs/51336604932) passed [Windows Server 2025 verification](https://github.com/ryancinsight/ritk/actions/runs/51342924330) with masking off, automatic masking and frame review. The extracted Apple silicon app reopened the coded copies.
- [x] [patch] Align the [Windows checks](../scripts/qualify_study/coded.py) with the 0.12.1 dialog. Verify the picker, default mask setting, export and reopen with masking off, automatic masks and frame review. [Windows Server readback](https://github.com/ryancinsight/ritk/actions/runs/51252812538) matched all 409 CT and 94 MRI payloads per mode at `8f1d78363`.
- [ ] [patch] Confirm site authorization and independent pixel and header review before using any coded copy. Use the [import checklist](../docs/manual/dicom-workflow.md#check-the-copy-before-import).
- [ ] [patch] Repeat the browser download and extracted-folder reopen on Safari with a redistributable DICOM study.
- [x] [minor] Preserve 0.18.0 literals and exhaustive patterns while reporting conversion counts for native and browser exports. Check all 24 coded study tests from unpacked 0.19.0 archives.
- [x] [patch] Verify [ritk-io 0.19.0](https://github.com/ryancinsight/ritk/releases/tag/ritk-io-v0.19.0) and its coordinated dependencies from crates.io without overrides. All 24 coded study tests pass again from the registry. See the [release checks](../docs/ritk-stable-qualification.md).

[Export evidence](../gap_audit.md#coded-export-qualification) · [Basic and Strict](../gap_audit.md#asterslice-040-export-evidence)
