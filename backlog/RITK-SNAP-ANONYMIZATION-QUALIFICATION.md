# AsterSlice 0.10.0 and ritk-io 0.16.0 · DICOM export qualification

- [x] [minor] Exercise the Windows folder picker and reopen the coded CT and MR copies with the [portable executable](https://github.com/ryancinsight/ritk/actions/runs/51228987538) on Windows Server 2025.
- [ ] [minor] Keep trial qualification CT-specific. Verify CT values, MRI signal, geometry, temporal ordering and study membership with separate nonclinical imports on the receiving system.
- [ ] [patch] Confirm site authorization and independent pixel and header review before using any coded copy. Verify locally with the [anonymization manual](../docs/manual/dicom-workflow.md).
- [ ] [patch] Repeat the browser download and extracted-folder reopen on Safari with a redistributable DICOM study.
- [ ] [patch] Verify independent registry resolution before distributing ritk-io 0.16.0. See the [desktop checks](../docs/ritk-stable-qualification.md).

[Export evidence](../gap_audit.md#coded-export-qualification) · [Basic and Strict](../gap_audit.md#asterslice-040-export-evidence)
