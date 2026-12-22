# PET and tract overlays

Open the reference image in AsterSlice and select its panel. Windows and macOS offer these commands in **File** when an image is loaded.

- **Overlay TRK or TCK…** draws intersecting streamlines in teal. Confirm that the tractogram and image are already registered. These formats supply coordinates without a DICOM frame identifier. An intersection alone cannot verify alignment.
- **Overlay PET folder…** expects a folder containing one PT acquisition. The reference and PET images must have qualified patient grids and matching study and frame identifiers. Check the alignment before interpreting the overlay. The viewer does no motion correction.
- **Cycle PET opacity** switches among 25%, 50% and 75%. The initial setting is 50%.
- **Clear PET and tracts** removes both overlays from the current panel. Loading a replacement reference also clears them.

The viewer samples PET at the reference voxel centers using trilinear interpolation. Padding and locations outside the PET image leave the reference visible. Calibrated SUVbw uses a 0–10 display range. When calibration is unavailable, the display uses modality units and windows the positive signal near its 99.5th percentile. Overlay colors are for visualization. Cursor and ROI measurements refer to the primary image. Open PET as the primary image to inspect its values.

A tract file must be at most 128 MiB. The slice index permits up to 256 MiB of segment references. TrackVis input requires a valid affine and compatible voxel order. Reversed axes are supported. Ambiguous or permuted axes are rejected. MRtrix input uses scanner RAS coordinates in millimeters. AsterSlice converts to LPS and clips each segment against each intersected slice slab before applying the display transform.

## Reproducible native captures

Save a JSON file such as the following. Voxel indices are zero-based in depth, row, column order. Paths are relative to the working directory or absolute. Omit any unused overlay fields.

```json
{
  "voxel": [30, 64, 64],
  "window": [500, 1000],
  "tracts": "registered.tck",
  "pet": "PT",
  "pet_opacity": 0.5
}
```

Run `asterslice MR --review review.json --capture fusion.png`. This also works with the Linux capture host. The native overlay controls are unavailable in the WebAssembly viewer.

## Public regression data

For the ignored `public_series` and `nibabel_standard` tests, point these variables to local copies. No source data is bundled.

- `DICOM2NIFTI_DATA` — [dicom2nifti tests/data](https://github.com/icometrix/dicom2nifti/tree/d68253ef3b173f43067b6f9db83788bc25cf50cd/tests/data)
- `MAGDEBURG_MR` — [Philips fMRI](https://github.com/neurolabusc/dcm_qa_philips/tree/1a851fb2e9cf9cc2432fb0264e724da29c4bcf51/In/Magdeburg_2014/fmri)
- `QIN_PET` — extracted [QIN-HEADNECK-01-0139 PET](https://github.com/QIICR/PETTumorSegmentation/releases/tag/4.10.2) from the QIN-HEADNECK collection via QIICR
- `NIBABEL_TEST_DATA` — [NiBabel test data](https://github.com/nipy/nibabel/tree/master/nibabel/tests/data)

Run `cargo test --locked -p ritk-snap --lib -- --ignored public_series nibabel_standard`.
