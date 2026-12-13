# Local study plans

The native AsterSlice executable owns selection, registration, rasterization,
strict export and readback. A study plan selects the actual inputs to those
operations. It does not accept imported transforms. Keep plans and outputs
private. Review the result before any research use.

Run `asterslice study --study-plan plan.json` with a new output path outside the input tree.

```json
{
  "output": "./run",
  "reference": {"name": "fixed", "folder": "mr"},
  "moving": [
    {"name": "thin", "folder": "ct"},
    {"name": "bone", "folder": "bone", "pose_from": "thin"}
  ],
  "export_studies": ["fixed", "thin"]
}
```

* Each folder must resolve inside the study and contain one acquisition. For
  classic mixed stacks, optional zero-based `partition` orders groups by decreasing
  size then by sequence name and image orientation text. Repeated instances fail.
  Confirm each partition before using the result. A prior pose requires equal
  study and frame identifiers. These identifiers alone cannot rule out motion.
* `ct_window` optionally clips CT intensities for the metric only, using
  [center, width]. CT/MR search uses CT samples in both directions because
  the partial-volume estimator interpolates the moving image. For the reverse
  request the rigid inverse has rotation R transpose and translation −R transpose t.
  The initial tilt search covers the nearest quadrant in steps of eight angular
  capture cells and translations of eight linear cells. Registration uses no
  deformable correction. Check landmarks even when optimization succeeds.
* Each matrix maps reference LPS mm to source LPS mm in row-major order.
  Linear resampling writes calibrated intensities on the reference grid.
  The NIfTI RAS representation negates the two horizontal LPS components.
  Display orientation acts on the rendered frame including labels.
* `export_studies` selects one source per study for separate strict DICOM export.
  These copies retain original image geometry. A successful metadata check
  cannot rule out text in pixels or identifiable anatomy.
* `check_only` validates acquisitions, pose references and any contours without
  fitting or writing. `omit_reference` suppresses the fixed image output.
  Discard incomplete products if `COMPLETE` is absent. Use a new output
  directory for another run.

Review the fixed image first. For example, `asterslice run/fixed.nii.gz --review review.json`
accepts `{"voxel":[10,32,36],"window":[100,250]}`. Indices are zero-based
[depth, row, column]. An optional `labels` path imports a NIfTI map. Add
`--capture frame.png` for a reproducible frame. Multi-series inputs require
a unique UID or a selected instance.

For a second run, set a fresh output directory and include a `segmentation`
member of the following form with reviewed integer vertex coordinates.

```json
{
  "reviewed_reference": "./run/fixed.nii.gz",
  "margin_mm": 5,
  "outlines": [{"z": 10, "xy": [[30,30],[42,30],[36,36]]}]
}
```

The reviewed image must already exist and match both geometry and samples.
Closed polygons include edge centers. Multiple outlines combine by union
without interpolation between slices. The expanded mask contains centers
within the specified Euclidean distance of any foreground center in patient
space. A physical ball union checks the separable distance field including
rounding and direction uncertainty. Reject shear or clipped margins. Reopen
each mask through the viewer and compare geometry and codes. The overlay
uses 1 for the original contour and 2 for the additional shell. The `volume_cm3`
object in `measurements.json` reports lesion and expanded volumes in cm³.
Multiply each voxel count by the absolute determinant of the linear
voxel-to-patient map in mm³ and divide by 1,000. These are
discrete draft labels and require qualified review.
