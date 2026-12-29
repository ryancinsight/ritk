# 0075 — Require a measured sensor width for a physical focal estimate

Status: Accepted

A model string alone does not identify the sensor crop used for a photograph.
A fixed 6.4 mm width tied to a model could silently change the camera prior.
For [#1865](https://github.com/ryancinsight/ritk/issues/1865), Consus reads
optional optics during the bounded JPEG pass. Theia estimates focal length.
A second TIFF parser and a model table would duplicate provider decisions.

Given a decoded long edge of L pixels, focal length f and active width w
in the same length unit, similar triangles give L × f / w pixels.
Only the application can supply the active width. If either measurement
is unusable, try the 35 mm equivalent with a 36 mm width, then the existing
0.8 × L estimate. A camera name alone never selects a width.

For a 128-pixel edge, 27 mm equivalent gives 96 pixels. A 4 mm lens on
an explicit 8 mm span gives 64 pixels. The capture test reads an actual JPEG
with only the root model field, then checks both paths and invalid widths.
Migration instructions accompany ritk-photogrammetry 0.2.0 in the changelog.
