# Measured PET/CT qualification

Use a local directory outside the checkout. Retain the source pseudonym
and issuer for comparison. Keep the downloads, derivatives and captures
private. The fetcher verifies TCIA license notices and SHA-256 over the
ordered original files before admitting a series.

- Muzi P, Wanner M, & Kinahan P. (2015). Data From RIDER Lung PET-CT.
  The Cancer Imaging Archive. [Dataset](https://doi.org/10.7937/k9/tcia.2015.ofip7tvm),
  [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/).
- Gatidis, S., Kuestner, T. (2022). A whole-body FDG-PET/CT dataset with
  manually annotated tumor lesions (FDG-PET-CT-Lesions) (Version 2)
  [dataset]. The Cancer Imaging Archive. [Dataset](https://doi.org/10.7937/gkr0-xv29),
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Reproduce

From the workspace root use Python 3.10 or later with pydicom 3.0.2,
NumPy, Pillow and curl. Set `DATA` to the local directory and `APP` to
the installed AsterSlice executable. The executable check uses the
1280 by 800 desktop capture surface.

```sh
python3 scripts/qualify_pet/fetch_open_pet.py "$DATA"
cargo build --locked -p ritk-snap --example qualify_pet
python3 scripts/qualify_pet/samples.py "${CARGO_TARGET_DIR:-target}/debug/examples/qualify_pet" "$DATA"
python3 scripts/qualify_pet/verify.py "$APP" "$DATA"
python3 scripts/qualify_pet/test_mapping.py
python3 scripts/qualify_pet/regions.py "$DATA"
```

## Measurements and limitations

Each study supplies nine planes per reconstruction. The two gated
acquisitions retain 10 and 16 measured slots in spatial-major order.
The reader must deinterleave them. The classic acquisition trigger times
remain categorical labels. They do not assert an Enhanced PET delay to a
different reference instant. The remaining three acquisitions supply
one stack each. The 306 source objects contain 261 PET and 45 CT planes.

The [derivation](derive_pet.py) repacks classic PET as Enhanced PET
research inputs. It preserves signedness, stored pixels, orientation,
plane positions, per-frame rescale and frame references without resampling.
It converts the dose from [Bq](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_C.8.9.2.html)
to [MBq](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_C.8.22.4.html).
This checks a frame-reading contract. Full IOD conformance, clinical
validation and [scanner-exported Enhanced PET](https://github.com/ryancinsight/ritk/issues/1929)
remain outside this evidence. See the [instance search](discovery/README.md) for source coverage.

The [sample check](samples.py) uses the original classic files to predict
all 5,568,768 decoded activities. Only the FDG-PET-CT-Lesions case has
complete absolute injection and correction times. For this case compare
SUVbw using measured activity concentration times body weight in grams
divided by the injected activity in Bq decayed to the series start.
Check every sample at the precision of the stored SI density. Require SUV
unavailability on the other four. No injection date is inferred.

The [desktop check](verify.py) computes the middle plane in both orders
from the original CT and PET patient coordinates. For the 16-slot study
the plane centers differ by 0.0599823 mm. Both orders must refuse that
plane without producing a capture. The other stacks exercise unequal
pixel pitch and different fields of view. The installed capture check
covers an unobscured rectangle of 284 × 424 pixels per pane. It omits the
border, colour scale, labels and track. The [native tests](regions.py)
also check the complete image buffers before UI composition. Both tests
compare all colour channels and opacity in all three panes.

RIDER-C exercises the difference between acquired and nominal positions.
At index 4 the measured separation is 0.00001525879 mm while the two
median pitches predict 0.00001651758 mm. Only the measured separation
lies within the existing plane bound of 5 × 2⁻²⁰ times the secondary pitch.
At the left and top edges the CT centres map to PET coordinate −0.5.
The [rounding test](test_mapping.py) checks that exact boundary and its
neighbours. The overlay excludes 1,023 pixels along these two edges.

The external-data nextest cases require cargo-nextest and verified files.
For FDG they also draw a 16 × 16 pixel rectangle in the third
pane in both orders. Check both displayed SUVbw statistics at three
decimals and the coverage count. The PET grid selects distinct source
samples. On the CT grid each CT pixel contributes its nearest PET sample,
including repeated indices. The code computes the two populations
independently of the viewer before sending any pointer events.

## Independent unit reference

Run `python3 scripts/qualify_pet/direct.py PATH_TO_QUALIFY_PET` for the
[oncoray IBSI digital SUV object 7_2_0](https://github.com/oncoray/suv_computation/tree/db3be81847f40a8484921a069ec99a39d0855aba/DRO)
and its original mask ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).
This supplementary digital phantom supplies the current [DICOM CID 85](https://dicom.nema.org/medical/DICOM/current/output/chtml/part16/sect_CID_85.html)
code for direct SUVbw. Its 203,202 masked voxels have expected counts of
515 at 0.2, 202,172 at 1 and 515 at 4 g/mL.
