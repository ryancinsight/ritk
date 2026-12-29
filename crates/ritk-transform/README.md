# ritk-transform

Spatial image transform operators for [RITK](https://github.com/ryancinsight/ritk).

Concrete implementations of the `Transform` and `Resampleable` traits.

| Transform | Description |
|---|---|
| `Translation` | Pure translation |
| `Rigid` | Rotation + translation |
| `Affine` | Full affine (12 DOF in 3-D) |
| `Scale` | Axis-aligned scaling |
| `Versor` | Unit-quaternion rotation (3-D) |
| `BSpline` | Free-form deformation on a control-point lattice |
| `DisplacementField` | Dense voxel-wise displacement |
| `ChainedTransform` | Sequential composition |
| `CompositeTransform` | Named composite with JSON serialization |

All transforms are generic over the Coeus backend and dimension; none is cloned
per scalar type or dimensionality.

## Usage

```toml
[dependencies]
ritk-transform = "0.8.0"
```

## Standalone ITK files

Use `ItkTransformFile::from_tfm_str`, `read_h5` or `from_mat` to keep
parameters and fixed parameters separately. Export that object with
`to_tfm_string`, `write_h5` or `write_mat`. Only HDF5 requires a parameter
count budget. It includes the fixed vectors and excludes file metadata.
Pass a fresh, empty positioned HDF5 sink and discard it on error.
The HDF5 writer emits the transform group without inventing ITK build metadata.

Call `into_live::<3>()` or `into_live::<2>()` to prepare physical evaluation.
A marked ITK composite stores children in reverse application order.
Legacy unmarked text lists retain application order. The geometry adapter
reverses grid axes and component planes. Dense ITK vectors are interleaved,
whereas cubic coefficients are component-major. Direct ITK imports use zero displacement outside
the half-voxel field boundary. RITK descriptions carry no boundary policy
and default to replicated edges. Use the file object's live conversion to
preserve ITK behavior. Exporting an existing RITK field to ITK changes its
extrapolation outside that domain.

The supported file classes include identity, translation, affine, matrix-offset,
scale, 2D rigid, Euler 2D/3D, versor rigid 3D, displacement and cubic B-spline.
A live conversion normalizes centered linear transforms to affine matrices.
Re-export the original file object when centers or class identity matter.
Use `ItkTransformFile::from_live` for oriented lattices. The older description
type cannot retain directions and rejects such imports.

MAT v4 supports one real transform column and its fixed column. Use TFM or
HDF5 for composite files. SimpleITK 2.6.0 did not read back its own composite
MAT fixture. No MATLAB runtime is required. See scripts/qualify_itk/verify.py
for independent fixture generation, readback and physical point checks.

## ITK parameter compatibility (issue #1601)

The original audit understated existing support. `ScaleTransform` already
trains axis factors around a fixed center. `RigidTransform` already rotates
around a fixed center with ZYX order in 3D. `AffineTransform` also accepts a
fixed center. Continue using those APIs for their existing parameter groups.

Use `ItkDescription` with `ItkTransform::<B, D>::new(description)` for ITK optimizer layouts.
`Module::parameters` exposes one flat vector. `description()` takes a fresh
snapshot after optimizer updates. In JSON, each new variant stores
`parameters` and `fixed_parameters`. Spline descriptions also store
`dimension`. D is 2 or 3. The following table lists optimizer order.

| Description | Parameters | Fixed parameters |
| --- | --- | --- |
| Scale | D axis factors | center |
| ScaleLogarithmic | D natural logs of factors | center |
| Similarity2D | uniform scale, angle, translation | center |
| Similarity3D | versor vector, translation, uniform scale | center |
| CenteredRigid2D | angle, center, translation | two unused ITK entries |
| CenteredEuler3D | x/y/z angles, center, translation | center copy, ComputeZYX flag (0 for ZXY, 1 for ZYX) |
| CenteredAffine | row-major matrix, center, translation | center copy |
| ScaleSkewVersor3D | versor vector, translation, axis factors, xy/xz/yx/yz/zx/zy additive skews | center |
| ThinPlateSpline, ElasticBodySpline, VolumeSpline | source landmarks, point-major | corresponding target landmarks |

Angles are radians. Versor vectors encode the positive scalar hemisphere.
Keep the squared norm below one during optimization. At a half turn the
coordinate chart has a singular derivative. The centered variants take their
live centers from the optimizer. The fixed copies in snapshots follow ITK.
Use `load_parameters` to refresh cached inference matrices and spline fits.
Invalid updates violate the module contract. Construct a new transform to
handle invalid input as a recoverable error.

Physical points use LPS order. Convert image indices with the image geometry
before mapping. `map_lps_mm` accepts Aequitas lengths for descriptions in mm.
The tensor boundary is f32. Spline fitting uses CPU f64 Leto algebra on those
rounded inputs. ITK's thin plate kernel uses r, volume uses r cubed and the
elastic kernel uses default alpha 8. The fit requires distinct, affinely
spanning landmarks and a nonsingular system. First derivatives include
refitting when source points move. At zero radius the thin plate derivative
uses the symmetric subgradient. The training path stores the output by source
Jacobian. Batch large point sets accordingly. No higher spline derivatives or
general spline inverse are provided. Linear inverses can be returned as
centered affine maps, so the inverse may have a different parameterization.

`ChainedTransform::new(a, b)` applies a then b. In SimpleITK the corresponding
queue is [b, a]. JSON uses RITK order. The five variants of `TransformDescription` and the
original `CompositeTransform` remain unchanged. Use `ItkComposite` for
mixed records. A `TransformStep` holds either a standard description or
an ITK description. Both serialize with their original JSON key. The
Python JSON dictionaries
use snake_case type names such as `similarity2d` and `thin_plate_spline`.
The ITK text writer accepts the original subset only. Unsupported records
fail instead of losing their optimizer parameters.

Run `cargo test -p ritk-transform --test itk`. The committed fixture comes
from `tests/generate_itk.py`. It compares weighted point and parameter
gradients to independent central differences. Set `RITK_METRICS` to a fresh
log path to record numeric errors. The ignored `timing_grid` test emits
timings there and optionally writes points to `RITK_GRID`.
