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
ritk-transform = "0.7.1"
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
