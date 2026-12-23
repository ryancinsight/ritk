# ritk-spatial

Validated spatial geometry and coordinate transforms for [RITK](https://github.com/ryancinsight/ritk).

The spatial crate is a workspace leaf. It uses Gaia Cartesian, Leto, Serde and thiserror.

## Types

| Type | Description |
|---|---|
| `Point<D>` | Position in D-dimensional physical space |
| `Vector<D>` | Displacement in D-dimensional physical space |
| `Spacing<D>` | Per-axis voxel spacing |
| `Direction<D>` | Orthonormal direction cosine matrix |
| `VoxelIndex<D>` | Discrete voxel coordinate |
| `VolumeDims<D>` | Validated volume extent |
| `CoordinateMap` | Index-to-physical and physical-to-index mapping |

Each is a transparent newtype over a Leto stack-backed primitive
(`leto::FixedVector`, `leto::FixedMatrix`), so `Point` and `Vector` stay
distinct types to the compiler at zero runtime cost, and validation and
serialization live on the newtype rather than the provider type.

## Usage

```toml
[dependencies]
ritk-spatial = "0.10.0"
```

## Migration from 0.6.0

Version 0.7.0 retains shared indexing. Deserialization and checked updates reject non-finite or non-positive components.
Replace `spacing[i] = next` with `spacing.try_set(i, next)?`. Failed updates preserve all components.
For a batch, edit a `to_array()` copy and commit the result of `Spacing::try_new` on success.

While using the published 0.6.0 archive, deserialize into an array and validate it with `Spacing::try_new`.
That archive permits unchecked writes.
