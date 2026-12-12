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
ritk-spatial = "0.6.0"
```

## Spacing in 0.6.0

Construct spacing with `Spacing::try_new` and validate untrusted values
before use. The published 0.6.0 archive does not check positivity during
deserialization. Decode into an array and pass it to `try_new`. To replace
a component, update the array returned by `to_array` and reconstruct the
value. Direct indexed writes can still invalidate spacing. Main additionally
validates deserialization and offers `try_set` for checked replacements.
