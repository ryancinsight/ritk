# 0076 — Publish the mesh, image and PET APIs together

Status: Accepted

## Contract

A caller must be able to pass a filter mesh to VTK without copying or
converting it. The public quantity types of block matching and image
geometry must agree. A phase selected through I/O must expose the padding
mask decoded for that phase within the same byte limit.

## Decision and alternatives

Use the same Gaia Mesh 0.14.2 and Cartesian 0.6.3 as Helios Math and
Domain. Helios exposes Gaia rays and bounds. The attempt to use Mesh
0.16.2 introduced a second package identity, which the [VTK check](../../.github/workflows/packed-cell-qualification.yml)
rejected. Cargo treats different pre-1.0 minors as distinct types. Move to
the next mesh line together with Helios. Keep Aequitas 0.12 at the RITK
boundary and construct mesh points through Gaia. Coeus Spatial 0.2 uses
Cartesian 0.7.1 internally. No Coeus Cartesian object crosses the mesh API.

A lockfile pin in RITK cannot constrain a downstream resolver. Rebuilding an
old release without its lock can fail before its API is compared. Archive
checks use the published locks. Independent consumers start without a lock.
The previous 28-package graph stays separate from the reviewed targets.
The release workflow lists only changed versions. A package that is already
present must resolve directly from the registry.

## Verification and migration

The [consumer](../../scripts/check_packaged_geometry.py) requires exactly
one version of each reviewed RITK package. With x-fastest samples alternating
between 0 and 2, the level L crosses the cell at L/2. An origin of −8 mm
and a 4 mm pitch give −7 and −5 mm for levels 0.5 and 1.5. Check the four
corners in VTK at each level, two faces and rejection of zero pitch.
The [PET test](../../crates/ritk-io/src/format/dicom/multiframe/tests/padding.rs)
checks stored membership across phase changes and rejection below budget.

By default, a Rust level-set sample equal to the threshold starts both
fronts at time zero. A missing neighbour contributes no term to the upwind
equation and zero speed admits no finite crossing. At sample i on a 2 mm
grid with field 4i − 8 and threshold L, the signed distance in mm is
(4i − 8 − L) / 2. The [public filter test](../../crates/ritk-filter/tests/front_contract.rs)
uses L = 0 and 2 to cover exact and fractional intersections on both APIs.

The Python binding follows SimpleITK full-band reinitialization. Its
`LevelSetBoundary::Itk` convention gives exact-level samples to the
inside only. A front with no seed retains half the largest finite output
value, signed by side. Sharing a seed between both sides changed the
[SimpleITK sphere result](https://github.com/ryancinsight/ritk/actions/runs/52610700133/job/162817465249).
Choosing a rule based on the presence of another crossing would let a
distant change redefine an existing boundary. Select the convention
explicitly and use the same solver for both. At 2 mm pitch the field
`[-2, -1, 0, 1, 2, 1, -1]` has crossings at 4 and 11 mm. At 6 mm the
shared convention returns 2 mm and SimpleITK returns 5 mm.
[Python parity cases](../../crates/ritk-python/tests/test_reinitialization_boundary.py)
also check signed zero, missing outside seeds and a translated level.

See the [migration table](../../CHANGELOG.md#ritk-libraries-for-ritk-io-0210).
