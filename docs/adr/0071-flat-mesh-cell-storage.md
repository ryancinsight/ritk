# 0071 — Store mesh cells as flat offsets and connectivity

Status: Accepted

[Issue #1358](https://github.com/ryancinsight/ritk/issues/1358) · breaking change in ritk-vtk 0.6.0. The owner chose this follow-up to the mesh reader fixes (#1359) on 2026-12-10.

## Problem

`VtkPolyData` (`vertices`, `lines`, `polygons`, `triangle_strips`) and
`VtkUnstructuredGrid::cells` stored cells as `Vec<Vec<u32>>`: one heap
allocation per cell, and one more per cell in every reader that filled them.
The VTK 5.1 legacy and XML readers expanded the file's own offsets and
connectivity into per-cell vectors only to have the writers flatten them
again. These were 17 of RITK's `scattered_containers` sites (ATLAS-ARCH-008),
three of them accepted temporarily in ryancinsight/atlas#960.

## Decision

Add `ritk_vtk::CellArray`, the layout of VTK 9's `vtkCellArray`:

- `connectivity: Vec<u32>` holds every point index, cell after cell;
- `offsets: Vec<usize>` holds `n_cells + 1` non-decreasing positions, starting
  at 0 and ending at `connectivity.len()`. Cell `i` is
  `connectivity[offsets[i]..offsets[i + 1]]`.

Every constructor and mutator keeps these invariants, so reading a cell never
re-checks them. `from_offsets_connectivity` validates foreign buffers and
names the violated invariant (`CellArrayError`). The five cell fields use the
type. Mixed cell sizes live in the offsets; mixed cell kinds stay in
`VtkUnstructuredGrid::cell_types`, parallel to the cells.

`CellArray` indexes (`cells[i]`) and iterates (`for cell in &cells`) as
`&[u32]`, so traversal code keeps its shape. `push` takes any `AsRef<[u32]>`.
Offsets are `usize` so a connectivity buffer past 4 Gi indices stays exact.

Readers emit the layout directly: legacy `[n, i…]` records append to the
connectivity, and VTK 5.1 and XML sections hand their offsets and
connectivity to `from_offsets_connectivity` without expanding them.

`VtkPolyData` grows by four offsets vectors, which made
`Block::Leaf(VtkDataObject)` 300 bytes larger than `Block::Composite`.
`Block::Leaf` now boxes its dataset; build leaves with `Block::leaf(data)`.

## Migration and verification

Replace `vec![vec![0, 1, 2]]` field values with `CellArray::from(...)` or
`.into()`; replace `cells.push(vec)` with `cells.push(&vec)` or an array, and
build without intermediate vectors through `push_iter`. Comparisons with
`Vec<Vec<u32>>` and arrays of arrays still work through `PartialEq`.

Layout tests cover the empty array, an empty cell, mixed sizes, both
iteration directions and each validation error. Round-trip tests carry mixed
sizes and an empty cell through legacy VTK, VTP, VTU and the legacy
unstructured grid, mixed polygon sizes through OBJ and PLY (ASCII and binary)
and triangles through STL. `benches/cell_layout_comparison.rs` compares the
nested and flat layouts: flat parsing is 8 to 47 times faster, and the
RITK-SNAP fan triangulation is within 5% on small meshes and 1.2 times faster
on a million cells.
