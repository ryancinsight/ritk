"""Packed polygon arrays agree with the existing Python presentation."""
import numpy as np
import ritk


def test_packed_mesh_offsets_and_copy(tmp_path):
    path = tmp_path / "mixed.obj"
    path.write_text(
        "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\n"
        "f 1 2 3\nf -4 -3 -2 -1\n",
        encoding="ascii",
    )
    mesh = ritk.io.read_mesh(str(path))
    assert mesh.polygons == [[0, 1, 2], [0, 1, 2, 3]]
    offsets = mesh.polygon_offsets
    connectivity = mesh.polygon_connectivity
    assert offsets.dtype == np.uint64
    assert connectivity.dtype == np.uint32
    assert offsets.flags.c_contiguous and connectivity.flags.c_contiguous
    np.testing.assert_array_equal(offsets, [0, 3, 7])
    np.testing.assert_array_equal(connectivity, [0, 1, 2, 0, 1, 2, 3])
    connectivity[0] = 3
    assert mesh.polygons[0] == [0, 1, 2]
