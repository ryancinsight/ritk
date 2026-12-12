"""Independent VTK reader/writer oracle for OBJ, PLY, STL and glTF meshes."""
from pathlib import Path
import struct
import sys

import vtk
from vtk.util.numpy_support import vtk_to_numpy

POINTS = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (-1, 0, 0)]
NORMALS = [(0, 0, 1), (0, 1, 0), (1, 0, 0), (0, -1, 0), (-1, 0, 0)]
ROWS = [[4, 0, 3], [0, 1, 2, 3]]
TRIS = [[0, 1, 2], [0, 2, 3]]
SOUP = [POINTS[i] for row in TRIS for i in row]
SOUP_ROWS = [[0, 1, 2], [3, 4, 5]]


def make_poly(points, rows, normals=None):
    pts = vtk.vtkPoints()
    pts.SetDataTypeToFloat()
    for point in points:
        pts.InsertNextPoint(*point)
    cells = vtk.vtkCellArray()
    for row in rows:
        cells.InsertNextCell(len(row))
        for index in row:
            cells.InsertCellPoint(index)
    poly = vtk.vtkPolyData()
    poly.SetPoints(pts)
    poly.SetPolys(cells)
    if normals is not None:
        array = vtk.vtkFloatArray()
        array.SetName("Normals")
        array.SetNumberOfComponents(3)
        for normal in normals:
            array.InsertNextTuple3(*normal)
        poly.GetPointData().SetNormals(array)
    return poly


def verify_data(poly, points, rows, normals=None):
    assert poly.GetNumberOfPoints() == len(points)
    assert [tuple(poly.GetPoint(i)) for i in range(len(points))] == points
    assert poly.GetNumberOfCells() == len(rows)
    for i, row in enumerate(rows):
        ids = vtk.vtkIdList()
        poly.GetCellPoints(i, ids)
        assert [ids.GetId(j) for j in range(ids.GetNumberOfIds())] == row
    if normals is not None:
        actual = poly.GetPointData().GetNormals()
        assert actual is not None
        assert vtk_to_numpy(actual).tolist() == [list(n) for n in normals]


def verify(path, reader, points, rows, normals=None):
    assert path.is_file(), path
    instance = reader()
    instance.SetFileName(str(path))
    if path.suffix == ".stl":
        instance.MergingOff()
    instance.Update()
    verify_data(instance.GetOutput(), points, rows, normals)
    print("PASS", path)


def generate(root):
    root.mkdir(parents=True, exist_ok=True)
    mixed = make_poly(POINTS, ROWS, NORMALS)
    tri = make_poly(POINTS[:4], TRIS)
    for filename, writer, reader, data, points, rows, normals in [
        ("mixed.obj", vtk.vtkOBJWriter, vtk.vtkOBJReader, mixed, POINTS, ROWS, NORMALS),
        ("mixed_ascii.ply", vtk.vtkPLYWriter, vtk.vtkPLYReader, mixed, POINTS, ROWS, NORMALS),
        ("mixed_binary.ply", vtk.vtkPLYWriter, vtk.vtkPLYReader, mixed, POINTS, ROWS, NORMALS),
        ("square_ascii.stl", vtk.vtkSTLWriter, vtk.vtkSTLReader, tri, SOUP, SOUP_ROWS, None),
        ("square_binary.stl", vtk.vtkSTLWriter, vtk.vtkSTLReader, tri, SOUP, SOUP_ROWS, None),
    ]:
        path = root / filename
        instance = writer()
        instance.SetFileName(str(path))
        instance.SetInputData(data)
        if "_ascii" in filename:
            instance.SetFileTypeToASCII()
        elif "_binary" in filename:
            instance.SetFileTypeToBinary()
            if path.suffix == ".ply":
                instance.SetDataByteOrderToLittleEndian()
        assert instance.Write() == 1
        verify(path, reader, points, rows, normals)


def check(root):
    verify(root / "ritk.obj", vtk.vtkOBJReader, POINTS, ROWS, NORMALS)
    for mode in ("ascii", "binary"):
        verify(root / f"ritk_{mode}.ply", vtk.vtkPLYReader, POINTS, ROWS, NORMALS)
        verify(root / f"ritk_{mode}.stl", vtk.vtkSTLReader, SOUP, SOUP_ROWS)
    stl = (root / "ritk_binary.stl").read_bytes()
    assert len(stl) == 184 and struct.unpack_from("<I", stl, 80) == (2,)
    for i in range(2):
        assert struct.unpack_from("<3f", stl, 84 + 50 * i) == (0, 0, 1)
    path = root / "ritk.gltf"
    reader = vtk.vtkGLTFReader()
    reader.SetFileName(str(path))
    reader.Update()
    iterator = reader.GetOutput().NewIterator()
    iterator.VisitOnlyLeavesOn()
    iterator.SkipEmptyNodesOn()
    iterator.InitTraversal()
    assert not iterator.IsDoneWithTraversal()
    verify_data(iterator.GetCurrentDataObject(), POINTS, [[4, 0, 3], [0, 1, 2], [0, 2, 3]])
    iterator.GoToNextItem()
    assert iterator.IsDoneWithTraversal()
    print("PASS", path)


if __name__ == "__main__":
    print("VTK", vtk.vtkVersion.GetVTKVersion())
    action, directory = sys.argv[1:]
    if action == "generate":
        generate(Path(directory))
    elif action == "check":
        check(Path(directory))
    else:
        raise SystemExit("usage: mesh_format_reference.py generate|check DIR")
