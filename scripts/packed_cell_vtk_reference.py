"""Independent VTK producer/consumer for synthetic mixed-cell fixtures."""
from pathlib import Path
import sys

import vtk
from vtk.util.numpy_support import vtk_to_numpy

POINTS = [
    (0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
    (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1),
]
VERTS = [[0], [2, 4]]
LINES = [[3, 1, 0]]
POLYS = [[0, 1, 2], [0, 2, 3, 4]]
STRIPS = [[4, 5, 7, 6]]
POLY_ROWS = VERTS + LINES + POLYS + STRIPS
GRID_ROWS = [[0], [3, 1], [0, 1, 2], [0, 1, 2, 4], list(range(8))]
TYPES = [vtk.VTK_VERTEX, vtk.VTK_LINE, vtk.VTK_TRIANGLE,
         vtk.VTK_TETRA, vtk.VTK_HEXAHEDRON]
MODES = ("ascii", "binary_le", "binary_be", "appended_base64",
         "appended_raw", "appended_raw_zlib")


def points():
    result = vtk.vtkPoints()
    result.SetDataTypeToFloat()
    for p in POINTS:
        result.InsertNextPoint(*p)
    return result


def cells(rows):
    result = vtk.vtkCellArray()
    for row in rows:
        result.InsertNextCell(len(row))
        for i in row:
            result.InsertCellPoint(i)
    return result


def attributes(dataset, n):
    p = vtk.vtkFloatArray()
    p.SetName("point_id")
    for i in range(len(POINTS)):
        p.InsertNextValue(100 + i)
    dataset.GetPointData().SetScalars(p)
    c = vtk.vtkFloatArray()
    c.SetName("cell_id")
    for i in range(n):
        c.InsertNextValue(200 + i)
    dataset.GetCellData().SetScalars(c)
    v = vtk.vtkFloatArray()
    v.SetName("cell_vector")
    v.SetNumberOfComponents(3)
    for i in range(n):
        v.InsertNextTuple3(i, -i, i + 0.25)
    dataset.GetCellData().SetVectors(v)


def verify(path, reader, rows, types=None):
    assert path.is_file(), path
    r = reader()
    r.SetFileName(str(path))
    if path.suffix == ".vtk":
        r.ReadAllScalarsOn()
        r.ReadAllVectorsOn()
        r.ReadAllFieldsOn()
    r.Update()
    ds = r.GetOutput()
    assert ds.GetNumberOfPoints() == len(POINTS), path
    assert [tuple(ds.GetPoint(i)) for i in range(len(POINTS))] == POINTS
    assert ds.GetNumberOfCells() == len(rows), path
    for j, row in enumerate(rows):
        ids = vtk.vtkIdList()
        ds.GetCellPoints(j, ids)
        assert [ids.GetId(i) for i in range(ids.GetNumberOfIds())] == row, (path, j)
        if types is not None:
            assert ds.GetCellType(j) == types[j], (path, j)
    assert vtk_to_numpy(ds.GetPointData().GetArray("point_id")).tolist() == [
        100 + i for i in range(len(POINTS))]
    assert vtk_to_numpy(ds.GetCellData().GetArray("cell_id")).tolist() == [
        200 + i for i in range(len(rows))]
    assert vtk_to_numpy(ds.GetCellData().GetArray("cell_vector")).tolist() == [
        [i, -i, i + 0.25] for i in range(len(rows))]
    print("PASS", path)


def generate(root):
    root.mkdir(parents=True, exist_ok=True)
    poly = vtk.vtkPolyData()
    poly.SetPoints(points())
    poly.SetVerts(cells(VERTS))
    poly.SetLines(cells(LINES))
    poly.SetPolys(cells(POLYS))
    poly.SetStrips(cells(STRIPS))
    attributes(poly, len(POLY_ROWS))
    grid = vtk.vtkUnstructuredGrid()
    grid.SetPoints(points())
    for row, kind in zip(GRID_ROWS, TYPES):
        ids = vtk.vtkIdList()
        for i in row:
            ids.InsertNextId(i)
        grid.InsertNextCell(kind, ids)
    attributes(grid, len(GRID_ROWS))
    for name, ds, rows, types, xw, xr, lw, lr, ext in (
        ("poly", poly, POLY_ROWS, None, vtk.vtkXMLPolyDataWriter,
         vtk.vtkXMLPolyDataReader, vtk.vtkPolyDataWriter, vtk.vtkPolyDataReader, "vtp"),
        ("grid", grid, GRID_ROWS, TYPES, vtk.vtkXMLUnstructuredGridWriter,
         vtk.vtkXMLUnstructuredGridReader, vtk.vtkUnstructuredGridWriter,
         vtk.vtkUnstructuredGridReader, "vtu"),
    ):
        for mode in MODES:
            path = root / f"{name}_{mode}.{ext}"
            w = xw()
            w.SetFileName(str(path))
            w.SetInputData(ds)
            w.SetCompressorTypeToNone()
            if mode == "ascii":
                w.SetDataModeToAscii()
            elif mode.startswith("binary"):
                w.SetDataModeToBinary()
            else:
                w.SetDataModeToAppended()
                w.SetEncodeAppendedData(mode == "appended_base64")
                if mode.endswith("zlib"):
                    w.SetCompressorTypeToZLib()
            if mode == "binary_be":
                w.SetByteOrderToBigEndian()
            else:
                w.SetByteOrderToLittleEndian()
            assert w.Write() == 1
            verify(path, xr, rows, types)
        for version in (42, 51):
            for mode in ("ascii", "binary"):
                path = root / f"{name}_{version}_{mode}.vtk"
                w = lw()
                w.SetFileName(str(path))
                w.SetInputData(ds)
                w.SetFileVersion(version)
                if mode == "ascii":
                    w.SetFileTypeToASCII()
                else:
                    w.SetFileTypeToBinary()
                assert w.Write() == 1
                verify(path, lr, rows, types)


def check(root):
    verify(root / "poly_ritk.vtp", vtk.vtkXMLPolyDataReader, POLY_ROWS)
    verify(root / "poly_ritk.vtk", vtk.vtkPolyDataReader, POLY_ROWS)
    verify(root / "grid_ritk.vtu", vtk.vtkXMLUnstructuredGridReader, GRID_ROWS, TYPES)
    verify(root / "grid_ritk.vtk", vtk.vtkUnstructuredGridReader, GRID_ROWS, TYPES)


if __name__ == "__main__":
    print("VTK", vtk.vtkVersion.GetVTKVersion())
    action, directory = sys.argv[1:]
    if action == "generate":
        generate(Path(directory))
    elif action == "check":
        check(Path(directory))
    else:
        raise SystemExit("usage: packed_cell_vtk_reference.py generate|check DIR")
