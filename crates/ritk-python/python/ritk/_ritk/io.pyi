"""Type stubs for the ``_ritk.io`` submodule (image and transform I/O)."""

from __future__ import annotations

from typing import Any, TypedDict

import numpy as np
from numpy.typing import NDArray

from ritk._ritk.image import Image

def read_image(path: str, series_instance_uid: str | None = None) -> Image: ...
def write_image(image: Image, path: str) -> None: ...
def read_transform(path: str) -> dict[str, Any]: ...
def write_transform(
    path: str,
    dimensionality: int,
    transforms: list[dict[str, Any]],
    description: str = "",
) -> None: ...

# -- DICOM anonymization ------------------------------------------------------

class _AnonymizeStats(TypedDict):
    file_count: int
    success_count: int
    error_count: int
    errors: list[list[int | str]]

def anonymize_dicom_dir(
    input_dir: str,
    output_dir: str,
    profile: str = "basic",
    patient_name: str = "ANONYMOUS",
    patient_id: str = "ANON001",
    uid_salt: str = "ritk-anon-salt",
    cleaning: str = "none",
) -> _AnonymizeStats:
    """Export immediate DICOM instances and report DICOMDIR as a per-file error."""
    ...

# -- Polygonal mesh I/O -------------------------------------------------------

class Mesh:
    @property
    def points(self) -> NDArray[np.float32]: ...
    @property
    def polygons(self) -> list[list[int]]: ...
    @property
    def polygon_offsets(self) -> NDArray[np.uint64]: ...
    @property
    def polygon_connectivity(self) -> NDArray[np.uint32]: ...
    @property
    def normals(self) -> NDArray[np.float32] | None: ...
    @property
    def n_points(self) -> int: ...
    @property
    def n_cells(self) -> int: ...

def read_mesh(path: str) -> Mesh: ...
def write_mesh(path: str, mesh: Mesh) -> None: ...
