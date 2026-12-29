//! Python representation of a label volume.

use numpy::{PyArray1, PyArray3, PyArrayMethods, PyReadonlyArray3};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use ritk_parcellation::{Parcellation, ParcellationGrid, RegionStatistics};
use ritk_spatial::Point;

use crate::errors::{RitkPyError, RitkResult};
use crate::image::{PyImage, ScalarImage};

/// A labelled anatomical volume.
///
/// Every voxel carries the identifier of the region it belongs to, with `0`
/// meaning background. Construct one from a `[Z, Y, X]` integer array and the
/// geometry the volume was acquired on.
#[pyclass(name = "Parcellation", module = "ritk.connectome")]
pub struct PyParcellation {
    inner: Parcellation,
    /// Array shape as Python sees it, `[Z, Y, X]`.
    shape: [usize; 3],
}

impl PyParcellation {
    pub(crate) const fn inner(&self) -> &Parcellation {
        &self.inner
    }

    /// Wrap a parcellation another crate produced, with the array shape Python
    /// should see it as.
    ///
    /// `shape` is the caller's `[Z, Y, X]` image shape, not the grid's own
    /// innermost-first order — the grid reverses on the way in, so reading it
    /// back off the grid here would hand Python a transposed view.
    pub(crate) const fn from_parts(inner: Parcellation, shape: [usize; 3]) -> Self {
        Self { inner, shape }
    }
}

/// Grid for a `[Z, Y, X]` label array that shares `image`'s native geometry.
///
/// Copies the image's spacing (image order), physical origin and direction
/// (columns in image order) unchanged, so the parcellation places every voxel
/// where the image does. No convention conversion is involved, which is what
/// makes this safer than passing `Image` getters to the constructor.
fn grid_matching_image(shape: [usize; 3], image: &ScalarImage) -> RitkResult<ParcellationGrid> {
    if image.shape() != shape {
        return Err(RitkPyError::value(format!(
            "label array shape {shape:?} does not match the image shape {:?}",
            image.shape()
        )));
    }
    let spacing = image.spacing();
    let direction = image.direction();
    let mut row_major = [0.0_f64; 9];
    for (index, value) in row_major.iter_mut().enumerate() {
        *value = direction[(index / 3, index % 3)];
    }
    ParcellationGrid::from_image_order(
        shape,
        [spacing[0], spacing[1], spacing[2]],
        image.origin().to_array(),
        row_major,
    )
    .map_err(RitkPyError::value)
}

fn parcellation_from_flat(
    flat: Vec<u32>,
    grid: ParcellationGrid,
    region_names: Option<Vec<(u32, String)>>,
) -> RitkResult<Parcellation> {
    Parcellation::new(
        flat.into_boxed_slice(),
        grid,
        region_names.unwrap_or_default(),
    )
    .map_err(RitkPyError::value)
}

#[pymethods]
impl PyParcellation {
    /// Build a parcellation from a label volume and its geometry.
    ///
    /// Args:
    ///     labels: `[Z, Y, X]` array of region identifiers. Zero is background.
    ///     spacing: Voxel size in mm, outermost axis first — the same order an
    ///         Image reports, so `spacing[0]` is the slice thickness.
    ///     origin: Physical `(x, y, z)` position of voxel (0, 0, 0)'s centre, in
    ///         mm. This is *not* the order `Image.origin` reports (`(oz, oy, ox)`).
    ///     direction: Row-major 3x3 direction cosines whose columns follow the
    ///         array axes `[Z, Y, X]`, the same axis order as `spacing`. This is
    ///         *not* `Image.direction`, which uses SimpleITK column order.
    ///         Defaults to the identity in this order, which maps the first
    ///         array axis to physical x — unlike an `Image` built from an array,
    ///         whose first axis is physical z. Supplying the volume's real
    ///         direction matters: an oblique volume read as axis-aligned returns
    ///         the label of a different region without failing. To copy an
    ///         image's geometry without converting conventions, use
    ///         `Parcellation.from_image`.
    ///     region_names: Optional `(label, name)` pairs.
    ///
    /// Returns:
    ///     Parcellation
    ///
    /// Raises:
    ///     ValueError: if the geometry cannot describe a volume, or every voxel
    ///         is background — a parcellation with no regions cannot answer any
    ///         question asked of it.
    #[new]
    #[pyo3(signature = (labels, spacing, origin, direction=None, region_names=None))]
    fn new(
        labels: PyReadonlyArray3<'_, u32>,
        spacing: [f64; 3],
        origin: [f64; 3],
        direction: Option<[f64; 9]>,
        region_names: Option<Vec<(u32, String)>>,
    ) -> RitkResult<Self> {
        let view = labels.as_array();
        let shape = [view.shape()[0], view.shape()[1], view.shape()[2]];
        let flat: Vec<u32> = view.iter().copied().collect();

        const IDENTITY: [f64; 9] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        let grid = ParcellationGrid::from_image_order(
            shape,
            spacing,
            origin,
            direction.unwrap_or(IDENTITY),
        )
        .map_err(RitkPyError::value)?;

        let inner = parcellation_from_flat(flat, grid, region_names)?;
        Ok(Self { inner, shape })
    }

    /// Build a parcellation that shares an image's geometry.
    ///
    /// Args:
    ///     labels: `[Z, Y, X]` array of region identifiers, the same shape as
    ///         `image`. Zero is background.
    ///     image: The Image the labels were drawn on. Its spacing, origin and
    ///         direction are copied exactly, so `label_at` answers in the same
    ///         physical frame as the image.
    ///     region_names: Optional `(label, name)` pairs.
    ///
    /// Returns:
    ///     Parcellation
    ///
    /// Raises:
    ///     ValueError: if the shapes differ, or every voxel is background.
    #[staticmethod]
    #[pyo3(signature = (labels, image, region_names=None))]
    fn from_image(
        labels: PyReadonlyArray3<'_, u32>,
        image: &PyImage,
        region_names: Option<Vec<(u32, String)>>,
    ) -> RitkResult<Self> {
        let view = labels.as_array();
        let shape = [view.shape()[0], view.shape()[1], view.shape()[2]];
        let flat: Vec<u32> = view.iter().copied().collect();
        let grid = grid_matching_image(shape, &image.inner)?;
        let inner = parcellation_from_flat(flat, grid, region_names)?;
        Ok(Self { inner, shape })
    }

    /// Number of voxels in the volume.
    fn __len__(&self) -> usize {
        self.inner.labels().len()
    }

    /// Number of distinct non-background regions.
    #[getter]
    fn region_count(&self) -> usize {
        self.inner.region_count()
    }

    /// Sorted non-background region labels.
    #[getter]
    fn region_labels(&self) -> Vec<u32> {
        self.inner.region_labels()
    }

    /// Array shape, `[Z, Y, X]`.
    #[getter]
    fn shape(&self) -> [usize; 3] {
        self.shape
    }

    /// The label volume, as a `[Z, Y, X]` array.
    fn labels<'py>(&self, py: Python<'py>) -> RitkResult<Bound<'py, PyArray3<u32>>> {
        PyArray1::<u32>::from_slice(py, self.inner.labels())
            .reshape(self.shape)
            .map_err(|error| RitkPyError::runtime(format!("reshaping the labels: {error}")))
    }

    /// Human-readable name of a region, or None when none was supplied.
    fn name_of(&self, label: u32) -> Option<String> {
        self.inner.name_of(label).map(ToOwned::to_owned)
    }

    /// Region label at a physical point.
    ///
    /// Args:
    ///     point: `(x, y, z)` in mm.
    ///
    /// Returns:
    ///     int | None: the label, or None when the point falls outside the
    ///     volume. A point inside the volume but on an unlabelled voxel returns
    ///     0 — outside the field of view and unassigned within it are different
    ///     answers, so they are not collapsed.
    fn label_at(&self, point: [f64; 3]) -> Option<u32> {
        self.inner.label_at(&Point::new(point))
    }

    /// Per-region size, position, and extent.
    ///
    /// Returns:
    ///     list[dict]: one entry per region, ordered by label, each with
    ///     `label`, `voxel_count`, `volume_mm3`, `centroid` (physical `(x, y, z)`),
    ///     and `extent` (index-space `[nx, ny, nz]` of its bounding box).
    ///
    /// Region volume is what normalises a connectome: a larger region attracts
    /// more streamline endpoints for reasons of geometry rather than anatomy.
    fn region_statistics<'py>(&self, py: Python<'py>) -> RitkResult<Vec<Bound<'py, PyDict>>> {
        self.inner
            .region_statistics()
            .into_iter()
            .map(|statistics| statistics_to_dict(py, &statistics))
            .collect()
    }

    fn __repr__(&self) -> String {
        let [z, y, x] = self.shape;
        format!(
            "Parcellation(shape=[{z}, {y}, {x}], regions={})",
            self.inner.region_count()
        )
    }
}

fn statistics_to_dict<'py>(
    py: Python<'py>,
    statistics: &RegionStatistics,
) -> RitkResult<Bound<'py, PyDict>> {
    let entry = PyDict::new(py);
    let map = |error: PyErr| RitkPyError::runtime(format!("building a statistics entry: {error}"));
    entry.set_item("label", statistics.label()).map_err(map)?;
    entry
        .set_item("voxel_count", statistics.voxel_count())
        .map_err(map)?;
    entry
        .set_item("volume_mm3", statistics.volume())
        .map_err(map)?;
    entry
        .set_item("centroid", statistics.centroid().to_array())
        .map_err(map)?;
    entry.set_item("extent", statistics.extent()).map_err(map)?;
    Ok(entry)
}

#[cfg(test)]
mod tests {
    use super::*;
    use coeus_core::MoiraiBackend;
    use ritk_image::{file_axes_direction, Image as NativeImage};
    use ritk_spatial::Spacing;

    /// Label 7 at array index `[z=3, y=0, x=0]` of a `[4, 1, 2]` volume.
    fn labels() -> Vec<u32> {
        let mut flat = vec![0; 8];
        flat[3 * 2] = 7;
        flat
    }

    /// An image built the way `ritk.Image(array, spacing, origin)` builds one:
    /// axis-aligned, so array axis Z runs along physical z (#1221).
    #[test]
    fn from_image_places_labels_where_the_image_places_voxels() {
        let image: ScalarImage = NativeImage::from_flat_on(
            vec![0.0; 8],
            [4, 1, 2],
            Point::new([30.0, 20.0, 10.0]),
            Spacing::new([2.0, 1.0, 1.0]),
            file_axes_direction(),
            &MoiraiBackend,
        )
        .expect("valid image");
        let grid = grid_matching_image([4, 1, 2], &image).expect("matching grid");
        let parcellation = parcellation_from_flat(labels(), grid, None).expect("parcellation");

        let voxel =
            image.continuous_index_to_physical_point(&ritk_spatial::ContinuousIndex::new([
                3.0, 0.0, 0.0,
            ]));
        assert_eq!(voxel, Point::new([30.0, 20.0, 16.0]));
        assert_eq!(parcellation.label_at(&voxel), Some(7));
        assert_eq!(
            parcellation.label_at(&Point::new([31.0, 20.0, 10.0])),
            Some(0)
        );
    }

    #[test]
    fn from_image_refuses_a_label_array_of_another_shape() {
        let image: ScalarImage = NativeImage::from_flat_on(
            vec![0.0; 8],
            [4, 1, 2],
            Point::origin(),
            Spacing::uniform(1.0),
            file_axes_direction(),
            &MoiraiBackend,
        )
        .expect("valid image");
        assert!(grid_matching_image([2, 1, 4], &image).is_err());
    }
}
