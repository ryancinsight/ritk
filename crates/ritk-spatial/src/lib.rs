//! Spatial types: Point, Direction, Spacing, Vector, VoxelIndex, VolumeDims.
//!
//! Spatial primitives use Leto and delegate Cartesian transforms to Gaia.

pub mod coordinate_map;
pub mod coordinates;
pub mod direction;
pub mod grid_geometry;
pub mod mpr;
pub mod point;
pub mod rays;
pub mod rotation;
pub mod sfm;
pub mod spacing;
pub mod surface;
pub mod surface_patches;
pub mod symmetric_eigen;
pub mod tracks;
pub mod vector;
pub mod volume_dims;
pub mod voxel_index;

pub use coordinate_map::{
    CoordinateMap, CurvilinearArray, InvalidCoordinateMap, PhasedArray3D, SliceSeries,
    SliceTransform,
};
pub use coordinates::{
    angle_radians, length_millimetres, ContinuousIndex, InnermostFirst, TensorOrder,
};
pub use direction::Direction;
pub use grid_geometry::{CartesianGridGeometry, NonCartesianGrid};
pub use point::Point;
pub use rotation::{rotation_from_linear, RotationExtractionError};
pub use spacing::{InvalidSpacing, Spacing};
pub use symmetric_eigen::{symmetric_eigen_3x3, SymmetricEigen3};
pub use vector::Vector;
pub use volume_dims::VolumeDims;
pub use voxel_index::VoxelIndex;

// Common type aliases for 2D and 3D
pub type Point2 = Point<2>;
pub type Point3 = Point<3>;
pub type Vector2 = Vector<2>;
pub type Vector3 = Vector<3>;
pub type Spacing2 = Spacing<2>;
pub type Spacing3 = Spacing<3>;
pub type Direction2 = Direction<2>;
pub type Direction3 = Direction<3>;
