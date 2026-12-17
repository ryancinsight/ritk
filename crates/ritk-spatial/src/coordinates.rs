//! Continuous indices whose axis order is part of the type.
//!
//! A physical [`Point`] is an axis-major position: component `d` is spatial
//! axis `d`, the same order as an image origin. A continuous index is not a
//! point. Tensor order matches the image shape, the spacing, and the columns
//! of the direction matrix (`[z, y, x]` for a 3-D volume). Innermost-first
//! order matches the batch transforms and the interpolators (`[x, y, z]`).
//!
//! The two orders are distinct types. Converting one to the other reverses
//! the components, so a tensor-order index cannot be passed where an
//! interpolator expects innermost-first columns.

use std::marker::PhantomData;
use std::ops::{Index, IndexMut};

use aequitas::systems::si::quantities::{Angle, Length};
use aequitas::systems::si::units::{Meter, Radian};

/// A length whose numeric value is already in metres.
///
/// Beam-geometry files and the historical constructors stored metres. This is
/// the one conversion from that number; `Length::from_unit::<Millimeter>` is
/// the conversion from a millimetre.
#[must_use]
pub fn length_metres(metres: f64) -> Length {
    Length::from_unit::<Meter>(metres)
}

/// An angle whose numeric value is already in radians.
#[must_use]
pub fn angle_radians(radians: f64) -> Angle {
    Angle::from_unit::<Radian>(radians)
}

/// Component `d` is shape axis `d` (slowest axis first).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TensorOrder;

/// Component `0` is the fastest-varying axis.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct InnermostFirst;

/// A continuous image index in order `Order`.
///
/// Tensor order and innermost-first order are not interchangeable:
///
/// ```compile_fail,E0308
/// use ritk_spatial::{ContinuousIndex, InnermostFirst, TensorOrder};
/// fn takes(index: ContinuousIndex<3, InnermostFirst>) -> [f64; 3] {
///     index.to_array()
/// }
/// takes(ContinuousIndex::<3, TensorOrder>::new([0.0, 1.0, 2.0]));
/// ```
///
/// A physical point is not an index either:
///
/// ```compile_fail,E0308
/// use ritk_spatial::{ContinuousIndex, Point, TensorOrder};
/// fn takes(index: ContinuousIndex<3, TensorOrder>) -> [f64; 3] {
///     index.to_array()
/// }
/// takes(Point::new([0.0, 1.0, 2.0]));
/// ```
///
/// The coordinates are dimensionless voxel coordinates, not lengths. Storage
/// is the raw `f64` the index/world arithmetic already uses.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContinuousIndex<const D: usize, Order> {
    coords: [f64; D],
    _order: PhantomData<Order>,
}

impl<const D: usize, Order> ContinuousIndex<D, Order> {
    /// Index coordinates already arranged in `Order`.
    #[must_use]
    pub const fn new(coords: [f64; D]) -> Self {
        Self {
            coords,
            _order: PhantomData,
        }
    }

    /// The coordinates in this order.
    #[must_use]
    pub const fn to_array(self) -> [f64; D] {
        self.coords
    }

    /// Borrow the coordinates in this order.
    #[must_use]
    pub const fn as_slice(&self) -> &[f64] {
        self.coords.as_slice()
    }
}

impl<const D: usize> ContinuousIndex<D, TensorOrder> {
    /// Reverse into the interpolator's innermost-first column order.
    #[must_use]
    pub fn to_innermost_first(self) -> ContinuousIndex<D, InnermostFirst> {
        reverse(self.coords)
    }

    /// Rebuild from innermost-first coordinates.
    #[must_use]
    pub fn from_innermost_first(index: ContinuousIndex<D, InnermostFirst>) -> Self {
        reverse(index.coords)
    }
}

impl<const D: usize> ContinuousIndex<D, InnermostFirst> {
    /// Reverse into tensor-axis order.
    #[must_use]
    pub fn to_tensor_order(self) -> ContinuousIndex<D, TensorOrder> {
        reverse(self.coords)
    }

    /// Rebuild from tensor-order coordinates.
    #[must_use]
    pub fn from_tensor_order(index: ContinuousIndex<D, TensorOrder>) -> Self {
        reverse(index.coords)
    }
}

impl<const D: usize, Order> Index<usize> for ContinuousIndex<D, Order> {
    type Output = f64;

    fn index(&self, index: usize) -> &Self::Output {
        &self.coords[index]
    }
}

impl<const D: usize, Order> IndexMut<usize> for ContinuousIndex<D, Order> {
    fn index_mut(&mut self, index: usize) -> &mut Self::Output {
        &mut self.coords[index]
    }
}

impl<const D: usize, Order> Default for ContinuousIndex<D, Order> {
    fn default() -> Self {
        Self::new([0.0; D])
    }
}

fn reverse<const D: usize, To>(coords: [f64; D]) -> ContinuousIndex<D, To> {
    let mut reversed = [0.0; D];
    let mut axis = 0;
    while axis < D {
        reversed[axis] = coords[D - 1 - axis];
        axis += 1;
    }
    ContinuousIndex {
        coords: reversed,
        _order: PhantomData,
    }
}

#[cfg(test)]
mod tests {
    use super::{ContinuousIndex, InnermostFirst, TensorOrder};

    #[test]
    fn reversing_an_index_swaps_the_outer_and_inner_axes() {
        let tensor = ContinuousIndex::<3, TensorOrder>::new([2.0, 5.0, 7.0]);
        let innermost = tensor.to_innermost_first();
        assert_eq!(innermost.to_array(), [7.0, 5.0, 2.0]);
        assert_eq!(innermost.to_tensor_order().to_array(), [2.0, 5.0, 7.0]);
    }

    #[test]
    fn innermost_first_round_trips_through_tensor_order() {
        let innermost = ContinuousIndex::<3, InnermostFirst>::new([1.0, 4.0, 9.0]);
        assert_eq!(
            ContinuousIndex::<3, InnermostFirst>::from_tensor_order(innermost.to_tensor_order())
                .to_array(),
            [1.0, 4.0, 9.0]
        );
    }
}
