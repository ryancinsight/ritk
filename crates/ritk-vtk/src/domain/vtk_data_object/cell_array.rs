//! Flat cell storage: offsets plus connectivity.
//!
//! # Layout
//!
//! A [`CellArray`] holds `n` cells of any size in two contiguous buffers,
//! the same layout as VTK 9's `vtkCellArray` and the `OFFSETS` +
//! `CONNECTIVITY` sections of VTK 5.1 legacy and XML files:
//!
//! - `connectivity`: every point index, cell after cell;
//! - `offsets`: `n + 1` non-decreasing positions into `connectivity`, with
//!   `offsets[0] == 0` and `offsets[n] == connectivity.len()`.
//!
//! Cell `i` is `connectivity[offsets[i]..offsets[i + 1]]`. Mixed cell sizes
//! are carried by the offsets; an empty cell is two equal offsets.
//!
//! # Invariants
//!
//! - `offsets` is never empty and starts at 0.
//! - `offsets` is non-decreasing.
//! - The last offset equals `connectivity.len()`.
//!
//! Every constructor and mutator preserves these, so [`CellArray::cell`]
//! never needs to check them.

use std::iter::FusedIterator;
use std::ops::Index;

/// Why a pair of offsets and connectivity buffers is not a valid
/// [`CellArray`].
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum CellArrayError {
    /// `offsets` was empty; even zero cells need the leading 0.
    #[error("offsets must hold at least the leading 0")]
    EmptyOffsets,
    /// `offsets[0]` was not 0.
    #[error("first offset is {0}, expected 0")]
    NonZeroStart(usize),
    /// `offsets[index] < offsets[index - 1]`.
    #[error("offset {value} at position {index} is less than previous offset {previous}")]
    Decreasing {
        index: usize,
        previous: usize,
        value: usize,
    },
    /// The last offset does not consume the whole connectivity buffer.
    #[error("final offset {last} does not match connectivity length {connectivity_len}")]
    FinalOffsetMismatch {
        last: usize,
        connectivity_len: usize,
    },
}

/// Cells of varying size stored as flat offsets plus connectivity.
///
/// Cell `i` is `connectivity[offsets[i]..offsets[i + 1]]`, VTK 9's
/// `vtkCellArray` layout. `offsets` holds `len() + 1` entries, starts at 0,
/// never decreases and ends at `connectivity.len()`; every constructor and
/// mutator keeps that true.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct CellArray {
    offsets: Vec<usize>,
    connectivity: Vec<u32>,
}

impl Default for CellArray {
    fn default() -> Self {
        Self::new()
    }
}

impl CellArray {
    /// An array with no cells.
    pub fn new() -> Self {
        Self {
            offsets: vec![0],
            connectivity: Vec::new(),
        }
    }

    /// An empty array with room for `n_cells` cells holding
    /// `n_connectivity` point indices in total.
    pub fn with_capacity(n_cells: usize, n_connectivity: usize) -> Self {
        let mut offsets = Vec::with_capacity(n_cells.saturating_add(1));
        offsets.push(0);
        Self {
            offsets,
            connectivity: Vec::with_capacity(n_connectivity),
        }
    }

    /// Build from VTK-style buffers, validating the invariants.
    ///
    /// `offsets` holds `n_cells + 1` entries; cell `i` is
    /// `connectivity[offsets[i]..offsets[i + 1]]`.
    pub fn from_offsets_connectivity(
        offsets: Vec<usize>,
        connectivity: Vec<u32>,
    ) -> Result<Self, CellArrayError> {
        let first = *offsets.first().ok_or(CellArrayError::EmptyOffsets)?;
        if first != 0 {
            return Err(CellArrayError::NonZeroStart(first));
        }
        for (i, w) in offsets.windows(2).enumerate() {
            if w[1] < w[0] {
                return Err(CellArrayError::Decreasing {
                    index: i + 1,
                    previous: w[0],
                    value: w[1],
                });
            }
        }
        let last = offsets[offsets.len() - 1];
        if last != connectivity.len() {
            return Err(CellArrayError::FinalOffsetMismatch {
                last,
                connectivity_len: connectivity.len(),
            });
        }
        Ok(Self {
            offsets,
            connectivity,
        })
    }

    /// Build `n` cells of exactly `size` point indices each from a flat
    /// connectivity buffer, as STL triangles or uniform faces are stored.
    ///
    /// # Panics
    /// Panics if `size == 0` or `connectivity.len()` is not a multiple of
    /// `size`.
    pub fn from_uniform(size: usize, connectivity: Vec<u32>) -> Self {
        assert!(size > 0, "uniform cell size must be positive");
        assert!(
            connectivity.len().is_multiple_of(size),
            "connectivity length {} is not a multiple of cell size {size}",
            connectivity.len()
        );
        let n = connectivity.len() / size;
        Self {
            offsets: (0..=n).map(|i| i * size).collect(),
            connectivity,
        }
    }

    /// Number of cells.
    pub fn len(&self) -> usize {
        self.offsets.len() - 1
    }

    /// `true` when there are no cells.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Point indices of cell `i`.
    ///
    /// # Panics
    /// Panics if `i >= self.len()`.
    pub fn cell(&self, i: usize) -> &[u32] {
        &self.connectivity[self.offsets[i]..self.offsets[i + 1]]
    }

    /// Point indices of cell `i`, or `None` when `i` is out of range.
    pub fn get(&self, i: usize) -> Option<&[u32]> {
        (i < self.len()).then(|| self.cell(i))
    }

    /// The first cell, if any.
    pub fn first(&self) -> Option<&[u32]> {
        self.get(0)
    }

    /// The last cell, if any.
    pub fn last(&self) -> Option<&[u32]> {
        self.len().checked_sub(1).map(|i| self.cell(i))
    }

    /// Iterate over the cells in order.
    pub fn iter(&self) -> Cells<'_> {
        Cells {
            offsets: &self.offsets,
            connectivity: &self.connectivity,
        }
    }

    /// Reserve room for `additional_cells` more cells holding
    /// `additional_connectivity` more point indices in total.
    pub fn reserve(&mut self, additional_cells: usize, additional_connectivity: usize) {
        self.offsets.reserve(additional_cells);
        self.connectivity.reserve(additional_connectivity);
    }

    /// Append one cell.
    pub fn push<C: AsRef<[u32]>>(&mut self, cell: C) {
        self.connectivity.extend_from_slice(cell.as_ref());
        self.offsets.push(self.connectivity.len());
    }

    /// Append one cell from an iterator of point indices.
    pub fn push_iter<I: IntoIterator<Item = u32>>(&mut self, cell: I) {
        self.connectivity.extend(cell);
        self.offsets.push(self.connectivity.len());
    }

    /// Remove every cell, keeping the allocations.
    pub fn clear(&mut self) {
        self.offsets.truncate(1);
        self.connectivity.clear();
    }

    /// The `len() + 1` offsets into [`connectivity`](Self::connectivity).
    pub fn offsets(&self) -> &[usize] {
        &self.offsets
    }

    /// Every point index, cell after cell.
    pub fn connectivity(&self) -> &[u32] {
        &self.connectivity
    }

    /// Size of each cell, in order.
    pub fn cell_sizes(&self) -> impl ExactSizeIterator<Item = usize> + '_ {
        self.offsets.windows(2).map(|w| w[1] - w[0])
    }

    /// Give up the buffers as `(offsets, connectivity)`.
    pub fn into_parts(self) -> (Vec<usize>, Vec<u32>) {
        (self.offsets, self.connectivity)
    }
}

impl Index<usize> for CellArray {
    type Output = [u32];

    fn index(&self, i: usize) -> &[u32] {
        self.cell(i)
    }
}

impl<'a> IntoIterator for &'a CellArray {
    type Item = &'a [u32];
    type IntoIter = Cells<'a>;

    fn into_iter(self) -> Cells<'a> {
        self.iter()
    }
}

impl<C: AsRef<[u32]>> Extend<C> for CellArray {
    fn extend<I: IntoIterator<Item = C>>(&mut self, iter: I) {
        let iter = iter.into_iter();
        self.offsets.reserve(iter.size_hint().0);
        for cell in iter {
            self.push(cell);
        }
    }
}

impl<C: AsRef<[u32]>> FromIterator<C> for CellArray {
    fn from_iter<I: IntoIterator<Item = C>>(iter: I) -> Self {
        let mut cells = Self::new();
        cells.extend(iter);
        cells
    }
}

impl<C: AsRef<[u32]>> From<Vec<C>> for CellArray {
    fn from(cells: Vec<C>) -> Self {
        cells.into_iter().collect()
    }
}

impl<C: AsRef<[u32]>, const N: usize> From<[C; N]> for CellArray {
    fn from(cells: [C; N]) -> Self {
        cells.into_iter().collect()
    }
}

impl<C: AsRef<[u32]>> PartialEq<Vec<C>> for CellArray {
    fn eq(&self, other: &Vec<C>) -> bool {
        self.len() == other.len() && self.iter().zip(other).all(|(a, b)| a == b.as_ref())
    }
}

/// Iterator over the cells of a [`CellArray`], yielding each as a slice.
#[derive(Debug, Clone)]
pub struct Cells<'a> {
    /// The offsets still to visit: `remaining + 1` entries, front cell's
    /// start first, back cell's end last.
    offsets: &'a [usize],
    connectivity: &'a [u32],
}

impl<'a> Iterator for Cells<'a> {
    type Item = &'a [u32];

    #[inline]
    fn next(&mut self) -> Option<&'a [u32]> {
        let [start, end, ..] = *self.offsets else {
            return None;
        };
        self.offsets = &self.offsets[1..];
        Some(&self.connectivity[start..end])
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let n = self.offsets.len().saturating_sub(1);
        (n, Some(n))
    }

    fn nth(&mut self, n: usize) -> Option<&'a [u32]> {
        let skip = n.min(self.offsets.len().saturating_sub(1));
        self.offsets = &self.offsets[skip..];
        self.next()
    }
}

impl DoubleEndedIterator for Cells<'_> {
    #[inline]
    fn next_back(&mut self) -> Option<Self::Item> {
        let [.., start, end] = *self.offsets else {
            return None;
        };
        self.offsets = &self.offsets[..self.offsets.len() - 1];
        Some(&self.connectivity[start..end])
    }
}

impl ExactSizeIterator for Cells<'_> {}

impl FusedIterator for Cells<'_> {}

#[cfg(test)]
#[path = "tests_cell_array.rs"]
mod tests;
