//! One label object: a label value and the run-length encoded voxels it owns.
//!
//! Follows `itk::LabelObject` and `itk::LabelObjectLine`
//! (`Modules/Filtering/LabelMap/include/itkLabelObject.h`,
//! `itkLabelObjectLine.h`): an object stores lines, each a start index and a
//! length along the fastest-varying axis. ITK's fastest axis is index 0 (x);
//! ritk indices are in tensor order, so a line runs along tensor axis `D - 1`.

/// A run of voxels along the fastest-varying tensor axis (`D - 1`).
///
/// `index` is the first voxel in tensor order; the run covers `length`
/// consecutive voxels with the same leading `D - 1` coordinates
/// (`itk::LabelObjectLine`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct LabelLine<const D: usize> {
    index: [usize; D],
    length: usize,
}

impl<const D: usize> LabelLine<D> {
    /// A line of `length` voxels starting at `index` (tensor order).
    #[must_use]
    pub const fn new(index: [usize; D], length: usize) -> Self {
        Self { index, length }
    }

    /// First voxel of the line, in tensor order.
    #[must_use]
    pub const fn index(&self) -> [usize; D] {
        self.index
    }

    /// Number of voxels in the line.
    #[must_use]
    pub const fn length(&self) -> usize {
        self.length
    }

    /// Whether `index` lies on this line.
    #[must_use]
    pub fn contains(&self, index: [usize; D]) -> bool {
        let Some((&last, leading)) = index.split_last() else {
            return false;
        };
        let start = self.index[D - 1];
        leading == &self.index[..D - 1] && last >= start && last - start < self.length
    }
}

/// A label value and the voxels it owns, stored as [`LabelLine`]s
/// (`itk::LabelObject`).
///
/// Lines built by [`LabelMap::from_label_image`](crate::LabelMap::from_label_image)
/// are maximal runs in scan order. Lines added by hand may be unordered,
/// adjacent or overlapping until [`Self::optimize`] sorts and merges them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LabelObject<const D: usize> {
    label: u32,
    lines: Vec<LabelLine<D>>,
}

impl<const D: usize> LabelObject<D> {
    /// An object with no voxels.
    #[must_use]
    pub const fn new(label: u32) -> Self {
        Self {
            label,
            lines: Vec::new(),
        }
    }

    /// An object owning `lines`, as given; empty lines are dropped.
    #[must_use]
    pub fn with_lines(label: u32, mut lines: Vec<LabelLine<D>>) -> Self {
        lines.retain(|line| line.length > 0);
        Self { label, lines }
    }

    /// The object's label value.
    #[must_use]
    pub const fn label(&self) -> u32 {
        self.label
    }

    /// Change the label value (`itk::LabelObject::SetLabel`). A [`LabelMap`]
    /// keys objects by label, so relabel through its methods rather than on a
    /// borrowed object.
    ///
    /// [`LabelMap`]: crate::LabelMap
    pub(crate) fn set_label(&mut self, label: u32) {
        self.label = label;
    }

    /// The object's lines.
    #[must_use]
    pub fn lines(&self) -> &[LabelLine<D>] {
        &self.lines
    }

    /// Append a line; an empty line is ignored (`itk::LabelObject::AddLine`).
    pub fn add_line(&mut self, line: LabelLine<D>) {
        if line.length > 0 {
            self.lines.push(line);
        }
    }

    /// Number of lines (`GetNumberOfLines`).
    #[must_use]
    pub fn number_of_lines(&self) -> usize {
        self.lines.len()
    }

    /// Number of voxels, summed over the lines (`Size`, ITK's
    /// `NumberOfPixels` before [`Self::optimize`] removes overlaps).
    #[must_use]
    pub fn number_of_pixels(&self) -> usize {
        self.lines.iter().map(|line| line.length).sum()
    }

    /// Whether the object holds no voxels (`Empty`).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.lines.is_empty()
    }

    /// Whether `index` belongs to the object (`HasIndex`).
    #[must_use]
    pub fn contains(&self, index: [usize; D]) -> bool {
        self.lines.iter().any(|line| line.contains(index))
    }

    /// Inclusive `(min, max)` corners of the voxels in tensor order, the
    /// convention of [`LabelStatistics::bounding_box`](crate::LabelStatistics);
    /// `None` for an empty object.
    #[must_use]
    pub fn bounding_box(&self) -> Option<([usize; D], [usize; D])> {
        let first = self.lines.first()?;
        let mut min = first.index;
        let mut max = first.index;
        for line in &self.lines {
            for axis in 0..D {
                let start = line.index[axis];
                let end = if axis + 1 == D {
                    start + line.length - 1
                } else {
                    start
                };
                min[axis] = min[axis].min(start);
                max[axis] = max[axis].max(end);
            }
        }
        Some((min, max))
    }

    /// Sort the lines in scan order and merge adjacent or overlapping runs
    /// (`itk::LabelObject::Optimize`).
    pub fn optimize(&mut self) {
        self.lines.sort_unstable_by_key(|line| line.index);
        let mut merged: Vec<LabelLine<D>> = Vec::with_capacity(self.lines.len());
        for line in self.lines.drain(..) {
            match merged.last_mut() {
                Some(last)
                    if last.index[..D - 1] == line.index[..D - 1]
                        && line.index[D - 1] <= last.index[D - 1] + last.length =>
                {
                    let end =
                        (line.index[D - 1] + line.length).max(last.index[D - 1] + last.length);
                    last.length = end - last.index[D - 1];
                }
                _ => merged.push(line),
            }
        }
        self.lines = merged;
    }

    /// Take the lines of `other` into this object (used by aggregation).
    pub(crate) fn absorb(&mut self, other: Self) {
        self.lines.extend(other.lines);
    }
}

#[cfg(test)]
#[path = "tests_object.rs"]
mod tests;
