//! Exact corner pruning for a coordinate-wise monotone forward map.
//!
//! Admission belongs to the caller: at most one affine step may mix axes,
//! and all other steps must be structurally axis-separable. A single mixing
//! step has just one monotone summand per source coordinate in each output.
//! Finite forward corner extrema then bound the rounded intermediate values
//! as well as the final coordinates. Never use this for arbitrary chains.

use anyhow::Result;

type Index = [usize; 3];

#[derive(Clone, Copy)]
struct Roi {
    min: [f64; 3],
    max: [f64; 3],
}

#[derive(Clone, Copy)]
struct Block {
    start: Index,
    end: Index,
}

enum Relation {
    Outside,
    Inside,
    Partial,
}

impl Block {
    fn relation(self, roi: Roi, map: &impl Fn(Index) -> Result<[f64; 3]>) -> Result<Relation> {
        let mut low = [f64::INFINITY; 3];
        let mut high = [f64::NEG_INFINITY; 3];
        for mask in 0..8 {
            // Skip duplicate corners for singleton axes.
            if (0..3)
                .any(|axis| mask & (1 << axis) != 0 && self.end[axis] - self.start[axis] == 1)
            {
                continue;
            }
            let corner = std::array::from_fn(|axis| {
                if mask & (1 << axis) == 0 {
                    self.start[axis]
                } else {
                    self.end[axis] - 1
                }
            });
            let point = map(corner)?;
            anyhow::ensure!(
                point.iter().all(|value| value.is_finite()),
                "non-finite ROI corner"
            );
            for axis in 0..3 {
                low[axis] = low[axis].min(point[axis]);
                high[axis] = high[axis].max(point[axis]);
            }
        }
        if (0..3).any(|axis| high[axis] < roi.min[axis] || low[axis] >= roi.max[axis]) {
            Ok(Relation::Outside)
        } else if (0..3).all(|axis| low[axis] >= roi.min[axis] && high[axis] < roi.max[axis]) {
            Ok(Relation::Inside)
        } else {
            Ok(Relation::Partial)
        }
    }

    fn traverse(
        self,
        roi: Roi,
        relation: Relation,
        map: &impl Fn(Index) -> Result<[f64; 3]>,
        accept: &mut impl FnMut(Index),
    ) -> Result<()> {
        match relation {
            Relation::Outside => {}
            Relation::Inside => {
                for z in self.start[0]..self.end[0] {
                    for y in self.start[1]..self.end[1] {
                        for x in self.start[2]..self.end[2] {
                            accept([z, y, x]);
                        }
                    }
                }
            }
            Relation::Partial => {
                // Split the first non-singleton axis so traversal is exactly
                // the full scan's lexicographic order. Recursion is bounded
                // by the sum of the three index bit widths, without a heap.
                let axis = (0..3)
                    .find(|&axis| self.end[axis] - self.start[axis] > 1)
                    .ok_or_else(|| anyhow::anyhow!("partial singleton ROI block"))?;
                let middle = self.start[axis] + (self.end[axis] - self.start[axis]) / 2;
                let mut left = self;
                left.end[axis] = middle;
                let mut right = self;
                right.start[axis] = middle;
                left.traverse(roi, left.relation(roi, map)?, map, accept)?;
                right.traverse(roi, right.relation(roi, map)?, map, accept)?;
            }
        }
        Ok(())
    }
}

/// Returns false before visiting any samples if the root cannot be bounded.
/// The caller then retains the original full-scan error and sample semantics.
pub(super) fn visit(
    shape: Index,
    min: [f64; 3],
    max: [f64; 3],
    map: impl Fn(Index) -> Result<[f64; 3]>,
    mut accept: impl FnMut(Index),
) -> Result<bool> {
    if shape.contains(&0) {
        return Ok(false);
    }
    let root = Block {
        start: [0; 3],
        end: shape,
    };
    let roi = Roi { min, max };
    let Ok(relation) = root.relation(roi, &map) else {
        return Ok(false);
    };
    root.traverse(roi, relation, &map, &mut accept)?;
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    #[test]
    fn registered_monotone_blocks_match_ordered_oblique_membership() -> Result<()> {
        let shape = [7, 13, 19];
        let map = |[z, y, x]: Index| {
            let [z, y, x] = [z, y, x].map(|v| v as f64);
            Ok([0.25 * x - 0.5 * y, x + y * 0.125, 1e16 + z])
        };
        for (min, max) in [
            ([-2., 3., 1e16 + 2.], [1., 8., 1e16 + 4.]),
            ([-100., -100., 0.], [100., 100., 2e16]),
            ([100.; 3], [101.; 3]),
        ] {
            let mut expected = Vec::new();
            for z in 0..shape[0] {
                for y in 0..shape[1] {
                    for x in 0..shape[2] {
                        let index = [z, y, x];
                        let point = map(index)?;
                        if (0..3).all(|i| min[i] <= point[i] && point[i] < max[i]) {
                            expected.push(index);
                        }
                    }
                }
            }
            let mut actual = Vec::new();
            assert!(visit(shape, min, max, map, |v| actual.push(v))?);
            assert_eq!(actual, expected);
        }
        Ok(())
    }

    #[test]
    fn registered_monotone_blocks_prune_small_roi_and_handle_singletons() -> Result<()> {
        let calls = Cell::new(0);
        let mut actual = Vec::new();
        assert!(visit(
            [1, 128, 128],
            [12., 15., 0.],
            [13., 16., 1.],
            |[z, y, x]| {
                calls.set(calls.get() + 1);
                Ok([x as f64, y as f64, z as f64])
            },
            |v| actual.push(v),
        )?);
        assert_eq!(actual, vec![[0, 15, 12]]);
        assert!(calls.get() < 4096, "{}", calls.get());
        assert!(!visit(
            [1, 2, 3],
            [0.; 3],
            [1.; 3],
            |_| Ok([f64::NAN; 3]),
            |_| panic!("invalid root must not publish samples"),
        )?);
        Ok(())
    }
}
