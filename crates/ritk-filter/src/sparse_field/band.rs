//! ITK's layer-value propagation and status-list cascade: the list bookkeeping
//! the `ApplyUpdate` loop performs once per iteration.

use super::layers::{move_to, SparseFieldLayers};
use super::scalar::SparseScalar;
use super::topology::GridTopology;

/// Not in the band.
pub(crate) const ST_NULL: i32 = -1;
/// Marked `Changing` by the cascade (transiently outside the numbered layers).
pub(crate) const ST_CHG: i32 = -2;
/// Moved outward, waiting to be assigned a layer.
pub(crate) const ST_CUP: i32 = -3;
/// Moved inward, waiting to be assigned a layer.
pub(crate) const ST_CDN: i32 = -4;

#[derive(Clone, Copy)]
enum LevelSetSide {
    /// Negative signed-distance layers.
    Inside,
    /// Positive signed-distance layers.
    Outside,
}

/// The source, target, promotion layer and sign convention for one transition.
/// A voxel promoted to no layer leaves the band.
#[derive(Clone, Copy)]
struct LayerTransition {
    from: i32,
    to: i32,
    promote: Option<i32>,
    side: LevelSetSide,
}

/// Buffers [`propagate_all`] reuses across layers and iterations.
#[derive(Default)]
pub(crate) struct LayerScratch {
    layer: Vec<usize>,
    survivors: Vec<usize>,
}

/// One direction of the `ProcessStatusList` cascade: the voxels whose status is
/// about to change, and the neighbours that change after them.
///
/// ITK pushes to and reads from the front of its lists, so the last voxel added
/// is the first processed. Both buffers keep their capacity between iterations.
#[derive(Default)]
pub(crate) struct StatusCascade {
    current: Vec<usize>,
    next: Vec<usize>,
}

impl StatusCascade {
    /// Queue voxel `f` ahead of those already waiting.
    pub(crate) fn push(&mut self, f: usize) {
        self.current.push(f);
    }

    /// `ProcessStatusList`: move every waiting voxel to layer `to`, mark its
    /// `from`-status neighbours as `Changing`, and leave those waiting instead.
    pub(crate) fn advance(
        &mut self,
        lists: &mut SparseFieldLayers,
        status: &mut [i32],
        topo: &GridTopology,
        to: i32,
        from: i32,
    ) {
        while let Some(f) = self.current.pop() {
            move_to(lists, status, f, to);
            for &off in topo.face_offsets() {
                if let Some(g) = topo.neighbor(f, off)
                    && status[g] == from
                {
                    move_to(lists, status, g, ST_CHG);
                    self.next.push(g);
                }
            }
        }
        std::mem::swap(&mut self.current, &mut self.next);
    }

    /// `ProcessOutsideList`: move the voxels still waiting to layer `to`.
    pub(crate) fn finish(&mut self, lists: &mut SparseFieldLayers, status: &mut [i32], to: i32) {
        while let Some(f) = self.current.pop() {
            move_to(lists, status, f, to);
        }
    }
}

/// `PropagateAllLayerValues`: layer 1 and 2 against the active layer, then every
/// deeper layer against the one two levels in.
pub(crate) fn propagate_all<T: SparseScalar>(
    lists: &mut SparseFieldLayers,
    phi: &mut [T],
    status: &mut [i32],
    topo: &GridTopology,
    num: i32,
    cgv: T,
    scratch: &mut LayerScratch,
) {
    let within_band = |layer: i32| (layer < num).then_some(layer);
    propagate_layer(
        lists,
        phi,
        status,
        topo,
        cgv,
        LayerTransition {
            from: 0,
            to: 1,
            promote: within_band(3),
            side: LevelSetSide::Inside,
        },
        scratch,
    );
    propagate_layer(
        lists,
        phi,
        status,
        topo,
        cgv,
        LayerTransition {
            from: 0,
            to: 2,
            promote: within_band(4),
            side: LevelSetSide::Outside,
        },
        scratch,
    );
    for i in 1..(num - 2) {
        let to = i + 2;
        propagate_layer(
            lists,
            phi,
            status,
            topo,
            cgv,
            LayerTransition {
                from: i,
                to,
                promote: within_band(i + 4),
                side: if to % 2 == 1 {
                    LevelSetSide::Inside
                } else {
                    LevelSetSide::Outside
                },
            },
            scratch,
        );
    }
}

/// Propagate values from a source layer into its target layer, promoting voxels
/// without a source neighbour outward or removing them beyond the band.
fn propagate_layer<T: SparseScalar>(
    lists: &mut SparseFieldLayers,
    phi: &mut [T],
    status: &mut [i32],
    topo: &GridTopology,
    cgv: T,
    transition: LayerTransition,
    scratch: &mut LayerScratch,
) {
    let LayerTransition {
        from,
        to,
        promote,
        side,
    } = transition;
    let offsets = topo.face_offsets();
    let delta = match side {
        LevelSetSide::Inside => -cgv,
        LevelSetSide::Outside => cgv,
    };
    let LayerScratch { layer, survivors } = scratch;
    survivors.clear();
    layer.clear();
    layer.extend(lists.iter(to as usize));
    for &f in layer.iter() {
        if status[f] != to {
            continue;
        }
        let mut val = T::zero();
        let mut found = false;
        for &off in offsets {
            if let Some(g) = topo.neighbor(f, off)
                && status[g] == from
            {
                let vt = phi[g];
                if !found {
                    val = vt;
                } else {
                    val = match side {
                        LevelSetSide::Inside => {
                            if val > vt {
                                val
                            } else {
                                vt
                            }
                        }
                        LevelSetSide::Outside => {
                            if val < vt {
                                val
                            } else {
                                vt
                            }
                        }
                    };
                }
                found = true;
            }
        }
        if found {
            phi[f] = val + delta;
            survivors.push(f);
        } else if let Some(layer) = promote {
            move_to(lists, status, f, layer);
        } else {
            status[f] = ST_NULL;
        }
    }
    lists.replace(to as usize, survivors);
}
