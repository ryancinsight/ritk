//! Draft single-subject interchange. All mutations validate before insertion.
//! Native path APIs validate and seal private output before publication.
//! Raw sink and reader APIs remain available without filesystem support.
#![forbid(unsafe_code)]
#![deny(missing_docs)]
use anyhow::{ensure, Result};
use ritk_spatial::{CartesianGridGeometry, CoordinateMap, Direction, Point, Spacing};
use ritk_transform::LiveComposite;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
mod codec;
mod precision;
#[cfg(any(unix, windows))]
mod publication;
#[cfg(any(unix, windows))]
pub use publication::{Amendment, Published};

/// Physical Cartesian sampling grid. Tensor axes index columns of direction.
/// The timepoint and physical frame are separate identifiers.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Grid<const D: usize> {
    /// Timepoint identifier within the subject.
    pub timepoint: String,
    /// Physical frame identifier shared by grids in the same space.
    pub frame: String,
    /// Positive extents in tensor order, with x fastest for an axis-aligned grid.
    pub dims: Vec<usize>,
    /// Physical LPS position of the zero index, in millimetres.
    #[serde(deserialize_with = "crate::precision::vector")]
    pub origin: Vec<f64>,
    /// Positive sampling intervals in tensor order, in millimetres.
    #[serde(deserialize_with = "crate::precision::vector")]
    pub spacing: Vec<f64>,
    /// Unit directions of the tensor axes as columns in physical space.
    #[serde(deserialize_with = "crate::precision::direction")]
    pub direction: Direction<D>,
}
fn id(s: &str) -> Result<()> {
    ensure!(
        (1..=128).contains(&s.len())
            && s.bytes()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'_' | b'-')),
        "invalid object id {s:?}"
    );
    Ok(())
}
fn count(dims: &[usize]) -> Result<usize> {
    ensure!(dims.iter().all(|&v| v > 0), "empty axis");
    dims.iter()
        .try_fold(1usize, |a, &b| a.checked_mul(b))
        .ok_or_else(|| anyhow::anyhow!("extent overflow"))
}
/// A physical mapping. Grid IDs resolve both frames and timepoints.
pub struct Mapping<const D: usize> {
    /// Source grid identifier.
    pub from: String,
    /// Destination grid identifier.
    pub to: String,
    /// Prepared physical mapping from source to destination.
    pub map: LiveComposite<D>,
}
/// Immutable references to images, points, agents and directed transforms
/// are available through accessors. Insertions never overwrite existing IDs.
pub struct Subject<const D: usize> {
    identity: String,
    agents: BTreeMap<String, String>,
    grids: BTreeMap<String, Grid<D>>,
    images: BTreeMap<String, (String, Vec<f32>)>,
    points: BTreeMap<String, (String, String, Vec<f64>)>,
    transforms: BTreeMap<String, Mapping<D>>,
}
fn fresh<T>(objects: &BTreeMap<String, T>, key: &str) -> Result<()> {
    id(key)?;
    ensure!(!objects.contains_key(key), "duplicate id {key}");
    Ok(())
}
impl<const D: usize> Subject<D> {
    /// Create an empty 2D or 3D subject with a nonblank identity.
    pub fn new(identity: &str) -> Result<Self> {
        ensure!(
            matches!(D, 2 | 3) && !identity.trim().is_empty(),
            "invalid subject or rank"
        );
        Ok(Self {
            identity: identity.into(),
            agents: BTreeMap::new(),
            grids: BTreeMap::new(),
            images: BTreeMap::new(),
            points: BTreeMap::new(),
            transforms: BTreeMap::new(),
        })
    }
    /// Return the subject identity stored in the manifest.
    pub fn identity(&self) -> &str {
        &self.identity
    }
    /// Look up the display name of a provenance agent.
    pub fn agent(&self, key: &str) -> Option<&str> {
        self.agents.get(key).map(String::as_str)
    }
    /// Borrow a grid by identifier or return an error for an unknown grid.
    pub fn grid(&self, key: &str) -> Result<&Grid<D>> {
        self.grids
            .get(key)
            .ok_or_else(|| anyhow::anyhow!("undeclared grid {key}"))
    }
    /// Borrow the grid identifier and scalar samples in tensor order.
    pub fn image(&self, key: &str) -> Option<(&str, &[f32])> {
        self.images
            .get(key)
            .map(|(g, v)| (g.as_str(), v.as_slice()))
    }
    /// Borrow the grid identifier, agent identifier and flattened physical points.
    pub fn points(&self, key: &str) -> Option<(&str, &str, &[f64])> {
        self.points
            .get(key)
            .map(|(g, a, v)| (g.as_str(), a.as_str(), v.as_slice()))
    }
    /// Borrow a directed mapping by identifier.
    pub fn mapping(&self, key: &str) -> Option<&Mapping<D>> {
        self.transforms.get(key)
    }
    /// Declare a new agent with a nonblank display name.
    pub fn add_agent(&mut self, key: &str, name: &str) -> Result<()> {
        fresh(&self.agents, key)?;
        ensure!(!name.trim().is_empty(), "missing agent name");
        self.agents.insert(key.into(), name.into());
        Ok(())
    }
    /// Validate geometry and identifiers before registering a new grid.
    pub fn add_grid(&mut self, key: &str, g: Grid<D>) -> Result<()> {
        fresh(&self.grids, key)?;
        id(&g.frame)?;
        id(&g.timepoint)?;
        ensure!(
            g.dims.len() == D && g.origin.iter().all(|x| x.is_finite()),
            "invalid grid {key}"
        );
        count(&g.dims)?;
        CartesianGridGeometry::new(
            &Point::new(g.origin.as_slice().try_into()?),
            &Spacing::try_new(g.spacing.as_slice().try_into()?)?,
            &g.direction,
            &CoordinateMap::Cartesian,
        )?;
        self.grids.insert(key.into(), g);
        Ok(())
    }
    /// Attach one scalar per sample to an existing grid under a new image ID.
    pub fn add_image(&mut self, key: &str, grid: &str, values: Vec<f32>) -> Result<()> {
        fresh(&self.images, key)?;
        ensure!(
            count(&self.grid(grid)?.dims)? == values.len(),
            "image shape {key}"
        );
        self.images.insert(key.into(), (grid.into(), values));
        Ok(())
    }
    /// Flattened physical coordinate rows, each of width D.
    pub fn add_points(
        &mut self,
        key: &str,
        grid: &str,
        agent: &str,
        values: Vec<f64>,
    ) -> Result<()> {
        fresh(&self.points, key)?;
        self.grid(grid)?;
        ensure!(self.agents.contains_key(agent), "unknown agent {agent}");
        ensure!(
            !values.is_empty()
                && values.len().is_multiple_of(D)
                && values.iter().all(|x| x.is_finite()),
            "invalid points {key}"
        );
        self.points
            .insert(key.into(), (grid.into(), agent.into(), values));
        Ok(())
    }
    /// Insert a nonempty chain between existing grids in distinct physical frames.
    pub fn add_mapping(
        &mut self,
        key: &str,
        from: &str,
        to: &str,
        map: LiveComposite<D>,
    ) -> Result<()> {
        fresh(&self.transforms, key)?;
        ensure!(
            self.grid(from)?.frame != self.grid(to)?.frame,
            "same frame {key}"
        );
        ensure!(!map.records().is_empty(), "empty mapping {key}");
        self.transforms.insert(
            key.into(),
            Mapping {
                from: from.into(),
                to: to.into(),
                map,
            },
        );
        Ok(())
    }
}
