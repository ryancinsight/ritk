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
mod document;
use document::issue;
pub use document::{Curation, Diagnostic, Target, CODES};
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
    timepoints: BTreeMap<String, Option<String>>,
    history: Vec<Curation>,
    meta_bytes: usize,
    agents: BTreeMap<String, String>,
    grids: BTreeMap<String, Grid<D>>,
    images: BTreeMap<String, (String, Vec<f32>)>,
    points: BTreeMap<String, (String, String, Vec<f64>)>,
    transforms: BTreeMap<String, Mapping<D>>,
}
fn fresh<T>(objects: &BTreeMap<String, T>, namespace: &str, key: &str) -> Result<()> {
    id(key).map_err(|_| issue("SUB002", format!("/{namespace}")))?;
    if objects.contains_key(key) {
        return Err(issue("SUB003", format!("/{namespace}/{key}")));
    }
    Ok(())
}
impl<const D: usize> Subject<D> {
    /// Create an empty 2D or 3D subject with a nonblank identity.
    pub fn new(identity: &str) -> Result<Self> {
        if !matches!(D, 2 | 3) || identity.trim().is_empty() {
            return Err(issue("SUB001", "/meta#/identity"));
        }
        let mut s = Self {
            timepoints: BTreeMap::new(),
            history: Vec::new(),
            meta_bytes: 0,
            identity: identity.into(),
            agents: BTreeMap::new(),
            grids: BTreeMap::new(),
            images: BTreeMap::new(),
            points: BTreeMap::new(),
            transforms: BTreeMap::new(),
        };
        s.init_budget()?;
        Ok(s)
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
            .ok_or_else(|| issue("SUB004", format!("/grids/{key}")))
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
        fresh(&self.agents, "agents", key)?;
        if name.trim().is_empty() {
            return Err(issue("SUB007", format!("/agents/{key}")));
        }
        self.reserve_meta(&(key, name), !self.agents.is_empty())?;
        self.agents.insert(key.into(), name.into());
        Ok(())
    }
    /// Validate geometry and identifiers before registering a new grid.
    pub fn add_grid(&mut self, key: &str, g: Grid<D>) -> Result<()> {
        fresh(&self.grids, "grids", key)?;
        let bad = || issue("SUB005", format!("/grids/{key}"));
        id(&g.frame)
            .and_then(|()| id(&g.timepoint))
            .map_err(|_| bad())?;
        if g.dims.len() != D || !g.origin.iter().all(|x| x.is_finite()) {
            return Err(bad());
        }
        count(&g.dims).map_err(|_| bad())?;
        CartesianGridGeometry::new(
            &Point::new(g.origin.as_slice().try_into().map_err(|_| bad())?),
            &Spacing::try_new(g.spacing.as_slice().try_into().map_err(|_| bad())?)
                .map_err(|_| bad())?,
            &g.direction,
            &CoordinateMap::Cartesian,
        )
        .map_err(|_| bad())?;
        let mut budget = self.meta_bytes;
        codec::charge(&mut budget, &(key, &g), !self.grids.is_empty())?;
        if !self.timepoints.contains_key(&g.timepoint) {
            codec::charge(
                &mut budget,
                &(&g.timepoint, None::<&str>),
                !self.timepoints.is_empty(),
            )?;
            self.timepoints.insert(g.timepoint.clone(), None);
        }
        self.meta_bytes = budget;
        self.grids.insert(key.into(), g);
        Ok(())
    }
    /// Attach one scalar per sample to an existing grid under a new image ID.
    pub fn add_image(&mut self, key: &str, grid: &str, values: Vec<f32>) -> Result<()> {
        fresh(&self.images, "images", key)?;
        if count(&self.grid(grid)?.dims)? != values.len() {
            return Err(issue("SUB006", format!("/images/{key}")));
        }
        self.reserve_meta(&(key, grid), !self.images.is_empty())?;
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
        fresh(&self.points, "points", key)?;
        self.grid(grid)?;
        if !self.agents.contains_key(agent) {
            return Err(issue("SUB007", format!("/agents/{agent}")));
        }
        if values.is_empty()
            || !values.len().is_multiple_of(D)
            || !values.iter().all(|x| x.is_finite())
        {
            return Err(issue("SUB008", format!("/points/{key}")));
        }
        self.reserve_meta(
            &(key, grid, agent, values.len() / D),
            !self.points.is_empty(),
        )?;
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
        fresh(&self.transforms, "transforms", key)?;
        if self.grid(from)?.frame == self.grid(to)?.frame {
            return Err(issue("SUB009", format!("/transforms/{key}")));
        }
        if map.records().is_empty() {
            return Err(issue("SUB010", format!("/transforms/{key}")));
        }
        let edge = Mapping {
            from: from.into(),
            to: to.into(),
            map,
        };
        self.reserve_mapping(key, &edge)?;
        self.transforms.insert(key.into(), edge);
        Ok(())
    }
}
