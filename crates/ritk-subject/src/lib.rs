//! Draft single-subject interchange. All mutations validate before insertion.
//! The caller owns the fresh staging sink and must discard it on I/O failure.
//! No publication, amendment, attestation or standalone ITK file semantics.
#![forbid(unsafe_code)]
use anyhow::{ensure, Result};
use ritk_spatial::{CartesianGridGeometry, CoordinateMap, Direction, Point, Spacing};
use ritk_transform::LiveComposite;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
mod codec;

/// Physical Cartesian sampling grid. Tensor axes index columns of direction.
/// The timepoint and physical frame are separate identifiers.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Grid<const D: usize> {
    pub timepoint: String,
    pub frame: String,
    pub dims: Vec<usize>,
    pub origin: Vec<f64>,
    pub spacing: Vec<f64>,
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
    pub from: String,
    pub to: String,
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
    pub fn identity(&self) -> &str {
        &self.identity
    }
    pub fn agent(&self, key: &str) -> Option<&str> {
        self.agents.get(key).map(String::as_str)
    }
    pub fn grid(&self, key: &str) -> Result<&Grid<D>> {
        self.grids
            .get(key)
            .ok_or_else(|| anyhow::anyhow!("undeclared grid {key}"))
    }
    pub fn image(&self, key: &str) -> Option<(&str, &[f32])> {
        self.images
            .get(key)
            .map(|(g, v)| (g.as_str(), v.as_slice()))
    }
    pub fn points(&self, key: &str) -> Option<(&str, &str, &[f64])> {
        self.points
            .get(key)
            .map(|(g, a, v)| (g.as_str(), a.as_str(), v.as_slice()))
    }
    pub fn mapping(&self, key: &str) -> Option<&Mapping<D>> {
        self.transforms.get(key)
    }
    pub fn add_agent(&mut self, key: &str, name: &str) -> Result<()> {
        fresh(&self.agents, key)?;
        ensure!(!name.trim().is_empty(), "missing agent name");
        self.agents.insert(key.into(), name.into());
        Ok(())
    }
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
