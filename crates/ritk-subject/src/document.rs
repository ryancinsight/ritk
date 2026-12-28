//! Curation and object-scoped errors for the subject document.
use super::{fresh, Subject};
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, sync::OnceLock};

/// Versioned catalog for construction and relationship validation.
pub const CODES: &str = include_str!("../data/codes.json");

/// An insertion error. Retrieve it with anyhow's downcast_ref.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Diagnostic {
    /// Stable code from the subject catalog.
    pub code: &'static str,
    /// Path of the affected object or manifest field.
    pub path: String,
    /// Explanation from the catalog.
    pub message: &'static str,
}
impl std::fmt::Display for Diagnostic {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} {} {}", self.code, self.path, self.message)
    }
}
impl std::error::Error for Diagnostic {}
pub(crate) fn issue(code: &'static str, path: impl Into<String>) -> anyhow::Error {
    #[derive(Deserialize)]
    struct Catalog<'a> {
        #[serde(borrow)]
        codes: BTreeMap<&'a str, &'a str>,
    }
    static TABLE: OnceLock<Catalog<'static>> = OnceLock::new();
    let table =
        TABLE.get_or_init(|| serde_json::from_str(CODES).expect("built-in diagnostic catalog"));
    Diagnostic {
        code,
        path: path.into(),
        message: table.codes[code],
    }
    .into()
}

/// Typed references prevent ambiguity when different namespaces share an ID.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub enum Target {
    /// The subject as a whole.
    Subject,
    /// A timepoint.
    Timepoint(String),
    /// A grid definition.
    Grid(String),
    /// A scalar image.
    Image(String),
    /// A set of annotated points.
    Points(String),
    /// A directed transform chain.
    Mapping(String),
}

/// An append-only curation statement in document order.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Curation {
    /// Declared agent responsible for the action.
    pub agent: String,
    /// Existing subject object.
    pub target: Target,
    /// Nonempty description of the action.
    pub action: String,
}

impl<const D: usize> Subject<D> {
    /// Declare a named timepoint before adding its grids. Legacy callers
    /// can still create an unnamed timepoint by adding the first grid.
    pub fn add_timepoint(&mut self, key: &str, label: &str) -> Result<()> {
        self.insert_timepoint(key, Some(label))
    }

    pub(crate) fn insert_timepoint(&mut self, key: &str, label: Option<&str>) -> Result<()> {
        fresh(&self.timepoints, "timepoints", key)?;
        if label.is_some_and(|s| s.trim().is_empty()) {
            return Err(issue("SUB011", format!("/timepoints/{key}")));
        }
        self.reserve_meta(&(key, label), !self.timepoints.is_empty())?;
        self.timepoints.insert(key.into(), label.map(str::to_owned));
        Ok(())
    }

    /// All timepoint IDs and optional labels, ordered by ID.
    pub fn timepoints(&self) -> impl Iterator<Item = (&str, Option<&str>)> {
        self.timepoints
            .iter()
            .map(|(k, t)| (k.as_str(), t.as_deref()))
    }

    /// Grid IDs and geometries, ordered by ID.
    pub fn grids(&self) -> impl Iterator<Item = (&str, &crate::Grid<D>)> {
        self.grids.iter().map(|(key, g)| (key.as_str(), g))
    }

    /// Image identifiers in this document.
    pub fn image_ids(&self) -> impl Iterator<Item = &str> {
        self.images.keys().map(String::as_str)
    }
    /// Point annotation identifiers in this document.
    pub fn point_ids(&self) -> impl Iterator<Item = &str> {
        self.points.keys().map(String::as_str)
    }
    /// Directed mapping identifiers in this document.
    pub fn mapping_ids(&self) -> impl Iterator<Item = &str> {
        self.transforms.keys().map(String::as_str)
    }
    /// Agent identifiers in this document.
    pub fn agent_ids(&self) -> impl Iterator<Item = &str> {
        self.agents.keys().map(String::as_str)
    }

    /// Return all curation statements in insertion order.
    pub fn history(&self) -> &[Curation] {
        &self.history
    }

    /// Validate the agent and target before appending a statement.
    pub fn record(&mut self, event: Curation) -> Result<()> {
        let path = || format!("/meta#/history/{}", self.history.len());
        if !self.agents.contains_key(&event.agent) {
            return Err(issue("SUB007", path()));
        }
        let exists = match &event.target {
            Target::Subject => true,
            Target::Timepoint(k) => self.timepoints.contains_key(k),
            Target::Grid(k) => self.grids.contains_key(k),
            Target::Image(k) => self.images.contains_key(k),
            Target::Points(k) => self.points.contains_key(k),
            Target::Mapping(k) => self.transforms.contains_key(k),
        };
        if !exists || event.action.trim().is_empty() {
            return Err(issue("SUB012", path()));
        }
        self.reserve_meta(&event, !self.history.is_empty())?;
        self.history.push(event);
        Ok(())
    }
}
