//! Opt-in parameter records. The original five-variant enum remains exhaustive.
//! The externally tagged JSON keys of the two disjoint families identify each
//! step without changing the on-disk representation of an existing composite.
use super::super::TransformDescription;
use serde::{Deserialize, Serialize};
use std::{fs, io, path::Path};

/// Optimizer and fixed values in native ITK order.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub enum ItkDescription {
    /// ITK Scale transform in native optimizer order.
    Scale {
        /// Trainable values.
        parameters: Vec<f64>,
        /// Fixed values in ITK order.
        fixed_parameters: Vec<f64>,
    },
    /// ITK Similarity2D transform in native optimizer order.
    Similarity2D {
        /// Trainable values.
        parameters: Vec<f64>,
        /// Fixed values in ITK order.
        fixed_parameters: Vec<f64>,
    },
    /// ITK Similarity3D transform in native optimizer order.
    Similarity3D {
        /// Trainable values.
        parameters: Vec<f64>,
        /// Fixed values in ITK order.
        fixed_parameters: Vec<f64>,
    },
    /// ITK ScaleLogarithmic transform in native optimizer order.
    ScaleLogarithmic {
        /// Trainable values.
        parameters: Vec<f64>,
        /// Fixed values in ITK order.
        fixed_parameters: Vec<f64>,
    },
    /// ITK CenteredRigid2D transform in native optimizer order.
    CenteredRigid2D {
        /// Trainable values.
        parameters: Vec<f64>,
        /// Fixed values in ITK order.
        fixed_parameters: Vec<f64>,
    },
    /// ITK CenteredEuler3D transform in native optimizer order.
    CenteredEuler3D {
        /// Trainable values.
        parameters: Vec<f64>,
        /// Fixed values in ITK order.
        fixed_parameters: Vec<f64>,
    },
    /// ITK CenteredAffine transform in native optimizer order.
    CenteredAffine {
        /// Trainable values.
        parameters: Vec<f64>,
        /// Fixed values in ITK order.
        fixed_parameters: Vec<f64>,
    },
    /// ITK ScaleSkewVersor3D transform in native optimizer order.
    ScaleSkewVersor3D {
        /// Trainable values.
        parameters: Vec<f64>,
        /// Fixed values in ITK order.
        fixed_parameters: Vec<f64>,
    },
    /// ITK ThinPlateSpline transform in native optimizer order.
    ThinPlateSpline {
        /// Physical dimension of each landmark.
        dimension: usize,
        /// Trainable values.
        parameters: Vec<f64>,
        /// Fixed values in ITK order.
        fixed_parameters: Vec<f64>,
    },
    /// ITK ElasticBodySpline transform in native optimizer order.
    ElasticBodySpline {
        /// Physical dimension of each landmark.
        dimension: usize,
        /// Trainable values.
        parameters: Vec<f64>,
        /// Fixed values in ITK order.
        fixed_parameters: Vec<f64>,
    },
    /// ITK VolumeSpline transform in native optimizer order.
    VolumeSpline {
        /// Physical dimension of each landmark.
        dimension: usize,
        /// Trainable values.
        parameters: Vec<f64>,
        /// Fixed values in ITK order.
        fixed_parameters: Vec<f64>,
    },
}

impl ItkDescription {
    pub(super) fn parts_mut(&mut self) -> (&mut [f64], &mut [f64]) {
        match self {
            Self::ThinPlateSpline {
                parameters,
                fixed_parameters,
                ..
            }
            | Self::ElasticBodySpline {
                parameters,
                fixed_parameters,
                ..
            }
            | Self::VolumeSpline {
                parameters,
                fixed_parameters,
                ..
            }
            | Self::Scale {
                parameters,
                fixed_parameters,
            }
            | Self::ScaleLogarithmic {
                parameters,
                fixed_parameters,
            }
            | Self::Similarity2D {
                parameters,
                fixed_parameters,
            }
            | Self::Similarity3D {
                parameters,
                fixed_parameters,
            }
            | Self::CenteredRigid2D {
                parameters,
                fixed_parameters,
            }
            | Self::CenteredEuler3D {
                parameters,
                fixed_parameters,
            }
            | Self::CenteredAffine {
                parameters,
                fixed_parameters,
            }
            | Self::ScaleSkewVersor3D {
                parameters,
                fixed_parameters,
            } => (parameters, fixed_parameters),
        }
    }

    /// Spatial dimension if parameter counts, values and flags agree.
    /// A landmark map needs at least D+1 pairs to span D-dimensional space.
    /// The live fit subsequently checks rank and tensor representability.
    pub fn implied_dimensionality(&self) -> Option<usize> {
        use ItkDescription::{
            CenteredAffine, CenteredEuler3D, CenteredRigid2D, ElasticBodySpline, Scale,
            ScaleLogarithmic, ScaleSkewVersor3D, Similarity2D, Similarity3D, ThinPlateSpline,
            VolumeSpline,
        };
        let (p, f, d) = match self {
            Scale {
                parameters,
                fixed_parameters,
            }
            | ScaleLogarithmic {
                parameters,
                fixed_parameters,
            }
            | Similarity2D {
                parameters,
                fixed_parameters,
            }
            | Similarity3D {
                parameters,
                fixed_parameters,
            }
            | CenteredRigid2D {
                parameters,
                fixed_parameters,
            }
            | CenteredAffine {
                parameters,
                fixed_parameters,
            }
            | ScaleSkewVersor3D {
                parameters,
                fixed_parameters,
            } => (parameters, fixed_parameters, fixed_parameters.len()),
            CenteredEuler3D {
                parameters,
                fixed_parameters,
            } => (parameters, fixed_parameters, 3),
            ThinPlateSpline {
                parameters,
                fixed_parameters,
                dimension,
            }
            | ElasticBodySpline {
                parameters,
                fixed_parameters,
                dimension,
            }
            | VolumeSpline {
                parameters,
                fixed_parameters,
                dimension,
            } => (parameters, fixed_parameters, *dimension),
        };
        if !matches!(d, 2 | 3) || !p.iter().chain(f).all(|x| x.is_finite()) {
            return None;
        }
        let valid = match self {
            Scale { .. } | ScaleLogarithmic { .. } => p.len() == d,
            Similarity2D { .. } => d == 2 && p.len() == 4,
            Similarity3D { .. } => d == 3 && p.len() == 7,
            CenteredRigid2D { .. } => d == 2 && p.len() == 5,
            CenteredEuler3D { .. } => p.len() == 9 && f.len() == 4 && matches!(f[3], 0.0 | 1.0),
            CenteredAffine { .. } => p.len() == d * d + 2 * d,
            ScaleSkewVersor3D { .. } => d == 3 && p.len() == 15,
            ThinPlateSpline { .. } | ElasticBodySpline { .. } | VolumeSpline { .. } => {
                p.len() == f.len() && p.len().is_multiple_of(d) && p.len() / d > d
            }
        };
        valid.then_some(d)
    }
}

/// One item in a mixed JSON transform list. Variant names are disjoint on disk.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(untagged)]
pub enum TransformStep {
    /// Original RITK transform, also accepted by the native composite reader.
    Standard(TransformDescription),
    /// ITK optimizer layout.
    Itk(ItkDescription),
}
impl TransformStep {
    /// Delegate dimensionality checks to the owning representation.
    pub fn implied_dimensionality(&self) -> Option<usize> {
        match self {
            Self::Standard(step) => step.implied_dimensionality(),
            Self::Itk(step) => step.implied_dimensionality(),
        }
    }
}

/// Parameter-only JSON composite supporting both families in application order.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ItkComposite {
    /// Shared coordinate dimension.
    pub dimensionality: usize,
    /// Optional application metadata.
    #[serde(default)]
    pub description: String,
    /// First record applies first.
    pub transforms: Vec<TransformStep>,
}
impl ItkComposite {
    /// Indices of records incompatible with the declared dimension.
    pub fn validate_dimensionality(&self) -> Vec<usize> {
        self.transforms
            .iter()
            .enumerate()
            .filter_map(|(i, step)| {
                (step.implied_dimensionality() != Some(self.dimensionality)).then_some(i)
            })
            .collect()
    }
    /// Decode JSON without constructing any device buffers.
    pub fn load_json(path: impl AsRef<Path>) -> io::Result<Self> {
        serde_json::from_slice(&fs::read(path)?)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
    }
    /// Serialize with the original composite field names and externally tagged steps.
    pub fn save_json(&self, path: impl AsRef<Path>) -> io::Result<()> {
        let bytes = serde_json::to_vec_pretty(self)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        fs::write(path, bytes)
    }
}
