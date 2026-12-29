//! Lossless ITK file records. Converting to a live mapping is explicit.
use super::{
    io::CompositeTransform,
    itk_geometry::{decode, encode, validate},
    tfm::{parse_transform_header, TfmError},
};
use crate::LiveComposite;

/// One entry in ITK file order.
#[derive(Debug, Clone, PartialEq)]
pub struct ItkBlock {
    /// ITK class including scalar type and input/output dimensions.
    pub name: String,
    /// ITK optimizer layout.
    pub parameters: Vec<f64>,
    /// Center, rotation convention, or lattice geometry as stored.
    pub fixed_parameters: Vec<f64>,
}

/// Validated ITK records, including an optional leading composite marker.
#[derive(Debug, Clone, PartialEq)]
pub struct ItkTransformFile {
    blocks: Vec<ItkBlock>,
    dim: usize,
}

pub(super) fn invalid(message: &str) -> TfmError {
    TfmError::Parse {
        line: 0,
        message: message.into(),
    }
}

impl ItkTransformFile {
    /// The source records in their original order, suitable for re-export.
    pub fn blocks(&self) -> &[ItkBlock] {
        &self.blocks
    }

    /// Input and output dimension.
    pub fn dimensionality(&self) -> usize {
        self.dim
    }

    pub(super) fn checked(blocks: Vec<ItkBlock>) -> Result<Self, TfmError> {
        let (_, dim) = parse_transform_header(&blocks.first().ok_or(TfmError::Empty)?.name)?;
        for (i, b) in blocks.iter().enumerate() {
            let (kind, d) = parse_transform_header(&b.name)?;
            if dim != d {
                return Err(TfmError::DimensionalityMismatch {
                    expected: dim,
                    actual: d,
                    name: b.name.clone(),
                });
            }
            if kind == "CompositeTransform" && (i != 0 || blocks.len() == 1) {
                return Err(invalid("composite must precede one or more children"));
            }
            validate(b, kind, d)?;
        }
        Ok(Self { blocks, dim })
    }

    /// Encode an axis-aligned RITK chain in ITK order.
    pub fn from_description(records: &CompositeTransform) -> Result<Self, TfmError> {
        match records.dimensionality {
            2 => Self::encode::<2>(records, None),
            3 => Self::encode::<3>(records, None),
            _ => Err(invalid("expected 2D or 3D")),
        }
    }

    /// Preserve the orientation of each prepared coefficient or displacement grid.
    pub fn from_live<const D: usize>(live: &LiveComposite<D>) -> Result<Self, TfmError> {
        Self::encode(live.records(), Some(live))
    }

    fn encode<const D: usize>(
        records: &CompositeTransform,
        live: Option<&LiveComposite<D>>,
    ) -> Result<Self, TfmError> {
        let mut blocks = Vec::new();
        if records.len() > 1 {
            blocks.push(ItkBlock {
                name: format!("CompositeTransform_double_{D}_{D}"),
                parameters: Vec::new(),
                fixed_parameters: Vec::new(),
            });
        }
        for (i, r) in records.transforms.iter().enumerate().rev() {
            let dir = live
                .and_then(|m| m.grids()[i].as_ref())
                .map(|g| *g.direction());
            blocks.push(encode::<D>(r, dir)?);
        }
        Self::checked(blocks)
    }

    fn application(mut self) -> Vec<ItkBlock> {
        // An unmarked legacy list already follows application order.
        if self.blocks[0].name.starts_with("CompositeTransform_") {
            self.blocks.remove(0);
            self.blocks.reverse();
        }
        self.blocks
    }

    /// Prepare a physical map. ITK composite children are evaluated back to front.
    pub fn into_live<const D: usize>(self) -> Result<LiveComposite<D>, TfmError> {
        if D != self.dim {
            return Err(invalid("requested dimension differs from file"));
        }
        let mut records = CompositeTransform::new(D);
        let mut dirs = Vec::new();
        for block in self.application() {
            let (record, direction) = decode::<D>(block)?;
            records.push(record);
            dirs.push(direction);
        }
        LiveComposite::with_boundary(records, &dirs, crate::DenseBoundary::Itk)
            .map_err(|e| invalid(&e.to_string()))
    }

    pub(super) fn into_description(self) -> Result<CompositeTransform, TfmError> {
        match self.dim {
            2 => self.axis_aligned::<2>(),
            _ => self.axis_aligned::<3>(),
        }
    }

    fn axis_aligned<const D: usize>(self) -> Result<CompositeTransform, TfmError> {
        let mut records = CompositeTransform::new(D);
        for block in self.application() {
            let (record, dir) = decode::<D>(block)?;
            if let Some(d) = dir
                && (0..D).any(|i| (0..D).any(|j| d[(i, j)] != f64::from(i + j == D - 1)))
            {
                return Err(invalid(
                    "oriented lattice requires ItkTransformFile::into_live",
                ));
            }
            records.push(record);
        }
        Ok(records)
    }
}
