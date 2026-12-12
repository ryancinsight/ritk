//! PLY type system and header structures.

use anyhow::{bail, Context, Result};
use consus_core::{read_integer, ByteOrder, EndianScalar};

// ── Type system ───────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum PlyType {
    Char,
    Uchar,
    Short,
    Ushort,
    Int,
    Uint,
    Float,
    Double,
}

impl PlyType {
    pub(super) fn from_str(s: &str) -> Result<Self> {
        match s {
            "char" | "int8" => Ok(Self::Char),
            "uchar" | "uint8" => Ok(Self::Uchar),
            "short" | "int16" => Ok(Self::Short),
            "ushort" | "uint16" => Ok(Self::Ushort),
            "int" | "int32" => Ok(Self::Int),
            "uint" | "uint32" => Ok(Self::Uint),
            "float" | "float32" => Ok(Self::Float),
            "double" | "float64" => Ok(Self::Double),
            _ => bail!("unknown PLY scalar type '{}'", s),
        }
    }

    pub(super) fn byte_size(self) -> usize {
        match self {
            Self::Char | Self::Uchar => 1,
            Self::Short | Self::Ushort => 2,
            Self::Int | Self::Uint | Self::Float => 4,
            Self::Double => 8,
        }
    }

    /// Parse one ASCII token of this type, widened to `f64`.
    pub(super) fn parse_ascii(self, s: &str) -> Result<f64> {
        Ok(match self {
            Self::Float | Self::Double => s
                .parse::<f64>()
                .with_context(|| format!("bad float '{}'", s))?,
            _ => {
                let v: i64 = s.parse().with_context(|| format!("bad integer '{}'", s))?;
                v as f64
            }
        })
    }

    /// Decode the little-endian value at `b[off..]`, widened to `f64`.
    /// The caller guarantees `off + byte_size() <= b.len()`.
    pub(super) fn read_le(self, b: &[u8], off: usize) -> f64 {
        let field = &b[off..];
        match self {
            Self::Float => f64::from(le_field::<f32>(field)),
            Self::Double => le_field::<f64>(field),
            Self::Int => f64::from(le_field::<i32>(field)),
            Self::Uint => f64::from(le_field::<u32>(field)),
            Self::Short => f64::from(le_field::<i16>(field)),
            Self::Ushort => f64::from(le_field::<u16>(field)),
            Self::Char => f64::from(le_field::<i8>(field)),
            Self::Uchar => f64::from(le_field::<u8>(field)),
        }
    }

    pub(super) const fn is_integer(self) -> bool {
        !matches!(self, Self::Float | Self::Double)
    }
}

/// Decode the little-endian `T` at the start of a PLY binary body field.
fn le_field<T: EndianScalar>(field: &[u8]) -> T {
    read_integer(field, ByteOrder::LittleEndian)
        .expect("invariant: the body holds every property the header declares")
}

// ── Header model ──────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum PlyFormat {
    Ascii,
    BinaryLe,
    BinaryBe,
}

/// One `property` line of a PLY element.
#[derive(Debug, Clone, PartialEq)]
pub(super) enum PlyPropKind {
    Scalar(PlyType),
    List { count: PlyType, item: PlyType },
}

#[derive(Debug, Clone, PartialEq)]
pub(super) struct PlyProperty {
    pub(super) name: String,
    pub(super) kind: PlyPropKind,
}

/// One `element` block of the header, with its properties in order.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct PlyElement {
    pub(super) name: String,
    pub(super) count: usize,
    pub(super) props: Vec<PlyProperty>,
}

impl PlyElement {
    /// Index of the scalar property `name`, if present.
    pub(super) fn scalar(&self, name: &str) -> Option<usize> {
        self.props
            .iter()
            .position(|p| p.name == name && matches!(p.kind, PlyPropKind::Scalar(_)))
    }
}

/// Every element of the header in declaration (= body) order.
pub(super) struct PlyHeader {
    pub(super) format: PlyFormat,
    pub(super) elements: Vec<PlyElement>,
}
