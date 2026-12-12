//! Bounded selection of top-level DICOM values by tag.

use anyhow::{bail, Result};
use bytes::Bytes;
use consus_core::ParseBudget;
use std::ops::Range;

use crate::dataset::VR;
use crate::{DicomTag, TransferSyntaxKind};

use super::{Event, NativeDatasetError, Scanner};

#[derive(Debug)]
struct RootValue {
    range: Range<usize>,
    primitive_vr: Option<VR>,
}

/// Select top-level values from a structurally validated Part 10 file.
///
/// Selection stores N tag slots and borrows existing value spans. Deflated
/// input owns one bounded inflated buffer that supplies those spans.
///
/// # Errors
/// Returns the same framing, transfer syntax, and budget failures as
/// [super::validate_part10]. Selected values must be decoded using their
/// respective DICOM representations.
pub fn scan_part10_attributes<'a, const N: usize>(
    data: &'a [u8],
    budget: &ParseBudget,
    tags: [DicomTag; N],
) -> Result<Part10Attributes<'a, N>> {
    scan_attributes(data, budget, tags, None)
}

/// Select top-level attributes from a bare dataset with a declared native syntax.
///
/// The scanner borrows the original encoded value spans, validates the entire
/// structure and rejects duplicate selected tags. It never copies Pixel Data.
/// This operation does not infer a syntax or validate SOP identities.
///
/// # Errors
/// Returns the structural, syntax and budget errors of
/// [super::validate_native_dataset], or a duplicate selected tag error.
pub fn scan_native_dataset_attributes<'a, const N: usize>(
    data: &'a [u8],
    syntax: &TransferSyntaxKind,
    budget: &ParseBudget,
    tags: [DicomTag; N],
) -> Result<DatasetAttributes<'a, N>> {
    scan_attributes(data, budget, tags, Some(syntax))
}

fn scan_attributes<'a, const N: usize>(
    data: &'a [u8],
    budget: &ParseBudget,
    tags: [DicomTag; N],
    native: Option<&TransferSyntaxKind>,
) -> Result<DatasetAttributes<'a, N>> {
    let mut values: [Option<RootValue>; N] = [const { None }; N];
    let mut inflated = None;
    let scanner = Scanner::new(data, budget, |event| {
        let (tag, range, primitive_vr) = match event {
            Event::Primitive {
                header,
                range,
                depth: 0,
                ..
            } => (header.tag, range, Some(header.vr)),
            Event::SequenceEnd {
                tag,
                range,
                depth: 0,
            } => (tag, range, None),
            Event::Inflated(bytes) => {
                inflated = Some(bytes);
                return Ok(());
            }
            _ => return Ok(()),
        };
        for (index, wanted) in tags.iter().enumerate() {
            if *wanted == tag {
                if native.is_some() && values[index].is_some() {
                    return Err(NativeDatasetError::DuplicateElement(tag).into());
                }
                values[index] = Some(RootValue {
                    range: range.clone(),
                    primitive_vr,
                });
            }
        }
        Ok(())
    })?;
    let summary = match native {
        Some(syntax) => scanner.scan_native(syntax)?,
        None => scanner.scan()?,
    };
    Ok(Part10Attributes {
        data,
        inflated,
        tags,
        values,
        transfer_syntax: summary.transfer_syntax,
    })
}

/// A fixed-size selection of top-level attributes from a validated dataset.
/// The historical type name is retained for existing Part 10 callers.
#[derive(Debug)]
pub struct Part10Attributes<'a, const N: usize> {
    data: &'a [u8],
    inflated: Option<Bytes>,
    tags: [DicomTag; N],
    values: [Option<RootValue>; N],
    transfer_syntax: TransferSyntaxKind,
}

/// A selection from either Part 10 or explicitly typed native dataset bytes.
pub type DatasetAttributes<'a, const N: usize> = Part10Attributes<'a, N>;

impl<'a, const N: usize> Part10Attributes<'a, N> {
    /// Dataset transfer syntax, declared by the file or caller.
    #[must_use]
    pub const fn transfer_syntax(&self) -> &TransferSyntaxKind {
        &self.transfer_syntax
    }

    /// Wire VR of a selected primitive, or None for absent/compound values.
    /// Implicit VR uses the structural dictionary, before context-dependent
    /// signed numeric resolution.
    #[must_use]
    pub fn primitive_vr(&self, tag: DicomTag) -> Option<VR> {
        self.tags
            .iter()
            .position(|wanted| *wanted == tag)
            .and_then(|position| self.values[position].as_ref())
            .and_then(|value| value.primitive_vr)
    }

    /// Borrow the original encoded bytes of a selected primitive.
    ///
    /// Returns None for an absent or unselected tag. A malformed compound
    /// representation for a selected primitive gives a separate error.
    ///
    /// # Errors
    /// Fails for sequences and encapsulated pixel fragments.
    pub fn primitive(&self, tag: DicomTag) -> Result<Option<&[u8]>> {
        let selected = self
            .tags
            .iter()
            .position(|wanted| *wanted == tag)
            .and_then(|position| self.values[position].as_ref());
        let Some(value) = selected else {
            return Ok(None);
        };
        if value.primitive_vr.is_none() {
            bail!(
                "DICOM element ({:04X},{:04X}) is a compound value",
                tag.group,
                tag.element
            );
        }
        let data = self.inflated.as_deref().unwrap_or(self.data);
        Ok(Some(&data[value.range.clone()]))
    }
}
