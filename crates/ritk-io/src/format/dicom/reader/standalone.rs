//! Single-image display when the source cannot participate in UID-based selection.
//! Never constructs a Part 10 export or supplies missing identity values.

use anyhow::{ensure, Context, Result};
use ritk_dicom::dataset::{Dataset, DicomFile, FileMeta};
use ritk_dicom::{tags, DicomTag, TransferSyntaxKind};
use ritk_spatial::{Direction, Point, Spacing};
use std::path::Path;

use super::{
    parse::extract_dicom_metadata, pixel::decode_pixels_from_object, scan::finalize_scanned_series,
    types::SeriesFirstSeen, DecodedDicomSeries, DicomReadBudget, DicomReadMetadata,
};
use crate::format::dicom::{
    color_common::read_required_unsigned,
    identity::{optional_uid, uid_is_valid},
    sop_class::{classify_sop_class, SopClassKind},
};
use ritk_codecs::pixel_layout::StoredPaddingMask;

/// A validated, ungroupable CT frame for viewing only.
pub struct StandaloneCt {
    object: DicomFile,
    metadata: DicomReadMetadata,
    budget: DicomReadBudget,
}

impl StandaloneCt {
    /// Cheap borrowed prefilter for single-file drops. Always validate with
    /// [`Self::parse`] before displaying or accepting a candidate.
    pub fn is_candidate(bytes: &[u8]) -> bool {
        let parser = DicomReadBudget::DEFAULT.parser();
        if bytes.starts_with(b"DICM") || bytes.get(128..132) == Some(b"DICM") {
            let tag = tags::SERIES_INSTANCE_UID;
            return ritk_dicom::scan_part10_attributes(bytes, &parser, [tag]).is_ok_and(|attrs| {
                attrs
                    .primitive(tag)
                    .ok()
                    .flatten()
                    .and_then(|raw| std::str::from_utf8(raw).ok())
                    .is_some_and(|uid| !uid_is_valid(uid.trim_end_matches('\0')))
            });
        }
        let marker = DicomTag::new(8, 0x10);
        ritk_dicom::scan_native_dataset_attributes(
            bytes,
            &TransferSyntaxKind::ImplicitVrLittleEndian,
            &parser,
            [marker],
        )
        .is_ok_and(|attrs| attrs.primitive(marker).ok().flatten() == Some(&b"ACR-NEMA 2.0"[..]))
    }

    /// Parse an isolated CT using bounded native or Part 10 parsing.
    /// # Errors
    /// Rejects ordinary series members, ambiguous layouts and unsupported legacy encodings.
    pub fn parse(path: &Path, bytes: Vec<u8>, budget: DicomReadBudget) -> Result<Self> {
        budget.checked_retained_bytes(bytes.len())?;
        // Do not pin a caller's oversized spare allocation in the parsed object.
        let bytes = bytes.into_boxed_slice();
        let framed = bytes.starts_with(b"DICM") || bytes.get(128..132) == Some(b"DICM");
        let object = if framed {
            let obj = DicomFile::parse(bytes.into_vec().into(), &budget.parser())?;
            let class = obj.element(tags::SOP_CLASS_UID)?.to_str()?;
            ensure!(
                matches!(
                    classify_sop_class(class.trim_end_matches([' ', '\0'])),
                    SopClassKind::CtImageStorage | SopClassKind::SecondaryCaptureImageStorage
                ),
                "expected CT or secondary capture"
            );
            let series = obj.element(tags::SERIES_INSTANCE_UID)?.to_str()?;
            ensure!(
                !uid_is_valid(series.trim_end_matches('\0')),
                "expected an invalid series identity"
            );
            obj
        } else {
            let syntax = TransferSyntaxKind::ImplicitVrLittleEndian;
            let dataset =
                Dataset::parse_native(bytes.into_vec().into(), &syntax, &budget.parser())?;
            ensure!(
                dataset.element(DicomTag::new(8, 0x10))?.to_str()?.trim() == "ACR-NEMA 2.0"
                    && dataset.get(tags::SOP_CLASS_UID).is_none()
                    && dataset.get(tags::SOP_INSTANCE_UID).is_none()
                    && dataset.get(tags::SERIES_INSTANCE_UID).is_none()
                    && dataset.element(DicomTag::new(0x28, 0x40))?.to_str()?.trim() == "RECT",
                "expected rectangular ACR-NEMA 2.0 CT"
            );
            // Only the transfer syntax is needed by the shared pixel decoder.
            let mut meta = FileMeta::default();
            meta.transfer_syntax = syntax.uid().to_owned();
            DicomFile::new(meta, dataset)
        };
        ensure!(
            object.element(tags::MODALITY)?.to_str()?.trim() == "CT",
            "expected CT"
        );
        if framed || object.get(tags::SAMPLES_PER_PIXEL).is_some() {
            ensure!(
                read_required_unsigned(&object, tags::SAMPLES_PER_PIXEL, "SamplesPerPixel")? == 1,
                "expected monochrome samples"
            );
        }
        if let Some(value) = object.get(DicomTag::new(0x28, 8)) {
            ensure!(
                value.value().cardinality() == 1 && value.to_num::<u32>()? == 1,
                "expected a single frame"
            );
        }
        if let Some(value) = object.get(tags::PHOTOMETRIC_INTERPRETATION) {
            ensure!(
                matches!(value.to_str()?.trim(), "MONOCHROME1" | "MONOCHROME2"),
                "expected monochrome CT"
            );
        } else {
            ensure!(!framed, "missing photometric interpretation");
        }
        // Bound the output and any temporary codec plane before metadata
        // extraction, which may itself inspect compressed sample precision.
        let syntax = TransferSyntaxKind::from_uid(object.meta().transfer_syntax());
        let bits = read_required_unsigned(&object, tags::BITS_ALLOCATED, "BitsAllocated")?;
        ensure!(
            matches!(bits, 8 | 16)
                && read_required_unsigned(
                    &object,
                    tags::PIXEL_REPRESENTATION,
                    "PixelRepresentation"
                )? <= 1
                && ritk_dicom::ScalarEncoding::from_dataset(&object)?
                    == ritk_dicom::ScalarEncoding::Integer,
            "unsupported CT pixel layout"
        );
        let rows = usize::from(read_required_unsigned(&object, tags::ROWS, "Rows")?);
        let cols = usize::from(read_required_unsigned(&object, tags::COLUMNS, "Columns")?);
        let samples = rows.checked_mul(cols).context("CT frame overflow")?;
        ensure!(samples > 0, "empty CT frame");
        let bytes = samples
            .checked_mul(size_of::<f32>())
            .context("CT buffer overflow")?;
        let workspace = if syntax.is_encapsulated() {
            bytes
                .checked_mul(2)
                .context("CT codec workspace overflow")?
        } else {
            bytes
        };
        let mask = if object.get(DicomTag::new(0x28, 0x120)).is_some() {
            StoredPaddingMask::new(samples).capacity_bytes()
        } else {
            0
        };
        budget.checked_decoded_bytes(workspace.checked_add(mask).context("CT mask overflow")?)?;
        if syntax.is_native_uncompressed() {
            // The native frame decoder can read a prefix of a larger volume.
            // A standalone frame must instead account for every pixel byte.
            let size = samples
                .checked_mul(usize::from(bits / 8))
                .context("CT pixel size overflow")?;
            ensure!(
                object
                    .element(DicomTag::new(0x7fe0, 0x10))?
                    .to_bytes()?
                    .len()
                    == size.next_multiple_of(2),
                "invalid standalone CT pixel length"
            );
        }
        let mut first = SeriesFirstSeen::default();
        let (mut slice, dimensions) = extract_dicom_metadata(&object, path.to_owned(), &mut first)?;
        ensure!(
            dimensions == (rows as u32, cols as u32),
            "inconsistent CT dimensions"
        );
        if !framed {
            first
                .photometric_interpretation
                .get_or_insert(super::literal_arraystring("MONOCHROME2"));
        }
        // Invalid or truncated UIDs are not valid study or linking keys either.
        // The original values remain in the source dataset.
        first.study_instance_uid = optional_uid(&object, tags::STUDY_INSTANCE_UID)
            .ok()
            .flatten();
        first.frame_of_reference_uid = optional_uid(&object, DicomTag::new(0x20, 0x52))
            .ok()
            .flatten();
        slice.sop_instance_uid = optional_uid(&object, tags::SOP_INSTANCE_UID).ok().flatten();
        first.series_instance_uid = None;
        let metadata = finalize_scanned_series(vec![slice], first, path.to_owned(), |_, _| {
            std::cmp::Ordering::Equal
        })?
        .metadata;
        Ok(Self {
            object,
            metadata,
            budget,
        })
    }

    /// Read one file under the same ceilings as an in-memory image.
    /// # Errors
    /// Returns I/O and standalone admission errors.
    pub fn open(path: &Path, budget: DicomReadBudget) -> Result<Self> {
        Self::parse(
            path,
            ritk_dicom::read_file_with_budget(path, &budget.parser())?,
            budget,
        )
    }

    /// Source metadata without an addressable series identity.
    pub fn into_metadata(self) -> DicomReadMetadata {
        self.metadata
    }

    /// Decode directly from the object admitted at scan time.
    /// # Errors
    /// Returns allocation and pixel decoding errors.
    pub fn decode(self) -> Result<DecodedDicomSeries> {
        self.decode_with_policy(&super::CtStackPolicy::default())
    }

    /// [`Self::decode`] with the pixel padding policy of `policy`; a single
    /// plane has no trajectory and no out-of-field voxels.
    /// # Errors
    /// Returns allocation and pixel decoding errors, and
    /// [`crate::HounsfieldFillError`] for a Hounsfield padding fill on a
    /// series that is not CT.
    pub fn decode_with_policy(self, policy: &super::CtStackPolicy) -> Result<DecodedDicomSeries> {
        let metadata = self.metadata;
        let [rows, cols, _] = metadata.dimensions;
        let mut volume = super::reconstruction::allocate_decoded_buffer(
            rows * cols,
            &self.budget,
            "standalone CT",
        )?;
        let padding = decode_pixels_from_object(&self.object, &metadata.slices[0], &mut volume)?;
        if let Some(value) = policy.padding.value_for(metadata.modality.as_deref())? {
            padding.fill_marked(&mut volume, value);
        }
        Ok(DecodedDicomSeries {
            volume,
            shape: [1, rows, cols],
            origin: Point::new(metadata.origin_mm()),
            spacing: Spacing::new(metadata.spacing_mm()),
            direction: Direction::from_column_major(metadata.direction),
            metadata,
            resampled_slice_grid: false,
            padding,
            ct_stack: None,
        })
    }
}
