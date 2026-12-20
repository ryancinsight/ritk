//! Lossless single-file NIfTI document transport.

use crate::header::{checked_spatial_pixdim, qfac_from_pixdim, HeaderVersion, NiftiHeader};
use crate::reader::GZIP_MAGIC;
use crate::spatial::{sform_handedness, SpatialHandedness};
use crate::writer::is_gzip_path;
use flate2::read::MultiGzDecoder;
use flate2::write::GzEncoder;
use flate2::Compression;
use std::borrow::Cow;
use std::fmt;
use std::fs;
use std::io::{self, Read, Write};
use std::ops::Range;
use std::path::Path;
use std::sync::Arc;

pub(crate) const MAX_DOCUMENT_BYTES: u64 = 1 << 30;

/// NIfTI header version carried by a [`NiftiDocument`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum NiftiVersion {
    /// NIfTI-1.1, with a 348-byte header.
    One,
    /// NIfTI-2, with a 540-byte header.
    Two,
}

/// Relationship between the NIfTI spatial transforms present in a document.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum SpatialFormRelation {
    /// Neither transform is active; only voxel sizes are defined.
    None,
    /// Only the scanner-oriented quaternion transform is active.
    QformOnly,
    /// Only the general affine transform is active.
    SformOnly,
    /// Both transforms are active and have the same handedness.
    CompatibleHandedness,
    /// Both transforms are active but disagree about handedness.
    HandednessConflict,
}

/// Parsed header semantics needed to inspect a lossless NIfTI document.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct NiftiDocumentHeader {
    /// Header layout version.
    pub version: NiftiVersion,
    /// Rank followed by the seven declared dimensions.
    pub dimensions: [usize; 8],
    /// NIfTI datatype code.
    pub datatype_code: i16,
    /// Stored bits per sample.
    pub bits_per_sample: u16,
    /// Sampling intervals, including the qform handedness value at index zero.
    pub pixel_dimensions: [f64; 8],
    /// Start of the sample payload in the uncompressed stream.
    pub voxel_offset: usize,
    /// Quaternion transform code.
    pub qform_code: i32,
    /// General affine transform code.
    pub sform_code: i32,
    /// Packed spatial and temporal unit codes.
    pub xyzt_units: i32,
    /// Multiplicative intensity scale; zero or non-finite means that scaling is disabled.
    pub scl_slope: f64,
    /// Additive intensity offset used when `scl_slope` is nonzero and finite.
    pub scl_inter: f64,
    /// Relationship between active spatial transforms.
    pub spatial_forms: SpatialFormRelation,
}

impl NiftiDocumentHeader {
    /// `dim[0]`, the number of voxel axes: `1..=7`.
    #[must_use]
    pub const fn rank(&self) -> usize {
        self.dimensions[0]
    }

    /// Extents of the seven voxel axes `dim[1..=7]`, one past the rank.
    ///
    /// Axes 1–3 are the spatial grid and 4–7 the non-spatial axes whose
    /// meaning the intent code gives (time in `dim[4]`, vector or matrix
    /// components in `dim[5]`).
    #[must_use]
    pub fn extents(&self) -> [usize; 7] {
        crate::header::extents(self.dimensions)
    }
}

/// Typed failure while reading or writing a complete NIfTI document.
#[derive(Debug)]
#[non_exhaustive]
pub enum NiftiDocumentError {
    /// The compressed stream is invalid or exceeds the decoded-byte limit.
    Compression(io::Error),
    /// The NIfTI header is invalid.
    Header(anyhow::Error),
    /// The declared sample range is invalid.
    Payload(anyhow::Error),
    /// Active qform fields are invalid.
    SpatialForms(anyhow::Error),
    /// The active sform has no finite handedness.
    DegenerateSform,
    /// The expanded document exceeds the bounded allocation.
    DecodedSizeLimit(u64),
    /// File-system I/O failed.
    Io(io::Error),
}

impl fmt::Display for NiftiDocumentError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Compression(error) => write!(formatter, "invalid gzip stream: {error}"),
            Self::Header(error) => write!(formatter, "invalid NIfTI header: {error}"),
            Self::Payload(error) => write!(formatter, "invalid NIfTI payload: {error}"),
            Self::SpatialForms(error) => write!(formatter, "invalid NIfTI qform: {error}"),
            Self::DegenerateSform => {
                formatter.write_str("active NIfTI sform must have a finite nonzero determinant")
            }
            Self::DecodedSizeLimit(limit) => {
                write!(formatter, "decoded NIfTI document exceeds {limit} bytes")
            }
            Self::Io(error) => write!(formatter, "NIfTI document I/O failed: {error}"),
        }
    }
}

impl std::error::Error for NiftiDocumentError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Compression(error) | Self::Io(error) => Some(error),
            Self::Header(error) | Self::Payload(error) | Self::SpatialForms(error) => {
                Some(error.root_cause())
            }
            Self::DegenerateSform | Self::DecodedSizeLimit(_) => None,
        }
    }
}

/// A validated, byte-preserving single-file NIfTI document.
#[derive(Debug, PartialEq)]
pub struct NiftiDocument {
    header: NiftiDocumentHeader,
    /// Every header field beside the samples and the grid, parsed once with
    /// the header.
    metadata: crate::NiftiMetadata,
    bytes: Arc<Vec<u8>>,
    samples: Range<usize>,
}

impl Clone for NiftiDocument {
    fn clone(&self) -> Self {
        Self {
            header: self.header.clone(),
            metadata: self.metadata.clone_shared(),
            bytes: Arc::clone(&self.bytes),
            samples: self.samples.clone(),
        }
    }
}

impl NiftiDocument {
    /// Parse uncompressed `.nii` bytes or a complete `.nii.gz` stream.
    ///
    /// Each gzip member is drained through its trailer, so checksum failures are
    /// reported instead of accepting only the declared sample prefix.
    pub fn from_bytes(encoded: &[u8]) -> Result<Self, NiftiDocumentError> {
        let bytes = if encoded.starts_with(&GZIP_MAGIC) {
            read_bounded(
                MultiGzDecoder::new(encoded),
                NiftiDocumentError::Compression,
            )?
        } else {
            ensure_document_size(encoded.len())?;
            encoded.to_vec()
        };
        Self::from_owned_bytes(bytes)
    }

    pub(crate) fn from_owned_bytes(bytes: Vec<u8>) -> Result<Self, NiftiDocumentError> {
        ensure_document_size(bytes.len())?;
        let mut parsed =
            NiftiHeader::parse_without_extensions(&bytes).map_err(NiftiDocumentError::Header)?;
        let samples = parsed
            .volume_byte_range(bytes.len())
            .map_err(NiftiDocumentError::Payload)?;
        let spatial_forms = classify_forms(&parsed)?;
        let bits_per_sample = u16::try_from(parsed.datatype.byte_width() * 8)
            .expect("invariant: supported NIfTI sample widths fit u16");
        let version = match parsed.version {
            HeaderVersion::One => NiftiVersion::One,
            HeaderVersion::Two => NiftiVersion::Two,
        };
        let header = NiftiDocumentHeader {
            version,
            dimensions: parsed.dim,
            datatype_code: parsed.datatype.code(),
            bits_per_sample,
            pixel_dimensions: parsed.pixdim,
            voxel_offset: parsed.vox_offset,
            qform_code: parsed.qform_code,
            sform_code: parsed.sform_code,
            xyzt_units: parsed.xyzt_units,
            scl_slope: parsed.scl_slope,
            scl_inter: parsed.scl_inter,
            spatial_forms,
        };
        // Arc<Vec<_>> moves the original allocation without copying it.
        // Validate samples and geometry before allocating extension descriptors.
        let bytes = Arc::new(bytes);
        parsed
            .load_shared_extensions(&bytes)
            .map_err(NiftiDocumentError::Header)?;
        Ok(Self {
            header,
            metadata: parsed.into_metadata(),
            bytes,
            samples,
        })
    }

    /// Read a single file or either member of a pair. Paired headers and
    /// extensions are normalized to single-file framing with no image prefix.
    pub fn read(path: impl AsRef<Path>) -> Result<Self, NiftiDocumentError> {
        if let Some(pair) = crate::pair::Pair::at(path.as_ref()) {
            let bytes = pair.read(path.as_ref()).map_err(pair_error)?;
            return Self::from_owned_bytes(bytes);
        }
        let mut file = fs::File::open(path).map_err(NiftiDocumentError::Io)?;
        let mut prefix = Vec::with_capacity(GZIP_MAGIC.len());
        Read::by_ref(&mut file)
            .take(GZIP_MAGIC.len() as u64)
            .read_to_end(&mut prefix)
            .map_err(NiftiDocumentError::Io)?;
        let bytes = if prefix == GZIP_MAGIC {
            let encoded = prefix.as_slice().chain(file);
            read_bounded(
                MultiGzDecoder::new(encoded),
                NiftiDocumentError::Compression,
            )?
        } else {
            if file.metadata().map_err(NiftiDocumentError::Io)?.len() > MAX_DOCUMENT_BYTES {
                return Err(NiftiDocumentError::DecodedSizeLimit(MAX_DOCUMENT_BYTES));
            }
            read_bounded(prefix.as_slice().chain(file), NiftiDocumentError::Io)?
        };
        Self::from_owned_bytes(bytes)
    }

    /// Return the parsed header view.
    #[must_use]
    pub const fn header(&self) -> &NiftiDocumentHeader {
        &self.header
    }

    /// Every header field beside the samples and the grid, extensions
    /// included, for [`NiftiDocument::from_stored_series_with_metadata`].
    ///
    /// Parsed once when the document is constructed; clone it to edit. A
    /// metadata clone owns only the extension payloads, not the voxel stream.
    #[must_use]
    pub const fn metadata(&self) -> &crate::NiftiMetadata {
        &self.metadata
    }

    /// Return the exact stored sample bytes in file byte order.
    #[must_use]
    pub fn sample_bytes(&self) -> &[u8] {
        &self.bytes[self.samples.clone()]
    }

    /// Return the complete uncompressed single-file stream.
    #[must_use]
    pub fn uncompressed_bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Write a new pair with independently selected compression and zero
    /// image offset. Existing members are never replaced.
    pub fn write_pair(
        &self,
        header: impl AsRef<Path>,
        image: impl AsRef<Path>,
    ) -> anyhow::Result<()> {
        let pair = crate::pair::Pair::explicit(header.as_ref(), image.as_ref())?;
        self.emit_pair(&pair, false)
    }

    /// Replace an existing valid pair, retaining its two names and compression.
    /// Both members must be regular files and the only pair for this stem.
    /// RITK readers synchronize with this operation. External readers must
    /// finish before replacement begins. See [Self::recover_pair].
    pub fn replace_pair(
        &self,
        header: impl AsRef<Path>,
        image: impl AsRef<Path>,
    ) -> anyhow::Result<()> {
        let pair = crate::pair::Pair::explicit(header.as_ref(), image.as_ref())?;
        self.emit_pair(&pair, true)
    }

    /// Recover an interrupted publication using the original destination paths.
    /// An installed header commits the new pair. Otherwise restore the old
    /// members or discard the incomplete creation. Safe to repeat.
    pub fn recover_pair(header: impl AsRef<Path>, image: impl AsRef<Path>) -> anyhow::Result<()> {
        crate::pair::Pair::explicit(header.as_ref(), image.as_ref())?.recover()
    }

    fn emit_pair(&self, pair: &crate::pair::Pair, replace: bool) -> anyhow::Result<()> {
        let version = match self.header.version {
            NiftiVersion::One => HeaderVersion::One,
            NiftiVersion::Two => HeaderVersion::Two,
        };
        let (prefix, payload) = self.bytes.split_at(self.samples.start);
        let (fixed, extensions) = prefix.split_at(version.header_len());
        let header = crate::header::pair::split_header(fixed.to_vec(), version);
        pair.publish_parts(
            &header,
            extensions,
            |writer| Ok(writer.write_all(payload)?),
            replace,
        )
    }

    /// Preserve single-file bytes, or emit a new pair for .hdr and .img paths.
    ///
    /// The `.gz` suffix selects gzip framing. Compression completes before the
    /// destination is opened, so compression errors cannot alter an existing
    /// output.
    pub fn write(&self, path: impl AsRef<Path>) -> Result<(), NiftiDocumentError> {
        let path = path.as_ref();
        if let Some(pair) = crate::pair::Pair::at(path) {
            return self.emit_pair(&pair, false).map_err(pair_error);
        }
        let encoded = if is_gzip_path(path) {
            Cow::Owned(encode_gzip(&self.bytes)?)
        } else {
            Cow::Borrowed(self.bytes.as_slice())
        };
        fs::write(path, encoded.as_ref()).map_err(NiftiDocumentError::Io)
    }
}

fn pair_error(error: anyhow::Error) -> NiftiDocumentError {
    match error.downcast::<io::Error>() {
        Ok(source) => NiftiDocumentError::Io(source),
        Err(error) => NiftiDocumentError::Header(error),
    }
}

fn ensure_document_size(length: usize) -> Result<(), NiftiDocumentError> {
    let length = u64::try_from(length).expect("invariant: usize length fits u64");
    if length > MAX_DOCUMENT_BYTES {
        return Err(NiftiDocumentError::DecodedSizeLimit(MAX_DOCUMENT_BYTES));
    }
    Ok(())
}

/// Validate and transcode a single-file NIfTI document between `.nii` and
/// `.nii.gz` framing.
pub fn transcode_nifti_document(
    source: impl AsRef<Path>,
    destination: impl AsRef<Path>,
) -> Result<(), NiftiDocumentError> {
    NiftiDocument::read(source)?.write(destination)
}

fn classify_forms(header: &NiftiHeader) -> Result<SpatialFormRelation, NiftiDocumentError> {
    let sform_handedness = if header.sform_code > 0 {
        Some(
            sform_handedness([header.srow_x, header.srow_y, header.srow_z])
                .ok_or(NiftiDocumentError::DegenerateSform)?,
        )
    } else {
        None
    };

    match (header.qform_code > 0, header.sform_code > 0) {
        (false, false) => Ok(SpatialFormRelation::None),
        (true, false) => Ok(SpatialFormRelation::QformOnly),
        (false, true) => Ok(SpatialFormRelation::SformOnly),
        (true, true) => {
            checked_spatial_pixdim(header.pixdim)
                .and_then(|_| qfac_from_pixdim(header.pixdim[0]))
                .map_err(NiftiDocumentError::SpatialForms)?;
            let Some(sform_handedness) = sform_handedness else {
                return Err(NiftiDocumentError::DegenerateSform);
            };
            let qform_handedness = if header.pixdim[0] == -1.0 {
                SpatialHandedness::Left
            } else {
                SpatialHandedness::Right
            };
            if qform_handedness == sform_handedness {
                Ok(SpatialFormRelation::CompatibleHandedness)
            } else {
                Ok(SpatialFormRelation::HandednessConflict)
            }
        }
    }
}

fn read_bounded(
    reader: impl Read,
    io_error: fn(io::Error) -> NiftiDocumentError,
) -> Result<Vec<u8>, NiftiDocumentError> {
    let mut decoded = Vec::new();
    reader
        .take(MAX_DOCUMENT_BYTES + 1)
        .read_to_end(&mut decoded)
        .map_err(io_error)?;
    ensure_document_size(decoded.len())?;
    Ok(decoded)
}

fn encode_gzip(bytes: &[u8]) -> Result<Vec<u8>, NiftiDocumentError> {
    let mut encoder = GzEncoder::new(Vec::new(), Compression::fast());
    encoder
        .write_all(bytes)
        .map_err(NiftiDocumentError::Compression)?;
    encoder.finish().map_err(NiftiDocumentError::Compression)
}

#[cfg(test)]
#[path = "document_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "document_scalar_tests.rs"]
mod scalar_tests;
