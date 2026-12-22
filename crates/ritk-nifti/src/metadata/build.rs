//! One header builder for every writer: the image, series, label and
//! stored-series paths all place a grid and its metadata through
//! [`build_header`].

use super::{NiftiMetadata, UNITS_MM};
use crate::header::{
    qform_from_sform, HeaderAxis, HeaderDims, HeaderSpatial, NiftiDatatype, NiftiHeader,
};
use crate::spatial::{
    metadata_from_nifti_ras_affine, metadata_from_nifti_ras_affine_precise,
    sform_from_internal_lps_metadata, InternalSpatialMetadata,
};
use anyhow::Result;

/// A grid in RITK's internal `[depth, row, col]` LPS convention, with the
/// direction cosines row-major.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct GridGeometry {
    pub(crate) origin: [f64; 3],
    pub(crate) spacing: [f64; 3],
    pub(crate) direction: [f64; 9],
}

impl From<&InternalSpatialMetadata> for GridGeometry {
    fn from(spatial: &InternalSpatialMetadata) -> Self {
        Self {
            origin: spatial.origin.to_array(),
            spacing: spatial.spacing.to_array(),
            direction: crate::spatial::direction_row_major(&spatial.direction),
        }
    }
}

/// How a reader turned a header into geometry, so a writer can tell whether
/// the geometry it was handed is still the one the header describes.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum GeometryReading {
    /// The `f32` image readers: [`NiftiHeader::affine`], scaled to millimetres.
    Convenience,
    /// The stored-series reader: [`NiftiHeader::affine_precise`].
    Precise,
}

/// Voxel layout of the header to build.
#[derive(Clone, Copy, Debug)]
pub(crate) struct HeaderShape {
    pub(crate) dims: HeaderDims,
    pub(crate) volumes: usize,
    pub(crate) axis: HeaderAxis,
    pub(crate) datatype: NiftiDatatype,
}

/// Builds the header for `geometry` carrying `metadata`, ready to encode.
pub(crate) fn build_header(
    shape: HeaderShape,
    geometry: &GridGeometry,
    metadata: &NiftiMetadata,
    reading: GeometryReading,
) -> Result<NiftiHeader> {
    let sform =
        sform_from_internal_lps_metadata(geometry.origin, geometry.spacing, geometry.direction);
    let [depth, row, col] = geometry.spacing;
    let [p4, p5, p6, p7] = metadata.non_spatial_pixdim;
    let mut header = NiftiHeader::new_with_version(
        metadata.version.into(),
        shape.dims,
        shape.volumes,
        shape.axis,
        shape.datatype,
        HeaderSpatial {
            pixdim: [1.0, col, row, depth, p4, p5, p6, p7],
            srow_x: sform.x,
            srow_y: sform.y,
            srow_z: sform.z,
        },
    )?;
    let source = metadata.source();
    if let Some(source) = source {
        header.reserved = source.reserved;
        restore_rank(&mut header, source);
    }
    header.annotations = super::acquisition::fit_annotations(
        metadata.annotations,
        source,
        geometry,
        reading,
        header.grid_xyz(),
    )?;
    let unchanged = source.filter(|source| {
        source.qform_code == metadata.qform_code
            && source.sform_code == metadata.sform_code
            && describes(source, geometry, reading)
    });
    let spatial_units = if let Some(source) = unchanged {
        header.adopt_forms(source);
        header.qform_code = source.qform_code;
        header.sform_code = source.sform_code;
        source.xyzt_units
    } else {
        header.qform_code = 0;
        if let Some(qform) = qform_from_sform([sform.x, sform.y, sform.z]) {
            [header.quatern_b, header.quatern_c, header.quatern_d] = qform.quaternion;
            [header.quatern_x, header.quatern_y, header.quatern_z] =
                [sform.x[3], sform.y[3], sform.z[3]];
            header.pixdim[0] = qform.qfac;
            header.qform_code = metadata.qform_code;
        }
        // A written grid always has an active transform: with no qform the
        // sform carries it, as NiBabel's `set_sform` defaults an unset code.
        header.sform_code = if metadata.sform_code == 0 && header.qform_code == 0 {
            super::XFORM_SCANNER_ANAT
        } else {
            metadata.sform_code
        };
        UNITS_MM
    };
    header.xyzt_units = metadata.units.with_spatial_code(spatial_units).0;
    header.set_extensions(
        metadata
            .extensions
            .iter()
            .map(super::NiftiExtension::clone_shared)
            .collect(),
    )?;
    Ok(header)
}

/// The grid reading `source` the way `reading` does yields.
pub(super) fn source_grid(
    source: &NiftiHeader,
    reading: GeometryReading,
) -> Result<InternalSpatialMetadata> {
    match reading {
        GeometryReading::Convenience => source.affine().and_then(metadata_from_nifti_ras_affine),
        GeometryReading::Precise => source
            .affine_precise()
            .and_then(metadata_from_nifti_ras_affine_precise),
    }
}

/// True when reading `source` the way `reading` does yields `geometry`.
fn describes(source: &NiftiHeader, geometry: &GridGeometry, reading: GeometryReading) -> bool {
    source_grid(source, reading).is_ok_and(|spatial| GridGeometry::from(&spatial) == *geometry)
}

/// Writes the source's rank when the built layout holds the same voxels.
///
/// A rank-1 or rank-2 source keeps its rank when the grid still has unit
/// extent on the missing axes. A source of rank four or more keeps its
/// non-spatial extents `dim[4..=7]` when their product is the volume count.
fn restore_rank(header: &mut NiftiHeader, source: &NiftiHeader) {
    let rank = source.dim[0];
    let [_, ny, nz] = header.grid_xyz();
    if rank <= 2 {
        if header.volume_count() == 1 && nz == 1 && (rank == 2 || ny == 1) {
            header.dim[0] = rank;
        }
    } else if rank >= 4 && header.volume_count() == source.volume_count() {
        header.dim[0] = rank;
        header.dim[4..].copy_from_slice(&source.dim[4..]);
    }
}
