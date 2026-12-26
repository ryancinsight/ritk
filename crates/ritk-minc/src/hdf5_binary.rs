//! MINC2 HDF5 writing via `consus_hdf5::file::writer::Hdf5FileBuilder` (#1279).
//!
//! Replaces the previous hand-assembled v1 HDF5 binary writer with the shared
//! Consus HDF5 writer used by `scaled_fixture.rs` and the rest of the Atlas stack.

use anyhow::{Context, Result};
use consus_core::{ByteOrder, Datatype, Shape};
use consus_hdf5::{
    file::writer::{ChildDatasetSpec, ChildGroupSpec, Hdf5FileBuilder},
    property_list::{DatasetCreationProps, FileCreationProps},
};
use core::num::NonZeroUsize;
use ritk_spatial::Direction;
use std::path::Path;

type AttrEntry<'a> = (&'a str, &'a Datatype, &'a Shape, &'a [u8]);

/// Construct a MINC2-compliant HDF5 file at `path` using `consus-hdf5`.
///
/// # Arguments
///
/// - `path`: output file path.
/// - `voxels`: voxel values, encoded as little-endian `f32`.
/// - `shape`: `[nz, ny, nx]`.
/// - `origin`: MINC `start` per dimorder axis (`zspace`, `yspace`, `xspace`).
/// - `spacing`: voxel spacing (`step`) per dimorder axis.
/// - `direction`: 3×3 matrix whose columns are the axes' MINC world (RAS)
///   `direction_cosines`.
pub fn write_minc2_hdf5(
    path: &Path,
    voxels: &[f32],
    shape: [usize; 3],
    origin: [f64; 3],
    spacing: [f64; 3],
    direction: &Direction<3>,
) -> Result<()> {
    let float32 = Datatype::Float {
        bits: NonZeroUsize::new(32).context("invariant: 32 is nonzero")?,
        byte_order: ByteOrder::LittleEndian,
    };
    let float64 = Datatype::Float {
        bits: NonZeroUsize::new(64).context("invariant: 64 is nonzero")?,
        byte_order: ByteOrder::LittleEndian,
    };
    let int32 = Datatype::Integer {
        bits: NonZeroUsize::new(32).context("invariant: 32 is nonzero")?,
        byte_order: ByteOrder::LittleEndian,
        signed: true,
    };

    let scalar_shape = Shape::scalar();
    let triple_shape = Shape::fixed(&[3]);
    let image_shape = Shape::fixed(&shape);

    let voxel_bytes: Vec<u8> = voxels
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();

    let starts = origin.map(f64::to_le_bytes);
    let steps = spacing.map(f64::to_le_bytes);
    let lengths = [
        i32::try_from(shape[0])
            .context("MINC2 zspace length exceeds i32")?
            .to_le_bytes(),
        i32::try_from(shape[1])
            .context("MINC2 yspace length exceeds i32")?
            .to_le_bytes(),
        i32::try_from(shape[2])
            .context("MINC2 xspace length exceeds i32")?
            .to_le_bytes(),
    ];
    let dir_bytes: [Vec<u8>; 3] = std::array::from_fn(|axis| {
        (0..3)
            .flat_map(|row| direction[(row, axis)].to_le_bytes())
            .collect()
    });

    let dim_attrs: [[AttrEntry<'_>; 4]; 3] = std::array::from_fn(|axis| {
        [
            ("start", &float64, &scalar_shape, starts[axis].as_slice()),
            ("step", &float64, &scalar_shape, steps[axis].as_slice()),
            ("length", &int32, &scalar_shape, lengths[axis].as_slice()),
            (
                "direction_cosines",
                &float64,
                &triple_shape,
                dir_bytes[axis].as_slice(),
            ),
        ]
    });

    let dim_groups = [
        ChildGroupSpec {
            name: "zspace",
            attributes: &dim_attrs[0],
            datasets: &[],
            sub_groups: &[],
        },
        ChildGroupSpec {
            name: "yspace",
            attributes: &dim_attrs[1],
            datasets: &[],
            sub_groups: &[],
        },
        ChildGroupSpec {
            name: "xspace",
            attributes: &dim_attrs[2],
            datasets: &[],
            sub_groups: &[],
        },
    ];
    let dimensions_group = ChildGroupSpec {
        name: "dimensions",
        attributes: &[],
        datasets: &[],
        sub_groups: &dim_groups,
    };

    let image_datasets = [ChildDatasetSpec {
        name: "image",
        datatype: &float32,
        shape: &image_shape,
        raw_data: &voxel_bytes,
        dcpl: DatasetCreationProps::default(),
        attributes: &[],
    }];
    let zero_groups = [ChildGroupSpec {
        name: "0",
        attributes: &[],
        datasets: &image_datasets,
        sub_groups: &[],
    }];
    let image_group = ChildGroupSpec {
        name: "image",
        attributes: &[],
        datasets: &[],
        sub_groups: &zero_groups,
    };
    let minc_groups = [dimensions_group, image_group];

    let mut builder = Hdf5FileBuilder::new(FileCreationProps::default());
    builder
        .add_group_with_children("minc-2.0", &[], &[], &minc_groups)
        .context("build MINC2 HDF5 hierarchy")?;
    let bytes = builder.finish().context("finish MINC2 HDF5")?;
    std::fs::write(path, bytes).with_context(|| format!("write MINC2 file {path:?}"))
}
