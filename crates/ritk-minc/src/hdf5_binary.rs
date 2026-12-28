//! MINC2 metadata and voxel traversal. Consus owns HDF5 layout and encoding.

use anyhow::{Context, Result};
use consus_hdf5::{
    file::writer::{AttributeSpec, Hdf5FileBuilder},
    property_list::FileCreationProps,
};
use ritk_image::VoxelRegion;
use ritk_spatial::Direction;
use std::path::Path;

#[cfg(any(unix, windows))]
pub(super) type Output = consus_io::staged::StagedWrite;
#[cfg(not(any(unix, windows)))]
pub(super) type Output = std::fs::File;

/// Write a preflighted region in tensor order. Starts and direction cosines
/// are in the MINC world frame, with columns in z, y, x order.
pub(super) fn write_minc2_hdf5(
    path: &Path,
    region: &VoxelRegion<'_, f32, 3>,
    starts: [f64; 3],
    direction: &Direction<3>,
) -> Result<Output> {
    let shape = region.shape();
    let lengths = shape.map(i32::try_from);
    let [z, y, x] = lengths;
    let lengths = [z?, y?, x?];
    let order = AttributeSpec::text("dimorder", "zspace,yspace,xspace")?;
    #[cfg(any(unix, windows))]
    let file = consus_io::staged::StagedWrite::new(path, consus_io::staged::Mode::Replace)
        .with_context(|| format!("stage MINC2 file {path:?}"))?;
    #[cfg(not(any(unix, windows)))]
    let file = std::fs::File::create(path)?;
    let mut builder = Hdf5FileBuilder::with_sink(FileCreationProps::default(), file);
    let mut root = builder.begin_group("minc-2.0");
    let mut dimensions = root.begin_sub_group("dimensions");
    for (axis, name) in ["zspace", "yspace", "xspace"].into_iter().enumerate() {
        let cosines: [f64; 3] = std::array::from_fn(|row| direction[(row, axis)]);
        let attrs = [
            AttributeSpec::number("start", starts[axis]),
            AttributeSpec::number("step", region.spacing()[axis]),
            AttributeSpec::number("length", lengths[axis]),
            AttributeSpec::numbers("direction_cosines", &cosines),
        ];
        dimensions
            .begin_sub_group(name)
            .finish_with_attributes(&attrs.each_ref().map(AttributeSpec::parts))
            .with_context(|| format!("write MINC2 {name}"))?;
    }
    dimensions.finish_with_attributes(&[])?;

    let mut image = root.begin_sub_group("image");
    let mut level = image.begin_sub_group("0");
    level
        .add_contiguous_array("image", &shape, &[order], |out| match region.as_slice() {
            // Keep the 8 KiB transfer size of the original file writer. Larger
            // bursts showed higher variance on ext4. Consus owns conversion,
            // positioned writes, bounds checking, and metadata.
            Some(values) => values
                .chunks(8192 / size_of::<f32>())
                .try_for_each(|block| out.write_slice(block)),
            None => out.write_iter(region.iter().copied()),
        })
        .context("stream MINC2 voxels")?;
    level.finish_with_attributes(&[])?;
    image.finish_with_attributes(&[])?;
    root.finish_with_attributes(&[])?;
    builder.finish_into_sink().context("finish MINC2 HDF5")
}
