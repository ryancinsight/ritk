#![forbid(unsafe_code)]
#![deny(missing_docs)]

use std::io::{Read, Write};

use gaia::domain::core::scalar::Point3r;
use gaia::Polyline;

use crate::parse::{
    detect_byte_order, encode_header, invert_affine, parse_header, read_exact, read_exact_or_end,
    read_f32, read_i32, recorded_vox_to_ras, BigEndian, ByteOrder, LittleEndian, StoredOrder,
    MAX_TRK_FIELD_COUNT, MAX_TRK_POINTS, TRK_HEADER_SIZE, TRK_MAGIC,
};
use crate::{TrkError, TrkHeader, TrkTractogram};

impl TrkTractogram {
    /// Read a `.trk` file from any byte source.
    ///
    /// The byte order is taken from `hdr_size`, which TrackVis defines as 1000:
    /// a file whose `hdr_size` reads as 1000 only when byte-swapped is decoded
    /// big-endian throughout. The returned header holds native values either
    /// way.
    ///
    /// `n_count == 0` means the count was not stored: records are read until
    /// the input ends cleanly at a record boundary, and `header.n_count` stays
    /// `0` as declared. A positive `n_count` reads exactly that many records.
    ///
    /// A header with `vox_to_ras[3][3] == 0` (version 1, or a matrix that was
    /// not recorded) is read with the identity affine, as nibabel does, and
    /// the returned header carries that identity, so it describes the affine
    /// the points were mapped with.
    ///
    /// # Errors
    ///
    /// Returns [`TrkError`] for invalid magic, a header size that is 1000 in
    /// neither byte order, premature EOF (including a record cut short),
    /// unreasonable counts, a non-finite or singular recorded affine,
    /// non-finite coordinates, or invalid Gaia geometry.
    pub fn read(reader: &mut impl Read) -> Result<Self, TrkError> {
        let mut offset: usize = 0;

        let mut header_buf = [0u8; TRK_HEADER_SIZE];
        read_exact(reader, &mut header_buf, &mut offset)?;

        let magic: [u8; 6] = header_buf[..6].try_into().expect("fixed-width byte field");
        if &magic != TRK_MAGIC {
            return Err(TrkError::InvalidMagic {
                got: magic[..5].try_into().expect("fixed-width byte field"),
            });
        }

        // The order is resolved once here; everything after it is decoded by a
        // body monomorphized for that order.
        match detect_byte_order(&header_buf)? {
            StoredOrder::Little => read_in::<LittleEndian>(&header_buf, reader, offset),
            StoredOrder::Big => read_in::<BigEndian>(&header_buf, reader, offset),
        }
    }

    /// Write a tractogram to a `.trk` file.
    ///
    /// Streamlines are expected in physical RAS+mm coordinates. Each point is
    /// stored in TrackVis *voxmm* coordinates, `(index + 0.5) * voxel_size`,
    /// where `index = inverse(vox_to_ras) * ras` is the continuous voxel index
    /// — the convention TrackVis, nibabel, DIPY and MRtrix read.
    ///
    /// The file is little-endian. The header is written as given except for
    /// the fields the data and the format determine: `n_count` is the number
    /// of streamlines and `hdr_size` is 1000. A `vox_to_ras` with
    /// `vox_to_ras[3][3] == 0` is the unrecorded matrix and is applied as the
    /// identity, as [`TrkTractogram::read`] reads it.
    ///
    /// # Errors
    ///
    /// Returns [`TrkError`] — before any byte is written — when a field count
    /// is out of the format's range, the voxel size or a recorded affine is
    /// unusable, `scalars` or `properties` do not match the streamlines and the
    /// header counts, or a streamline has more points than the reader accepts.
    /// Write failures are reported as [`TrkError::UnexpectedEof`].
    pub fn write(&self, writer: &mut impl Write) -> Result<(), TrkError> {
        // The header's name tables cannot describe more fields than this, so a
        // value outside the range has no valid on-disk encoding: reject it here
        // rather than emit a file whose declared stride disagrees with its
        // names, which the reader above would then refuse.
        if !(0..=MAX_TRK_FIELD_COUNT).contains(&self.header.n_scalars) {
            return Err(TrkError::InvalidScalarCount {
                count: self.header.n_scalars,
            });
        }
        if !(0..=MAX_TRK_FIELD_COUNT).contains(&self.header.n_properties) {
            return Err(TrkError::InvalidPropertyCount {
                count: self.header.n_properties,
            });
        }

        let voxel_size = checked_voxel_size(&self.header)?;
        let inv =
            invert_affine(&recorded_vox_to_ras(&self.header)).ok_or(TrkError::InvalidVoxToRas {
                vox_to_ras: self.header.vox_to_ras,
            })?;

        let n_scalars = self.header.n_scalars as usize;
        let n_properties = self.header.n_properties as usize;
        self.check_per_streamline_data(n_scalars, n_properties)?;

        let n_count = i32::try_from(self.streamlines.len())
            .map_err(|_| TrkError::InvalidStreamlineCount { count: i32::MAX })?;
        let header = TrkHeader {
            n_count,
            hdr_size: TRK_HEADER_SIZE as i32,
            ..self.header
        };
        writer
            .write_all(&encode_header(&header))
            .map_err(|_| TrkError::UnexpectedEof { offset: 0 })?;

        let stride = 3 + n_scalars;

        for (index, polyline) in self.streamlines.iter().enumerate() {
            let pts = polyline.points();
            // Bounded by MAX_TRK_POINTS in `check_per_streamline_data`.
            let n_points = pts.len() as i32;
            writer
                .write_all(&n_points.to_le_bytes())
                .map_err(|_| TrkError::UnexpectedEof { offset: 0 })?;

            let mut buf: Vec<f32> = Vec::with_capacity(pts.len() * stride);
            for (point_index, point) in pts.iter().enumerate() {
                let [vx, vy, vz] = ras_to_voxmm(&inv, voxel_size, [point.x, point.y, point.z]);
                buf.push(vx);
                buf.push(vy);
                buf.push(vz);

                if n_scalars > 0 {
                    let base = point_index * n_scalars;
                    buf.extend_from_slice(&self.scalars[index][base..base + n_scalars]);
                }
            }

            write_float_values(writer, &buf)?;

            if n_properties > 0 {
                write_float_values(writer, &self.properties[index])?;
            }
        }

        Ok(())
    }

    /// Check that every streamline fits a record and that `scalars` and
    /// `properties` hold exactly the values the header counts call for, so the
    /// writer never indexes out of range or silently drops data.
    fn check_per_streamline_data(
        &self,
        n_scalars: usize,
        n_properties: usize,
    ) -> Result<(), TrkError> {
        for (index, polyline) in self.streamlines.iter().enumerate() {
            let n_points = polyline.points().len();
            if n_points > MAX_TRK_POINTS {
                return Err(TrkError::InvalidPointCount {
                    index,
                    count: i32::try_from(n_points).unwrap_or(i32::MAX),
                });
            }
        }
        check_field(
            "scalars",
            &self.scalars,
            &self.streamlines,
            n_scalars,
            |polyline| polyline.points().len() * n_scalars,
        )?;
        check_field(
            "properties",
            &self.properties,
            &self.streamlines,
            n_properties,
            |_| n_properties,
        )
    }
}

/// Validate one per-streamline array: absent when its header count is zero,
/// otherwise one entry per streamline of `expected_len(streamline)` values.
fn check_field(
    field: &'static str,
    values: &[Box<[f32]>],
    streamlines: &[Polyline<f64>],
    header_count: usize,
    expected_len: impl Fn(&Polyline<f64>) -> usize,
) -> Result<(), TrkError> {
    let expected = if header_count == 0 {
        0
    } else {
        streamlines.len()
    };
    if values.len() != expected {
        return Err(TrkError::PerStreamlineCountMismatch {
            field,
            expected,
            actual: values.len(),
        });
    }
    for (index, (entry, polyline)) in values.iter().zip(streamlines).enumerate() {
        let expected = expected_len(polyline);
        if entry.len() != expected {
            return Err(TrkError::PerStreamlineLengthMismatch {
                field,
                index,
                expected,
                actual: entry.len(),
            });
        }
    }
    Ok(())
}

/// Decode the header and every record of a file stored in byte order `E`.
///
/// `offset` is the number of bytes already consumed (the header).
fn read_in<E: ByteOrder>(
    header_buf: &[u8; TRK_HEADER_SIZE],
    reader: &mut impl Read,
    mut offset: usize,
) -> Result<TrkTractogram, TrkError> {
    let mut header = parse_header::<E>(header_buf);

    let voxel_size = checked_voxel_size(&header)?;

    // Resolve an unrecorded matrix to the identity in the returned header, and
    // accept only an affine the writer can invert, so a file this reader
    // accepts is one `TrkTractogram::write` can store again.
    let recorded = header.vox_to_ras;
    header.vox_to_ras = recorded_vox_to_ras(&header);
    if invert_affine(&header.vox_to_ras).is_none() {
        return Err(TrkError::InvalidVoxToRas {
            vox_to_ras: recorded,
        });
    }

    let n_count = header.n_count;
    if n_count < 0 {
        return Err(TrkError::InvalidStreamlineCount { count: n_count });
    }

    // `n_scalars` and `n_properties` index the header's fixed name tables
    // (`scalar_name[10][20]`, `property_name[10][20]`), so a value outside
    // that range is malformed rather than merely unusual. Rejecting it also
    // bounds the per-point stride `3 + n_scalars`: it reaches the decode
    // buffer size as `n_points * stride`, where `n_points` is already capped
    // at MAX_TRK_POINTS. Without the check a crafted 1 KiB header asked for
    // ~13 GB.
    if !(0..=MAX_TRK_FIELD_COUNT).contains(&header.n_scalars) {
        return Err(TrkError::InvalidScalarCount {
            count: header.n_scalars,
        });
    }
    if !(0..=MAX_TRK_FIELD_COUNT).contains(&header.n_properties) {
        return Err(TrkError::InvalidPropertyCount {
            count: header.n_properties,
        });
    }

    // `n_count` is a claim from a 1000-byte header, not a fact about the
    // file, so nothing is reserved from it: `Vec::with_capacity(n_count)`
    // let a short malformed file demand gigabytes before a single record
    // was read. The vectors grow as records genuinely decode, which bounds
    // them by the real input — each iteration must read at least the
    // 4-byte point count, so the reader reaching EOF ends the loop.
    //
    // TrackVis defines `n_count == 0` as "not stored": the records then run
    // to the end of the input, and only a clean end at a record boundary
    // terminates the file.
    let declared = (n_count > 0).then_some(n_count as usize);
    let mut streamlines = Vec::new();
    let mut scalars = Vec::new();
    let mut properties = Vec::new();

    let n_scalars = header.n_scalars as usize;
    let n_properties = header.n_properties as usize;
    let stride = 3 + n_scalars;

    let mut point_buf: Vec<f32> = Vec::new();

    for index in 0.. {
        let mut count_buf = [0u8; 4];
        let more = match declared {
            Some(n) if index == n => false,
            Some(_) => {
                read_exact(reader, &mut count_buf, &mut offset)?;
                true
            }
            None => read_exact_or_end(reader, &mut count_buf, &mut offset)?,
        };
        if !more {
            break;
        }

        let n_points = read_i32::<E>(&count_buf, 0);
        if !(0..=MAX_TRK_POINTS as i32).contains(&n_points) {
            return Err(TrkError::InvalidPointCount {
                index,
                count: n_points,
            });
        }
        let n_points = n_points as usize;

        let total_floats = n_points * stride;
        point_buf.clear();
        point_buf
            .try_reserve_exact(total_floats)
            .map_err(|_| TrkError::InvalidPointCount {
                index,
                count: n_points as i32,
            })?;
        read_float_values::<E>(reader, total_floats, &mut point_buf, &mut offset)?;

        if n_scalars > 0 {
            let mut streamline_scalars: Vec<f32> = Vec::with_capacity(n_points * n_scalars);
            for p in 0..n_points {
                let base = p * stride + 3;
                streamline_scalars.extend_from_slice(&point_buf[base..base + n_scalars]);
            }
            scalars.push(streamline_scalars.into_boxed_slice());
        }

        let mut points = Vec::with_capacity(n_points);
        for p in 0..n_points {
            let base = p * stride;
            let x = point_buf[base];
            let y = point_buf[base + 1];
            let z = point_buf[base + 2];
            if !x.is_finite() || !y.is_finite() || !z.is_finite() {
                return Err(TrkError::NonFiniteCoordinate {
                    index,
                    point_index: p,
                });
            }
            let (px, py, pz) = voxmm_to_ras(&header.vox_to_ras, voxel_size, [x, y, z]);
            points.push(Point3r::new(px, py, pz));
        }

        if n_properties > 0 {
            let mut prop = Vec::with_capacity(n_properties);
            read_float_values::<E>(reader, n_properties, &mut prop, &mut offset)?;
            properties.push(prop.into_boxed_slice());
        }

        let polyline =
            Polyline::new(points).map_err(|source| TrkError::InvalidPolyline { index, source })?;
        streamlines.push(polyline);
    }

    Ok(TrkTractogram {
        header,
        streamlines,
        scalars,
        properties,
    })
}

/// The header voxel size as `f64`, rejecting a component that cannot scale
/// voxmm coordinates (zero or non-finite).
fn checked_voxel_size(header: &TrkHeader) -> Result<[f64; 3], TrkError> {
    let size = header.voxel_size.map(f64::from);
    if size.iter().any(|v| !v.is_finite() || *v == 0.0) {
        return Err(TrkError::InvalidVoxelSize {
            voxel_size: header.voxel_size,
        });
    }
    Ok(size)
}

/// Map a stored TrackVis voxmm point to RAS+mm.
///
/// TrackVis measures points in millimetres from the corner of the voxel grid,
/// so the centre of voxel `i` sits at `(i + 0.5) * voxel_size`. The header
/// affine maps voxel *indices* (centres) to RAS, so the point is converted to
/// an index first: `ras = vox_to_ras * (voxmm / voxel_size - 0.5)`, the
/// composition nibabel's `get_affine_trackvis_to_rasmm` builds.
fn voxmm_to_ras(affine: &[[f32; 4]; 4], voxel_size: [f64; 3], voxmm: [f32; 3]) -> (f64, f64, f64) {
    let index: [f64; 3] = std::array::from_fn(|a| f64::from(voxmm[a]) / voxel_size[a] - 0.5);
    let row = |r: usize| {
        f64::from(affine[r][0]) * index[0]
            + f64::from(affine[r][1]) * index[1]
            + f64::from(affine[r][2]) * index[2]
            + f64::from(affine[r][3])
    };
    (row(0), row(1), row(2))
}

/// Map a RAS+mm point to stored TrackVis voxmm, the inverse of
/// [`voxmm_to_ras`]: `voxmm = (inverse(vox_to_ras) * ras + 0.5) * voxel_size`.
fn ras_to_voxmm(inverse: &[[f32; 4]; 4], voxel_size: [f64; 3], ras: [f64; 3]) -> [f32; 3] {
    std::array::from_fn(|r| {
        let index = f64::from(inverse[r][0]) * ras[0]
            + f64::from(inverse[r][1]) * ras[1]
            + f64::from(inverse[r][2]) * ras[2]
            + f64::from(inverse[r][3]);
        // The on-disk format stores f32 coordinates.
        ((index + 0.5) * voxel_size[r]) as f32
    })
}

/// Read `count` `f32` values stored in byte order `E` from `reader` into `out`.
///
/// `out` must already hold room for `count` values — the caller reserves it
/// from the confirmed payload size. Values pass through a fixed stack buffer,
/// so the decode holds exactly one payload-sized heap allocation instead of a
/// second byte copy of the same size; the peak for a streamline's point data is
/// therefore its own buffer plus 4 KiB, not twice its own buffer.
fn read_float_values<E: ByteOrder>(
    reader: &mut impl Read,
    count: usize,
    out: &mut Vec<f32>,
    offset: &mut usize,
) -> Result<(), TrkError> {
    /// Stack scratch for one read; a multiple of four so chunks split on values.
    const CHUNK_BYTES: usize = 4096;
    let mut buf = [0u8; CHUNK_BYTES];
    let values_per_chunk = CHUNK_BYTES / 4;

    let mut remaining = count;
    while remaining > 0 {
        let chunk_values = remaining.min(values_per_chunk);
        let chunk_bytes = chunk_values * 4;
        read_exact(reader, &mut buf[..chunk_bytes], offset)?;
        for chunk in buf[..chunk_bytes].chunks_exact(4) {
            out.push(read_f32::<E>(chunk, 0));
        }
        remaining -= chunk_values;
    }
    Ok(())
}

/// Write `values` as little-endian `f32` bytes to `writer`.
///
/// Serializing through a fixed stack buffer avoids materializing a byte copy of
/// the whole payload, so writing a streamline holds no second allocation the
/// size of its point data — the writer streams the same way the reader does.
fn write_float_values(writer: &mut impl Write, values: &[f32]) -> Result<(), TrkError> {
    /// Values serialized per write; bounded so the scratch buffer stays on the stack.
    const CHUNK_VALUES: usize = 1024;
    let mut buf = [0u8; CHUNK_VALUES * 4];

    for chunk in values.chunks(CHUNK_VALUES) {
        let mut len = 0;
        for value in chunk {
            buf[len..len + 4].copy_from_slice(&value.to_le_bytes());
            len += 4;
        }
        writer
            .write_all(&buf[..len])
            .map_err(|_| TrkError::UnexpectedEof { offset: 0 })?;
    }
    Ok(())
}
