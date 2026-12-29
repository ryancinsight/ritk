use aequitas::systems::si::{quantities::Length, units::Millimeter};
use arrayvec::ArrayString;

#[cfg(not(target_arch = "wasm32"))]
mod corrected;
mod measurement;

pub(crate) const READER_ORIENTATION_DIRECTION_TOLERANCE: f64 = 1e-3;
pub(crate) const READER_NONUNIFORM_SPACING_THRESHOLD: f64 = 0.01;

/// How the depth (axis-0) planes of a [`LoadedVolume`] relate to the retained
/// DICOM source metadata. Reformatted planes on axes 1 and 2 never qualify.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AcquiredPlanes {
    /// No qualified source association: reformats, resampled or interpolated
    /// grids, and images without DICOM source instances.
    #[default]
    Unqualified,
    /// Plane `k` is retained source instance `k`, one instance per plane.
    SourceInstances,
    /// Every plane is an acquired frame of the single retained object, whose
    /// object-level attributes apply to each frame.
    ObjectFrames,
    /// Spatial tiles from one validated Siemens MR mosaic.
    Mosaic,
    /// Unresolved mosaic sheet, unsuitable for physical measurements.
    MosaicPreview,
}

/// Type-erased loaded volume for viewer use (avoids propagating `<B: Backend>` through UI).
///
/// Data is stored in row-major `[depth, rows, cols, channels]` order with
/// interleaved channel samples. Voxel values are in HU for CT or relative
/// intensity for other modalities.
#[derive(Debug, Clone)]
pub struct LoadedVolume {
    /// Pixel data in row-major [depth, rows, cols, channels] order, f32.
    pub data: std::sync::Arc<Vec<f32>>,
    /// Image shape [depth, rows, cols] (spatial dimensions only).
    pub shape: [usize; 3],
    /// Number of interleaved channels per voxel (1 = scalar, 3 = RGB).
    pub channels: u8,
    /// Voxel spacing [dz, dy, dx] in mm/pixel.
    pub spacing: [f64; 3],
    /// Image origin in physical space.
    pub origin: [f64; 3],
    /// Direction cosine matrix (row-major 3x3 flattened).
    pub direction: [f64; 9],
    /// Optional DICOM metadata.
    pub metadata: Option<Box<ritk_io::DicomReadMetadata>>,
    /// How axis-0 planes map to the retained source metadata.
    pub acquired_planes: AcquiredPlanes,
    /// Source path.
    pub source: Option<std::path::PathBuf>,
    /// DICOM modality string (CS VR, max 16 chars).
    pub modality: Option<ArrayString<16>>,
    /// Patient name from metadata.
    pub patient_name: Option<String>,
    /// Patient ID from metadata.
    pub patient_id: Option<String>,
    /// Study date from metadata (DA VR, 8 chars).
    pub study_date: Option<ArrayString<8>>,
    /// Series description from metadata.
    pub series_description: Option<String>,
    /// Series time from metadata (TM VR, max 16 chars).
    pub series_time: Option<ArrayString<16>>,
    /// Patient weight in kg (for PET SUV computation).
    pub patient_weight_kg: Option<aequitas::systems::si::quantities::Mass>,
    /// Injected radionuclide total dose in Bq (for PET SUV computation).
    pub injected_dose_bq: Option<ritk_io::Radioactivity>,
    /// Radionuclide physical half-life in seconds (for PET SUV computation).
    pub radionuclide_half_life_s: Option<aequitas::systems::si::quantities::Time>,
    /// Radiopharmaceutical start time (TM VR, max 16 chars).
    pub radiopharmaceutical_start_time: Option<ArrayString<16>>,
    /// Pixel decay-correction mode from (0054,1102) (CS VR, max 16 chars).
    pub decay_correction: Option<ArrayString<16>>,
    /// Stored-integer padding bits in the same voxel order as [`Self::data`].
    /// An empty mask marks nothing. Calibrated padding values stay in `data`.
    pub padding: ritk_io::StoredPaddingMask,
}

mod status;

impl LoadedVolume {
    /// Exact native stored sample at an acquired voxel, before modality calibration.
    /// Reconstructed images without a one-to-one source mapping have no stored sample.
    pub fn exact_stored_value(&self, [z, y, x]: [usize; 3]) -> Option<ritk_io::StoredScalar> {
        let (slice, _, index) = self.acquired_sample([z, y, x])?;
        slice.exact_pixels.as_ref()?.get(index)
    }

    /// Decoded stored graphic overlay planes (60xx) for one axis-0 plane.
    ///
    /// The plane resolution matches acquired-sample lookup: an acquired
    /// source instance contributes its own planes, a single retained object
    /// contributes its planes to every frame, and reformatted or interpolated
    /// planes contribute none.
    pub fn graphic_overlay_planes(&self, plane: usize) -> &[ritk_io::OverlayPlane] {
        let Some(metadata) = self.metadata.as_deref() else {
            return &[];
        };
        if self.channels != 1 || metadata.enhanced_pet_selection.is_some() {
            return &[];
        }
        let slice = if let Some(sources) = &metadata.slice_sources {
            let Some(ritk_io::SliceSource::Acquired(index)) = sources.get(plane).copied() else {
                return &[];
            };
            metadata.slices.get(index)
        } else if metadata.slices.len() == 1 {
            metadata.slices.first()
        } else if metadata.slices.len() == self.shape[0] {
            metadata.slices.get(plane)
        } else {
            None
        };
        slice.map_or(&[], |slice| slice.overlay_planes.as_slice())
    }

    pub(crate) fn window_offset(&self, voxel: [usize; 3], center: f64) -> Option<f64> {
        let (slice, frame, index) = self.acquired_sample(voxel)?;
        slice
            .exact_pixels
            .as_ref()?
            .window_offset(index, frame, center)
    }

    fn acquired_sample(
        &self,
        [z, y, x]: [usize; 3],
    ) -> Option<(&ritk_io::DicomSliceMetadata, usize, usize)> {
        let [depth, rows, cols] = self.shape;
        if self.channels != 1 || z >= depth || y >= rows || x >= cols {
            return None;
        }
        let metadata = self.metadata.as_deref()?;
        if metadata.enhanced_pet_selection.is_some() {
            return None;
        }
        let (slice, frame) = if let Some(sources) = &metadata.slice_sources {
            let ritk_io::SliceSource::Acquired(index) = *sources.get(z)? else {
                return None;
            };
            (metadata.slices.get(index)?, 0)
        } else if metadata.slices.len() == 1 {
            (metadata.slices.first()?, z)
        } else if metadata.slices.len() == depth {
            (metadata.slices.get(z)?, 0)
        } else {
            return None;
        };
        let index = frame
            .checked_mul(rows)?
            .checked_add(y)?
            .checked_mul(cols)?
            .checked_add(x)?;
        Some((slice, frame, index))
    }

    pub(crate) const REGISTRATION_PREVIEW: &'static str = "Rigid registration preview";

    pub(crate) fn is_registration_preview(&self) -> bool {
        self.source.is_none()
            && self.metadata.is_none()
            && self.series_description.as_deref() == Some(Self::REGISTRATION_PREVIEW)
    }

    /// Replace the active PET reconstruction and its SUV and geometry together.
    pub fn select_enhanced_pet_volume(&mut self, index: usize) -> Option<()> {
        let metadata = self.metadata.as_deref_mut()?;
        let selection = metadata.enhanced_pet_selection.as_mut()?;
        let volume = selection.select(index)?;
        self.data = std::sync::Arc::clone(&volume.data);
        self.shape = volume.shape;
        self.origin = volume.origin.to_array();
        self.spacing = volume.spacing.to_array();
        self.direction = volume.direction.to_row_major();
        metadata.dimensions = [self.shape[1], self.shape[2], self.shape[0]];
        metadata.origin = self.origin.map(Length::from_unit::<Millimeter>);
        metadata.spacing = self.spacing.map(Length::from_unit::<Millimeter>);
        metadata.direction = volume.direction.to_column_major();
        metadata.enhanced_pet_suv = volume.suv_bw.clone();
        self.padding = selection.selected_padding().clone();
        Some(())
    }

    /// Label a reconstructed plane on the original DICOM stack axis.
    pub fn reconstructed_slice_label(&self, axis: usize, slice: usize) -> Option<&'static str> {
        if axis == 0
            && let Some(sources) = self.metadata.as_ref()?.slice_sources.as_ref()
        {
            return match sources.get(slice)? {
                ritk_io::SliceSource::Acquired(_) => None,
                ritk_io::SliceSource::Rectified(_) => Some("Tilt-corrected slice"),
                ritk_io::SliceSource::Interpolated { .. } => Some("Interpolated slice"),
                ritk_io::SliceSource::Copied(_) => Some("Copied slice"),
            };
        }
        self.enhanced_pet_slice_label(axis, slice)
    }

    /// Label a reconstructed plane of the selected Enhanced PET volume.
    #[must_use]
    pub fn enhanced_pet_slice_label(&self, axis: usize, slice: usize) -> Option<&'static str> {
        use ritk_io::SliceProvenance;

        if axis != 0 {
            return None;
        }
        let selection = self.metadata.as_ref()?.enhanced_pet_selection.as_ref()?;
        let volume = selection.volumes().get(selection.selected_index())?;
        match volume.slice_provenance.as_ref()?.get(slice)? {
            SliceProvenance::Acquired => None,
            SliceProvenance::Rectified => Some("Rectified slice"),
            SliceProvenance::Interpolated => Some("Interpolated PET slice"),
            SliceProvenance::Copied => Some("Copied PET slice"),
        }
    }

    /// Read an Enhanced PET quantitative voxel in grams per millilitre.
    #[must_use]
    pub fn enhanced_pet_suv_at(&self, [depth, row, col]: [usize; 3]) -> Option<f64> {
        let [planes, rows, cols] = self.shape;
        if depth >= planes || row >= rows || col >= cols {
            return None;
        }
        let index = depth
            .checked_mul(rows)?
            .checked_add(row)?
            .checked_mul(cols)?
            .checked_add(col)?;
        self.metadata
            .as_ref()?
            .enhanced_pet_suv
            .as_ref()?
            .at(index)
            .map(|value| value.in_unit::<aequitas::systems::si::units::GramPerCubicCentimeter>())
    }

    /// Get the first channel value at voxel position (d, r, c).
    ///
    /// For multi-channel volumes (e.g. RGB), returns the first channel.
    /// Returns `0.0` when any index exceeds the corresponding dimension bound.
    pub fn pixel_at(&self, d: usize, r: usize, c: usize) -> f32 {
        let [depth, rows, cols] = self.shape;
        let ch = self.channels as usize;
        if d >= depth || r >= rows || c >= cols {
            return 0.0;
        }
        self.data[((d * rows + r) * cols + c) * ch]
    }

    /// Get all channel values at voxel position (d, r, c).
    ///
    /// Returns a slice of length `self.channels`. For scalar volumes this
    /// is a single-element slice.
    pub fn pixel_channels(&self, d: usize, r: usize, c: usize) -> &[f32] {
        let [depth, rows, cols] = self.shape;
        let ch = self.channels as usize;
        if d >= depth || r >= rows || c >= cols {
            return &[];
        }
        let base = ((d * rows + r) * cols + c) * ch;
        &self.data[base..base + ch]
    }

    /// Extract a 2D slice as a flat `Vec<f32>` in row-major order.
    ///
    /// For multi-channel volumes, extracts only the first channel.
    ///
    /// # Axis semantics
    /// - `axis = 0` — axial (fixed depth index `d`): output shape `[rows, cols]`,
    ///   returns `(pixels, cols, rows)`.
    /// - `axis = 1` — coronal (fixed row index `r`): output shape `[depth, cols]`,
    ///   returns `(pixels, cols, depth)`.
    /// - `axis = 2` — sagittal (fixed column index `c`): output shape `[depth, rows]`,
    ///   returns `(pixels, rows, depth)`.
    ///
    /// An out-of-range `index` is silently clamped to the last valid position.
    /// An unknown `axis` returns an empty result `(vec![], 0, 0)`.
    pub fn extract_slice(&self, axis: usize, index: usize) -> (Vec<f32>, usize, usize) {
        if self.channels == 0 {
            return (Vec::new(), 0, 0);
        }
        let (width, height) = self.slice_dimensions(axis);
        let mut pixels = Vec::with_capacity(width * height);
        self.visit_slice_offsets(axis, index, |offset| {
            pixels.push(self.data[offset]);
        });
        (pixels, width, height)
    }

    /// Extract a 2-D slice while retaining every interleaved channel.
    ///
    /// The returned samples use row-major pixel order with channel-fastest
    /// storage: `[pixel_0_channel_0, ..., pixel_0_channel_n, pixel_1_channel_0, ...]`.
    /// RGB DICOM slices therefore retain the decoded red, green, and blue
    /// samples for every axial, coronal, and sagittal view.
    ///
    /// # Axis semantics
    ///
    /// The dimensions and clamping rules are identical to [`Self::extract_slice`].
    pub fn extract_slice_channels(&self, axis: usize, index: usize) -> (Vec<f32>, usize, usize) {
        if self.channels == 0 {
            return (Vec::new(), 0, 0);
        }
        let (width, height) = self.slice_dimensions(axis);
        let channels = usize::from(self.channels);
        let mut samples = Vec::with_capacity(width * height * channels);
        if channels != 0 {
            self.visit_slice_offsets(axis, index, |offset| {
                samples.extend_from_slice(&self.data[offset..offset + channels]);
            });
        }
        (samples, width, height)
    }

    /// Extract a 2-D slice into a pre-allocated buffer, returning `(width, height)`.
    ///
    /// This is the zero-allocation variant of [`Self::extract_slice`]: the caller
    /// supplies `out`, which is resized (never shrunk in capacity) to exactly the
    /// number of pixels in the slice before being filled. Capacity is reused when
    /// `out` already has sufficient capacity, eliminating the per-call heap alloc
    /// that `extract_slice` incurs.
    ///
    /// # Axis semantics
    ///
    /// Identical to [`Self::extract_slice`]:
    /// - `axis = 0` — axial (fixed `d`): returns `(cols, rows)`.
    /// - `axis = 1` — coronal (fixed `r`): returns `(cols, depth)`.
    /// - `axis = 2` — sagittal (fixed `c`): returns `(rows, depth)`.
    ///
    /// Unknown axes clear `out` and return `(0, 0)`.
    pub fn extract_slice_into(
        &self,
        out: &mut mnemosyne::AlignedVec<f32>,
        axis: usize,
        index: usize,
    ) -> (usize, usize) {
        if self.channels == 0 {
            out.clear();
            return (0, 0);
        }
        let (width, height) = self.slice_dimensions(axis);
        out.resize(width * height, 0.0);
        let mut position = 0;
        self.visit_slice_offsets(axis, index, |offset| {
            out[position] = self.data[offset];
            position += 1;
        });
        (width, height)
    }

    /// Extract every channel into a caller-supplied scratch buffer.
    ///
    /// The output layout matches [`Self::extract_slice_channels`]. The buffer
    /// is resized to `width × height × channels`, preserving capacity between
    /// frames so RGB rendering does not allocate in its hot path.
    pub fn extract_slice_channels_into(
        &self,
        out: &mut mnemosyne::AlignedVec<f32>,
        axis: usize,
        index: usize,
    ) -> (usize, usize) {
        if self.channels == 0 {
            out.clear();
            return (0, 0);
        }
        let (width, height) = self.slice_dimensions(axis);
        let channels = usize::from(self.channels);
        out.resize(width * height * channels, 0.0);
        let mut position = 0;
        self.visit_slice_offsets(axis, index, |offset| {
            out[position..position + channels]
                .copy_from_slice(&self.data[offset..offset + channels]);
            position += channels;
        });
        (width, height)
    }

    pub(crate) fn slice_dimensions(&self, axis: usize) -> (usize, usize) {
        match axis {
            0 => (self.shape[2], self.shape[1]),
            1 => (self.shape[2], self.shape[0]),
            2 => (self.shape[1], self.shape[0]),
            _ => (0, 0),
        }
    }

    pub(crate) fn visit_slice_offsets<F>(&self, axis: usize, index: usize, mut visit: F)
    where
        F: FnMut(usize),
    {
        let [depth, rows, cols] = self.shape;
        let channels = usize::from(self.channels);
        match axis {
            0 => {
                let depth_index = index.min(depth.saturating_sub(1));
                let offset = depth_index * rows * cols * channels;
                for voxel in 0..rows * cols {
                    visit(offset + voxel * channels);
                }
            }
            1 => {
                let row = index.min(rows.saturating_sub(1));
                for depth_index in 0..depth {
                    let base = depth_index * rows * cols * channels + row * cols * channels;
                    for column in 0..cols {
                        visit(base + column * channels);
                    }
                }
            }
            2 => {
                let column = index.min(cols.saturating_sub(1));
                for depth_index in 0..depth {
                    for row in 0..rows {
                        visit((depth_index * rows + row) * cols * channels + column * channels);
                    }
                }
            }
            _ => {}
        }
    }
}
