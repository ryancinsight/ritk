//! Native export of the selected spatial reconstruction, before display transforms.
use super::{AcquiredPlanes, LoadedVolume};
use crate::geometry::affine::AffineTransform;
use anyhow::{ensure, Context, Result};
use ritk_io::format::dicom::CorrectedSeries;
use std::path::{Path, PathBuf};

impl LoadedVolume {
    /// Write a derived scalar series to a fresh child of the selected folder.
    /// Patient identifiers remain in the output. This never exports a window,
    /// viewport rotation, browse permutation or painted overlay.
    ///
    /// # Errors
    /// Rejects preview or unqualified geometry, unsupported samples and I/O failures.
    pub fn export_corrected_series(&self, parent: &Path) -> Result<PathBuf> {
        let m = self
            .metadata
            .as_deref()
            .context("Open a DICOM series first")?;
        ensure!(
            self.channels == 1 && self.acquired_planes != AcquiredPlanes::MosaicPreview,
            "Select a reconstructed grayscale series"
        );
        ensure!(
            self.shape[0] > 1,
            "Select a spatial stack with multiple planes"
        );
        ensure!(
            m.enhanced_pet_selection.is_none(),
            "Enhanced PET needs frame-specific calibration"
        );
        match self.acquired_planes {
            AcquiredPlanes::Unqualified => ensure!(
                m.slice_sources
                    .as_ref()
                    .is_some_and(|s| s.len() == self.shape[0]),
                "No source map for the reconstructed grid"
            ),
            AcquiredPlanes::SourceInstances => ensure!(
                m.slices.len() == self.shape[0],
                "Source count does not match the export depth"
            ),
            _ => {}
        }
        let grid = AffineTransform::from_parts(self.origin, self.direction, self.spacing)?;
        let derived = match self.acquired_planes {
            AcquiredPlanes::Mosaic => "MR mosaic reconstructed as spatial slices",
            // Enhanced CT rectification requires measured positions,
            // orientation and pixel measures for every contributing frame.
            _ if m.modality.as_deref() == Some("CT")
                && m.slices.len() == 1
                && m.slice_sources.as_ref().is_some_and(|s| {
                    s.len() == self.shape[0]
                        && s.iter()
                            .any(|x| matches!(x, ritk_io::SliceSource::Rectified(_)))
                }) =>
            {
                "Enhanced CT tilt rectified from measured frame positions"
            }
            _ if self.selected_mr_stack().is_some() => {
                ensure!(
                    self.measurement_slice_spacing().is_some()
                        && self.measurement_pixel_spacing().is_some(),
                    "Incomplete MR stack geometry"
                );
                "Selected spatial group of enhanced MR"
            }
            _ => {
                ensure!(
                    self.measurement_pixel_spacing().is_some(),
                    "Missing or inconsistent source pixel spacing"
                );
                let mut anchors = 0;
                for (i, s) in m.slices.iter().enumerate() {
                    ensure!(
                        s.image_orientation_patient.is_some(),
                        "Missing source orientation"
                    );
                    if let Some(p) = s.image_position_mm() {
                        anchors += 1;
                        if self.acquired_planes == AcquiredPlanes::SourceInstances {
                            let expected = grid.voxel_to_patient([i as f64, 0., 0.]);
                            ensure!(
                                p.into_iter()
                                    .zip(expected)
                                    .all(|(a, b)| (a - b).abs() <= 0.01),
                                "Measured positions disagree with the export grid"
                            );
                        }
                    }
                }
                ensure!(
                    anchors >= 2,
                    "Insufficient measured positions for spatial export"
                );
                if anchors < m.slices.len() {
                    // The classic MR reader already required an unambiguous
                    // fit to measured positions before ordering these slices.
                    ensure!(
                        self.acquired_planes == AcquiredPlanes::SourceInstances
                            && m.slices.len() == self.shape[0]
                            && self.modality.as_deref() == Some("MR"),
                        "Unresolved source positions"
                    );
                    "MR positions inferred from measured planes and calibrated slice order"
                } else if let Some(sources) = &m.slice_sources {
                    ensure!(
                        sources.len() == self.shape[0],
                        "Reconstruction provenance does not match the grid"
                    );
                    "Reconstructed from measured image positions on a regular patient grid"
                } else {
                    ensure!(
                        self.measurement_slice_spacing().is_some(),
                        "Unqualified slice spacing"
                    );
                    "Spatially ordered DICOM reconstruction"
                }
            }
        };
        CorrectedSeries {
            source: m,
            pixels: &self.data,
            padding: &self.padding,
            shape: self.shape,
            origin: self.origin,
            spacing: self.spacing,
            direction: self.direction,
            derivation: derived,
        }
        .write_in(parent)
    }
}
