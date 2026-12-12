//! RT Dose Storage (SOP Class 1.2.840.10008.5.1.4.1.1.481.2) reader/writer.
//!
//! # Specification
//!
//! An RT Dose file contains a 3-D dose grid:
//! - (3004,000E) DoseGridScaling: multiply raw pixel values to get dose in Gy.
//! - (3004,0002) DoseUnits: must be GY (RELATIVE and missing units are refused).
//! - (3004,000A) DoseSummationType: PLAN, BEAM, FRACTION, CONTROL_POINT, etc.
//! - (3004,0004) DoseType: PHYSICAL, EFFECTIVE, or ERROR.
//! - (3004,000C) GridFrameOffsetVector: plane offsets (DS, multi-value), normalized
//!   on read to option (a), relative to ImagePositionPatient (PS3.3 C.8.8.3.2).
//! - (0028,0010) Rows, (0028,0011) Columns, (0028,0008) NumberOfFrames.
//! - (7FE0,0010) PixelData: 16- or 32-bit LE samples, unsigned except for
//!   ERROR dose, which is two's complement (PS3.3 C.8.8.3.4).
//! - Dose(x) = PixelValue(x) * DoseGridScaling.
//!
//! ## Dose computation invariant
//!
//! For voxel index `k = frame * rows * cols + row * cols + col`:
//!   `raw = sample k of PixelData at the declared width and signedness`
//!   `dose_gy[k] = raw as f64 * dose_grid_scaling`

mod ds_parse;
mod reader;
mod types;
mod writer;

pub use reader::read_rt_dose;
pub use types::{RtDoseGrid, RtDoseSummationType, RtDoseType, RT_DOSE_SOP_CLASS_UID};
pub use writer::write_rt_dose;

#[cfg(test)]
mod tests;
