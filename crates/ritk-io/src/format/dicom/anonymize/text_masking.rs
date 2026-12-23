//! Opt-in, local detection and destructive masking in the exported copy.
mod detect;
mod editor;
pub(super) mod exports;
pub use detect::Rect as MaskRect;
pub(super) use editor::AllLines;
pub use editor::{MaskFrame, TextMaskEditor};

use super::{AnonymizeOptions, CleaningPolicy, StudyAnonymizeError};
use crate::format::dicom::writer::pixel_preflight::preflight_native_pixel_data;
use anyhow::{ensure, Result};
use ritk_dicom::{
    dataset::{DicomFile, DicomTag, VR},
    tags, ScalarEncoding, TransferSyntaxKind,
};
use std::ops::ControlFlow;

const DATA: DicomTag = DicomTag::new(0x7fe0, 0x10);
const FLAG: DicomTag = DicomTag::new(0x28, 0x301);

/// Counts across retained objects, including frames with no detections.
/// A zero count does not establish absence of identifying information.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct TextMaskReport {
    /// Native frames scanned in full.
    pub frames: usize,
    /// Padded text-line rectangles overwritten, counted independently per frame.
    pub regions: usize,
}

pub(super) type ProgressFn = fn(TextMaskReport) -> ControlFlow<()>;

impl TextMaskReport {
    pub(super) fn apply(
        &mut self,
        obj: &mut DicomFile,
        options: &AnonymizeOptions,
        editor: &mut impl TextMaskEditor,
        progress: Option<&mut impl FnMut(Self) -> ControlFlow<()>>,
    ) -> Result<(), StudyAnonymizeError> {
        if options.clean_pixel_data != CleaningPolicy::Skip {
            return Err(StudyAnonymizeError::TextMasking);
        }
        let flagged = match obj.get(FLAG) {
            None => false,
            Some(e) if e.vr() == VR::CS => match e.to_str().ok().as_deref().map(str::trim) {
                Some("YES") => true,
                Some("NO") => false,
                _ => return Err(StudyAnonymizeError::BurnedAnnotation),
            },
            Some(_) => return Err(StudyAnonymizeError::BurnedAnnotation),
        };
        // Do not surface identifying element contents in diagnostics.
        let before = self.regions;
        if self
            .mask(obj, editor, flagged, progress)
            .map_err(|_| StudyAnonymizeError::TextMasking)?
            .is_break()
        {
            return Err(StudyAnonymizeError::MaskingCancelled);
        }
        if flagged && before == self.regions {
            return Err(StudyAnonymizeError::BurnedAnnotation);
        }
        Ok(())
    }

    fn mask(
        &mut self,
        obj: &mut DicomFile,
        editor: &mut impl TextMaskEditor,
        flagged: bool,
        mut progress: Option<&mut impl FnMut(Self) -> ControlFlow<()>>,
    ) -> Result<ControlFlow<()>> {
        let syntax = TransferSyntaxKind::from_uid(obj.meta().transfer_syntax());
        ensure!(syntax.is_native_uncompressed(), "requires native pixels");
        ScalarEncoding::from_dataset(obj)?;
        preflight_native_pixel_data(obj)?;
        let field = obj.element(DATA)?;
        let vr = field.vr();
        let width = usize::from(obj.element(tags::COLUMNS)?.to_num::<u16>()?);
        let height = usize::from(obj.element(tags::ROWS)?.to_num::<u16>()?);
        let area = width * height;
        let frames = obj
            .get(DicomTag::new(0x28, 8))
            .map_or(Ok(1), |e| e.to_num::<usize>())?;
        let bits = obj.element(tags::BITS_ALLOCATED)?.to_num::<u16>()?;
        let stored = obj.element(tags::BITS_STORED)?.to_num::<u16>()?;
        let signed = obj.element(tags::PIXEL_REPRESENTATION)?.to_num::<u16>()? == 1;
        let photo = obj.element(tags::PHOTOMETRIC_INTERPRETATION)?.to_str()?;
        ensure!(matches!(bits, 8 | 16), "unsupported pixel width");
        ensure!(
            !(syntax.is_big_endian() && bits == 8 && vr == VR::OW),
            "ambiguous byte ordering"
        );
        // The preflight proves frame size * count fits usize and checks final
        // padding. OW cells in the parsed dataset have little-endian byte order.
        let layout = match photo.trim() {
            "MONOCHROME1" | "MONOCHROME2" => {
                let mask = u16::MAX >> (16 - stored);
                let sign = if signed { 1 << (stored - 1) } else { 0 };
                // XOR with the sign bit orders two's-complement codes as
                // unsigned. Undo it at the low or high endpoint and sign-extend.
                let code = (if photo.trim() == "MONOCHROME1" {
                    mask
                } else {
                    0
                }) ^ sign;
                let black = if code & sign != 0 { code | !mask } else { code };
                Layout::Gray {
                    cell: usize::from(bits / 8),
                    mask,
                    sign,
                    black: black.to_le_bytes(),
                }
            }
            "RGB" if bits == 8 && stored == 8 && !signed => {
                let planar = obj.element(DicomTag::new(0x28, 6))?.to_num::<u16>()? == 1;
                Layout::Rgb {
                    step: if planar { 1 } else { 3 },
                    channel: if planar { area } else { 1 },
                }
            }
            _ => anyhow::bail!("unsupported photometric interpretation"),
        };
        let modality = obj
            .get(tags::MODALITY)
            .and_then(|e| e.to_str().ok())
            .unwrap_or_default();
        let stride = area * layout.bytes_per_pixel();
        let mut bytes = field.to_bytes()?.into_owned();
        let mut samples = Vec::with_capacity(area);
        for frame in bytes[..frames * stride].chunks_exact_mut(stride) {
            // Independent channels retain equal-brightness color transitions.
            // Detect before overwriting any channel. Equal rectangles count once.
            let mut regions = Vec::new();
            let channels = if matches!(layout, Layout::Rgb { .. }) {
                3
            } else {
                1
            };
            for c in 0..channels {
                samples.clear();
                layout.intensities(frame, area, c, &mut samples);
                regions.extend(detect::detect(&samples, width));
            }
            regions.sort_unstable();
            regions.dedup();
            if let Layout::Rgb { step, channel } = layout {
                // A nonzero stroke in any primary survives on a black background.
                for (i, sample) in samples.iter_mut().enumerate() {
                    *sample =
                        (*sample).max(u16::from(frame[i * step].max(frame[i * step + channel])));
                }
            }
            let view = MaskFrame {
                samples: &samples,
                width,
                modality: modality.trim(),
                flagged,
                inverse: photo.trim() == "MONOCHROME1",
                index: self.frames,
            };
            let ControlFlow::Continue(mut regions) = editor.select(view, regions)? else {
                return Ok(ControlFlow::Break(()));
            };
            regions.sort_unstable();
            regions.dedup();
            for rect in &regions {
                ensure!(
                    rect.left < rect.right
                        && rect.right <= width
                        && rect.top < rect.bottom
                        && rect.bottom <= height,
                    "invalid mask rectangle"
                );
                for y in rect.top..rect.bottom {
                    for i in y * width + rect.left..y * width + rect.right {
                        layout.erase(frame, i);
                    }
                }
            }
            self.frames += 1;
            self.regions += regions.len();
            if let Some(notify) = progress.as_mut()
                && notify(*self).is_break()
            {
                return Ok(ControlFlow::Break(()));
            }
        }
        obj.put_value(DATA, vr, bytes);
        Ok(ControlFlow::Continue(()))
    }
}

enum Layout {
    Gray {
        cell: usize,
        mask: u16,
        sign: u16,
        black: [u8; 2],
    },
    Rgb {
        step: usize,
        channel: usize,
    },
}

impl Layout {
    fn bytes_per_pixel(&self) -> usize {
        match *self {
            Self::Gray { cell, .. } => cell,
            Self::Rgb { .. } => 3,
        }
    }

    fn intensities(&self, bytes: &[u8], area: usize, c: usize, out: &mut Vec<u16>) {
        match *self {
            Self::Gray {
                cell, mask, sign, ..
            } => out.extend(bytes.chunks_exact(cell).map(|p| {
                let code = if cell == 1 {
                    u16::from(p[0])
                } else {
                    u16::from_le_bytes([p[0], p[1]])
                };
                (code & mask) ^ sign
            })),
            Self::Rgb { step, channel } => {
                out.extend((0..area).map(|i| u16::from(bytes[i * step + c * channel])))
            }
        }
    }

    fn erase(&self, frame: &mut [u8], i: usize) {
        match *self {
            Self::Gray { cell, black, .. } => {
                frame[i * cell..(i + 1) * cell].copy_from_slice(&black[..cell])
            }
            Self::Rgb { step, channel } => {
                for c in 0..3 {
                    frame[i * step + c * channel] = 0;
                }
            }
        }
    }
}
