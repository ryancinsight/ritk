//! Local OCR for optional masking of identifying overlays on DICOM images.
//! The network weights are part of AsterSlice. No OCR text leaves this module.
mod classify;
mod geometry;

use anyhow::{ensure, Result};
use ocrs::{ImageSource, OcrEngine, OcrEngineParams, TextItem};
use ritk_io::format::dicom::anonymize::{MaskFrame, MaskRect, TextMaskEditor};
use rten::Model;
use std::{ops::ControlFlow, sync::OnceLock};

/// Select likely identifiers. This does not certify absence of other text.
#[derive(Clone, Copy, Default, Debug)]
pub struct IdentifierMasks;

fn engine() -> Result<&'static OcrEngine> {
    static ENGINE: OnceLock<Result<OcrEngine, ()>> = OnceLock::new();
    ENGINE
        .get_or_init(|| {
            let load = |bytes| Model::load_static_slice(bytes).map_err(|_| ());
            OcrEngine::new(OcrEngineParams {
                detection_model: Some(load(include_bytes!("../../models/detection.onnx"))?),
                recognition_model: Some(load(include_bytes!("../../models/recognition.onnx"))?),
                ..Default::default()
            })
            .map_err(|_| ())
        })
        .as_ref()
        .map_err(|()| anyhow::anyhow!("Local OCR model could not be loaded"))
}

/// Map the ordered stored range to the OCR byte input. The numerator is
/// bounded by 65535 * 255 + 32767, so a 32-bit accumulator suffices. This
/// display transform never supplies replacement values to the exporter.
pub(crate) fn grayscale(frame: MaskFrame<'_>) -> Vec<u8> {
    let (lo, hi) = frame
        .samples
        .iter()
        .fold((u16::MAX, 0), |(lo, hi), &v| (lo.min(v), hi.max(v)));
    let span = u32::from(hi.saturating_sub(lo)).max(1);
    frame
        .samples
        .iter()
        .map(|&v| {
            let offset = if frame.inverse { hi - v } else { v - lo };
            u8::try_from((u32::from(offset) * 255 + span / 2) / span).expect("normalized sample")
        })
        .collect()
}

impl TextMaskEditor for IdentifierMasks {
    fn select(
        &mut self,
        frame: MaskFrame<'_>,
        proposals: Vec<MaskRect>,
    ) -> Result<ControlFlow<(), Vec<MaskRect>>> {
        ensure!(
            frame.width > 0
                && !frame.samples.is_empty()
                && frame.samples.len().is_multiple_of(frame.width),
            "invalid OCR dimensions"
        );
        let height = frame.samples.len() / frame.width;
        // Projection images can carry stamps over anatomy with too little
        // contrast for the stroke filter. Inspect them independently. For
        // unflagged stacks, run OCR only when the full raster scan finds ink.
        if proposals.is_empty()
            && !frame.flagged
            && matches!(frame.modality, "CT" | "MR" | "PT" | "US")
        {
            return Ok(ControlFlow::Continue(Vec::new()));
        }
        let pixels = grayscale(frame);
        let model = engine()?;
        let input = model.prepare_input(ImageSource::from_bytes(
            &pixels,
            (frame.width.try_into()?, height.try_into()?),
        )?)?;
        let words = model.detect_words(&input)?;
        // Separate distant labels before recognition. A gap exceeding two
        // line heights is a column boundary even on the same baseline.
        use rten_imageproc::BoundingRect;
        let mut lines = Vec::new();
        for line in model.find_text_lines(&input, &words) {
            for group in line.chunk_by(|a, b| {
                let a = a.bounding_rect();
                let b = b.bounding_rect();
                b.left() - a.right() <= 2.0 * a.height().max(b.height())
            }) {
                lines.push(group.to_vec());
            }
        }
        let text = model.recognize_text(&input, &lines)?;
        let mut fields = Vec::new();
        for line in text.iter().flatten() {
            let Some(bounds) = geometry::bounds(line.bounding_rect(), frame.width, height) else {
                continue;
            };
            let value = line.to_string();
            let kind = classify::field(&value);
            fields.push(geometry::Field {
                bounds,
                kind,
                characters: value.chars().count(),
            });
        }
        Ok(ControlFlow::Continue(geometry::regions(
            &fields,
            &proposals,
            frame.width,
            height,
            &pixels,
        )))
    }
}
