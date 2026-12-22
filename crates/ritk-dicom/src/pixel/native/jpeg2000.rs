//! Preserve wide monochrome JPEG 2000 component values before modality rescale.
use super::{NativeScalarPixels, ScalarEncoding};
use crate::backend::EncapsulatedFrameSource;
use crate::dataset::DicomFile;
use crate::{DicomTag, PixelLayout};
use anyhow::{ensure, Context, Result};
use ritk_codecs::jpeg_2000::{decode_jpeg2000_stored_with_profile, grayscale_component_format};
use ritk_codecs::{ImageReadBudget, ImageReadResource};

impl NativeScalarPixels {
    /// Retain exact source samples if any frame's codestream can exceed f32 precision.
    /// DICOM PS3.5 §8.2.4 gives the codestream precedence over the enclosing dataset.
    pub fn from_wide_jpeg2000(obj: &DicomFile, layout: PixelLayout) -> Result<Option<Self>> {
        Ok(Self::inspect_jpeg2000(obj, layout)?.0)
    }

    /// Retain wide samples and report whether any frame's encoded signedness
    /// disagrees with the DICOM Pixel Representation in `layout`.
    ///
    /// # Errors
    /// Rejects malformed monochrome frames and failures decoding wide samples.
    pub fn inspect_jpeg2000(obj: &DicomFile, layout: PixelLayout) -> Result<(Option<Self>, bool)> {
        crate::backend::native::reject_shifted_codestream(layout, obj.high_bit()?)?;
        let frames = obj
            .get(DicomTag::new(0x0028, 0x0008))
            .map_or(Ok(1), |e| e.to_num::<u32>())?;
        ensure!(frames > 0, "empty JPEG 2000 volume");
        let mut conflict = false;
        for index in 0..frames {
            let frame = obj.encapsulated_frame(index)?;
            let (precision, sign) = grayscale_component_format(&frame)?;
            conflict |= sign != layout.pixel_representation;
            if precision > 24 {
                // Check remaining headers as their frames are fetched for exact
                // decoding. A fragmented frame may own a temporary join buffer.
                drop(frame);
                let exact = Self::collect_jpeg2000(obj, layout, frames, index, &mut conflict)?;
                return Ok((Some(exact), conflict));
            }
        }
        Ok((None, conflict))
    }

    fn collect_jpeg2000(
        obj: &DicomFile,
        layout: PixelLayout,
        frames: u32,
        first_wide: u32,
        conflict: &mut bool,
    ) -> Result<Self> {
        let count = layout
            .samples_per_frame()?
            .checked_mul(usize::try_from(frames)?)
            .context("JPEG 2000 sample count overflow")?;
        let bytes = count
            .checked_mul(size_of::<i64>())
            .context("JPEG 2000 exact storage overflow")?;
        let budget = ImageReadBudget::DEFAULT;
        budget.check_len(ImageReadResource::DecodedBytes, bytes)?;
        let mut data = Vec::new();
        data.try_reserve_exact(bytes)?;
        let syntax = crate::TransferSyntaxKind::from_uid(obj.meta().transfer_syntax());
        let Some(crate::syntax::Codec::Jpeg2000(profile)) = syntax.codec() else {
            anyhow::bail!("expected a JPEG 2000 transfer syntax");
        };
        for index in 0..frames {
            let frame = obj.encapsulated_frame(index)?;
            if index > first_wide && !*conflict {
                *conflict = grayscale_component_format(&frame)?.1 != layout.pixel_representation;
            }
            let values = decode_jpeg2000_stored_with_profile(&frame, layout, budget, profile)?;
            for value in values {
                data.extend_from_slice(&value.to_le_bytes());
            }
        }
        Ok(Self {
            data: data.into(),
            encoding: ScalarEncoding::Integer,
            allocated: 64,
            field: ritk_codecs::pixel_layout::StoredBitField::new(64, 64, None)?,
            signed: true,
            rescale: Self::modality_rescale(obj),
            frame_rescale: Vec::new(),
        })
    }
}
