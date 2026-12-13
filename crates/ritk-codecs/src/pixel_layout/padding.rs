//! Packed row-major stored-sample exclusions, separate from numeric validity.

use std::collections::TryReserveError;
use std::ops::RangeInclusive;

const WORD_BITS: usize = 64; // Fixed width of a u64 packing word.

/// One bit per decoded sample; no heap storage until the first marked sample.
///
/// An absent word array is an all-valid mask, not an unknown or unchecked mask.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoredPaddingMask {
    samples: usize,
    words: Vec<u64>,
}

/// Failure while marking a decoded stored sample as padding.
#[derive(Debug, thiserror::Error)]
pub enum PaddingMarkError {
    #[error("padding index {index} is outside {samples} decoded samples")]
    Index { index: usize, samples: usize },
    #[error("cannot allocate decoded padding mask")]
    Allocation(#[from] TryReserveError),
}

impl StoredPaddingMask {
    #[must_use]
    pub const fn new(samples: usize) -> Self {
        Self {
            samples,
            words: Vec::new(),
        }
    }

    /// Whether the mask has no marked samples and uses no heap storage.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.words.is_empty()
    }

    /// Number of payload bytes for the packed words, excluding allocator overhead.
    #[must_use]
    pub const fn capacity_bytes(&self) -> usize {
        self.samples.div_ceil(WORD_BITS) * size_of::<u64>()
    }

    /// Whether the decoded sample is padding, or `None` outside the frame.
    #[must_use]
    pub fn is_padding(&self, index: usize) -> Option<bool> {
        (index < self.samples).then(|| {
            self.words
                .get(index / WORD_BITS)
                .is_some_and(|word| word & (1 << (index % WORD_BITS)) != 0)
        })
    }

    /// Mark one decoded sample. The caller owns the combined decode budget.
    ///
    /// # Errors
    /// Returns an error for an out-of-frame index or a failed allocation.
    pub fn try_mark(&mut self, index: usize) -> Result<(), PaddingMarkError> {
        if index >= self.samples {
            return Err(PaddingMarkError::Index {
                index,
                samples: self.samples,
            });
        }
        if self.words.is_empty() {
            let words = self.samples.div_ceil(WORD_BITS);
            self.words.try_reserve_exact(words)?;
            self.words.resize(words, 0);
        }
        self.words[index / WORD_BITS] |= 1 << (index % WORD_BITS);
        Ok(())
    }

    /// Mark `index` when its decoded stored integer lies in `range`.
    ///
    /// Every integer decoder classifies padding here, on the extracted SS/US
    /// value before the modality transform; `None` marks nothing.
    ///
    /// # Errors
    /// Returns the errors of [`Self::try_mark`] for a matching sample.
    pub fn mark_stored(
        &mut self,
        index: usize,
        stored: i64,
        range: Option<&RangeInclusive<i64>>,
    ) -> Result<(), PaddingMarkError> {
        if range.is_some_and(|range| range.contains(&stored)) {
            self.try_mark(index)?;
        }
        Ok(())
    }

    /// OR every marked sample of `source` into this mask at `offset`.
    ///
    /// # Errors
    /// Returns an error when the shifted source extends past this mask or the
    /// destination word array cannot be allocated.
    pub fn or_from(&mut self, source: &Self, offset: usize) -> Result<(), PaddingMarkError> {
        if source.words.is_empty() {
            return Ok(());
        }
        let end = offset
            .checked_add(source.samples)
            .ok_or(PaddingMarkError::Index {
                index: usize::MAX,
                samples: self.samples,
            })?;
        if end > self.samples {
            return Err(PaddingMarkError::Index {
                index: end.saturating_sub(1),
                samples: self.samples,
            });
        }
        if offset.is_multiple_of(WORD_BITS) {
            self.ensure_words()?;
            let word = offset / WORD_BITS;
            for (index, bits) in source.words.iter().copied().enumerate() {
                self.words[word + index] |= bits;
            }
            return Ok(());
        }
        for index in 0..source.samples {
            if source.is_padding(index) == Some(true) {
                self.try_mark(offset + index)?;
            }
        }
        Ok(())
    }

    fn ensure_words(&mut self) -> Result<(), PaddingMarkError> {
        if self.words.is_empty() && self.samples > 0 {
            let words = self.samples.div_ceil(WORD_BITS);
            self.words.try_reserve_exact(words)?;
            self.words.resize(words, 0);
        }
        Ok(())
    }
}
