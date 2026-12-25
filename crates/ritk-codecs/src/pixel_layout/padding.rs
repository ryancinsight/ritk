//! Packed row-major stored-sample exclusions, separate from numeric validity.

use std::collections::TryReserveError;
use std::ops::RangeInclusive;
use std::sync::Arc;

const WORD_BITS: usize = 64; // Fixed width of a u64 packing word.

/// One bit per decoded sample; no heap storage until the first marked sample.
///
/// An absent word array is an all-valid mask, not an unknown or unchecked mask.
#[derive(Debug, Clone)]
pub struct StoredPaddingMask {
    samples: usize,
    words: Vec<u64>,
    shared_words: Option<Arc<Vec<u64>>>,
}

impl PartialEq for StoredPaddingMask {
    fn eq(&self, other: &Self) -> bool {
        self.samples == other.samples && self.words() == other.words()
    }
}

impl Eq for StoredPaddingMask {}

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
            shared_words: None,
        }
    }

    /// Whether the mask has no marked samples and uses no heap storage.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.words().is_empty()
    }

    /// Share finalized packed words without copying their payload.
    /// Empty masks stay allocation-free. The Arc control allocation occurs
    /// outside decoder growth; subsequent mutation detaches fallibly.
    #[must_use]
    pub fn into_shared(mut self) -> Self {
        if self.shared_words.is_none() && !self.words.is_empty() {
            self.shared_words = Some(Arc::new(std::mem::take(&mut self.words)));
        }
        self
    }

    fn words(&self) -> &[u64] {
        self.shared_words.as_deref().unwrap_or(&self.words)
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
            self.words()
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
        self.ensure_words()?;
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
        if source.words().is_empty() {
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
            for (index, bits) in source.words().iter().copied().enumerate() {
                self.words[word + index] |= bits;
            }
            return Ok(());
        }
        self.ensure_words()?;
        let word = offset / WORD_BITS;
        let shift = offset % WORD_BITS;
        for (index, bits) in source.words().iter().copied().enumerate() {
            self.words[word + index] |= bits << shift;
            let carry = bits >> (WORD_BITS - shift);
            // The source's unused tail bits are zero. A nonzero carry
            // therefore lies within the validated destination range.
            if carry != 0 {
                self.words[word + index + 1] |= carry;
            }
        }
        Ok(())
    }

    /// Write `value` into every sample of `samples` that this mask marks.
    ///
    /// Unmarked words are skipped whole, so an all-valid mask costs one pass
    /// over its words and an empty mask none. Marks past `samples.len()` are
    /// ignored.
    pub fn fill_marked<T: Copy>(&self, samples: &mut [T], value: T) {
        for (word, &bits) in self.words().iter().enumerate() {
            let mut bits = bits;
            while bits != 0 {
                let index = word * WORD_BITS + bits.trailing_zeros() as usize;
                if let Some(sample) = samples.get_mut(index) {
                    *sample = value;
                }
                bits &= bits - 1;
            }
        }
    }

    fn ensure_words(&mut self) -> Result<(), PaddingMarkError> {
        if let Some(words) = self.shared_words.as_mut().and_then(Arc::get_mut) {
            self.words = std::mem::take(words);
            self.shared_words = None;
        } else if let Some(shared) = &self.shared_words {
            self.words.try_reserve_exact(shared.len())?;
            self.words.extend_from_slice(shared);
            self.shared_words = None;
        }
        if self.words.is_empty() && self.samples > 0 {
            let words = self.samples.div_ceil(WORD_BITS);
            self.words.try_reserve_exact(words)?;
            self.words.resize(words, 0);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference_merge(
        destination: &mut StoredPaddingMask,
        source: &StoredPaddingMask,
        offset: usize,
    ) -> Result<(), PaddingMarkError> {
        for index in 0..source.samples {
            if source.is_padding(index) == Some(true) {
                destination.try_mark(offset + index)?;
            }
        }
        Ok(())
    }

    #[test]
    fn packed_padding_merge_matches_sample_reference() -> Result<(), PaddingMarkError> {
        for samples in [1, 2, 63, 64, 65, 127, 128, 129, 257] {
            for offset in 0..=129 {
                for pattern in 0..4 {
                    let mut source = StoredPaddingMask::new(samples);
                    for index in 0..samples {
                        let marked = match pattern {
                            0 => false,
                            1 => index == samples - 1,
                            2 => index % 7 == 0,
                            _ => true,
                        };
                        if marked {
                            source.try_mark(index)?;
                        }
                    }
                    for extra in [0, 3] {
                        let mut actual = StoredPaddingMask::new(offset + samples + extra);
                        actual.try_mark(0)?;
                        let mut expected = actual.clone();
                        reference_merge(&mut expected, &source, offset)?;
                        actual.or_from(&source, offset)?;
                        assert_eq!(
                            actual, expected,
                            "samples={samples} offset={offset} pattern={pattern}"
                        );
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn packed_padding_merge_is_transactional_on_invalid_range() -> Result<(), PaddingMarkError> {
        let mut source = StoredPaddingMask::new(65);
        source.try_mark(64)?;
        let mut destination = StoredPaddingMask::new(128);
        destination.try_mark(1)?;
        let before = destination.clone();
        assert!(destination.or_from(&source, 64).is_err());
        assert!(destination.or_from(&source, usize::MAX).is_err());
        assert_eq!(destination, before);

        let empty = StoredPaddingMask::new(65);
        let mut destination = StoredPaddingMask::new(128);
        destination.or_from(&empty, usize::MAX)?;
        assert!(destination.is_empty());
        Ok(())
    }

    #[test]
    fn fill_marked_writes_exactly_the_marked_samples() -> Result<(), PaddingMarkError> {
        for samples in [0, 1, 63, 64, 65, 130] {
            let marked = [0, 1, 62, 63, 64, 65, 127, 128, 129];
            let mut mask = StoredPaddingMask::new(samples);
            let mut values: Vec<i32> = (0..samples as i32).collect();
            mask.fill_marked(&mut values, -1);
            assert_eq!(values, (0..samples as i32).collect::<Vec<_>>());
            for &index in marked.iter().filter(|&&index| index < samples) {
                mask.try_mark(index)?;
            }
            // A slice shorter than the mask ignores marks past its end.
            mask.clone().into_shared().fill_marked(&mut values, -1);
            for (index, &value) in values.iter().enumerate() {
                let expected = if marked.contains(&index) {
                    -1
                } else {
                    index as i32
                };
                assert_eq!(value, expected, "{samples} samples, index {index}");
            }
            let mut short = vec![7_u8; samples / 2];
            mask.fill_marked(&mut short, 0);
            assert!(short
                .iter()
                .enumerate()
                .all(|(i, &v)| v == u8::from(!marked.contains(&i)) * 7));
        }
        Ok(())
    }

    #[test]
    #[ignore = "same-runner release comparison"]
    fn packed_padding_merge_release_comparison() -> anyhow::Result<()> {
        use std::{fmt::Write as _, hint::black_box, time::Instant};

        let samples = 513 * 513;
        let mut report = String::from("pattern,offset,samples,baseline_ns,candidate_ns\n");
        for (pattern, stride) in [("sparse", 127), ("dense", 1)] {
            let mut source = StoredPaddingMask::new(samples);
            for index in (0..samples).step_by(stride) {
                source.try_mark(index)?;
            }
            for offset in [1, 63, 64] {
                let mut baseline = Vec::new();
                let mut candidate = Vec::new();
                for repetition in 0..11 {
                    let mut expected = StoredPaddingMask::new(samples + offset);
                    let mut actual = StoredPaddingMask::new(samples + offset);
                    expected.try_mark(0)?;
                    actual.try_mark(0)?;
                    let run_baseline = |destination: &mut StoredPaddingMask| {
                        let start = Instant::now();
                        let destination = black_box(destination);
                        let source = black_box(&source);
                        if offset.is_multiple_of(WORD_BITS) {
                            destination.ensure_words()?;
                            let word = offset / WORD_BITS;
                            for (index, bits) in source.words().iter().copied().enumerate() {
                                destination.words[word + index] |= bits;
                            }
                        } else {
                            reference_merge(destination, source, offset)?;
                        }
                        Ok::<_, PaddingMarkError>(start.elapsed().as_nanos())
                    };
                    let run_candidate = |destination: &mut StoredPaddingMask| {
                        let start = Instant::now();
                        black_box(destination).or_from(black_box(&source), offset)?;
                        Ok::<_, PaddingMarkError>(start.elapsed().as_nanos())
                    };
                    let (before, after) = if repetition % 2 == 0 {
                        (run_baseline(&mut expected)?, run_candidate(&mut actual)?)
                    } else {
                        let after = run_candidate(&mut actual)?;
                        (run_baseline(&mut expected)?, after)
                    };
                    assert_eq!(actual, expected);
                    baseline.push(before);
                    candidate.push(after);
                }
                baseline.sort_unstable();
                candidate.sort_unstable();
                let before = baseline[5];
                let after = candidate[5];
                writeln!(report, "{pattern},{offset},{samples},{before},{after}")?;
            }
        }
        std::fs::write(std::env::var("RITK_PADDING_MERGE_COMPARISON")?, report)?;
        Ok(())
    }

    #[test]
    fn finalized_padding_shares_and_detaches() -> Result<(), PaddingMarkError> {
        let empty = StoredPaddingMask::new(129).into_shared();
        assert!(empty.shared_words.is_none());
        assert!(empty.is_empty());

        let mut owned = StoredPaddingMask::new(129);
        owned.try_mark(128)?;
        let ptr = owned.words().as_ptr();
        let shared = owned.into_shared();
        assert_eq!(shared.words().as_ptr(), ptr);
        let mut clone = shared.clone();
        assert_eq!(clone.words().as_ptr(), ptr);
        assert!(clone.try_mark(129).is_err());
        assert_eq!(clone.words().as_ptr(), ptr);
        clone.try_mark(1)?;
        assert_ne!(clone.words().as_ptr(), ptr);
        assert_eq!(clone.is_padding(128), Some(true));
        assert_eq!(clone.is_padding(1), Some(true));
        assert_eq!(shared.is_padding(1), Some(false));

        let mut source = StoredPaddingMask::new(65);
        source.try_mark(64)?;
        let source = source.into_shared();
        let mut destination = shared.clone();
        assert!(destination.or_from(&source, 65).is_err());
        assert_eq!(destination.words().as_ptr(), ptr);
        destination.or_from(&source, 1)?;
        assert_eq!(destination.is_padding(65), Some(true));
        assert_eq!(shared.is_padding(65), Some(false));
        assert_eq!(clone.clone().into_shared(), clone);
        let mut sole_owner = shared;
        sole_owner.try_mark(2)?;
        assert_eq!(sole_owner.words().as_ptr(), ptr);
        assert_eq!(sole_owner.is_padding(128), Some(true));
        assert_eq!(sole_owner.is_padding(2), Some(true));
        Ok(())
    }

    #[test]
    #[ignore = "isolated process memory comparison"]
    fn finalized_padding_process_memory() -> anyhow::Result<()> {
        let mut mask = StoredPaddingMask::new(512 * 512 * 300);
        for index in (0..mask.samples).step_by(127) {
            mask.try_mark(index)?;
        }
        let shared = match std::env::var("RITK_MASK_STORAGE")?.as_str() {
            "owned" => false,
            "shared" => true,
            _ => anyhow::bail!("unknown mask storage"),
        };
        if shared {
            mask = mask.into_shared();
        }
        let copies = std::array::from_fn::<_, 4, _>(|_| mask.clone());
        for copy in std::hint::black_box(&copies) {
            assert_eq!(copy.words().as_ptr() == mask.words().as_ptr(), shared);
            assert_eq!(copy, &mask);
        }
        Ok(())
    }

    #[test]
    #[ignore = "same-runner release comparison"]
    fn finalized_padding_release_comparison() -> anyhow::Result<()> {
        use std::{fmt::Write as _, hint::black_box, time::Instant};

        let samples = 512 * 512 * 300;
        let mut owned = StoredPaddingMask::new(samples);
        for index in (0..samples).step_by(127) {
            owned.try_mark(index)?;
        }
        let shared = owned.clone().into_shared();
        assert_eq!(owned, shared);
        let mut report = String::from("mode,baseline_ns,candidate_ns\n");
        for mode in ["clone4", "read"] {
            let mut baseline = Vec::new();
            let mut candidate = Vec::new();
            for repetition in 0..9 {
                let measure = |mask: &StoredPaddingMask| {
                    let start = Instant::now();
                    let checksum: usize = if mode == "clone4" {
                        let copies: Vec<_> = (0..4).map(|_| black_box(mask).clone()).collect();
                        black_box(&copies);
                        copies
                            .iter()
                            .map(|copy| usize::from(copy.is_padding(0) == Some(true)))
                            .sum()
                    } else {
                        (0..262_144)
                            .map(|i| {
                                usize::from(
                                    black_box(mask).is_padding(i * 127 % samples) == Some(true),
                                )
                            })
                            .sum()
                    };
                    (start.elapsed().as_nanos(), checksum)
                };
                let (before, after) = if repetition % 2 == 0 {
                    (measure(&owned), measure(&shared))
                } else {
                    let after = measure(&shared);
                    (measure(&owned), after)
                };
                assert_eq!(before.1, after.1);
                baseline.push(before.0);
                candidate.push(after.0);
            }
            baseline.sort_unstable();
            candidate.sort_unstable();
            writeln!(report, "{mode},{},{}", baseline[4], candidate[4])?;
        }
        let clones: Vec<_> = (0..4).map(|_| shared.clone()).collect();
        assert!(clones
            .iter()
            .all(|copy| copy.words().as_ptr() == shared.words().as_ptr()));
        std::fs::write(std::env::var("RITK_PADDING_SHARE_COMPARISON")?, report)?;
        Ok(())
    }
}
