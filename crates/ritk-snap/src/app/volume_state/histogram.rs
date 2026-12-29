//! A histogram belongs to one volume. Both passes see the same measured
//! samples. An empty or constant population has no display interval.
use crate::render::histogram::{measured_histogram, Histogram};
use ritk_io::StoredPaddingMask;

pub(super) fn measure(
    samples: impl Iterator<Item = f32> + Clone,
    padding: &StoredPaddingMask,
) -> Option<Histogram> {
    if padding.is_empty() {
        return measured_histogram(samples, 256);
    }
    let measured = samples
        .enumerate()
        .filter_map(|(index, sample)| (padding.is_padding(index) != Some(true)).then_some(sample));
    measured_histogram(measured, 256)
}

#[cfg(target_arch = "wasm32")]
impl crate::app::SnapApp {
    pub(in crate::app) fn refresh_histogram(&mut self) {
        self.cached_histogram = self
            .loaded
            .as_ref()
            .and_then(|volume| measure(volume.data.iter().copied(), &volume.padding));
    }
}

#[cfg(not(target_arch = "wasm32"))]
mod native;

#[cfg(not(target_arch = "wasm32"))]
pub(crate) use native::Job;
