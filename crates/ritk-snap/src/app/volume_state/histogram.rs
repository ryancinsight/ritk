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
mod native {
    #[cfg(test)]
    mod phases;

    use super::{measure, Histogram};
    use crate::app::{load_tasks::LoadCancellation, SnapApp};
    use crate::LoadedVolume;
    use std::sync::Arc;

    /// Dropping the receiver retires this population. A cancelled calculation
    /// cannot reach the new cache even if it finishes concurrently with drop.
    struct CancelOnDrop(LoadCancellation);
    impl Drop for CancelOnDrop {
        fn drop(&mut self) {
            self.0.cancel();
        }
    }

    pub(crate) struct Job {
        _cancel: CancelOnDrop,
        handle: moirai::TaskHandle<Option<Histogram>>,
    }

    impl SnapApp {
        /// Move only shared ownership of samples and packed mask words to a
        /// worker. The first image does not depend on either histogram pass.
        pub(crate) fn load_interactive(&mut self, mut volume: LoadedVolume, status: String) {
            volume.padding = volume.padding.into_shared();
            self.install_volume(volume, status);
            self.refresh_histogram();
        }

        /// A phase change keeps the grid but replaces the measured population.
        /// Retire both completed bins and the previous worker before dispatch.
        pub(in crate::app) fn refresh_histogram(&mut self) {
            self.histogram_job = None;
            self.cached_histogram = None;
            let Some(volume) = self.loaded.as_ref() else {
                return;
            };
            let padding = volume.padding.clone();
            let data = Arc::clone(&volume.data);
            let token = LoadCancellation::default();
            self.histogram_job = Some(Job {
                _cancel: CancelOnDrop(token.clone()),
                handle: moirai::global().spawn_blocking(move || {
                    let samples = data.iter().copied().take_while(|_| !token.is_cancelled());
                    measure(samples, &padding)
                }),
            });
        }

        pub(crate) fn poll_histogram(&mut self) -> bool {
            if !self
                .histogram_job
                .as_ref()
                .is_some_and(|job| job.handle.is_finished())
            {
                return false;
            }
            let job = self.histogram_job.take().expect("finished histogram");
            match job.handle.join() {
                Some(Ok(histogram)) => {
                    self.cached_histogram = histogram;
                    self.cached_histogram.is_some()
                }
                _ => {
                    self.status_message = "Volume histogram worker failed.".into();
                    true
                }
            }
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) use native::Job;
