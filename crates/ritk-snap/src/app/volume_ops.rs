//! DICOM series scanning and loading methods.

#[cfg(not(target_arch = "wasm32"))]
use tracing::error;

use super::state::SnapApp;

impl SnapApp {
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn process_pending_loads(&mut self) {
        if let Some(input) = self.pending_load.take() {
            self.queue_primary(input);
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn primary_load_active(&self) -> bool {
        self.pending_load.is_some() || self.load_tasks[0].is_some()
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn queue_primary(&mut self, input: super::volume_input::VolumeInput) {
        self.queue_load(super::load_tasks::LoadTarget::Primary, input);
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn queue_load(
        &mut self,
        target: super::load_tasks::LoadTarget,
        input: super::volume_input::VolumeInput,
    ) {
        let slot = match target {
            super::load_tasks::LoadTarget::Primary => 0,
        };
        let Some(generation) = self.load_generations[slot].checked_add(1) else {
            self.report_load_error(target, "load generation exhausted".to_owned());
            return;
        };
        self.load_generations[slot] = generation;
        if let Some(task) = self.load_tasks[slot].take() {
            task.cancellation.cancel();
        }
        self.load_tasks[slot] = Some(super::load_tasks::LoadTask::spawn(
            target,
            self.load_generations[slot],
            input,
        ));
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn poll_load_tasks(&mut self) {
        for slot in 0..self.load_tasks.len() {
            let finished = self.load_tasks[slot]
                .as_ref()
                .is_some_and(|task| task.handle.is_finished());
            if !finished {
                continue;
            }
            let Some(task) = self.load_tasks[slot].take() else {
                continue;
            };
            self.publish_task(slot, task);
        }
    }

    #[cfg(all(test, not(target_arch = "wasm32")))]
    pub(crate) fn wait_for_load_tasks(&mut self) {
        for slot in 0..self.load_tasks.len() {
            let Some(task) = self.load_tasks[slot].take() else {
                continue;
            };
            self.publish_task(slot, task);
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn publish_task(&mut self, slot: usize, task: super::load_tasks::LoadTask) {
        let result = task.handle.join();
        if task.generation != self.load_generations[slot] {
            return;
        }
        let Some(result) = result else {
            self.report_load_error(task.target, "load task returned no result".to_owned());
            return;
        };
        match result {
            Ok(Ok(volume)) => self.publish_loaded(task.target, volume),
            Ok(Err(error)) => self.report_load_error(task.target, format!("{error:#}")),
            Err(error) => self.report_load_error(task.target, error.to_string()),
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn cancel_load_tasks(&mut self) {
        for task in self.load_tasks.iter().flatten() {
            task.cancellation.cancel();
        }
        self.load_tasks = std::array::from_fn(|_| None);
        self.pending_load = None;

        for generation in &mut self.load_generations {
            *generation = next_generation(*generation);
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn publish_loaded(
        &mut self,
        target: super::load_tasks::LoadTarget,
        volume: crate::LoadedVolume,
    ) {
        match target {
            super::load_tasks::LoadTarget::Primary => {
                let message = format!("Loaded volume — shape {:?}", volume.shape);
                self.load_interactive(volume, message);
            }
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn report_load_error(&mut self, target: super::load_tasks::LoadTarget, error: String) {
        let message = match target {
            super::load_tasks::LoadTarget::Primary => format!("Volume load failed: {error}"),
        };
        error!("{message}");
        self.status_message = message;
    }

    /// Decode completely before replacing primary state.
    #[cfg(all(test, not(target_arch = "wasm32")))]
    pub(crate) fn load_primary(&mut self, input: super::volume_input::VolumeInput) {
        match input.load() {
            Ok(volume) => {
                let message = format!("Loaded volume — shape {:?}", volume.shape);
                self.load_volume(volume, message);
            }
            Err(error) => {
                self.status_message = format!("Volume load failed: {error:#}");
                error!("{}", self.status_message);
            }
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn next_generation(generation: u64) -> u64 {
    generation.saturating_add(1)
}
