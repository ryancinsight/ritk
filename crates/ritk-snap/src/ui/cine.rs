//! Cine playback timing state for slice navigation.
//!
//! Keeps frame-rate timing logic isolated from app-shell rendering code.

/// Playback state for cine loop over the active axis.
#[derive(Debug, Clone, PartialEq)]
pub struct CinePlayback {
    /// True while playback is active.
    pub enabled: bool,
    /// Target frames per second. Clamped to [1, 60].
    pub fps: f32,
    last_tick_seconds: Option<f64>,
}

impl Default for CinePlayback {
    fn default() -> Self {
        Self {
            enabled: false,
            fps: 12.0,
            last_tick_seconds: None,
        }
    }
}

impl CinePlayback {
    /// Toggle playback and clear the timing anchor for the next host tick.
    ///
    /// Hosts own their clock. Clearing the anchor prevents a toggle from
    /// converting the time elapsed before activation into an artificial burst
    /// of slice advances.
    pub fn toggle(&mut self) -> bool {
        if self.enabled {
            self.stop();
            false
        } else {
            self.enabled = true;
            self.last_tick_seconds = None;
            true
        }
    }

    /// Enable or disable playback at the current wall-clock time.
    pub fn set_enabled(&mut self, enabled: bool, now_seconds: f64) {
        if enabled {
            self.enabled = true;
            self.last_tick_seconds = Some(now_seconds);
        } else {
            self.stop();
        }
    }

    /// Stop playback and clear accumulated timing state.
    pub fn stop(&mut self) {
        self.enabled = false;
        self.last_tick_seconds = None;
    }

    /// Update FPS while preserving bounded domain.
    pub fn set_fps(&mut self, fps: f32) {
        let next = fps.clamp(1.0, 60.0);
        if self.fps.to_bits() != next.to_bits() {
            self.fps = next;
            self.last_tick_seconds = None;
        }
    }

    /// Restore state from a saved session.
    pub fn restore(&mut self, enabled: bool, fps: f32) {
        self.fps = fps.clamp(1.0, 60.0);
        self.enabled = enabled;
        self.last_tick_seconds = None;
    }

    /// Return the number of frame steps that should be advanced at `now_seconds`.
    ///
    /// Advance at most 64 frames. If more complete frames are due, discard
    /// the backlog and start the next frame period at this host timestamp.
    pub fn consume_steps(&mut self, now_seconds: f64) -> u32 {
        if !self.enabled {
            return 0;
        }

        let frame_dt = 1.0 / f64::from(self.fps.clamp(1.0, 60.0));
        let Some(last) = self.last_tick_seconds else {
            self.last_tick_seconds = Some(now_seconds);
            return 0;
        };

        let elapsed = (now_seconds - last).max(0.0);
        if elapsed < frame_dt {
            return 0;
        }

        let steps = (elapsed / frame_dt).floor() as u32;
        const MAX_STEPS: u32 = 64;
        // At or below the cap, consuming floor(elapsed / frame_dt) periods
        // preserves the fractional remainder. Above it, advancing only the
        // returned steps would leave whole frames due on the next repaint.
        self.last_tick_seconds = Some(if steps > MAX_STEPS {
            now_seconds
        } else {
            last + f64::from(steps) * frame_dt
        });
        steps.min(MAX_STEPS)
    }
}

#[cfg(test)]
mod tests {
    use super::CinePlayback;

    #[test]
    fn default_is_paused_with_12_fps() {
        let cine = CinePlayback::default();
        assert!(!cine.enabled);
        assert_eq!(cine.fps, 12.0);
    }

    #[test]
    fn consume_steps_returns_zero_while_paused() {
        let mut cine = CinePlayback::default();
        assert_eq!(cine.consume_steps(10.0), 0);
    }

    #[test]
    fn consume_steps_advances_on_frame_boundary() {
        let mut cine = CinePlayback::default();
        cine.set_fps(10.0);
        cine.set_enabled(true, 0.0);

        assert_eq!(cine.consume_steps(0.09), 0);
        assert_eq!(cine.consume_steps(0.10), 1);
        assert_eq!(cine.consume_steps(0.31), 2);
    }

    #[test]
    fn consume_steps_caps_large_catch_up() {
        let mut cine = CinePlayback::default();
        cine.set_fps(60.0);
        cine.set_enabled(true, 0.0);

        let steps = cine.consume_steps(10.0);
        assert_eq!(steps, 64);
    }

    #[test]
    fn cine_pause_discards_only_excess_whole_frames() {
        let _trace = crate::tests::trace();
        // A dyadic period makes the exact cap and both adjacent timestamps
        // representable. A 64.5-frame tick must retain its half-frame phase.
        for (pause, due) in [(64.5 / 16.0, 65.0_f64 / 16.0), (65.5 / 16.0, 66.5 / 16.0)] {
            let _case = tracing::info_span!("cine", pause, due).entered();
            let mut cine = tracing::info_span!("arrange").in_scope(|| {
                let mut cine = CinePlayback::default();
                cine.set_fps(16.0);
                cine.set_enabled(true, 0.0);
                cine
            });
            let steps = tracing::info_span!("act").in_scope(|| {
                [pause, pause, due.next_down(), due, due.next_up()].map(|t| cine.consume_steps(t))
            });
            tracing::info_span!("assert").in_scope(|| assert_eq!(steps, [64, 0, 0, 1, 0]));
        }
    }

    #[test]
    fn toggle_starts_from_the_next_host_timestamp() {
        let mut cine = CinePlayback::default();
        assert!(cine.toggle());
        assert!(cine.enabled);
        assert_eq!(cine.consume_steps(100.0), 0);
        assert!(!cine.toggle());
        assert!(!cine.enabled);
    }

    #[test]
    fn set_fps_clamps_to_supported_range() {
        let mut cine = CinePlayback::default();
        cine.set_fps(0.5);
        assert_eq!(cine.fps, 1.0);
        cine.set_fps(120.0);
        assert_eq!(cine.fps, 60.0);
    }

    #[test]
    fn changing_fps_restarts_timing_anchor() {
        let mut cine = CinePlayback::default();
        cine.set_enabled(true, 0.0);
        cine.set_fps(24.0);
        assert_eq!(cine.consume_steps(0.0), 0);
        assert_eq!(cine.consume_steps(1.0 / 24.0), 1);
    }
}
