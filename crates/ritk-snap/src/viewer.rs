//! Viewer navigation state.

use crate::render::{FileWindow, WindowLevel};
use serde::de::Error as _;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

/// Navigation state for a volume viewer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ViewerState {
    /// Current slice index along the depth axis.
    pub slice_index: usize,
    /// Window centre and width. Absent until a study or preset supplies one.
    pub window: Option<FileWindow>,
}

impl ViewerState {
    /// Create a default state at the first slice.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            slice_index: 0,
            window: None,
        }
    }

    /// Display window, using the unsigned 8-bit default when none is stored.
    #[must_use]
    pub fn file_window(self) -> FileWindow {
        self.window.unwrap_or_else(default_file_window)
    }

    /// Window passed to a renderer. This is the numeric boundary.
    #[must_use]
    pub fn window_level(self) -> WindowLevel {
        self.file_window().window_level()
    }

    /// Centre and width for a control that edits the two numbers separately.
    #[must_use]
    pub fn display_components(self) -> (f32, f32) {
        let window = self.file_window();
        (window.center, window.width.get())
    }
}

impl Default for ViewerState {
    fn default() -> Self {
        Self::new()
    }
}

/// Default window centre used when no explicit value is present.
pub(crate) const DEFAULT_WINDOW_CENTER: f32 = 128.0;

/// Default window width used when no explicit value is present.
pub(crate) const DEFAULT_WINDOW_WIDTH: f32 = 256.0;

/// Unsigned 8-bit window used when viewer state has not chosen one.
#[must_use]
pub(crate) fn default_file_window() -> FileWindow {
    const WINDOW: FileWindow =
        match FileWindow::try_new(DEFAULT_WINDOW_CENTER, DEFAULT_WINDOW_WIDTH) {
            Some(window) => window,
            None => panic!("default display window width is at least 1"),
        };
    WINDOW
}

impl Serialize for ViewerState {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        use serde::ser::SerializeStruct;
        let mut state = serializer.serialize_struct("ViewerState", 3)?;
        state.serialize_field("slice_index", &self.slice_index)?;
        let center = self.window.map(|window| window.center);
        let width = self.window.map(|window| window.width.get());
        state.serialize_field("window_center", &center)?;
        state.serialize_field("window_width", &width)?;
        state.end()
    }
}

impl<'de> Deserialize<'de> for ViewerState {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        #[derive(Deserialize)]
        struct Wire {
            slice_index: usize,
            window_center: Option<f32>,
            window_width: Option<f32>,
        }

        let wire = Wire::deserialize(deserializer)?;
        let window =
            match (wire.window_center, wire.window_width) {
                (None, None) => None,
                (center, width) => {
                    let center = center.unwrap_or(DEFAULT_WINDOW_CENTER);
                    let width = width.unwrap_or(DEFAULT_WINDOW_WIDTH);
                    // The older render boundary tolerated non-positive widths via
                    // its unit-width fallback. Keep accepting those saved sessions.
                    let width = if width <= 0.0 { 1.0 } else { width };
                    Some(FileWindow::try_display(center, width).ok_or_else(|| {
                        D::Error::custom("window center and width must be finite")
                    })?)
                }
            };
        Ok(Self {
            slice_index: wire.slice_index,
            window,
        })
    }
}
