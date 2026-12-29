#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::presentation::native_session) enum Menu {
    File,
    View,
    #[cfg(not(target_arch = "wasm32"))]
    Fusion,
    #[cfg(not(target_arch = "wasm32"))]
    FusionPalette,
    Tools,
    Window,
    Display,
    Labels(usize),
    Anonymize,
    AdvancedAnonymize,
    GridPicker,
}

impl Menu {
    pub(super) fn tab(self) -> Self {
        match self {
            #[cfg(not(target_arch = "wasm32"))]
            Self::Fusion | Self::FusionPalette => Self::View,
            Self::AdvancedAnonymize => Self::Anonymize,
            other => other,
        }
    }
}
