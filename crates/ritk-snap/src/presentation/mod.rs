//! Format-neutral presentation outputs for RITK viewer hosts.
//!
//! The viewer owns decoding, geometry and display transforms. This module
//! converts those validated results into bounded pixels and translates host
//! input into typed events that Métis can use without receiving DICOM state.

mod actions;
#[cfg(any(target_arch = "wasm32", test))]
pub(crate) mod browser_coordinates;
#[cfg(any(target_arch = "wasm32", test))]
mod browser_policy;
#[cfg(not(target_arch = "wasm32"))]
mod capture;
mod events;
mod frame;
mod framebuffer_rgba;
mod layout;
mod snapshot;
#[cfg(any(target_arch = "wasm32", test))]
mod viewport;
mod web_keys;

#[cfg(target_arch = "wasm32")]
mod web;

#[cfg(not(target_arch = "wasm32"))]
mod native;
mod native_session;

pub use actions::{
    ActionDispatchError, PointerDelta, PointerGesture, PresentationDispatcher, ViewerAction,
    ViewportPoint, WheelDelta,
};
pub use events::{
    AccessibilityAction, AccessibilityActionRequest, CompositionPhase, PointerButton,
    PresentationEvent, PresentationModifiers, MAX_ACCESSIBILITY_VALUE_BYTES, MAX_COMPOSITION_UNITS,
    MAX_PRESENTATION_EVENTS,
};
#[cfg(not(target_arch = "wasm32"))]
pub(crate) use frame::labels::compose as compose_label_pixel;
pub use frame::{PresentationFrame, PresentationSpacing};
pub(crate) use layout::{PaneLayout, PaneRole};
pub use snapshot::{AnnotationKind, AnnotationSummary, PresentationSnapshot};

#[cfg(target_arch = "wasm32")]
pub use web::{WebCanvasInputError, WebCanvasPresenter};

#[cfg(not(target_arch = "wasm32"))]
pub use native::translate_native_events;
#[cfg(windows)]
pub use native::{run_native_frame, NativeFrameOutcome};
#[cfg(not(target_arch = "wasm32"))]
pub(crate) use native_session::run_native_session;
#[cfg(not(target_arch = "wasm32"))]
pub use native_session::run_review;
#[cfg(not(target_arch = "wasm32"))]
pub use native_session::run_study_plan;
#[cfg(not(target_arch = "wasm32"))]
pub use native_session::{
    run_native_comparison_viewer, run_native_fusion_viewer, run_native_patient_viewer,
    run_native_responsive_viewer, run_native_viewer, NativeViewerOutcome,
};
