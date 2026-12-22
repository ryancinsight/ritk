//! Apply one input segment using the layout visible at batch admission.
use super::super::routing::{EventRoute, RoutedBatch};
use super::{
    NativeViewerError, NativeViewerSession, PanelRouteMap, PresentationEvent,
    ViewerActionDisposition,
};

impl NativeViewerSession {
    pub(super) fn apply_viewer_event_segment(
        &mut self,
        events: &[PresentationEvent],
        routes: &[EventRoute],
        panel_routes: &PanelRouteMap,
        routed: &RoutedBatch,
    ) -> std::result::Result<ViewerActionDisposition, NativeViewerError> {
        self.apply_events(
            events,
            routes,
            panel_routes,
            routed.view_mappings(),
            routed.layout,
        )
    }
}
