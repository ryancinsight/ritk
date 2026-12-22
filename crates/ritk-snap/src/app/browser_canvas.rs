//! Browser canvas state and presentation metadata for the RITK viewer.

use super::browser_geometry::PhysicalCanvasAspect;
use super::browser_semantics::BrowserCanvasSemantics;
use crate::presentation::{PaneLayout, PaneRole, PresentationFrame, WebCanvasPresenter};
use crate::render::ProjectionStatistic;
use moirai_pal::wasm::{WebDocument, WebElement};

pub(super) struct BrowserCanvas {
    presenter: WebCanvasPresenter,
    element: WebElement,
    last_semantics: Option<BrowserCanvasSemantics>,
    last_physical_aspect: Option<PhysicalCanvasAspect>,
    frame_generation: u64,
}

impl BrowserCanvas {
    pub(super) fn from_id(id: &str) -> std::io::Result<Self> {
        let presenter = WebCanvasPresenter::from_canvas_id_with_input(id)?;
        Self::from_presenter(id, presenter)
    }

    pub(super) async fn from_id_gpu(id: &str) -> std::io::Result<Self> {
        let presenter = WebCanvasPresenter::from_canvas_id_gpu_with_input(id).await?;
        Self::from_presenter(id, presenter)
    }

    pub(super) fn from_id_without_input(id: &str) -> std::io::Result<Self> {
        let presenter = WebCanvasPresenter::from_canvas_id(id)?;
        Self::from_presenter(id, presenter)
    }

    pub(super) async fn from_id_gpu_without_input(id: &str) -> std::io::Result<Self> {
        let presenter = WebCanvasPresenter::from_canvas_id_gpu(id).await?;
        Self::from_presenter(id, presenter)
    }

    fn from_presenter(id: &str, presenter: WebCanvasPresenter) -> std::io::Result<Self> {
        let document = WebDocument::current()?;
        let element = document.get_element_by_id(id).ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::NotFound,
                "browser canvas element disappeared during setup",
            )
        })?;
        // Keyboard events target the focused canvas; make the retained
        // presentation surface keyboard-focusable at the RITK boundary.
        element.set_attribute("tabindex", "0")?;
        Ok(Self {
            presenter,
            element,
            last_semantics: None,
            last_physical_aspect: None,
            frame_generation: 0,
        })
    }

    pub(super) fn listener_count(&self) -> usize {
        self.presenter.listener_count()
    }

    pub(super) fn set_pane_metadata(
        &self,
        layout: PaneLayout,
        role: PaneRole,
        visible: bool,
        index: usize,
    ) -> std::io::Result<()> {
        self.element
            .set_attribute("data-ritk-pane-layout", layout.label())?;
        self.element
            .set_attribute("data-ritk-pane-role", role.label())?;
        self.element
            .set_attribute("data-ritk-pane-index", &index.to_string())?;
        self.element.set_attribute(
            "data-ritk-pane-visible",
            if visible { "true" } else { "false" },
        )?;
        let (column, row) = match (layout, role) {
            (PaneLayout::Single, _) | (PaneLayout::Dual, PaneRole::Axis(0)) => (1, 1),
            (PaneLayout::Dual, PaneRole::Axis(1)) => (2, 1),
            (PaneLayout::Quad, PaneRole::Axis(0)) => (1, 1),
            (PaneLayout::Quad, PaneRole::Axis(1)) => (2, 1),
            (PaneLayout::Quad, PaneRole::Axis(2)) => (1, 2),
            (PaneLayout::Quad, PaneRole::Projection) => (2, 2),
            (_, PaneRole::Axis(_)) | (_, PaneRole::Projection) => (1, 1),
        };
        self.element
            .set_style_property("grid-column", &column.to_string())?;
        self.element
            .set_style_property("grid-row", &row.to_string())?;
        self.element.set_style_property("min-width", "0")?;
        self.element.set_style_property("min-height", "0")?;
        self.element
            .set_style_property("display", if visible { "block" } else { "none" })?;
        Ok(())
    }

    pub(super) fn set_responsive_sizing(&self) -> std::io::Result<()> {
        // Responsive panes are grid tracks. The generic aspect publisher uses
        // an auto height for fixed gallery canvases; responsive tracks instead
        // need both dimensions definite so the browser keeps every pane inside
        // the container and the canvas object-fit preserves physical aspect.
        self.element.set_style_property("width", "100%")?;
        self.element.set_style_property("height", "100%")
    }

    pub(super) fn take_events(
        &self,
    ) -> Result<
        Box<[crate::presentation::PresentationEvent]>,
        crate::presentation::WebCanvasInputError,
    > {
        self.presenter.take_events()
    }

    /// Counts newly rendered frames only after their canvas upload succeeds.
    /// Cached animation-frame uploads do not establish repaint evidence.
    pub(super) fn present_rendered_frame(
        &mut self,
        frame: &PresentationFrame,
    ) -> std::io::Result<()> {
        let generation = self
            .frame_generation
            .checked_add(1)
            .ok_or_else(|| std::io::Error::other("browser rendered-frame generation exhausted"))?;
        self.presenter.present(frame)?;
        self.element
            .set_attribute("data-ritk-frame-generation", &generation.to_string())?;
        self.frame_generation = generation;
        Ok(())
    }

    pub(super) fn publish_semantics(
        &mut self,
        semantics: BrowserCanvasSemantics,
        physical_aspect: Option<PhysicalCanvasAspect>,
    ) -> std::io::Result<()> {
        self.publish_physical_aspect(physical_aspect)?;
        if self.last_semantics == Some(semantics) {
            return Ok(());
        }
        let axis = semantics.axis().to_string();
        let slice_index = semantics.slice_index().to_string();
        let slice_count = semantics.slice_count().to_string();
        let (width, height) = semantics.frame_dimensions_or_zero();
        let width = width.to_string();
        let height = height.to_string();
        let cine_enabled = semantics.cine_enabled_value();
        let cine_fps = semantics.cine_fps_value();
        let window_center = semantics.window_center_value();
        let window_width = semantics.window_width_value();
        let window_preset_index = semantics.window_preset_index_value();
        let active_tool_index = semantics.active_tool_index_value();
        let annotation_count = semantics.annotation_count_value();
        let last_annotation_value = semantics.last_annotation_value();
        let linked_cursor = semantics.linked_cursor_value();
        self.element
            .set_attribute("data-ritk-load-state", semantics.load_state_value())?;
        self.element
            .set_attribute("data-ritk-frame-state", semantics.frame_state_value())?;
        self.element.set_attribute("data-ritk-axis", &axis)?;
        self.element
            .set_attribute("data-ritk-slice-index", &slice_index)?;
        self.element
            .set_attribute("data-ritk-slice-count", &slice_count)?;
        self.element
            .set_attribute("data-ritk-frame-width", &width)?;
        self.element
            .set_attribute("data-ritk-frame-height", &height)?;
        self.element
            .set_attribute("data-ritk-cine-enabled", cine_enabled)?;
        self.element
            .set_attribute("data-ritk-cine-fps", &cine_fps)?;
        self.element
            .set_attribute("data-ritk-window-center", &window_center)?;
        self.element
            .set_attribute("data-ritk-window-width", &window_width)?;
        self.element
            .set_attribute("data-ritk-window-preset-index", &window_preset_index)?;
        self.element
            .set_attribute("data-ritk-voi", semantics.voi_value())?;
        self.element
            .set_attribute("data-ritk-active-tool-index", &active_tool_index)?;
        self.element
            .set_attribute("data-ritk-active-tool", semantics.active_tool_name())?;
        self.element
            .set_attribute("data-ritk-annotation-count", &annotation_count)?;
        self.element.set_attribute(
            "data-ritk-last-annotation-kind",
            semantics.last_annotation_kind_value(),
        )?;
        self.element
            .set_attribute("data-ritk-last-annotation-value", &last_annotation_value)?;
        self.element.set_attribute(
            "data-ritk-crosshair-visible",
            semantics.crosshair_visible_value(),
        )?;
        self.element
            .set_attribute("data-ritk-linked-cursor", &linked_cursor)?;
        self.element
            .set_attribute("data-ritk-view-flip-h", semantics.view_flip_h_value())?;
        self.element
            .set_attribute("data-ritk-view-flip-v", semantics.view_flip_v_value())?;
        self.element
            .set_attribute("data-ritk-view-rotation", semantics.view_rotation_value())?;
        self.last_semantics = Some(semantics);
        Ok(())
    }

    pub(super) fn publish_projection(
        &mut self,
        loaded: bool,
        frame: Option<&PresentationFrame>,
        statistic: ProjectionStatistic,
        physical_aspect: Option<PhysicalCanvasAspect>,
    ) -> std::io::Result<()> {
        self.publish_physical_aspect(physical_aspect)?;
        let (width, height) = frame
            .map(|frame| (frame.width(), frame.height()))
            .unwrap_or((0, 0));
        self.element.set_attribute("data-ritk-role", "projection")?;
        self.element.set_attribute(
            "data-ritk-load-state",
            if loaded { "ready" } else { "empty" },
        )?;
        self.element.set_attribute(
            "data-ritk-frame-state",
            if frame.is_some() {
                "presented"
            } else {
                "empty"
            },
        )?;
        self.element
            .set_attribute("data-ritk-projection-statistic", statistic.label())?;
        self.element
            .set_attribute("data-ritk-frame-width", &width.to_string())?;
        self.element
            .set_attribute("data-ritk-frame-height", &height.to_string())?;
        Ok(())
    }

    fn publish_physical_aspect(
        &mut self,
        physical_aspect: Option<PhysicalCanvasAspect>,
    ) -> std::io::Result<()> {
        let Some(physical_aspect) = physical_aspect else {
            return Ok(());
        };
        if self.last_physical_aspect == Some(physical_aspect) {
            return Ok(());
        }
        let value = physical_aspect.attribute_value();
        self.element.set_style_property("width", "100%")?;
        self.element.set_style_property("height", "auto")?;
        self.element.set_style_property("aspect-ratio", &value)?;
        self.element
            .set_attribute("data-ritk-display-aspect", &value)?;
        self.last_physical_aspect = Some(physical_aspect);
        Ok(())
    }
}
