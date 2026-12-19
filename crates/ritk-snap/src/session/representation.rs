use super::{
    Annotation, NamedColorMap, RegisteredWorkspace, SessionFormat, SidebarTab, StudySource,
    ToolKind, ViewerSessionSnapshot, ViewerState,
};
use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize)]
#[serde(
    rename = "ViewerSessionSnapshot",
    expecting = "struct ViewerSessionSnapshot"
)]
pub(super) struct ViewerSessionRepresentation<S, A> {
    #[serde(default = "legacy_format")]
    format: u8,
    source: Option<S>,
    viewer_state: ViewerState,
    colormap: NamedColorMap,
    axis: usize,
    active_tool: ToolKind,
    multi_planar: bool,
    show_overlay: bool,
    show_crosshair: bool,
    show_rt_struct_overlay: bool,
    #[serde(default)]
    show_rt_dose_overlay: bool,
    #[serde(default = "default_rt_dose_opacity")]
    rt_dose_opacity: f32,
    #[serde(default = "default_show_graphic_overlays")]
    show_graphic_overlays: bool,
    show_series_browser: bool,
    sidebar_tab: SidebarTab,
    coronal_slice: usize,
    sagittal_slice: usize,
    pan_offset: [f32; 2],
    zoom: f32,
    cine_enabled: bool,
    cine_fps: f32,
    #[serde(default)]
    annotations: A,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    registered_workspace: Option<RegisteredWorkspace>,
}

impl<'a> From<&'a ViewerSessionSnapshot>
    for ViewerSessionRepresentation<&'a StudySource, &'a [Annotation]>
{
    fn from(snapshot: &'a ViewerSessionSnapshot) -> Self {
        let ViewerSessionSnapshot {
            format: _,
            source,
            registered_workspace,
            viewer_state,
            colormap,
            axis,
            active_tool,
            multi_planar,
            show_overlay,
            show_crosshair,
            show_rt_struct_overlay,
            show_rt_dose_overlay,
            rt_dose_opacity,
            show_graphic_overlays,
            show_series_browser,
            sidebar_tab,
            coronal_slice,
            sagittal_slice,
            pan_offset,
            zoom,
            cine_enabled,
            cine_fps,
            annotations,
        } = snapshot;
        Self {
            format: if registered_workspace.is_some() { 4 } else { 3 },
            registered_workspace: registered_workspace.clone(),
            source: source.as_ref(),
            viewer_state: *viewer_state,
            colormap: *colormap,
            axis: *axis,
            active_tool: *active_tool,
            multi_planar: *multi_planar,
            show_overlay: *show_overlay,
            show_crosshair: *show_crosshair,
            show_rt_struct_overlay: *show_rt_struct_overlay,
            show_rt_dose_overlay: *show_rt_dose_overlay,
            rt_dose_opacity: *rt_dose_opacity,
            show_graphic_overlays: *show_graphic_overlays,
            show_series_browser: *show_series_browser,
            sidebar_tab: *sidebar_tab,
            coronal_slice: *coronal_slice,
            sagittal_slice: *sagittal_slice,
            pan_offset: *pan_offset,
            zoom: *zoom,
            cine_enabled: *cine_enabled,
            cine_fps: *cine_fps,
            annotations: annotations.as_slice(),
        }
    }
}

impl TryFrom<ViewerSessionRepresentation<StudySource, Vec<Annotation>>> for ViewerSessionSnapshot {
    type Error = anyhow::Error;

    fn try_from(
        representation: ViewerSessionRepresentation<StudySource, Vec<Annotation>>,
    ) -> anyhow::Result<Self> {
        let ViewerSessionRepresentation {
            format,
            source,
            viewer_state,
            colormap,
            axis,
            active_tool,
            multi_planar,
            show_overlay,
            show_crosshair,
            show_rt_struct_overlay,
            show_rt_dose_overlay,
            rt_dose_opacity,
            show_graphic_overlays,
            show_series_browser,
            sidebar_tab,
            coronal_slice,
            sagittal_slice,
            pan_offset,
            zoom,
            cine_enabled,
            cine_fps,
            annotations,
            registered_workspace,
        } = representation;
        let version = SessionFormat::try_from(format).map_err(anyhow::Error::msg)?;
        anyhow::ensure!(
            (format == 4) == registered_workspace.is_some(),
            "registered workspace requires format 4 and format 4 requires a workspace"
        );
        let snapshot = Self {
            format: version,
            source,
            registered_workspace,
            viewer_state,
            colormap,
            axis,
            active_tool,
            multi_planar,
            show_overlay,
            show_crosshair,
            show_rt_struct_overlay,
            show_rt_dose_overlay,
            rt_dose_opacity,
            show_graphic_overlays,
            show_series_browser,
            sidebar_tab,
            coronal_slice,
            sagittal_slice,
            pan_offset,
            zoom,
            cine_enabled,
            cine_fps,
            annotations,
        };
        snapshot.validate_workspace()?;
        Ok(snapshot)
    }
}

fn default_rt_dose_opacity() -> f32 {
    0.5
}

fn default_show_graphic_overlays() -> bool {
    true
}

fn legacy_format() -> u8 {
    1
}
