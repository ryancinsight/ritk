//! Native overlay import actions operate on the selected panel only.
use super::dialog;
use crate::app::SnapApp;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Action {
    Tracts,
    Pet,
    Opacity,
    FusionOpacity,
    Adjust(crate::app::overlays::fusion::Adjustment),
    ExportPet,
    Clear,
}

impl Action {
    pub(super) fn apply(self, app: &mut SnapApp) -> bool {
        let result = match self {
            Self::Adjust(setting) => app.adjust_fusion(setting).map(Some),
            Self::FusionOpacity => Ok(app.overlays.cycle_fusion().map(str::to_owned)),
            Self::Clear => {
                app.overlays.clear_imports();
                Ok(Some("PET and tract overlays cleared.".to_owned()))
            }
            Self::Tracts => app
                .overlays
                .require_source()
                .and_then(|()| dialog::pick_file())
                .and_then(|p| p.map(|path| app.attach_tracts(&path)).transpose()),
            Self::Pet => app
                .overlays
                .require_source()
                .and_then(|()| dialog::pick_folder())
                .and_then(|p| p.map(|path| app.attach_pet(&path, 0.5)).transpose()),
            Self::ExportPet => dialog::pick_folder()
                .and_then(|p| p.map(|dir| app.overlays.export_pet(&dir)).transpose()),
            Self::Opacity => app.overlays.cycle_alpha().map(Some),
        };
        app.status_message = match result {
            Ok(None) => return false,
            Ok(Some(message)) => message,
            Err(error) => format!("Could not update overlay. {error:#}"),
        };
        app.bump_visual_revision();
        true
    }
}
