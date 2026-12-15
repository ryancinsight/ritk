//! Native overlay import actions operate on the selected panel only.
use super::dialog;
use crate::app::SnapApp;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Action {
    Tracts,
    Pet,
    Opacity,
    Clear,
}

impl Action {
    pub(super) fn apply(self, app: &mut SnapApp) -> bool {
        let result = match self {
            Self::Clear => {
                app.overlays = crate::app::overlays::Overlays::default();
                Ok(Some("PET and tract overlays cleared.".to_owned()))
            }
            Self::Tracts => {
                dialog::pick_file().and_then(|p| p.map(|path| app.attach_tracts(&path)).transpose())
            }
            Self::Pet => dialog::pick_folder()
                .and_then(|p| p.map(|path| app.attach_pet(&path, 0.5)).transpose()),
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
