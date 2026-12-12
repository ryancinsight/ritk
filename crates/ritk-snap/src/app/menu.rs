use super::eframe::EguiApp;
use super::volume_input::VolumeInput;
use crate::render::NamedColorMap;
use crate::ui::window_presets::WindowPreset;
use crate::ui::AnatomicalPlane;
use crate::ModalityDisplay;

#[cfg(not(target_arch = "wasm32"))]
use rfd::FileDialog;

#[cfg(target_arch = "wasm32")]
struct FileDialog;

#[cfg(target_arch = "wasm32")]
impl FileDialog {
    fn new() -> Self {
        Self
    }
    fn set_file_name(self, _name: &str) -> Self {
        self
    }
    fn add_filter(self, _name: &str, _extensions: &[&str]) -> Self {
        self
    }
    fn pick_file(self) -> Option<std::path::PathBuf> {
        None
    }
    fn pick_folder(self) -> Option<std::path::PathBuf> {
        None
    }
}

impl EguiApp {
    pub(crate) fn show_menu_bar(&mut self, ctx: &egui::Context) {
        egui::TopBottomPanel::top("menu_bar").show(ctx, |ui| {
            egui::menu::bar(ui, |ui| {
                // ── File ─────────────────────────────────────────────────────
                ui.menu_button("File", |ui| {
                    #[cfg(target_arch = "wasm32")]
                    {
                        ui.colored_label(
                            egui::Color32::YELLOW,
                            "Browser build: local file/folder dialogs are not available yet.",
                        );
                        ui.separator();
                    }

                    if ui.button("Open DICOM folder…").clicked() {
                        ui.close_menu();
                        if let Some(folder) = FileDialog::new().pick_folder() {
                            self.scan_for_series(folder.clone());
                            self.pending_load = Some(VolumeInput::Path(folder));
                        }
                    }

                    if ui.button("Open DICOMDIR…").clicked() {
                        ui.close_menu();
                        if let Some(path) = FileDialog::new().set_file_name("DICOMDIR").pick_file()
                        {
                            self.scan_for_series(path.clone());
                            self.pending_load = Some(VolumeInput::Path(path));
                        }
                    }

                    if ui.button("Open DICOM file…").clicked() {
                        ui.close_menu();
                        if let Some(path) = FileDialog::new()
                            .add_filter("DICOM", &["dcm", "dicom"])
                            .pick_file()
                        {
                            self.scan_for_series(path.clone());
                            self.pending_load = Some(VolumeInput::Path(path));
                        }
                    }

                    if ui.button("Open NIfTI / MHA / NRRD file\u{2026}").clicked() {
                        ui.close_menu();
                        if let Some(path) = FileDialog::new()
                            .add_filter(
                                "Medical images",
                                &["nii", "gz", "mha", "mhd", "nrrd", "nhdr", "mgh", "mgz"],
                            )
                            .pick_file()
                        {
                            self.load_volume_file(path);
                        }
                    }

                    if ui.button("Open Mesh\u{2026}").clicked() {
                        ui.close_menu();
                        if let Some(path) = FileDialog::new()
                            .add_filter("Surface meshes", &["stl", "obj", "ply"])
                            .pick_file()
                        {
                            self.load_mesh_file(path);
                        }
                    }

                    if ui.button("Open RT-STRUCT file…").clicked() {
                        ui.close_menu();
                        if let Some(path) =
                            FileDialog::new().add_filter("DICOM", &["dcm"]).pick_file()
                        {
                            self.load_rt_struct_file(path);
                        }
                    }

                    if ui.button("Open RT Dose file…").clicked() {
                        ui.close_menu();
                        if let Some(path) =
                            FileDialog::new().add_filter("DICOM", &["dcm"]).pick_file()
                        {
                            self.load_rt_dose_file(path);
                        }
                    }

                    if ui.button("Open RT Plan file…").clicked() {
                        ui.close_menu();
                        if let Some(path) =
                            FileDialog::new().add_filter("DICOM", &["dcm"]).pick_file()
                        {
                            self.load_rt_plan_file(path);
                        }
                    }

                    if ui.button("Export current slice as PNG…").clicked() {
                        ui.close_menu();
                        self.export_current_slice();
                    }

                    if ui.button("Export all MPR slices as PNG…").clicked() {
                        ui.close_menu();
                        self.export_all_mpr_slices();
                    }

                    if ui.button("Export clinical distribution package…").clicked() {
                        ui.close_menu();
                        self.export_clinical_distribution_dialog();
                    }

                    if ui.button("Save segmentation as NIfTI…").clicked() {
                        ui.close_menu();
                        self.save_segmentation_dialog();
                    }

                    if ui.button("Save segmentation as DICOM-SEG…").clicked() {
                        ui.close_menu();
                        self.save_segmentation_dicom_seg_dialog();
                    }

                    if ui.button("Save segmentation as RT-STRUCT…").clicked() {
                        ui.close_menu();
                        self.save_rt_struct_dialog();
                    }

                    if ui.button("Export label surface as VTK…").clicked() {
                        ui.close_menu();
                        self.export_surface_dialog();
                    }

                    if ui.button("Load segmentation from NIfTI…").clicked() {
                        ui.close_menu();
                        self.load_segmentation_dialog();
                    }

                    if ui.button("Load segmentation from DICOM-SEG…").clicked() {
                        ui.close_menu();
                        self.load_segmentation_dicom_seg_dialog();
                    }

                    if ui.button("Save session…").clicked() {
                        ui.close_menu();
                        self.save_session_dialog();
                    }

                    if ui.button("Load session…").clicked() {
                        ui.close_menu();
                        self.load_session_dialog();
                    }

                    if ui.button("Close study").clicked() {
                        ui.close_menu();
                        self.close_study();
                    }

                    ui.separator();

                    if ui.button("Quit").clicked() {
                        ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                    }
                });

                // ── View ─────────────────────────────────────────────────────
                ui.menu_button("View", |ui| {
                    let layout_label = if self.multi_planar {
                        "⬛ Multi-planar 2×2 (active)"
                    } else {
                        "⬜ Single view (active)"
                    };
                    if ui.button(layout_label).clicked() {
                        ui.close_menu();
                        self.multi_planar = !self.multi_planar;
                        self.bump_visual_revision();
                    }

                    ui.separator();

                    let overlay_label = if self.show_overlay {
                        "✔ Show Overlay"
                    } else {
                        " Show Overlay"
                    };
                    if ui.button(overlay_label).clicked() {
                        ui.close_menu();
                        self.show_overlay = !self.show_overlay;
