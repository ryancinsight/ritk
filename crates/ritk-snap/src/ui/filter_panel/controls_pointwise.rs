use crate::FilterKind;
use ritk_filter::BinarizationThreshold;

/// Render parameter controls for Pointwise + Geometry + Threshold filter variants.
///
/// Returns `true` if the active variant was handled (i.e. belonged to this
/// group), `false` otherwise.
pub fn show_controls(ui: &mut egui::Ui, active_filter: &mut FilterKind) -> bool {
    match active_filter {
        FilterKind::Abs => {
            ui.label(
                egui::RichText::new(
                    "ITK AbsImageFilter / ImageJ Abs. out(x) = |in(x)|. No adjustable parameters.",
                )
                .small(),
            );
            true
        }
        FilterKind::InvertIntensity { maximum } => {
            ui.label(
                egui::RichText::new(
                    "ITK InvertIntensityImageFilter. out(x) = maximum - in(x). maximum=None → computed from image.",
                )
                .small(),
            );
            let mut use_fixed = maximum.is_some();
            if ui.checkbox(&mut use_fixed, "Use fixed maximum").changed() {
                *maximum = if use_fixed { Some(255.0) } else { None };
            }
            if let Some(m) = maximum {
                ui.horizontal(|ui| {
                    ui.label("Maximum:");
                    ui.add(egui::DragValue::new(m).speed(1.0).range(0.0..=f32::MAX));
                });
            }
            true
        }
        FilterKind::NormalizeIntensity => {
            ui.label(
                egui::RichText::new(
                    "ITK NormalizeImageFilter. out(x) = (in(x) - mean) / std. Constant image → all zero. No adjustable parameters.",
                )
                .small(),
            );
            true
        }
        FilterKind::Square => {
            ui.label(
                egui::RichText::new(
                    "ITK SquareImageFilter / ImageJ Square. out(x) = in(x)². No adjustable parameters.",
                )
                .small(),
            );
            true
        }
        FilterKind::Sqrt => {
            ui.label(
                egui::RichText::new(
                    "ITK SqrtImageFilter / ImageJ Square Root. out(x) = √in(x). Negative → NaN. No adjustable parameters.",
                )
                .small(),
            );
            true
        }
        FilterKind::Log => {
            ui.label(
                egui::RichText::new(
                    "ITK LogImageFilter / ImageJ Log. out(x) = ln(in(x)). Non-positive → -inf/NaN. No adjustable parameters.",
                )
                .small(),
            );
            true
        }
        FilterKind::Exp => {
            ui.label(
                egui::RichText::new(
                    "ITK ExpImageFilter / ImageJ Exp. out(x) = e^in(x). No adjustable parameters.",
                )
                .small(),
            );
            true
        }
        FilterKind::DistanceTransform { threshold }
        | FilterKind::SignedDistanceTransform { threshold } => {
            ui.label(
                egui::RichText::new(
                    "Euclidean distance transform. Each voxel receives distance (mm) to nearest foreground voxel.",
                )
                .small(),
            );
            ui.horizontal(|ui| {
                ui.label("Foreground threshold:");
                let mut t = f32::from(*threshold);
                if ui
                    .add(egui::Slider::new(&mut t, 0.0_f32..=1000.0).step_by(0.1))
                    .changed()
                {
                    *threshold = BinarizationThreshold::new(t)
                        .expect("invariant: threshold slider is finite and non-negative");
                }
            });
            true
        }
        FilterKind::FlipZ | FilterKind::FlipY | FilterKind::FlipX => {
            ui.label(
                egui::RichText::new(
                    "Reverses voxel ordering along the selected axis. No adjustable parameters.",
                )
                .small(),
            );
            true
        }
        FilterKind::MaskThreshold { threshold } => {
            ui.label(
                egui::RichText::new(
                    "Zero-out voxels at or below the threshold (binary self-mask).",
                )
                .small(),
            );
            ui.horizontal(|ui| {
                ui.label("Threshold:");
                let mut t = f32::from(*threshold);
                if ui
                    .add(egui::Slider::new(&mut t, 0.0_f32..=1000.0).step_by(0.1))
                    .changed()
                {
                    *threshold = BinarizationThreshold::new(t)
                        .expect("invariant: threshold slider is finite and non-negative");
                }
            });
            true
        }
        FilterKind::ShiftScale { shift, scale } => {
            ui.label(
                egui::RichText::new(
                    "ITK ShiftScaleImageFilter: out(x) = (in(x) + shift) × scale. Applied in f64 precision.",
                )
                .small(),
            );
            ui.horizontal(|ui| {
                ui.label("Shift:");
                ui.add(egui::Slider::new(shift, -10000.0_f32..=10000.0).step_by(1.0));
            });
            ui.horizontal(|ui| {
                ui.label("Scale:");
                ui.add(egui::Slider::new(scale, -100.0_f32..=100.0).step_by(0.001));
            });
            true
        }
        FilterKind::ZeroCrossing {
            foreground_value,
            background_value,
        } => {
            ui.label(
                egui::RichText::new(
                    "ITK ZeroCrossingImageFilter: emits foreground_value where a sign change (or exact zero) exists in the 6-connected neighbourhood.",
                )
                .small(),
            );
            ui.horizontal(|ui| {
                ui.label("Foreground:");
                ui.add(egui::Slider::new(&mut foreground_value.0, 0.0_f32..=1000.0).step_by(1.0));
            });
            ui.horizontal(|ui| {
                ui.label("Background:");
                ui.add(egui::Slider::new(background_value, -1000.0_f32..=1000.0).step_by(1.0));
            });
            true
        }
        FilterKind::RegionOfInterest {
            start_z,
            start_y,
            start_x,
            size_z,
            size_y,
            size_x,
        } => {
            ui.label(
                egui::RichText::new(
                    "ITK RegionOfInterestImageFilter: extract a rectangular sub-volume. Origin is updated to the physical start voxel.",
                )
                .small(),
            );
            let mut sz_ = *start_z as i32;
            let mut sy_ = *start_y as i32;
            let mut sx_ = *start_x as i32;
            let mut esz = *size_z as i32;
            let mut esy = *size_y as i32;
            let mut esx = *size_x as i32;
            ui.horizontal(|ui| {
                ui.label("Start Z:");
                if ui
                    .add(egui::Slider::new(&mut sz_, 0..=4095).step_by(1.0))
                    .changed()
                {
                    *start_z = sz_.max(0) as usize;
                }
            });
            ui.horizontal(|ui| {
                ui.label("Start Y:");
                if ui
                    .add(egui::Slider::new(&mut sy_, 0..=4095).step_by(1.0))
                    .changed()
                {
                    *start_y = sy_.max(0) as usize;
                }
            });
            ui.horizontal(|ui| {
                ui.label("Start X:");
                if ui
                    .add(egui::Slider::new(&mut sx_, 0..=4095).step_by(1.0))
                    .changed()
                {
                    *start_x = sx_.max(0) as usize;
                }
            });
            ui.horizontal(|ui| {
                ui.label("Size Z:");
                if ui
                    .add(egui::Slider::new(&mut esz, 1..=4096).step_by(1.0))
                    .changed()
                {
                    *size_z = esz.max(1) as usize;
