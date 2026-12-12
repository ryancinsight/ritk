//! RT dose/plan and viewer metadata tests.

use super::*;
use arrayvec::ArrayString;

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn sparse_nifti_labels_draw_two_colored_cells() -> anyhow::Result<()> {
    let _trace = crate::tests::trace();
    let (app, _) = super::seg_grid::load_sparse_nifti()?;
    // Axial slice 0 maps offsets 1 and 10 to columns 1 and 2, rows 0 and 1.
    // An 80 by 40 point pane gives each sample a 10 by 10 point cell.
    let context = egui::Context::default();
    let frame = tracing::info_span!("act").in_scope(|| {
        context.run(egui::RawInput::default(), |ctx| {
            let painter = ctx.layer_painter(egui::LayerId::background());
            let rect = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(80., 40.));
            app.draw_label_overlay(&painter, rect, 0, crate::ui::ViewTransform::default());
        })
    });
    let _assert = tracing::info_span!("assert").entered();
    let cells: Vec<_> = frame
        .shapes
        .iter()
        .filter_map(|s| match &s.shape {
            egui::Shape::Rect(rect) => Some((rect.rect, rect.fill)),
            _ => None,
        })
        .collect();
    let cell = |x, y| egui::Rect::from_min_size(egui::pos2(x, y), egui::vec2(10., 10.));
    assert_eq!(
        cells,
        [
            (
                cell(10., 0.),
                egui::Color32::from_rgba_unmultiplied(55, 124, 44, 180)
            ),
            (
                cell(20., 10.),
                egui::Color32::from_rgba_unmultiplied(154, 155, 150, 180)
            ),
        ]
    );
    Ok(())
}

#[test]
fn load_rt_plan_file_sets_plan_summary_state() {
    let mut app = SnapApp::default();
    let tmp = tempfile::tempdir().expect("tempdir");
    let path = tmp.path().join("plan.dcm");
    let plan = ritk_io::RtPlanInfo {
        sop_instance_uid: ArrayString::new(),
        rt_plan_label: "PLAN_A".to_owned(),
        rt_plan_name: "Plan A".to_owned(),
        rt_plan_description: "Synthetic plan".to_owned(),
        plan_intent: ArrayString::from("CURATIVE").expect("valid fixed plan intent"),
        beams: vec![ritk_io::RtBeamInfo {
            beam_number: 1,
            beam_name: "BEAM_1".to_owned(),
            beam_description: "Beam one".to_owned(),
            radiation_type: ArrayString::from("PHOTON").expect("valid fixed radiation type"),
            treatment_delivery_type: ArrayString::from("TREATMENT")
                .expect("valid fixed delivery type"),
            n_control_points: 2,
        }],
        fraction_groups: vec![ritk_io::RtFractionGroup {
            fraction_group_number: 1,
            n_fractions_planned: 30,
            referenced_beam_numbers: vec![1],
        }],
    };
    ritk_io::write_rt_plan(&path, &plan).expect("write rt plan");
    app.load_rt_plan_file(path);
    let loaded = app.rt_plan.as_ref().expect("rt plan loaded");
    assert_eq!(loaded.rt_plan_label, "PLAN_A");
    assert_eq!(loaded.beams.len(), 1);
    assert_eq!(loaded.fraction_groups.len(), 1);
    assert!(app.status_message.contains("Loaded RT-PLAN PLAN_A"));
}

#[test]
fn rt_dose_plan_link_status_reports_linked_uid() {
    let mut app = SnapApp::default();
    app.rt_plan = Some(ritk_io::RtPlanInfo {
        sop_instance_uid: ArrayString::from("2.25.9001").expect("valid fixed uid"),
        rt_plan_label: "PLAN_LINK".to_owned(),
        rt_plan_name: String::new(),
        rt_plan_description: String::new(),
        plan_intent: ArrayString::new(),
        beams: vec![],
        fraction_groups: vec![],
    });
    app.rt_dose = Some(ritk_io::RtDoseGrid {
        rows: 1,
        cols: 1,
        n_frames: 1,
        dose_type: ritk_io::RtDoseType::Physical,
        dose_summation_type: ritk_io::RtDoseSummationType::Plan,
        dose_grid_scaling: 1.0,
        frame_offsets: vec![0.0],
        dose_gy: vec![1.0],
        image_position: None,
        image_orientation: None,
        pixel_spacing: None,
        referenced_rt_plan_sop_instance_uid: Some(
            ArrayString::from("2.25.9001").expect("valid fixed uid"),
        ),
    });

    let message = app.rt_dose_plan_link_status().expect("link status present");
    assert!(message.contains("linked to loaded RT-PLAN UID 2.25.9001"));
}

#[test]
fn geometry_summary_preserves_dicom_geometry() {
    let metadata = ritk_io::DicomReadMetadata {
        dimensions: [3, 4, 5],
        spacing: [0.8, 0.8, 1.5].map(
            aequitas::systems::si::quantities::Length::from_unit::<
                aequitas::systems::si::units::Millimeter,
            >,
        ),
        origin: [10.0, 20.0, -30.0].map(
            aequitas::systems::si::quantities::Length::from_unit::<
                aequitas::systems::si::units::Millimeter,
            >,
        ),
        direction: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        ..Default::default()
    };

    let summary = crate::GeometrySummary::from_dicom(&metadata);

    assert_eq!(summary.dimensions, metadata.dimensions);
    assert_eq!(summary.spacing, metadata.spacing_mm());
    assert_eq!(summary.origin, metadata.origin_mm());
    assert_eq!(summary.direction, metadata.direction);
}

#[test]
fn viewer_status_retains_message() {
    let status = crate::ViewerStatus::new("loaded");
    assert_eq!(status.message, "loaded");
}
