use super::*;
use crate::dicom::loader::tests::fixtures::{write_study, SAMPLES, SERIES_UID};
use serde_json::json;

#[test]
fn workflow_plan_requires_an_independent_review_and_disjoint_sources() -> Result<()> {
    let _trace = crate::tests::trace();
    let arrange = tracing::info_span!("arrange").entered();
    let temp = tempfile::tempdir()?;
    let path = temp.path().join("plan.json");
    let root = temp.path().join("inputs");
    let dir = temp.path().join("output");
    write_study(&root.join("series"), "MR", SERIES_UID, &SAMPLES)?;
    let base = json!({"reference":{"folder":"series","name":"fixed"},"output":dir});
    let run = |v| -> Result<()> {
        fs::write(&path, serde_json::to_vec(&v)?)?;
        run_study_plan(&root, &path)
    };
    drop(arrange);
    let act = tracing::info_span!("act").entered();
    let mut invalid = base.clone();
    invalid["segmentation"] = json!({"reviewed_reference":dir.join("fixed.nii.gz"),"margin_mm":0.1,"outlines":[{"z":1,"xy":[[0,0],[1,0],[0,1]]}]});
    let attempted = run(invalid);
    let mut dry = base.clone();
    dry["check_only"] = json!(true);
    let mut duplicate = dry.clone();
    duplicate["moving"] = json!([{"folder":".","name":"second"}]);
    let overlap = run(duplicate);
    let mut reserved = dry.clone();
    reserved["reference"]["name"] = json!("OverLay");
    let collision = run(reserved);
    dry["ct_window"] = json!([10., -1.]);
    let window = run(dry);
    drop(act);
    let _assert = tracing::info_span!("assert").entered();
    ensure!(
        attempted.is_err() && !dir.exists(),
        "a plan reviewed its own output"
    );
    ensure!(overlap.is_err() && collision.is_err() && window.is_err());
    run(base)?;
    ensure!(dir.join("COMPLETE").is_file());
    let mut reviewed = json!({"reference":{"folder":"series","name":"fixed"},"output":temp.path().join("second"),
       "segmentation":{"reviewed_reference":dir.join("fixed.nii.gz"),"margin_mm":0.5,"outlines":[{"z":1,"xy":[[1,0],[2,0],[1,1]]}]}});
    run(reviewed.clone())?;
    let mask = temp.path().join("second/overlay.nii.gz");
    let volume = crate::dicom::loader::load_nifti_volume(dir.join("fixed.nii.gz"))?;
    let (values, shape) = ritk_nifti::read_nifti_labels(&mask)?;
    assert_eq!(shape, volume.shape);
    assert_eq!(values.iter().filter(|&&n| n == 1).count(), 3);
    assert_eq!(values.iter().filter(|&&n| n == 2).count(), 4);
    let report: serde_json::Value =
        serde_json::from_slice(&fs::read(temp.path().join("second/measurements.json"))?)?;
    // Three voxels at 2 × 1.5 × 0.5 mm. Only ±1 column is within 0.5 mm.
    // The two triangle rows grow from lengths 2 and 1 to 4 and 3.
    assert_eq!(
        report["volume_cm3"],
        json!({"lesion":0.0045,"expanded":0.0105})
    );
    reviewed["check_only"] = json!(true);
    reviewed["segmentation"]["reviewed_reference"] = json!(mask);
    ensure!(run(reviewed).is_err());
    Ok(())
}
