//! Registered geometry precision and secondary-frame lookup regressions.

use super::*;

#[test]
fn registered_workspace_retains_binary64_geometry() -> Result<()> {
    let root = tempfile::tempdir()?;
    let path = root.path().join("workspace.json");
    let mut snapshot = fixture(&path)?;
    // This origin is not representable as f32 (but has modest subvoxel
    // error); NIfTI-2 must preserve it without the convenience-reader cast.
    let origin = [42.000_000_125, 86.5, 25.];
    write_volume(
        &root.path().join("mr.nii.gz"),
        MR_SHAPE,
        origin,
        [1., 2., 4.],
        150.,
    )?;
    snapshot
        .registered_workspace
        .as_mut()
        .context("graph")?
        .secondary[0]
        .revisions[0] = revision(&path, "mr.nii.gz")?;
    save_to_file(&snapshot, &path)?;
    let reopened = open_registered_workspace(&path)?;
    assert_eq!(reopened.secondary()[0].origin, origin);
    Ok(())
}

#[test]
fn registered_workspace_secondary_voxel_lookup() -> Result<()> {
    let root = tempfile::tempdir()?;
    let path = root.path().join("workspace.json");
    let mut snapshot = fixture(&path)?;
    // The second volume shares the mesh frame. Its origin reaches the
    // target through surface -> MR -> CT, using a different grid and path.
    write_volume(
        &root.path().join("second.nii"),
        [2, 2, 2],
        [41., 91.5, 25.],
        [3., 2., 1.],
        50.,
    )?;
    let graph = snapshot.registered_workspace.as_mut().context("graph")?;
    let second = volume(&path, "second.nii", "surface")?;
    graph.secondary.push(second);
    save_to_file(&snapshot, &path)?;
    let opened = open_registered_workspace(&path)?;
    let lookup = |voxel| opened.label_at_secondary_voxel(0, voxel);
    // MR [2,1,1] maps to CT [1,2,3]. Moving two MR depth steps
    // toward the origin lands on the corresponding background CT plane.
    assert_eq!(lookup([2, 1, 1])?, Some(LabelId(LARGE_LABEL)));
    assert_eq!(lookup([0, 1, 1])?, Some(LabelId::BACKGROUND));
    assert_eq!(lookup([2, 0, 1])?, None);
    for voxel in [[4, 1, 1], [2, 3, 1], [2, 1, 3]] {
        assert!(lookup(voxel).is_err());
    }
    assert_eq!(
        opened.label_at_secondary_voxel(1, [0; 3])?,
        Some(LabelId(LARGE_LABEL))
    );
    assert!(opened.label_at_secondary_voxel(1, [2, 1, 1]).is_err());
    assert!(opened.label_at_secondary_voxel(2, [0; 3]).is_err());
    Ok(())
}
