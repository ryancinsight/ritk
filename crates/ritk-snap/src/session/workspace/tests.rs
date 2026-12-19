//! Offline, independently specified anisotropic phantom landmarks and exact
//! integer label codes. No patient data, scanner, or therapy hardware.

use super::*;
use crate::session::{load_from_file, save_to_file, ViewerSessionSnapshot};
use coeus_core::SequentialBackend;
use ritk_annotation::{LabelId, RgbaBytes};
use ritk_spatial::{Point, Spacing};
use std::{
    fs,
    path::{Path, PathBuf},
};

const CT_SHAPE: [usize; 3] = [3, 4, 5];
const MR_SHAPE: [usize; 3] = [4, 3, 3];
const CT_ORIGIN: [f64; 3] = [10., 20., 30.];
const CT_SPACING: [f64; 3] = [2., 3., 0.5];
const AXIAL: [f64; 9] = [0., 0., 1., 0., 1., 0., 1., 0., 0.];
const LARGE_LABEL: u32 = 16_777_217;
const TO_CT: [f64; 16] = [
    0., -1., 0., 100., 1., 0., 0., -20., 0., 0., 1., 5., 0., 0., 0., 1.,
];
const MESH_TO_MR: [f64; 16] = [
    1., 0., 0., 5., 0., 1., 0., -3., 0., 0., 1., 2., 0., 0., 0., 1.,
];

fn write_volume(
    path: &Path,
    shape: [usize; 3],
    origin: [f64; 3],
    spacing: [f64; 3],
    base: f32,
) -> Result<()> {
    let pixels = (0..shape.iter().product::<usize>())
        .map(|i| base + i as f32)
        .collect();
    let image = ritk_image::Image::from_flat_on(
        pixels,
        shape,
        Point::new(origin),
        Spacing::new(spacing),
        Direction::from_row_major(AXIAL),
        &SequentialBackend,
    )?;
    ritk_nifti::write_nifti2(path, &image, &SequentialBackend)
}

fn revision(session: &Path, file: &str) -> Result<FileRevision> {
    FileRevision::capture(session, PathBuf::from(file))
}

fn volume(session: &Path, file: &str, frame: &str) -> Result<VolumeReference> {
    Ok(VolumeReference {
        frame: frame.to_owned(),
        source: StudySource::Path(PathBuf::from(file)),
        revisions: vec![revision(session, file)?],
    })
}

pub(crate) fn fixture(session: &Path) -> Result<ViewerSessionSnapshot> {
    let root = session.parent().context("fixture parent")?;
    write_volume(
        &root.join("ct.nii"),
        CT_SHAPE,
        CT_ORIGIN,
        CT_SPACING,
        -1000.,
    )?;
    write_volume(
        &root.join("mr.nii.gz"),
        MR_SHAPE,
        [42., 86.5, 25.],
        [1., 2., 4.],
        150.,
    )?;
    let mut codes = vec![0; CT_SHAPE.iter().product::<usize>()];
    codes[33] = LARGE_LABEL; // [1,2,3], LPS [11.5,26,32]
    codes[4] = 12; // asymmetric second structure
    ritk_nifti::write_nifti2_labels(
        root.join("labels.nii"),
        &codes,
        CT_SHAPE,
        CT_ORIGIN.map(|x| x as f32),
        CT_SPACING.map(|x| x as f32),
        AXIAL.map(|x| x as f32),
    )?;
    fs::write(
        root.join("surface.obj"),
        b"v 41 91.5 25\nv 43 91.5 25\nv 41 92.5 25\nf 1 2 3\n",
    )?;
    let mut table = LabelTable::new();
    table.add_label(LARGE_LABEL, "Target", RgbaBytes::new(255, 0, 0, 255))?;
    table.add_label(12_u32, "Avoid", RgbaBytes::new(10, 20, 255, 255))?;
    let primary = volume(session, "ct.nii", "ct")?;
    Ok(ViewerSessionSnapshot {
        source: Some(primary.source.clone()),
        registered_workspace: Some(RegisteredWorkspace {
            convention: FrameConvention::Lps,
            unit: FrameUnit::Millimeter,
            primary,
            secondary: vec![volume(session, "mr.nii.gz", "mr")?],
            labels: CanonicalLabels {
                frame: "ct".into(),
                file: revision(session, "labels.nii")?,
                table,
            },
            meshes: vec![MeshReference {
                frame: "surface".into(),
                file: revision(session, "surface.obj")?,
            }],
            transforms: vec![
                FrameTransform {
                    from: "mr".into(),
                    to: "ct".into(),
                    kind: TransformKind::Rigid,
                    matrix: TO_CT,
                },
                FrameTransform {
                    from: "surface".into(),
                    to: "mr".into(),
                    kind: TransformKind::Rigid,
                    matrix: MESH_TO_MR,
                },
            ],
        }),
        ..ViewerSessionSnapshot::default()
    })
}

#[test]
fn registered_workspace_roundtrip_exact_labels_mesh_and_landmarks() -> Result<()> {
    let root = tempfile::tempdir()?;
    let path = root.path().join("workspace.json");
    let snapshot = fixture(&path)?;
    let graph = snapshot.registered_workspace.as_ref().context("graph")?;
    let original = graph
        .files()
        .map(|file| {
            let path = file.resolved_path(&path);
            Ok((path.clone(), fs::read(path)?))
        })
        .collect::<Result<Vec<_>>>()?;
    save_to_file(&snapshot, &path)?;
    assert_eq!(load_from_file(&path)?, snapshot);
    let restored = open_registered_workspace(&path)?;
    assert_eq!(restored.snapshot(), &snapshot);
    assert_eq!(restored.primary().shape, CT_SHAPE);
    assert_eq!(restored.primary().spacing, CT_SPACING);
    assert_eq!(restored.primary().origin, CT_ORIGIN);
    assert_eq!(restored.primary().pixel_at(1, 2, 3), -967.);
    assert_eq!(restored.secondary()[0].shape, MR_SHAPE);
    assert_eq!(restored.secondary()[0].spacing, [1., 2., 4.]);
    assert_eq!(restored.secondary()[0].pixel_at(2, 1, 1), 172.);
    assert_eq!(restored.labels().as_slice()[33], LARGE_LABEL);
    assert_eq!(restored.labels().as_slice()[4], 12);
    assert_eq!(restored.labels().table, graph.labels.table);
    let ct = [11.5, 26., 32.];
    let mr = [46., 88.5, 27.]; // MR voxel [2,1,1]
    for (image, index, expected) in [
        (restored.primary(), [1., 2., 3.], ct),
        (&restored.secondary()[0], [2., 1., 1.], mr),
    ] {
        let geometry = ritk_spatial::CartesianGridGeometry::new(
            &Point::new(image.origin),
            &Spacing::try_new(image.spacing)?,
            &Direction::from_row_major(image.direction),
            &ritk_spatial::CoordinateMap::Cartesian,
        )?;
        assert_eq!(geometry.point(index), expected);
        assert_eq!(geometry.index(expected), index);
    }
    use aequitas::systems::si::{quantities::Length, units::Millimeter};
    assert_eq!(
        graph
            .reference_point("mr", mr.map(Length::from_unit::<Millimeter>))?
            .map(|v| v.in_unit::<Millimeter>()),
        ct
    );
    assert_eq!(graph.reference_point_mm("mr", mr)?, ct);
    assert_eq!(graph.point_from_reference_mm("mr", ct)?, mr);
    assert_eq!(
        restored.label_at_frame_mm("ct", ct)?,
        Some(LabelId(LARGE_LABEL))
    );
    assert_eq!(
        restored.label_at_frame_mm("mr", mr)?,
        Some(LabelId(LARGE_LABEL))
    );
    assert_eq!(restored.label_at_frame_mm("mr", [1000.; 3])?, None);
    let scene = crate::render::RegisteredSurfaceScene::from_workspace(&restored)?;
    assert_eq!(scene.reference_points_mm(0).context("surface")?[0], ct);
    assert!(scene
        .render(128, 96, 17., 90.)?
        .pixels()
        .chunks_exact(4)
        .any(|p| p[3] > 0));
    let mesh = &restored.meshes()[0];
    assert_eq!(mesh.points.len(), 3);
    assert_eq!(mesh.polygons.len(), 1);
    let landmark = mesh.points[0].map(f64::from);
    assert_eq!(graph.reference_point_mm("surface", landmark)?, ct);
    assert_eq!(graph.point_from_reference_mm("surface", ct)?, landmark);
    assert_eq!(
        restored.label_at_frame_mm("surface", landmark)?,
        Some(LabelId(LARGE_LABEL))
    );
    for (source, bytes) in original {
        assert_eq!(fs::read(source)?, bytes);
    }
    Ok(())
}

#[test]
fn prepared_reference_mapping_preserves_inverse_chain_and_rejects_invalid_paths() -> Result<()> {
    let root = tempfile::tempdir()?;
    let path = root.path().join("workspace.json");
    let mut graph = fixture(&path)?.registered_workspace.context("graph")?;
    let ct = [11.5, 26., 32.];
    let identity = graph.prepare_reference_to_frame("ct")?;
    let mr = graph.prepare_reference_to_frame("mr")?;
    let surface = graph.prepare_reference_to_frame("surface")?;
    let forward = graph.prepare_frame_to_reference("surface")?;
    assert_eq!(identity.map_point(ct)?, ct);
    assert_eq!(mr.map_point(ct)?, [46., 88.5, 27.]);
    assert_eq!(surface.map_point(ct)?, [41., 91.5, 25.]);
    // Translation and rotation do not commute. A second independent
    // landmark detects accidental mapping in forward rather than inverse order.
    assert_eq!(surface.map_point([12.5, 29., 34.])?, [44., 90.5, 27.]);
    assert_eq!(forward.map_point([41., 91.5, 25.])?, ct);
    assert_eq!(forward.map_point([44., 90.5, 27.])?, [12.5, 29., 34.]);
    assert_eq!(
        surface.map_point([12.5, 29., 34.])?,
        graph.point_from_reference_mm("surface", [12.5, 29., 34.])?
    );
    assert!(mr.map_point([f64::INFINITY, 0., 0.]).is_err());
    assert!(identity.map_point([f64::NAN, 0., 0.]).is_err());
    assert!(forward.map_point([f64::NAN, 0., 0.]).is_err());
    assert!(graph.prepare_reference_to_frame("unknown").is_err());
    graph.transforms.push(graph.transforms[0].clone());
    assert!(graph.prepare_reference_to_frame("surface").is_err());
    let _ = graph.transforms.pop();
    // Prepared maps own their coefficients and remain valid after editing the source graph.
    graph.transforms.remove(0);
    assert!(graph.prepare_reference_to_frame("surface").is_err());
    assert!(graph.prepare_frame_to_reference("surface").is_err());
    assert_eq!(surface.map_point(ct)?, [41., 91.5, 25.]);
    assert_eq!(forward.map_point([41., 91.5, 25.])?, ct);
    Ok(())
}

#[test]
fn registered_workspace_rejects_missing_changed_and_overwritten_assets() -> Result<()> {
    let root = tempfile::tempdir()?;
    let path = root.path().join("workspace.json");
    let snapshot = fixture(&path)?;
    save_to_file(&snapshot, &path)?;
    let mesh = root.path().join("surface.obj");
    let previous = fs::read(&mesh)?;
    assert!(save_to_file(&snapshot, &mesh).is_err());
    assert_eq!(fs::read(&mesh)?, previous);
    fs::remove_file(&mesh)?;
    let error = load_from_file(&path).expect_err("missing mesh");
    assert!(format!("{error:#}").contains("surface.obj"));
    assert!(open_registered_workspace(&path).is_err());
    fs::write(mesh, previous)?;
    let mr = root.path().join("mr.nii.gz");
    let mut bytes = fs::read(&mr)?;
    bytes[0] ^= 1;
    fs::write(mr, bytes)?;
    let error = load_from_file(&path).expect_err("changed MR");
    assert!(format!("{error:#}").contains("changed workspace asset"));
    assert!(open_registered_workspace(&path).is_err());
    Ok(())
}

#[test]
fn registered_workspace_strict_version_units_and_frame_chains() -> Result<()> {
    let root = tempfile::tempdir()?;
    let path = root.path().join("workspace.json");
    let snapshot = fixture(&path)?;
    let mut value = serde_json::to_value(&snapshot)?;
    assert_eq!(value["format"], 4);
    value["format"] = 3.into();
    assert!(serde_json::from_value::<ViewerSessionSnapshot>(value).is_err());
    let mut value = serde_json::to_value(&snapshot)?;
    value["registered_workspace"]["unit"] = "unknown".into();
    assert!(serde_json::from_value::<ViewerSessionSnapshot>(value).is_err());
    let mut value = serde_json::to_value(&snapshot)?;
    value["registered_workspace"] = serde_json::Value::Null;
    assert!(serde_json::from_value::<ViewerSessionSnapshot>(value).is_err());

    let graph = snapshot.registered_workspace.context("graph")?;
    let mut missing = graph.clone();
    missing.transforms.remove(0);
    assert!(missing.validate().is_err());
    let mut cycle = graph.clone();
    cycle.transforms[0].to = "surface".into();
    assert!(cycle.validate().is_err());
    let mut ambiguous = graph.clone();
    ambiguous.transforms.push(graph.transforms[0].clone());
    assert!(ambiguous.validate().is_err());
    let mut reflection = graph.clone();
    reflection.transforms[0].matrix[1] = 1.;
    assert!(reflection.validate().is_err());
    let mut projective = graph.clone();
    projective.transforms[0].matrix[15] = 0.;
    assert!(projective.validate().is_err());
    assert!(graph.reference_point_mm("unknown", [0.; 3]).is_err());

    let legacy = ViewerSessionSnapshot::default();
    let mut legacy_json = serde_json::to_value(&legacy)?;
    assert_eq!(legacy_json["format"], 3);
    legacy_json
        .as_object_mut()
        .context("legacy object")?
        .remove("format");
    let migrated: ViewerSessionSnapshot = serde_json::from_value(legacy_json)?;
    assert_eq!(migrated, legacy);
    assert!(migrated.registered_workspace.is_none());
    Ok(())
}

#[test]
fn registered_workspace_unknown_nifti_units_fail_closed() -> Result<()> {
    let root = tempfile::tempdir()?;
    let path = root.path().join("workspace.json");
    let mut snapshot = fixture(&path)?;
    let ct_path = root.path().join("ct.nii");
    let mut ct = fs::read(&ct_path)?;
    // NIfTI-2 xyzt_units field: endian-independent all-zero value.
    ct[500..504].fill(0);
    fs::write(ct_path, ct)?;
    snapshot
        .registered_workspace
        .as_mut()
        .context("graph")?
        .primary
        .revisions[0] = revision(&path, "ct.nii")?;
    save_to_file(&snapshot, &path)?;
    let result = open_registered_workspace(&path);
    assert!(
        format!("{:#}", result.err().context("unknown units must fail")?)
            .contains("explicitly declare millimetres")
    );
    Ok(())
}

#[test]
fn registered_workspace_classic_dicom_exact_membership() -> Result<()> {
    use crate::dicom::loader::tests::fixtures;
    let root = tempfile::tempdir()?;
    let path = root.path().join("workspace.json");
    let mut snapshot = fixture(&path)?;
    let dicom = root.path().join("dicom");
    let members = fixtures::write_positioned_study(
        &dicom,
        "CT",
        fixtures::SERIES_UID,
        &fixtures::SAMPLES,
        (Some([1.5, 0.5]), true),
        [10, 12, 14],
        Some("2.25.20260905099"),
    )?;
    let files: Vec<_> = members
        .iter()
        .map(|(name, _)| PathBuf::from("dicom").join(name))
        .collect();
    let revisions = files
        .iter()
        .map(|file| FileRevision::capture(&path, file.clone()))
        .collect::<Result<Vec<_>>>()?;
    let secondary = &mut snapshot
        .registered_workspace
        .as_mut()
        .context("graph")?
        .secondary[0];
    secondary.source = StudySource::Dicom {
        series_uid: fixtures::SERIES_UID.to_owned(),
        files,
    };
    secondary.revisions = revisions;
    save_to_file(&snapshot, &path)?;
    let reopened = open_registered_workspace(&path)?;
    assert_eq!(reopened.secondary()[0].shape, [3, 2, 4]);
    assert_eq!(reopened.secondary()[0].spacing, [2., 1.5, 0.5]);
    let db = crate::session::patients::PatientDatabase::open(&root.path().join("patients"))?;
    db.append("dicom", 0, &path)?;
    let subject = db.restore("dicom", 1)?;
    let graph = subject
        .snapshot()
        .registered_workspace
        .as_ref()
        .context("graph")?;
    assert_eq!(
        graph.secondary[0].source,
        StudySource::Dicom {
            series_uid: fixtures::SERIES_UID.to_owned(),
            files: members.iter().map(|(name, _)| dicom.join(name)).collect(),
        }
    );
    for (name, bytes) in &members {
        assert_eq!(fs::read(dicom.join(name))?, *bytes);
    }
    let secondary = &mut snapshot
        .registered_workspace
        .as_mut()
        .context("graph")?
        .secondary[0];
    if let StudySource::Dicom { series_uid, .. } = &mut secondary.source {
        *series_uid = "2.25.999".into();
    }
    save_to_file(&snapshot, &path)?;
    assert!(open_registered_workspace(&path).is_err());
    Ok(())
}

#[test]
fn registered_workspace_rejects_undefined_labels_and_invalid_mesh() -> Result<()> {
    let root = tempfile::tempdir()?;
    let path = root.path().join("workspace.json");
    let mut snapshot = fixture(&path)?;
    snapshot
        .registered_workspace
        .as_mut()
        .context("graph")?
        .labels
        .table
        .remove_label(LARGE_LABEL);
    save_to_file(&snapshot, &path)?;
    let error = open_registered_workspace(&path)
        .err()
        .context("undefined label must fail")?;
    assert!(format!("{error:#}").contains("has no definition"));

    let mut snapshot = fixture(&path)?;
    fs::write(root.path().join("surface.obj"), b"v 0 0 0\n")?;
    snapshot
        .registered_workspace
        .as_mut()
        .context("graph")?
        .meshes[0]
        .file = revision(&path, "surface.obj")?;
    save_to_file(&snapshot, &path)?;
    assert!(open_registered_workspace(&path).is_err());
    Ok(())
}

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
