//! Analytic synthetic registered surfaces, with no scanner or patient data.

use super::*;
use crate::session::workspace::{
    CanonicalLabels, FileRevision, FrameConvention, FrameTransform, FrameUnit, MeshReference,
    TransformKind, VolumeReference,
};
use crate::session::StudySource;
use gaia::domain::topology::PackedRows;
use ritk_annotation::LabelTable;

fn revision(path: &str) -> FileRevision {
    FileRevision {
        path: path.into(),
        sha256: "0".repeat(64),
    }
}

fn volume(path: &str, frame: &str) -> VolumeReference {
    VolumeReference {
        frame: frame.into(),
        source: StudySource::Path(path.into()),
        revisions: vec![revision(path)],
    }
}

fn graph() -> RegisteredWorkspace {
    RegisteredWorkspace {
        convention: FrameConvention::Lps,
        unit: FrameUnit::Millimeter,
        primary: volume("ct.nii", "ct"),
        secondary: vec![volume("mr.nii", "mr")],
        labels: CanonicalLabels {
            frame: "ct".into(),
            file: revision("labels.nii"),
            table: LabelTable::new(),
        },
        meshes: vec![MeshReference {
            frame: "capture".into(),
            file: revision("surface.obj"),
        }],
        transforms: vec![
            FrameTransform {
                from: "mr".into(),
                to: "ct".into(),
                kind: TransformKind::Rigid,
                matrix: [
                    0., -1., 0., 100., 1., 0., 0., -20., 0., 0., 1., 5., 0., 0., 0., 1.,
                ],
            },
            FrameTransform {
                from: "capture".into(),
                to: "mr".into(),
                kind: TransformKind::Rigid,
                matrix: [
                    1., 0., 0., 5., 0., 1., 0., -3., 0., 0., 1., 2., 0., 0., 0., 1.,
                ],
            },
        ],
    }
}

fn triangle() -> VtkPolyData {
    VtkPolyData {
        points: vec![[41., 91.5, 25.], [43., 91.5, 25.], [41., 92.5, 25.]],
        polygons: PackedRows::from_rows(vec![[0, 1, 2]]),
        ..Default::default()
    }
}

fn visible_pixels(image: &RgbaImage) -> usize {
    image
        .pixels()
        .chunks_exact(4)
        .filter(|pixel| pixel[3] == 255)
        .count()
}

#[test]
fn registered_surface_landmarks_and_double_sided_camera() -> Result<()> {
    let graph = graph();
    graph.validate()?;
    let input = triangle();
    let scene = RegisteredSurfaceScene::prepare(&graph, std::slice::from_ref(&input))?;
    // Independently evaluated chain:
    // (x,y,z)->(x+5,y-3,z+2)->(103-y,x-15,z+7).
    let expected = [[11.5, 26., 32.], [11.5, 28., 32.], [10.5, 26., 32.]];
    assert_eq!(scene.reference_points_mm(0), Some(expected.as_slice()));
    assert!(scene.reference_points_mm(1).is_none());
    // Uniform scaling must not stretch the 2:1 physical side lengths.
    assert_eq!(
        scene.display.points,
        vec![[0.5, -1., 0.], [0.5, 1., 0.], [-0.5, -1., 0.]]
    );
    assert_eq!(scene.display.polygons.len(), 2);
    assert_eq!(input.polygons.len(), 1);
    assert_eq!(input.points[0], [41., 91.5, 25.]);
    for elevation in [-90.0, 90.0] {
        let image = scene.render(128, 96, 17.0, elevation)?;
        assert_eq!(image.size(), [128, 96]);
        assert!(
            visible_pixels(&image) > 50,
            "an open capture must be visible at both poles"
        );
        assert!(image
            .pixels()
            .chunks_exact(4)
            .all(|pixel| pixel[3] == 255 || pixel.iter().all(|&value| value == 0)));
    }
    assert_eq!(
        scene.render(128, 96, 17.0, 90.0)?,
        scene.render(128, 96, 377.0, 90.0)?
    );
    assert_eq!(visible_pixels(&scene.render(128, 96, 0.0, 0.0)?), 0);
    Ok(())
}

#[test]
fn registered_surface_large_translation_preserves_local_display_precision() -> Result<()> {
    let mut graph = graph();
    let mesh = triangle();
    let scene = RegisteredSurfaceScene::prepare(&graph, std::slice::from_ref(&mesh))?;
    // Add a primary-frame translation beyond binary32's ability to store
    // sub-millimetre or millimetre detail; use dyadic coordinates throughout.
    let translation = 1_073_741_824.;
    graph.transforms[0].matrix[3] += translation;
    graph.transforms[0].matrix[7] -= translation;
    let translated = RegisteredSurfaceScene::prepare(&graph, &[mesh])?;
    assert_eq!(
        translated
            .reference_points_mm(0)
            .context("surface points")?[0],
        [translation + 11.5, 26.0 - translation, 32.]
    );
    assert_eq!(scene.display.points, translated.display.points);
    assert_eq!(
        scene.render(117, 97, 24.0, 33.0)?,
        translated.render(117, 97, 24.0, 33.0)?
    );
    Ok(())
}

#[test]
fn registered_surface_strips_and_separate_meshes_share_depth_buffer() -> Result<()> {
    let mut graph = graph();
    graph.meshes[0].frame = "ct".into();
    graph.meshes.push(MeshReference {
        frame: "ct".into(),
        file: revision("second.vtp"),
    });
    let front = VtkPolyData {
        points: vec![[-1., -1., 1.], [1., -1., 1.], [-1., 1., 1.], [1., 1., 1.]],
        triangle_strips: PackedRows::from_rows(vec![[0, 1, 2, 3]]),
        ..Default::default()
    };
    let back = VtkPolyData {
        points: vec![[-1., -1., -1.], [1., -1., 0.], [0., 1., -1.]],
        polygons: PackedRows::from_rows(vec![[0, 1, 2]]),
        ..Default::default()
    };
    let scene = RegisteredSurfaceScene::prepare(&graph, &[front.clone(), back.clone()])?;
    let faces: Vec<_> = scene.display.polygons.iter().collect();
    let expected: [&[u32]; 6] = [
        &[0, 1, 2],
        &[0, 2, 1],
        &[2, 1, 3],
        &[2, 3, 1],
        &[4, 5, 6],
        &[4, 6, 5],
    ];
    assert_eq!(faces.as_slice(), expected.as_slice());
    let image = scene.render(128, 128, 0.0, 90.0)?;
    // The front strip occludes the back triangle. Reversing mesh encounter
    // order cannot change the result with one camera and depth buffer.
    let reversed = RegisteredSurfaceScene::prepare(&graph, &[back, front])?;
    assert_eq!(image, reversed.render(128, 128, 0.0, 90.0)?);
    assert!(visible_pixels(&image) > 100);
    let mut only_front = scene;
    only_front.display.polygons =
        PackedRows::from_rows(vec![[0, 1, 2], [0, 2, 1], [2, 1, 3], [2, 3, 1]]);
    assert_eq!(image, only_front.render(128, 128, 0.0, 90.0)?);
    Ok(())
}

#[test]
fn registered_surface_reports_invalid_camera_topology_and_missing_chain() -> Result<()> {
    let mut graph = graph();
    let mesh = triangle();
    let scene = RegisteredSurfaceScene::prepare(&graph, std::slice::from_ref(&mesh))?;
    assert!(scene.render(0, 64, 0.0, 0.0).is_err());
    assert!(scene.render(64, 0, 0.0, 0.0).is_err());
    assert!(scene.render(usize::MAX, 64, 0.0, 0.0).is_err());
    assert!(scene.render(64, 64, f64::NAN, 0.0).is_err());
    assert!(scene.render(64, 64, 0.0, 91.0).is_err());
    let mut bad_polygon = mesh.clone();
    bad_polygon.points.push([40., 93., 25.]);
    bad_polygon.polygons = PackedRows::from_rows(vec![[0, 1, 2, 3]]);
    assert!(RegisteredSurfaceScene::prepare(&graph, &[bad_polygon]).is_err());
    graph.transforms.truncate(1);
    assert!(RegisteredSurfaceScene::prepare(&graph, &[mesh]).is_err());
    graph.meshes.clear();
    let empty = RegisteredSurfaceScene::prepare(&graph, &[])?;
    assert!(empty.is_empty());
    assert!(empty.render(64, 64, 0.0, 0.0).is_err());
    Ok(())
}
