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
    assert_eq!(scene.display.polygons.len(), 1);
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
    let expected: [&[u32]; 3] = [&[0, 1, 2], &[2, 1, 3], &[4, 5, 6]];
    assert_eq!(faces.as_slice(), expected.as_slice());
    let image = scene.render(128, 128, 0.0, 90.0)?;
    // The front strip occludes the back triangle. Reversing mesh encounter
    // order cannot change the result with one camera and depth buffer.
    let reversed = RegisteredSurfaceScene::prepare(&graph, &[back, front])?;
    assert_eq!(image, reversed.render(128, 128, 0.0, 90.0)?);
    assert!(visible_pixels(&image) > 100);
    let mut only_front = scene;
    only_front.display.polygons = PackedRows::from_rows(vec![[0, 1, 2], [2, 1, 3]]);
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

fn wavy_mesh(side: u16) -> VtkPolyData {
    let mut points = Vec::new();
    let mut faces = Vec::new();
    for row in 0..side {
        for col in 0..side {
            let x = 2.0 * f32::from(col) / f32::from(side - 1) - 1.0;
            let y = 2.0 * f32::from(row) / f32::from(side - 1) - 1.0;
            points.push([x, y, 0.2 * (3.0 * x).sin() * (4.0 * y).cos()]);
        }
    }
    let stride = u32::from(side);
    for row in 0..stride - 1 {
        for col in 0..stride - 1 {
            let a = row * stride + col;
            let b = a + 1;
            let c = a + stride;
            let d = c + 1;
            // Mix source windings so both branches execute in each camera.
            faces.push([a, b, c]);
            faces.push([b, c, d]);
        }
    }
    VtkPolyData {
        points,
        polygons: PackedRows::from_rows(faces),
        ..Default::default()
    }
}

fn doubled(mesh: &VtkPolyData) -> VtkPolyData {
    let mut reference = mesh.clone();
    let faces: Vec<_> = mesh
        .polygons
        .iter()
        .flat_map(|f| [[f[0], f[1], f[2]], [f[0], f[2], f[1]]])
        .collect();
    reference.polygons = PackedRows::from_rows(faces);
    reference
}

fn surface_camera(eye: [f32; 3], width: u16, height: u16) -> MeshCamera {
    MeshCamera {
        eye,
        aspect: f32::from(width) / f32::from(height),
        ..Default::default()
    }
}

#[test]
fn registered_surface_single_winding_matches_doubled_reference() {
    let mesh = wavy_mesh(17);
    let reference = doubled(&mesh);
    assert_eq!(reference.polygons.len(), 2 * mesh.polygons.len());
    let material = PhongMaterial::default();
    let lights = [DirectionalLight::default()];
    for eye in [[0., 0., 3.], [0., 0., -3.], [2., 1., 3.], [-3., 2., -1.]] {
        let renderer = MeshRenderer::new(127, 91);
        let camera = surface_camera(eye, 127, 91);
        let expected = renderer.render(&reference, &camera, &material, &lights);
        let actual = renderer.render_double_sided(&mesh, &camera, &material, &lights);
        assert!(expected.chunks_exact(4).any(|p| p[3] == 255));
        assert_eq!(actual, expected);
    }
}

#[test]
#[ignore = "explicit same-runner release comparison"]
fn registered_surface_single_winding_release_comparison() -> Result<()> {
    use std::{fmt::Write as _, hint::black_box, time::Instant};
    let mesh = wavy_mesh(96);
    let reference = doubled(&mesh);
    let renderer = MeshRenderer::new(512, 512);
    let material = PhongMaterial::default();
    let lights = [DirectionalLight::default()];
    let mut csv = String::from(
        "view,triangles,old_index_bytes,new_index_bytes,old_median_ns,new_median_ns\n",
    );
    for (view, eye) in [
        ("front", [0., 0., 3.]),
        ("back", [0., 0., -3.]),
        ("oblique", [2., 1., 3.]),
    ] {
        let camera = surface_camera(eye, 512, 512);
        let old = || renderer.render(&reference, &camera, &material, &lights);
        let new = || renderer.render_double_sided(&mesh, &camera, &material, &lights);
        assert_eq!(old(), new());
        let mut before = [0; 11];
        let mut after = [0; 11];
        for i in 0..11 {
            let mut timed_old = || {
                let start = Instant::now();
                let frame = old();
                before[i] = start.elapsed().as_nanos();
                black_box(frame)
            };
            let mut timed_new = || {
                let start = Instant::now();
                let frame = new();
                after[i] = start.elapsed().as_nanos();
                black_box(frame)
            };
            let (a, b) = if i % 2 == 0 {
                (timed_old(), timed_new())
            } else {
                let b = timed_new();
                (timed_old(), b)
            };
            assert_eq!(a, b);
        }
        before.sort_unstable();
        after.sort_unstable();
        let bytes = mesh.polygons.len() * 3 * std::mem::size_of::<u32>();
        writeln!(
            csv,
            "{view},{},{},{},{},{}",
            mesh.polygons.len(),
            bytes * 2,
            bytes,
            before[5],
            after[5]
        )?;
    }
    std::fs::write(std::env::var("RITK_SURFACE_WINDING_COMPARISON")?, csv)?;
    Ok(())
}

#[test]
#[ignore = "explicit same-runner raster comparison"]
fn registered_surface_raster_release_comparison() -> Result<()> {
    use std::{fmt::Write as _, hint::black_box, time::Instant};
    let mut timings = String::new();
    let output = std::path::PathBuf::from(std::env::var("RITK_RASTER_OUTPUT")?);
    std::fs::create_dir_all(&output)?;
    let material = PhongMaterial::default();
    let lights = [DirectionalLight::default()];
    let renderer = MeshRenderer::new(512, 512);
    for (name, side) in [("large_faces", 2), ("dense_mesh", 96)] {
        let mesh = wavy_mesh(side);
        for (view, eye) in [
            ("front", [0., 0., 3.]),
            ("back", [0., 0., -3.]),
            ("oblique", [2., 1., 3.]),
        ] {
            let camera = surface_camera(eye, 512, 512);
            let warm = renderer.render_double_sided(&mesh, &camera, &material, &lights);
            let start = Instant::now();
            let frame = black_box(renderer.render_double_sided(&mesh, &camera, &material, &lights));
            let elapsed = start.elapsed().as_nanos();
            assert_eq!(warm, frame);
            assert!(frame.chunks_exact(4).any(|p| p[3] == 255));
            std::fs::write(output.join(format!("{name}-{view}.rgba")), frame)?;
            writeln!(timings, "RASTER_CASE {name}-{view} {elapsed}")?;
        }
    }
    std::fs::write(std::env::var("RITK_RASTER_METRICS")?, timings)?;
    Ok(())
}
