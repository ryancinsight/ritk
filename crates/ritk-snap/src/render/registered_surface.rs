//! Host-neutral CPU preview of revision-verified registered surfaces.
//!
//! Surface positions are transformed into the primary LPS/mm frame in f64
//! before a single uniform, display-only recentering and normalization for
//! the existing f32 mesh renderer. This preview neither registers nor edits
//! a mesh or label map. All surfaces share one camera and depth buffer.
//!
//! Arbitrary nontriangular polygon cells are not yet supported: a fan can
//! falsely fill concave faces. Triangle strips are expanded losslessly.
//! Unlabelled surface files receive a neutral material; their indices and
//! winding do not imply an anatomical segmentation label.

use super::{DirectionalLight, MeshCamera, MeshRenderer, PhongMaterial, RgbaImage};
use crate::session::workspace::{OpenedWorkspace, RegisteredWorkspace};
use anyhow::{ensure, Context, Result};
use gaia::domain::topology::PackedRowsBuilder;
use metis_platform::framebuffer::MAX_PIXELS;
use ritk_vtk::VtkPolyData;

/// Prepared, immutable registered surface preview, reusable across hosts and
/// camera angles without reading sources or repeating physical transforms.
#[derive(Debug)]
pub struct RegisteredSurfaceScene {
    /// Exact transformed coordinates (to the precision of the admitted source)
    /// in mesh order, still in primary-frame LPS millimetres.
    reference_points: Vec<Vec<[f64; 3]>>,
    /// A fused display-only mesh; all faces use a neutral material and share
    /// a depth buffer. Source topology is untouched.
    display: VtkPolyData,
}

impl RegisteredSurfaceScene {
    /// Prepare surfaces from a fully admitted registered workspace.
    pub fn from_workspace(workspace: &OpenedWorkspace) -> Result<Self> {
        let graph = workspace
            .snapshot()
            .registered_workspace
            .as_ref()
            .context("registered workspace is missing its graph")?;
        Self::prepare(graph, workspace.meshes())
    }

    fn prepare(graph: &RegisteredWorkspace, meshes: &[VtkPolyData]) -> Result<Self> {
        ensure!(
            graph.meshes.len() == meshes.len(),
            "registered surface references and payloads disagree"
        );
        let mut reference_points = Vec::with_capacity(meshes.len());
        let mut low = [f64::INFINITY; 3];
        let mut high = [f64::NEG_INFINITY; 3];
        let mut point_count = 0usize;
        let mut triangle_count = 0usize;
        for (reference, mesh) in graph.meshes.iter().zip(meshes) {
            ensure!(
                !mesh.points.is_empty()
                    && mesh.polygons.iter().all(|face| face.len() == 3)
                    && mesh.triangle_strips.iter().all(|strip| strip.len() >= 3),
                "surface {} needs triangulated polygon cells for display",
                reference.file.path.display()
            );
            mesh.validate().map_err(anyhow::Error::msg)?;
            point_count = point_count
                .checked_add(mesh.points.len())
                .context("surface point count overflow")?;
            triangle_count = triangle_count
                .checked_add(mesh.polygons.len())
                .context("surface triangle count overflow")?;
            for strip in mesh.triangle_strips.iter() {
                triangle_count = triangle_count
                    .checked_add(strip.len() - 2)
                    .context("surface strip triangle count overflow")?;
            }
            let mut points = Vec::new();
            points.try_reserve_exact(mesh.points.len())?;
            let transform = graph.prepare_frame_to_reference(&reference.frame)?;
            for point in &mesh.points {
                let point = transform.map_point(point.map(f64::from))?;
                for i in 0..3 {
                    low[i] = low[i].min(point[i]);
                    high[i] = high[i].max(point[i]);
                }
                points.push(point);
            }
            reference_points.push(points);
        }
        if meshes.is_empty() {
            return Ok(Self {
                reference_points,
                display: VtkPolyData::default(),
            });
        }
        ensure!(
            u32::try_from(point_count).is_ok() && triangle_count > 0,
            "registered surface scene has too many points or no triangles"
        );
        // The physical center and uniform scale are calculated in f64 so
        // large patient translations do not discard local surface detail.
        let center: [f64; 3] = std::array::from_fn(|i| low[i].midpoint(high[i]));
        let scale = (0..3)
            .map(|i| (high[i] - center[i]).max(center[i] - low[i]))
            .fold(0.0, f64::max);
        ensure!(
            scale.is_finite() && scale > 0.0,
            "registered surface has no usable physical extent"
        );
        let mut points = Vec::new();
        points.try_reserve_exact(point_count)?;
        // Two windings enable display of open captures without assigning an
        // unqualified inside/outside orientation; the shared renderer culls
        // the back face. This is display-only topology.
        let face_count = triangle_count
            .checked_mul(2)
            .context("double-sided surface face count overflow")?;
        let index_count = face_count
            .checked_mul(3)
            .context("surface index count overflow")?;
        let mut faces = PackedRowsBuilder::try_with_capacity(face_count, index_count)
            .map_err(|error| anyhow::anyhow!("surface face allocation: {error}"))?;
        for (source, physical_points) in meshes.iter().zip(&reference_points) {
            let offset = u32::try_from(points.len())?;
            for point in physical_points {
                points.push(std::array::from_fn(|i| {
                    ((point[i] - center[i]) / scale) as f32
                }));
            }
            let mut add_triangle = |a, b, c| {
                // Repeated indices in strips represent degenerate stitch
                // triangles, not a physical surface to display.
                if a != b && b != c && a != c {
                    faces.push_row([offset + a, offset + b, offset + c]);
                    faces.push_row([offset + a, offset + c, offset + b]);
                }
            };
            for face in source.polygons.iter() {
                add_triangle(face[0], face[1], face[2]);
            }
            for strip in source.triangle_strips.iter() {
                for (i, triangle) in strip.windows(3).enumerate() {
                    if i.is_multiple_of(2) {
                        add_triangle(triangle[0], triangle[1], triangle[2]);
                    } else {
                        add_triangle(triangle[1], triangle[0], triangle[2]);
                    }
                }
            }
        }
        let display = VtkPolyData {
            points,
            polygons: faces.finish(),
            ..Default::default()
        };
        ensure!(
            !display.polygons.is_empty(),
            "registered surface has no non-repeated triangle indices"
        );
        Ok(Self {
            reference_points,
            display,
        })
    }

    /// Whether the workspace has no supplied surface assets.
    pub fn is_empty(&self) -> bool {
        self.reference_points.is_empty()
    }

    /// Registered geometry in physical LPS/mm, independent of display framing,
    /// indexed by the registered workspace's mesh order.
    pub fn reference_points_mm(&self, mesh_index: usize) -> Option<&[[f64; 3]]> {
        self.reference_points.get(mesh_index).map(Vec::as_slice)
    }

    /// Render a bounded RGBA preview, with camera azimuth measured from +L
    /// toward +P and elevation toward +S. No display scale is a physical ruler;
    /// the camera is perspective and automatically fits all supplied surfaces.
    pub fn render(
        &self,
        width: usize,
        height: usize,
        azimuth_deg: f64,
        elevation_deg: f64,
    ) -> Result<RgbaImage> {
        ensure!(
            !self.is_empty(),
            "registered workspace has no surface assets"
        );
        ensure!(
            width > 0
                && height > 0
                && i32::try_from(width).is_ok()
                && i32::try_from(height).is_ok()
                && width
                    .checked_mul(height)
                    .is_some_and(|count| count <= MAX_PIXELS && count.checked_mul(4).is_some()),
            "registered surface viewport dimensions are invalid"
        );
        ensure!(
            azimuth_deg.is_finite()
                && elevation_deg.is_finite()
                && (-90.0..=90.0).contains(&elevation_deg),
            "invalid registered surface camera angles"
        );
        let azimuth = azimuth_deg.rem_euclid(360.0).to_radians();
        let elevation = elevation_deg.to_radians();
        let (sin_azimuth, cos_azimuth) = azimuth.sin_cos();
        let (sin_elevation, cos_elevation) = elevation.sin_cos();
        let direction = [
            cos_elevation * cos_azimuth,
            cos_elevation * sin_azimuth,
            sin_elevation,
        ];
        // Camera up is the elevation derivative, remaining well-defined at
        // either pole instead of becoming parallel to the view direction.
        let up = [
            -sin_elevation * cos_azimuth,
            -sin_elevation * sin_azimuth,
            cos_elevation,
        ];
        let aspect = width as f64 / height as f64;
        let fov_y = std::f64::consts::FRAC_PI_4;
        let half_angle = (fov_y * 0.5).min(((fov_y * 0.5).tan() * aspect).atan());
        // Uniformly normalized coordinates are within the unit cube; the
        // circumsphere fits the smaller of the vertical/horizontal frusta.
        let radius = 3.0_f64.sqrt();
        let distance = 1.1 * radius / half_angle.sin();
        let camera = MeshCamera {
            eye: direction.map(|value| (distance * value) as f32),
            target: [0.0; 3],
            up: up.map(|value| value as f32),
            fov_y: fov_y as f32,
            aspect: aspect as f32,
            near: (distance - radius * 1.1) as f32,
            far: (distance + radius * 1.1) as f32,
        };
        ensure!(
            camera.near > 0.0 && camera.far > camera.near,
            "registered surface viewport aspect exceeds camera precision"
        );
        let material = PhongMaterial {
            ambient: [0.17, 0.20, 0.23],
            diffuse: [0.50, 0.65, 0.72],
            specular: [0.15; 3],
            ..Default::default()
        };
        let light = DirectionalLight {
            direction: direction.map(|value| value as f32),
            ..Default::default()
        };
        // MeshRenderer output is already premultiplied here: it writes only
        // opaque shaded triangles and transparent black background.
        let pixels =
            MeshRenderer::new(width, height).render(&self.display, &camera, &material, &[light]);
        Ok(RgbaImage::new([width, height], pixels))
    }
}

#[cfg(test)]
#[path = "tests_registered_surface.rs"]
mod tests;
