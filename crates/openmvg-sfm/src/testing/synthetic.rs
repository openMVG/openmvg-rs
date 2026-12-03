// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! # Synthetic scene generator
//!
//! Builds the noise-free scene of the oracle fixture: points drawn uniformly in a cube centered
//! at the origin, seen by cameras on a circle around it, each looking at the origin.

use nalgebra::{Matrix3, Point2, Point3, Rotation3, Vector3};
use std::f64::consts::PI;

use openmvg_core::RunSeed;
use openmvg_core::camera::{Camera, CameraModel, PinholeCamera};
use openmvg_core::determinism::AlgorithmRng;
use openmvg_core::model::{
    CameraIntrinsics, StateValidationError, TrackId, ViewId, WorldToCameraPose,
};

/// Side length of the cube the points are drawn in.
const POINT_CUBE_SIZE: f64 = 2.0;
/// Radius of the circle the cameras stand on.
const CAMERA_CIRCLE_RADIUS: f64 = 5.0;

/// Configuration for synthetic scene generation.
#[derive(Debug, Clone)]
pub struct SyntheticSceneConfig {
    /// Number of views.
    pub num_cameras: usize,
    /// Number of 3D points.
    pub num_points: usize,
    /// Image dimensions (width, height).
    pub image_size: (usize, usize),
    /// Focal length in pixels.
    pub focal_length: f64,
    /// Random seed for reproducibility.
    pub seed: RunSeed,
    /// Minimum visibility per point.
    pub min_observations_per_point: usize,
}

impl Default for SyntheticSceneConfig {
    fn default() -> Self {
        Self {
            num_cameras: 10,
            num_points: 100,
            image_size: (640, 480),
            focal_length: 500.0,
            seed: RunSeed::from_u64(12345),
            min_observations_per_point: 3,
        }
    }
}

/// Generated synthetic scene with ground truth.
#[derive(Debug, Clone)]
pub struct SyntheticScene {
    /// Ground-truth camera poses, indexed by view.
    pub poses: Vec<(ViewId, WorldToCameraPose)>,
    /// Ground-truth points, indexed by their originating track.
    pub points: Vec<(TrackId, Point3<f64>)>,
    /// 2D observations keyed by `(view_id, track_id)`.
    pub observations: Vec<((ViewId, TrackId), Point2<f64>)>,
    /// Configuration used.
    pub config: SyntheticSceneConfig,
}

/// Panics on a fixture configuration no camera can represent; the fixture owns that contract.
#[allow(
    clippy::expect_used,
    reason = "the fixture configuration is a test-support contract"
)]
fn synthetic_intrinsic_data(
    config: &SyntheticSceneConfig,
) -> Result<CameraIntrinsics, StateValidationError> {
    let width = u32::try_from(config.image_size.0).expect("synthetic image width fits in u32");
    let height = u32::try_from(config.image_size.1).expect("synthetic image height fits in u32");
    let camera =
        PinholeCamera::try_with_focal(config.focal_length, width as f64 / 2.0, height as f64 / 2.0)
            .expect("synthetic focal length is valid");
    Ok(
        CameraIntrinsics::try_new(Camera::Pinhole(camera), width, height)
            .expect("synthetic camera matches its image domain"),
    )
}

/// Synthetic scene generator.
#[derive(Debug)]
pub struct SyntheticSceneGenerator {
    config: SyntheticSceneConfig,
    rng: AlgorithmRng,
}

impl SyntheticSceneGenerator {
    /// Create a new generator with the given configuration.
    pub fn new(config: SyntheticSceneConfig) -> Self {
        let seed = config.seed.derive("sfm/testing/synthetic-scene", &[]);
        let rng = AlgorithmRng::new(seed);
        Self { config, rng }
    }

    /// Generate the synthetic scene.
    pub fn generate(&mut self) -> Result<SyntheticScene, StateValidationError> {
        let intrinsics = synthetic_intrinsic_data(&self.config)?;

        // Generate camera poses
        let poses = self.generate_camera_poses()?;

        // Generate 3D points
        let points = self.generate_points();

        // Project points to cameras and create observations
        let mut observations = Vec::new();
        let mut track_lengths = vec![0_usize; points.len()];

        for (point_id, point_3d) in points.iter().enumerate() {
            for (view_id, pose) in poses.iter().enumerate() {
                if let Some(proj) = self.project_point(point_3d, pose, &intrinsics) {
                    // Check if within image bounds
                    if proj.x >= 0.0
                        && proj.x < self.config.image_size.0 as f64
                        && proj.y >= 0.0
                        && proj.y < self.config.image_size.1 as f64
                    {
                        let view_id = ViewId::new(view_id);
                        observations.push(((view_id, TrackId::new(point_id)), proj));
                        track_lengths[point_id] += 1;
                    }
                }
            }
        }

        let points: Vec<_> = points
            .into_iter()
            .zip(&track_lengths)
            .enumerate()
            .filter(|(_, (_, length))| **length >= self.config.min_observations_per_point)
            .map(|(point_id, (point, _))| (TrackId::new(point_id), point))
            .collect();

        Ok(SyntheticScene {
            poses: poses
                .into_iter()
                .enumerate()
                .map(|(view_id, pose)| (ViewId::new(view_id), pose))
                .collect(),
            points,
            observations,
            config: self.config.clone(),
        })
    }

    /// Cameras on a circle of radius [`CAMERA_CIRCLE_RADIUS`] in the plane z = 0, each looking
    /// at the origin.
    fn generate_camera_poses(&mut self) -> Result<Vec<WorldToCameraPose>, StateValidationError> {
        let radius = CAMERA_CIRCLE_RADIUS;
        let n = self.config.num_cameras;
        (0..n)
            .map(|i| {
                let angle = 2.0 * PI * i as f64 / n as f64;
                let center = Point3::new(radius * angle.cos(), radius * angle.sin(), 0.0);
                // Look at origin
                let look_dir = (Point3::origin() - center).normalize();
                let rotation = look_at_rotation(&look_dir, &Vector3::z());
                WorldToCameraPose::from_rotation_center(rotation, center)
            })
            .collect()
    }

    /// Points drawn uniformly in a cube of side [`POINT_CUBE_SIZE`] centered at the origin.
    fn generate_points(&mut self) -> Vec<Point3<f64>> {
        let half = POINT_CUBE_SIZE / 2.0;
        (0..self.config.num_points)
            .map(|_| {
                Point3::new(
                    half * self.rng.symmetric_unit_f64(),
                    half * self.rng.symmetric_unit_f64(),
                    half * self.rng.symmetric_unit_f64(),
                )
            })
            .collect()
    }

    /// Project a 3D point to 2D image coordinates.
    fn project_point(
        &self,
        point: &Point3<f64>,
        pose: &WorldToCameraPose,
        intrinsics: &CameraIntrinsics,
    ) -> Option<Point2<f64>> {
        // Transform to camera coordinates
        let camera_point = pose.project_to_camera(point);

        // Check if point is in front of camera
        if camera_point.z <= 0.0 {
            return None;
        }

        intrinsics.camera().project(&camera_point.coords).ok()
    }
}

/// Compute a **world-to-camera** rotation for a camera that looks toward `look_dir`.
///
/// Camera convention: +Z looks forward (into the scene), +X is right, +Y is up.
/// The returned rotation R satisfies: X_cam = R * X_world.
fn look_at_rotation(look_dir: &Vector3<f64>, up: &Vector3<f64>) -> Rotation3<f64> {
    // Forward direction (where camera looks) = +Z in camera frame
    let forward = look_dir.normalize();
    // Right vector = +X in camera frame
    let right = forward.cross(up).normalize();
    // Down vector = +Y in camera frame (CV convention, Y points down).
    // Must be `forward × right` so that {right, down, forward} is a *right-handed*
    // basis (right × down = forward). Using `right × forward` would yield a
    // left-handed triple, making R_c2w improper (det = -1) — an invalid rotation.
    let down = forward.cross(&right);

    // R_c2w (camera-to-world) has the world directions as columns.
    // We need R_w2c = R_c2w^T, i.e. the world directions as *rows*.
    let r_c2w = Matrix3::from_columns(&[right, down, forward]);
    Rotation3::from_matrix_unchecked(r_c2w.transpose())
}

/// Builder for creating synthetic scenes with fluent API.
#[derive(Debug)]
pub struct SyntheticSceneBuilder {
    config: SyntheticSceneConfig,
}

impl Default for SyntheticSceneBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl SyntheticSceneBuilder {
    /// Create a new builder with default configuration.
    pub fn new() -> Self {
        Self {
            config: SyntheticSceneConfig::default(),
        }
    }

    /// Set number of cameras.
    pub fn with_cameras(mut self, n: usize) -> Self {
        self.config.num_cameras = n;
        self
    }

    /// Set number of points.
    pub fn with_points(mut self, n: usize) -> Self {
        self.config.num_points = n;
        self
    }

    /// Set random seed.
    pub fn with_seed(mut self, seed: impl Into<RunSeed>) -> Self {
        self.config.seed = seed.into();
        self
    }

    /// Build and generate the scene.
    pub fn build(self) -> Result<SyntheticScene, StateValidationError> {
        let mut generator = SyntheticSceneGenerator::new(self.config);
        generator.generate()
    }
}
