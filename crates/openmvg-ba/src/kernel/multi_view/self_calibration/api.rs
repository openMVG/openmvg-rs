// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Public state and workspace for opt-in camera self-calibration.

#![deny(missing_docs)]

#[cfg(any(test, feature = "unstable-internals"))]
use super::super::MultiViewBundleAdjustmentError;
use super::super::PixelObservation;
#[cfg(feature = "unstable-internals")]
use super::super::ScaleGauge;
#[cfg(any(test, feature = "unstable-internals"))]
use super::super::dense::DenseBundleAdjustmentWorkspace;
use super::super::model::ObservationModel;
#[cfg(feature = "unstable-internals")]
use crate::numerics::refine::NoiseModel;
use openmvg_core::camera::Camera;

/// Centered two-coefficient radial camera model.
///
/// A positive-depth camera point `(X, Y, Z)` maps to
/// `focal * (1 + k1*r² + k2*r⁴) * (X/Z, Y/Z)`.
/// This uses the intrinsic parameterization of BAL (Bundle Adjustment in the
/// Large) after converting BAL's negative-depth, negated-image-coordinate
/// convention.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RadialCamera {
    /// Positive focal length in pixels.
    pub focal: f64,
    /// Quadratic radial-distortion coefficient.
    pub k1: f64,
    /// Quartic radial-distortion coefficient.
    pub k2: f64,
}

impl RadialCamera {
    /// Construct a centered radial camera.
    pub const fn new(focal: f64, k1: f64, k2: f64) -> Self {
        Self { focal, k1, k2 }
    }

    /// Invert a centered radial measurement into a unit camera bearing.
    ///
    /// Returns `None` for invalid camera state, non-finite measurements, or
    /// measurements outside the central orientation-preserving branch.
    #[cfg(any(test, feature = "unstable-internals"))]
    pub fn bearing(self, measurement: [f64; 2]) -> Option<[f64; 3]> {
        super::super::model::radial_bearing(self, &measurement)
    }

    pub(crate) fn is_valid(self) -> bool {
        self.focal.is_finite() && self.focal > 0.0 && self.k1.is_finite() && self.k2.is_finite()
    }
}

/// Sparse point-major pixel tracks for camera self-calibration.
///
/// Each row is a pixel in the frame of the lens that sees it. A radial lens group has no principal
/// point variable, so its rows are pixels already centered on the principal point; a group seen
/// through a fixed camera ([`with_fixed_lenses`](Self::with_fixed_lenses)) applies that camera's
/// own principal point, so its rows stay raw image pixels. One table can mix both kinds of rows,
/// one kind per group.
///
/// Rows name their camera, or, with [`with_view_poses`](Self::with_view_poses), their view: then
/// the camera-to-group map is a view-to-group map, and each view is taken from the camera pose
/// `view_poses` gives it, so views that share a pose can see through different groups.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SelfCalibratingMeasurements<'a> {
    pub(super) observations: &'a [PixelObservation],
    pub(super) point_offsets: &'a [usize],
    pub(super) fixed: &'a [Option<Camera>],
    pub(super) view_poses: &'a [usize],
    pub(super) view_sensors: &'a [usize],
}

impl<'a> SelfCalibratingMeasurements<'a> {
    /// Construct measurements from point-major CSR tracks.
    ///
    /// `point_offsets` must have one more entry than the point slice supplied
    /// to the solver, and each free point needs at least two observations.
    pub const fn new(observations: &'a [PixelObservation], point_offsets: &'a [usize]) -> Self {
        Self {
            observations,
            point_offsets,
            fixed: &[],
            view_poses: &[],
            view_sensors: &[],
        }
    }

    /// Let rows name views, each taken from camera pose `view_poses[view]`; empty when rows name
    /// cameras. The camera-to-group map then holds one group per view.
    pub const fn with_view_poses(mut self, view_poses: &'a [usize]) -> Self {
        self.view_poses = view_poses;
        self
    }

    /// See each view of [`Self::with_view_poses`] through the sensor `view_sensors[view]`, an
    /// index into the sensor transforms of the solve's state, composed with its camera pose;
    /// empty when no view has a sensor.
    pub const fn with_view_sensors(mut self, view_sensors: &'a [usize]) -> Self {
        self.view_sensors = view_sensors;
        self
    }

    /// The sensor of each view; empty when no view has one.
    #[cfg(feature = "faer")]
    pub(in crate::kernel::multi_view) const fn view_sensors(self) -> &'a [usize] {
        self.view_sensors
    }

    /// See some intrinsic groups through a fixed camera instead of their radial lens.
    ///
    /// `fixed` is empty, or holds one entry per intrinsic group. A `Some` group projects through
    /// its fixed camera, pinhole, Brown-Conrady, fisheye or spherical, with any focal lengths,
    /// distortion and principal point, in that camera's own domain, and its radial value is
    /// ignored; its rows are raw image pixels. A `None` group keeps its radial lens and its
    /// centered rows. A group with a fixed camera has no variable to refine: a solve refuses it
    /// with `FixedLensNotHeld` unless it is a fixed intrinsic block.
    pub const fn with_fixed_lenses(mut self, fixed: &'a [Option<Camera>]) -> Self {
        self.fixed = fixed;
        self
    }

    /// Number of pixel observations.
    #[cfg(feature = "unstable-internals")]
    pub const fn observation_count(self) -> usize {
        self.observations.len()
    }

    /// Number of point tracks represented by the CSR offsets.
    #[cfg(feature = "unstable-internals")]
    pub const fn point_count(self) -> usize {
        self.point_offsets.len().saturating_sub(1)
    }

    #[cfg(feature = "faer")]
    pub(in crate::kernel::multi_view) const fn observations(self) -> &'a [PixelObservation] {
        self.observations
    }

    #[cfg(feature = "faer")]
    pub(in crate::kernel::multi_view) const fn point_offsets(self) -> &'a [usize] {
        self.point_offsets
    }

    /// The camera pose of each view; empty when rows name cameras.
    #[cfg(feature = "faer")]
    pub(in crate::kernel::multi_view) const fn view_poses(self) -> &'a [usize] {
        self.view_poses
    }
}

/// The observation model of `measurements` with per-camera intrinsics, or with intrinsic groups
/// when `camera_to_group` maps every camera to one, and the fixed cameras `measurements` gives
/// some of them.
pub(in crate::kernel::multi_view) fn radial_model<'a>(
    measurements: SelfCalibratingMeasurements<'a>,
    cameras: &'a [RadialCamera],
    camera_to_group: Option<&'a [usize]>,
) -> ObservationModel<'a> {
    match camera_to_group {
        Some(camera_to_group) => ObservationModel::radial_grouped(
            measurements.observations,
            measurements.point_offsets,
            cameras,
            camera_to_group,
        ),
        None => ObservationModel::radial(
            measurements.observations,
            measurements.point_offsets,
            cameras,
        ),
    }
    .with_fixed_lenses(measurements.fixed)
    .with_view_poses(measurements.view_poses)
    .with_view_sensors(measurements.view_sensors)
}

/// Zero-copy radial self-calibration problem description.
///
/// Intrinsics may be per-camera or shared through `camera_to_group`. Poses,
/// points, solver scratch, and nonlinear controls are arguments of each
/// operation. The same value drives sparse optimization, lifecycle evaluation,
/// and selected-track triangulation without allocating.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg(feature = "unstable-internals")]
pub struct SelfCalibratingBundleAdjustmentProblem<'a> {
    measurements: SelfCalibratingMeasurements<'a>,
    intrinsic_groups: &'a [RadialCamera],
    camera_to_group: Option<&'a [usize]>,
    gauge: ScaleGauge,
    noise: NoiseModel<'a>,
}

#[cfg(feature = "unstable-internals")]
impl<'a> SelfCalibratingBundleAdjustmentProblem<'a> {
    /// Borrow a per-camera radial problem with unit residual noise.
    #[cfg(feature = "unstable-internals")]
    pub const fn new(
        measurements: SelfCalibratingMeasurements<'a>,
        cameras: &'a [RadialCamera],
        gauge: ScaleGauge,
    ) -> Self {
        Self {
            measurements,
            intrinsic_groups: cameras,
            camera_to_group: None,
            gauge,
            noise: NoiseModel::Unit,
        }
    }

    /// Borrow a grouped radial problem with unit residual noise.
    #[cfg(feature = "unstable-internals")]
    pub const fn new_grouped(
        measurements: SelfCalibratingMeasurements<'a>,
        intrinsic_groups: &'a [RadialCamera],
        camera_to_group: &'a [usize],
        gauge: ScaleGauge,
    ) -> Self {
        Self {
            measurements,
            intrinsic_groups,
            camera_to_group: Some(camera_to_group),
            gauge,
            noise: NoiseModel::Unit,
        }
    }

    /// Attach shared or per-observation residual standard deviations.
    #[cfg(feature = "unstable-internals")]
    pub const fn with_noise(mut self, noise: NoiseModel<'a>) -> Self {
        self.noise = noise;
        self
    }

    /// Borrowed point-major radial measurements.
    #[cfg(feature = "unstable-internals")]
    pub const fn measurements(self) -> SelfCalibratingMeasurements<'a> {
        self.measurements
    }

    /// Borrowed radial intrinsic groups.
    #[cfg(feature = "unstable-internals")]
    pub const fn intrinsic_groups(self) -> &'a [RadialCamera] {
        self.intrinsic_groups
    }

    /// Camera-to-group assignment, or `None` for per-camera intrinsics.
    #[cfg(feature = "unstable-internals")]
    pub const fn camera_to_group(self) -> Option<&'a [usize]> {
        self.camera_to_group
    }

    /// Selected monocular scale treatment.
    #[cfg(feature = "unstable-internals")]
    pub const fn gauge(self) -> ScaleGauge {
        self.gauge
    }

    /// Residual-noise model applied during whitening.
    #[cfg(feature = "unstable-internals")]
    pub const fn noise(self) -> NoiseModel<'a> {
        self.noise
    }

    /// Number of observations in all point tracks.
    #[cfg(feature = "unstable-internals")]
    pub const fn observation_count(self) -> usize {
        self.measurements.observation_count()
    }

    /// Number of point tracks represented by the CSR offsets.
    #[cfg(feature = "unstable-internals")]
    pub const fn point_count(self) -> usize {
        self.measurements.point_count()
    }
}

/// Reusable allocation for the dense self-calibrating covariance.
///
/// For a nonzero camera capacity, construction allocates for the maximum
/// `3 + 9 * (camera_capacity - 1)` reduced dimension: three anchor-camera
/// intrinsics and nine parameters for every other camera.
#[cfg(any(test, feature = "unstable-internals"))]
pub struct SelfCalibrationWorkspace {
    pub(super) dense: DenseBundleAdjustmentWorkspace,
}

#[cfg(any(test, feature = "unstable-internals"))]
impl SelfCalibrationWorkspace {
    /// Allocate a reusable workspace.
    pub fn try_new(
        camera_capacity: usize,
        point_capacity: usize,
    ) -> Result<Self, MultiViewBundleAdjustmentError> {
        let variable_camera_dimension = camera_capacity
            .saturating_sub(1)
            .checked_mul(9)
            .ok_or(MultiViewBundleAdjustmentError::CameraCapacityOverflow)?;
        let anchor_dimension = if camera_capacity == 0 { 0 } else { 3 };
        let camera_dimension = variable_camera_dimension
            .checked_add(anchor_dimension)
            .ok_or(MultiViewBundleAdjustmentError::CameraCapacityOverflow)?;
        Ok(Self {
            dense: DenseBundleAdjustmentWorkspace::try_new_with_dimension(
                camera_capacity,
                point_capacity,
                camera_dimension,
            )?,
        })
    }

    /// Maximum number of cameras accepted by the workspace.
    #[cfg(feature = "unstable-internals")]
    pub const fn camera_capacity(&self) -> usize {
        self.dense.camera_capacity()
    }

    /// Maximum number of points accepted by the workspace.
    #[cfg(feature = "unstable-internals")]
    pub const fn point_capacity(&self) -> usize {
        self.dense.point_capacity()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn workspace_allocates_the_exact_free_gauge_maximum() {
        for (cameras, expected_dimension) in [(0, 0), (1, 3), (4, 30)] {
            let workspace = SelfCalibrationWorkspace::try_new(cameras, 4)
                .expect("small workspace capacity must fit");
            assert_eq!(workspace.dense.step.len(), expected_dimension);
            assert_eq!(
                workspace.dense.hessian.len(),
                expected_dimension * expected_dimension
            );
        }
    }
}
