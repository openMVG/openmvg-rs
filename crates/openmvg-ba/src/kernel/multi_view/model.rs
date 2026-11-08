// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The observation model of the multi-view kernels: what each residual measures and through
//! which lens a camera point reaches it.
//!
//! A residual is the angle between two bearings, or a pixel offset through the [`Lens`] of its
//! observation: a fixed Core camera, or a centered radial lens group that a self-calibrating
//! solve refines. A self-calibrating table can also see some of its groups through a fixed Core
//! camera, whose observations are then raw pixels. Every kernel stage (linearization, cost,
//! triangulation, validation and the inverse-domain diagnostic) evaluates an observation through
//! its lens, so one table decides how every residual is computed.
//!
//! A fixed lens projects in its own Core domain. A pinhole or Brown-Conrady camera sees only
//! points in front of its image plane, but a fisheye camera sees up to the end of its polynomial's
//! increasing branch, beyond 90 degrees, and a spherical camera sees every direction but its two
//! poles, where the longitude has no derivative. A spherical pixel offset takes the shorter way
//! around the image, because longitude is periodic.
//!
//! Radial lens groups use the centered radial projection and its analytic local Jacobians.
//! Physical forward and inverse measurements use the principal increasing radial branch, ending
//! at the first positive zero of `1 + 3*k1*r² + 5*k2*r⁴`.

use super::super::RelativePose;
use super::{
    AngularObservation, MultiViewBundleAdjustmentError, MultiViewMeasurements, PixelObservation,
    self_calibration::RadialCamera,
};
use crate::kernel::projection::{Projection, angular_projection, pixel_residual};
use nalgebra::{Point2, Vector3};
use openmvg_core::camera::{Camera, CameraModel};
#[cfg(all(feature = "parallel", feature = "faer"))]
use rayon::prelude::*;

/// Residual model and physical domain bound into a reusable workspace signature.
#[cfg_attr(not(feature = "faer"), allow(dead_code))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ObservationModelIdentity {
    Angular,
    FixedPerspective,
    Radial,
}

/// The lens through which one pixel observation sees its camera point.
#[derive(Clone, Copy)]
pub(super) enum Lens<'a> {
    /// A fixed Core camera, on raw image pixels, which projects and inverts with Core's pixel
    /// model, in Core's domain: pinhole, Brown-Conrady, fisheye or spherical.
    Fixed(&'a Camera),
    /// A centered radial lens `(f, k1, k2)`, which a self-calibrating solve refines.
    Radial(RadialCamera),
}

impl Lens<'_> {
    /// Whether the lens has finite parameters and positive focal lengths; a fixed lens must also
    /// have valid distortion coefficients. A spherical camera has no focal length: Core accepts
    /// only an even, nonzero image width.
    fn is_valid(self) -> bool {
        match self {
            Self::Fixed(camera) => {
                let (fx, fy, cx, cy) = match camera {
                    Camera::Pinhole(camera) => (
                        camera.focal_x(),
                        camera.focal_y(),
                        camera.principal_x(),
                        camera.principal_y(),
                    ),
                    Camera::BrownConrady(camera) => {
                        if camera.radial_distortion().validate().is_err()
                            || camera.tangential_distortion().validate().is_err()
                        {
                            return false;
                        }
                        (
                            camera.focal_x(),
                            camera.focal_y(),
                            camera.principal_x(),
                            camera.principal_y(),
                        )
                    }
                    Camera::Fisheye(camera) => {
                        if camera.fisheye_distortion().validate().is_err() {
                            return false;
                        }
                        (
                            camera.focal_x(),
                            camera.focal_y(),
                            camera.principal_x(),
                            camera.principal_y(),
                        )
                    }
                    Camera::Spherical(camera) => {
                        return camera.width() > 0 && camera.width().is_multiple_of(2);
                    }
                };
                [fx, fy, cx, cy].iter().all(|value| value.is_finite()) && fx > 0.0 && fy > 0.0
            }
            Self::Radial(camera) => camera.is_valid(),
        }
    }

    /// The residual `predicted - observation` in pixels and its derivative with respect to the
    /// camera point, or `None` outside the lens's projection domain.
    #[inline(always)]
    fn project(self, observation: &[f64; 2], camera_point: &[f64; 3]) -> Option<Projection> {
        match self {
            Self::Fixed(camera) => core_projection(camera, observation, camera_point),
            Self::Radial(camera) => radial_projection(camera, observation, camera_point),
        }
    }

    /// [`project`](Self::project) and, for a radial lens, the derivative of the prediction with
    /// respect to `(log f, k1, k2)`; a fixed lens has no intrinsic variables.
    #[inline(always)]
    #[cfg_attr(not(feature = "faer"), allow(dead_code))]
    fn linearize(
        self,
        observation: &[f64; 2],
        camera_point: &[f64; 3],
    ) -> Option<(Projection, Option<[[f64; 3]; 2]>)> {
        match self {
            Self::Radial(camera) => radial_linearization(camera, observation, camera_point)
                .map(|(projection, intrinsics)| (projection, Some(intrinsics))),
            Self::Fixed(_) => Some((self.project(observation, camera_point)?, None)),
        }
    }

    /// The unit camera bearing of a measured pixel, or `None` where the lens cannot invert it
    /// unambiguously. Validation has checked a fixed lens.
    fn bearing(self, measurement: &[f64; 2]) -> Option<[f64; 3]> {
        match self {
            Self::Fixed(camera) => {
                let bearing = camera
                    .bearing(&Point2::new(measurement[0], measurement[1]))
                    .ok()?;
                Some([bearing.x, bearing.y, bearing.z])
            }
            Self::Radial(camera) => radial_bearing(camera, measurement),
        }
    }

    /// Whether `camera_point` lies in front of the lens that measured `measurement`: a positive
    /// depth for a perspective lens, and for a radial lens one above its relative floor of 64
    /// machine epsilons. A fisheye or spherical camera also sees points behind its image plane:
    /// such a point is in front when it lies along the measured ray, as for a bearing.
    #[cfg(any(test, feature = "unstable-internals"))]
    fn positive_depth(self, measurement: &[f64; 2], camera_point: &[f64; 3]) -> bool {
        match self {
            Self::Fixed(Camera::Pinhole(_) | Camera::BrownConrady(_)) => camera_point[2] > 0.0,
            Self::Fixed(Camera::Fisheye(_) | Camera::Spherical(_)) => self
                .bearing(measurement)
                .is_some_and(|bearing| dot(&bearing, camera_point) > 0.0),
            Self::Radial(_) => {
                let scale = camera_point
                    .iter()
                    .map(|value| value.abs())
                    .fold(0.0, f64::max);
                camera_point[2] > 64.0 * f64::EPSILON * scale
            }
        }
    }
}

/// Core's projection of a fixed camera: the residual and its camera-point derivative, or `None`
/// outside Core's domain.
///
/// It inlines into every per-observation loop because a pinhole camera, or a Brown-Conrady camera
/// without distortion, projects in a few products and sums, cheaper than a call. Distorted and
/// wide-angle projections stay out of line, in Core and in [`wide_angle_projection`].
#[inline(always)]
fn core_projection(
    camera: &Camera,
    observation: &[f64; 2],
    camera_point: &[f64; 3],
) -> Option<Projection> {
    let point = Vector3::from(*camera_point);
    let (pixel, jacobian) = match camera {
        Camera::Pinhole(camera) => camera.project_with_jacobian(&point),
        Camera::BrownConrady(camera) => camera.project_with_jacobian(&point),
        Camera::Fisheye(_) | Camera::Spherical(_) => {
            return wide_angle_projection(camera, observation, camera_point);
        }
    }
    .ok()?;
    // Core's pixel and Jacobian are finite; the residual can still overflow.
    let residual = [pixel.x - observation[0], pixel.y - observation[1]];
    residual
        .iter()
        .all(|value| value.is_finite())
        .then(|| Projection {
            residual,
            jacobian: std::array::from_fn(|row| {
                std::array::from_fn(|column| jacobian[(row, column)])
            }),
        })
}

/// [`core_projection`] of a fisheye or spherical camera, in Core's domain: a fisheye camera up to
/// the end of its polynomial's increasing branch, beyond 90 degrees, and a spherical camera in
/// every direction but its poles. A spherical residual takes the shorter way around the image
/// ([`pixel_residual`]).
#[inline(never)]
fn wide_angle_projection(
    camera: &Camera,
    observation: &[f64; 2],
    camera_point: &[f64; 3],
) -> Option<Projection> {
    let (pixel, jacobian) = camera
        .project_with_jacobian(&Vector3::from(*camera_point))
        .ok()?;
    let residual = pixel_residual(camera, [pixel.x, pixel.y], observation);
    // Core's pixel and Jacobian are finite; the residual can still overflow.
    residual
        .iter()
        .all(|value| value.is_finite())
        .then(|| Projection {
            residual,
            jacobian: std::array::from_fn(|row| {
                std::array::from_fn(|column| jacobian[(row, column)])
            }),
        })
}

/// The view table of a model whose observations name cameras.
const NO_VIEWS: &[usize] = &[];
/// The sensor map of a model whose views have no sensor.
const NO_SENSOR_MAP: &[usize] = &[];
/// The sensor state of a model without one.
static NO_SENSOR_STATE: SensorState<'static> = SensorState {
    sensors: &[],
    view_cameras: &[],
};

/// The sensors of a rig at one state: each sensor's body-to-sensor transform, and each view's
/// world-to-camera pose, its sensor composed with its camera's pose
/// ([`ObservationModel::compose_view_cameras`]). A model refers to it rather than holding it, which
/// keeps the model the same size with or without sensors.
#[derive(Clone, Copy)]
pub(super) struct SensorState<'a> {
    pub(super) sensors: &'a [RelativePose],
    pub(super) view_cameras: &'a [RelativePose],
}

/// What every observation of a solve measures, grouped by point, and through which lens.
///
/// An observation names its camera, or, when `view_poses` is not empty, its view: the view
/// selects the lens, and `view_poses` the camera whose pose it is taken from. A view can also be
/// seen through a sensor (`view_sensors`), a rig mounting composed with its camera's pose; the
/// sensors' transforms are part of the state, like the poses, and so is each view's composed
/// pose, formed once per state ([`compose_view_cameras`](Self::compose_view_cameras)).
#[derive(Clone, Copy)]
pub(super) struct ObservationModel<'a> {
    /// Point `j`'s observations are `point_offsets[j]..point_offsets[j + 1]`.
    point_offsets: &'a [usize],
    space: Space<'a>,
    /// The camera of each view; empty when observations name cameras.
    view_poses: &'a [usize],
    /// The sensor of each view, an index into the sensors of `sensor_state`; empty when no view
    /// has one.
    view_sensors: &'a [usize],
    /// The sensors and view poses at the model's state.
    sensor_state: &'a SensorState<'a>,
}

/// The residual space of a model: angles between bearings, or pixels through a lens table.
#[derive(Clone, Copy)]
enum Space<'a> {
    Angular(&'a [AngularObservation]),
    Pixel {
        observations: &'a [PixelObservation],
        lenses: Lenses<'a>,
    },
}

/// The lens table of a pixel space, indexed by the camera or view an observation names.
#[derive(Clone, Copy)]
enum Lenses<'a> {
    /// One fixed camera per camera, or per view.
    Fixed { cameras: &'a [Camera] },
    /// One radial lens per pose, or one per group when `camera_to_group` maps every pose to one.
    /// `fixed` is empty, or holds one entry per lens: a `Some` lens is that fixed camera instead,
    /// and its radial value is ignored.
    Radial {
        groups: &'a [RadialCamera],
        camera_to_group: Option<&'a [usize]>,
        fixed: &'a [Option<Camera>],
    },
}

impl<'a> From<MultiViewMeasurements<'a>> for ObservationModel<'a> {
    fn from(measurements: MultiViewMeasurements<'a>) -> Self {
        Self::calibrated(measurements)
    }
}

impl<'a> ObservationModel<'a> {
    pub const fn calibrated(measurements: MultiViewMeasurements<'a>) -> Self {
        let (point_offsets, space, view_poses, view_sensors) = match measurements {
            MultiViewMeasurements::Angular {
                observations,
                point_offsets,
            } => (
                point_offsets,
                Space::Angular(observations),
                NO_VIEWS,
                NO_SENSOR_MAP,
            ),
            MultiViewMeasurements::AngularViews {
                observations,
                point_offsets,
                view_poses,
                view_sensors,
            } => (
                point_offsets,
                Space::Angular(observations),
                view_poses,
                view_sensors,
            ),
            MultiViewMeasurements::FixedPerspective {
                observations,
                point_offsets,
                cameras,
            } => (
                point_offsets,
                Space::Pixel {
                    observations,
                    lenses: Lenses::Fixed { cameras },
                },
                NO_VIEWS,
                NO_SENSOR_MAP,
            ),
            MultiViewMeasurements::FixedPerspectiveViews {
                observations,
                point_offsets,
                cameras,
                view_poses,
                view_sensors,
            } => (
                point_offsets,
                Space::Pixel {
                    observations,
                    lenses: Lenses::Fixed { cameras },
                },
                view_poses,
                view_sensors,
            ),
        };
        Self {
            point_offsets,
            space,
            view_poses,
            view_sensors,
            sensor_state: &NO_SENSOR_STATE,
        }
    }

    pub const fn radial(
        observations: &'a [PixelObservation],
        point_offsets: &'a [usize],
        cameras: &'a [RadialCamera],
    ) -> Self {
        Self {
            point_offsets,
            space: Space::Pixel {
                observations,
                lenses: Lenses::Radial {
                    groups: cameras,
                    camera_to_group: None,
                    fixed: &[],
                },
            },
            view_poses: &[],
            view_sensors: &[],
            sensor_state: &NO_SENSOR_STATE,
        }
    }

    pub const fn radial_grouped(
        observations: &'a [PixelObservation],
        point_offsets: &'a [usize],
        intrinsic_groups: &'a [RadialCamera],
        camera_to_group: &'a [usize],
    ) -> Self {
        Self {
            point_offsets,
            space: Space::Pixel {
                observations,
                lenses: Lenses::Radial {
                    groups: intrinsic_groups,
                    camera_to_group: Some(camera_to_group),
                    fixed: &[],
                },
            },
            view_poses: &[],
            view_sensors: &[],
            sensor_state: &NO_SENSOR_STATE,
        }
    }

    /// This model with observations that name views, each taken from camera `view_poses[view]`
    /// and seen through the lens or group of its view; empty when they name cameras.
    pub const fn with_view_poses(mut self, view_poses: &'a [usize]) -> Self {
        self.view_poses = view_poses;
        self
    }

    /// This model with each view seen through the sensor `view_sensors[view]`, one per view of
    /// [`Self::with_view_poses`]; empty when no view has a sensor.
    pub const fn with_view_sensors(mut self, view_sensors: &'a [usize]) -> Self {
        self.view_sensors = view_sensors;
        self
    }

    /// This model at the sensor state `sensor_state`.
    #[cfg_attr(not(feature = "faer"), allow(dead_code))]
    pub const fn with_sensors(mut self, sensor_state: &'a SensorState<'a>) -> Self {
        self.sensor_state = sensor_state;
        self
    }

    /// Whether views are seen through sensors.
    #[inline(always)]
    pub fn has_sensors(self) -> bool {
        !self.view_sensors.is_empty()
    }

    /// The sensor state of a model with sensors; `None` without.
    #[cfg(feature = "faer")]
    pub fn sensor_state(self) -> Option<&'a SensorState<'a>> {
        self.has_sensors().then_some(self.sensor_state)
    }

    /// The sensor of each view; empty when no view has one.
    #[cfg_attr(not(feature = "faer"), allow(dead_code))]
    pub const fn view_sensor_map(self) -> &'a [usize] {
        self.view_sensors
    }

    /// The index of the sensor `observation`'s view is seen through; `None` without sensors.
    #[inline(always)]
    #[cfg_attr(not(feature = "faer"), allow(dead_code))]
    pub fn sensor_index(self, observation: usize) -> Option<usize> {
        self.view_sensors.get(self.named(observation)).copied()
    }

    /// The sensor `observation`'s view is seen through, in a model with sensors
    /// ([`Self::has_sensors`]); validation checked that every view has one.
    #[inline(always)]
    #[cfg_attr(not(feature = "faer"), allow(dead_code))]
    pub fn view_sensor(self, observation: usize) -> &'a RelativePose {
        &self.sensor_state.sensors[self.view_sensors[self.named(observation)]]
    }

    /// The composed world-to-camera pose of `observation`'s view at the model's state, in a model
    /// with sensors.
    #[inline(always)]
    pub fn view_camera(self, observation: usize) -> &'a RelativePose {
        &self.sensor_state.view_cameras[self.named(observation)]
    }

    /// The world-to-camera pose `observation` is seen from at `poses`: its camera's pose, or, in
    /// a model with sensors, its view's composed pose at the model's state.
    #[inline(always)]
    pub fn observation_pose<'p>(
        self,
        observation: usize,
        poses: &'p [RelativePose],
    ) -> &'p RelativePose
    where
        'a: 'p,
    {
        if self.has_sensors() {
            self.view_camera(observation)
        } else {
            &poses[self.camera(observation)]
        }
    }

    /// Write into `view_cameras` the world-to-camera pose of each view of this model with
    /// sensors at `poses` and `sensors`: its sensor composed with its camera's pose,
    /// `R_s R_b, R_s t_b + t_s`. Validation checked the sensors and the cameras of the observed
    /// views; a view outside them keeps its entry, which no observation reads.
    #[cfg_attr(not(feature = "faer"), allow(dead_code))]
    pub fn compose_view_cameras(
        self,
        poses: &[RelativePose],
        sensors: &[RelativePose],
        view_cameras: &mut [RelativePose],
    ) {
        for ((&camera, &sensor), view_camera) in self
            .view_poses
            .iter()
            .zip(self.view_sensors)
            .zip(view_cameras)
        {
            if let (Some(body), Some(sensor)) = (poses.get(camera), sensors.get(sensor)) {
                *view_camera = compose(sensor, body);
            }
        }
    }

    /// Check that this model's sensors are a state of its sensor map: every view's sensor is one
    /// of `sensors`, each a rigid transform. A model whose state has no sensor transforms, from
    /// measurements alone, fails when a view has a sensor.
    pub fn validate_sensors(self) -> Result<(), MultiViewBundleAdjustmentError> {
        if self.view_sensors.is_empty() {
            return Ok(());
        }
        // A sensor is checked as a camera pose is: finite, and its rotation in SO(3).
        let valid = |sensor: &RelativePose| {
            crate::numerics::manifold::Rotation3::try_from_matrix(sensor.rotation).is_ok()
                && sensor.translation.iter().all(|value| value.is_finite())
        };
        match self
            .view_sensors
            .iter()
            .position(|&sensor| !self.sensor_state.sensors.get(sensor).is_some_and(valid))
        {
            Some(view) => Err(MultiViewBundleAdjustmentError::InvalidViewSensor { view }),
            None => Ok(()),
        }
    }

    /// The radial model with the lenses that `fixed` names seen through their fixed camera:
    /// `fixed` is empty, or holds one entry per radial lens. Other models are returned unchanged.
    pub const fn with_fixed_lenses(mut self, fixed: &'a [Option<Camera>]) -> Self {
        if let Space::Pixel {
            lenses: Lenses::Radial { fixed: table, .. },
            ..
        } = &mut self.space
        {
            *table = fixed;
        }
        self
    }

    #[cfg_attr(not(feature = "faer"), allow(dead_code))]
    pub const fn identity(self) -> ObservationModelIdentity {
        match self.space {
            Space::Angular(_) => ObservationModelIdentity::Angular,
            Space::Pixel { lenses, .. } => match lenses {
                Lenses::Fixed { .. } => ObservationModelIdentity::FixedPerspective,
                Lenses::Radial { .. } => ObservationModelIdentity::Radial,
            },
        }
    }

    /// The lens of pixel observation `observation`; `None` for a bearing, or for a lens index
    /// outside its table.
    #[inline(always)]
    fn lens(self, observation: usize) -> Option<Lens<'a>> {
        let Space::Pixel {
            observations,
            lenses,
        } = self.space
        else {
            return None;
        };
        let camera = observations[observation].camera;
        match lenses {
            Lenses::Fixed { cameras } => cameras.get(camera).map(Lens::Fixed),
            Lenses::Radial {
                groups,
                camera_to_group,
                fixed,
            } => {
                let group = match camera_to_group {
                    Some(camera_to_group) => *camera_to_group.get(camera)?,
                    None => camera,
                };
                if let Some(Some(fixed_camera)) = fixed.get(group) {
                    return Some(Lens::Fixed(fixed_camera));
                }
                groups.get(group).copied().map(Lens::Radial)
            }
        }
    }

    pub fn observation_count(self) -> usize {
        match self.space {
            Space::Angular(observations) => observations.len(),
            Space::Pixel { observations, .. } => observations.len(),
        }
    }

    #[cfg(feature = "unstable-internals")]
    pub fn point_count(self) -> usize {
        self.offsets().len().saturating_sub(1)
    }

    pub const fn offsets(self) -> &'a [usize] {
        self.point_offsets
    }

    /// Each camera's depth at `poses` and `points`: the geometric mean of its distances to the
    /// points it observes, from their squares, like [`scene_length`](crate::kernel::scene_length);
    /// zero for a camera without a positive finite distance. Entries of `depths` past the cameras
    /// are the sensors', over the observations through each. `counts` is scratch of the same
    /// length as `depths`.
    #[cfg(feature = "faer")]
    pub fn camera_depths(
        self,
        poses: &[RelativePose],
        points: &[[f64; 3]],
        depths: &mut [f64],
        counts: &mut [usize],
    ) {
        if self.has_sensors() {
            self.camera_depths_with::<true>(poses, points, depths, counts);
        } else {
            self.camera_depths_with::<false>(poses, points, depths, counts);
        }
    }

    /// [`Self::camera_depths`] for a model with view sensors (`SENSORS`) or without.
    #[cfg(feature = "faer")]
    fn camera_depths_with<const SENSORS: bool>(
        self,
        poses: &[RelativePose],
        points: &[[f64; 3]],
        depths: &mut [f64],
        counts: &mut [usize],
    ) {
        depths.fill(0.0);
        counts.fill(0);
        let offsets = self.offsets();
        for (point_index, point) in points.iter().enumerate() {
            for observation in offsets[point_index]..offsets[point_index + 1] {
                let camera = self.camera(observation);
                let camera_point = self.camera_point::<SENSORS>(observation, poses, point);
                let squared = camera_point.iter().map(|value| value * value).sum::<f64>();
                if squared.is_finite() && squared > 0.0 {
                    let logarithm = squared.ln();
                    depths[camera] += logarithm;
                    counts[camera] += 1;
                    if SENSORS
                        && let Some(sensor) = self.sensor_index(observation)
                        && let Some(depth) = depths.get_mut(poses.len() + sensor)
                    {
                        *depth += logarithm;
                        counts[poses.len() + sensor] += 1;
                    }
                }
            }
        }
        for (depth, &count) in depths.iter_mut().zip(counts.iter()) {
            *depth = if count == 0 {
                0.0
            } else {
                (0.5 * *depth / count as f64).exp()
            };
        }
    }

    /// [`scene_length`](crate::kernel::scene_length) of every observation at `poses` and `points`.
    #[cfg(feature = "faer")]
    pub fn scene_length(self, poses: &[RelativePose], points: &[[f64; 3]]) -> f64 {
        if self.has_sensors() {
            self.scene_length_with::<true>(poses, points)
        } else {
            self.scene_length_with::<false>(poses, points)
        }
    }

    /// [`Self::scene_length`] for a model with view sensors (`SENSORS`) or without.
    #[cfg(feature = "faer")]
    fn scene_length_with<const SENSORS: bool>(
        self,
        poses: &[RelativePose],
        points: &[[f64; 3]],
    ) -> f64 {
        let offsets = self.offsets();
        crate::kernel::scene_length(points.iter().enumerate().flat_map(|(point_index, point)| {
            (offsets[point_index]..offsets[point_index + 1]).map(move |observation| {
                let camera_point = self.camera_point::<SENSORS>(observation, poses, point);
                camera_point.iter().map(|value| value * value).sum::<f64>()
            })
        }))
    }

    /// The camera point of `point` seen by `observation` at `poses`: in its camera's frame, or,
    /// in a model with sensors (`SENSORS`), in its view's composed pose.
    #[cfg(feature = "faer")]
    #[inline(always)]
    pub fn camera_point<const SENSORS: bool>(
        self,
        observation: usize,
        poses: &[RelativePose],
        point: &[f64; 3],
    ) -> [f64; 3] {
        if SENSORS {
            transform(self.view_camera(observation), point)
        } else {
            transform(&poses[self.camera(observation)], point)
        }
    }

    /// The largest absolute coordinate of a measurement, in the units of its residual: pixels,
    /// raw for a fixed camera and centered on the principal point for a radial lens group, or 1
    /// for a bearing, whose residual is an angle between unit vectors. A spherical pixel counts at
    /// least the image width: its prediction carries the rounding of a longitude up to π scaled
    /// to the width, even at a pixel near the image origin.
    #[cfg(feature = "faer")]
    pub fn measurement_magnitude(self, observation: usize) -> f64 {
        match self.space {
            Space::Angular(_) => 1.0,
            Space::Pixel { observations, .. } => {
                let point = observations[observation].point;
                let magnitude = point[0].abs().max(point[1].abs());
                match self.lens(observation) {
                    Some(Lens::Fixed(Camera::Spherical(camera))) => {
                        magnitude.max(f64::from(camera.width()))
                    }
                    _ => magnitude,
                }
            }
        }
    }

    /// The camera whose pose `observation` is taken from: the camera it names, or its view's.
    /// A view outside the table gives `usize::MAX`, which validation rejects.
    #[inline(always)]
    pub fn camera(self, observation: usize) -> usize {
        let named = self.named(observation);
        if self.view_poses.is_empty() {
            named
        } else {
            self.view_poses.get(named).copied().unwrap_or(usize::MAX)
        }
    }

    /// The camera or view `observation` names.
    #[inline(always)]
    fn named(self, observation: usize) -> usize {
        match self.space {
            Space::Angular(observations) => observations[observation].camera,
            Space::Pixel { observations, .. } => observations[observation].camera,
        }
    }

    #[inline(always)]
    pub fn project(self, observation: usize, camera_point: &[f64; 3]) -> Option<Projection> {
        match self.space {
            Space::Angular(observations) => {
                angular_projection(&observations[observation].bearing, camera_point)
            }
            Space::Pixel { observations, .. } => self
                .lens(observation)?
                .project(&observations[observation].point, camera_point),
        }
    }

    /// [`project`](Self::project) and the observation's intrinsic Jacobian: the derivative of
    /// its prediction with respect to its radial lens group's `(log f, k1, k2)`, or `None` for a
    /// bearing or a fixed lens, a group seen through a fixed camera included.
    #[inline(always)]
    #[cfg_attr(not(feature = "faer"), allow(dead_code))]
    pub fn linearize(
        self,
        observation: usize,
        camera_point: &[f64; 3],
    ) -> Option<(Projection, Option<[[f64; 3]; 2]>)> {
        match self.space {
            Space::Angular(observations) => Some((
                angular_projection(&observations[observation].bearing, camera_point)?,
                None,
            )),
            Space::Pixel { observations, .. } => self
                .lens(observation)?
                .linearize(&observations[observation].point, camera_point),
        }
    }

    /// The unit camera bearing of `observation`: its normalized bearing, or its pixel inverted
    /// through its lens.
    pub fn observation_bearing(self, observation: usize) -> Option<[f64; 3]> {
        match self.space {
            Space::Angular(observations) => normalize(&observations[observation].bearing),
            Space::Pixel { observations, .. } => self
                .lens(observation)?
                .bearing(&observations[observation].point),
        }
    }

    /// Number of pixel measurements that their final lens cannot map to an unambiguous camera
    /// bearing: a Brown-Conrady or radial measurement beyond the lens's orientation-preserving
    /// branch, a fisheye measurement beyond the end of its polynomial's increasing branch, or a
    /// spherical one above or below the image's poles, is counted instead of being hidden by a
    /// finite forward projection. Bearings count zero.
    #[cfg(any(test, feature = "faer"))]
    pub fn noninvertible_measurement_count(self) -> usize {
        let Space::Pixel { observations, .. } = self.space else {
            return 0;
        };
        (0..observations.len())
            .filter(|&observation| self.observation_bearing(observation).is_none())
            .count()
    }

    #[cfg(all(feature = "parallel", feature = "faer"))]
    pub fn noninvertible_measurement_count_parallel(self) -> usize {
        let Space::Pixel { observations, .. } = self.space else {
            return 0;
        };
        (0..observations.len())
            .into_par_iter()
            .filter(|&observation| self.observation_bearing(observation).is_none())
            .count()
    }

    #[cfg(any(test, feature = "unstable-internals"))]
    pub fn positive_depth(self, observation: usize, camera_point: &[f64; 3]) -> Option<bool> {
        match self.space {
            Space::Angular(observations) => {
                Some(dot(&observations[observation].bearing, camera_point) > 0.0)
            }
            Space::Pixel { observations, .. } => Some(
                self.lens(observation)?
                    .positive_depth(&observations[observation].point, camera_point),
            ),
        }
    }

    /// Index of the intrinsic block `observation` is seen through: the group of the camera or
    /// view it names; `None` without radial lenses.
    #[inline(always)]
    #[cfg_attr(not(feature = "faer"), allow(dead_code))]
    pub fn observation_group(self, observation: usize) -> Option<usize> {
        match self.space {
            Space::Pixel {
                observations,
                lenses: Lenses::Radial {
                    camera_to_group, ..
                },
            } => {
                let named = observations[observation].camera;
                Some(camera_to_group.map_or(named, |camera_to_group| camera_to_group[named]))
            }
            _ => None,
        }
    }

    pub const fn intrinsic_group_count(self) -> usize {
        match self.space {
            Space::Pixel {
                lenses: Lenses::Radial { groups, .. },
                ..
            } => groups.len(),
            _ => 0,
        }
    }

    /// The radial value of intrinsic group `group`, which a group seen through a fixed camera
    /// ignores.
    #[cfg_attr(not(feature = "faer"), allow(dead_code))]
    pub fn intrinsic_value(self, group: usize) -> Option<RadialCamera> {
        match self.space {
            Space::Pixel {
                lenses: Lenses::Radial { groups, .. },
                ..
            } => groups.get(group).copied(),
            _ => None,
        }
    }

    /// Whether intrinsic group `group` is seen through a fixed camera rather than its radial lens.
    pub fn has_fixed_lens(self, group: usize) -> bool {
        matches!(
            self.space,
            Space::Pixel {
                lenses: Lenses::Radial { fixed, .. },
                ..
            } if matches!(fixed.get(group), Some(Some(_)))
        )
    }

    #[cfg(any(test, feature = "unstable-internals"))]
    pub fn validate(
        self,
        camera_count: usize,
        point_count: usize,
    ) -> Result<(), MultiViewBundleAdjustmentError> {
        self.validate_with_fixed_points(camera_count, point_count, &[])
    }

    pub fn validate_with_fixed_points(
        self,
        camera_count: usize,
        point_count: usize,
        fixed_points: &[bool],
    ) -> Result<(), MultiViewBundleAdjustmentError> {
        if !fixed_points.is_empty() && fixed_points.len() != point_count {
            return Err(MultiViewBundleAdjustmentError::FixedBlockCountMismatch {
                block: super::BundleAdjustmentBlock::Point,
                expected: point_count,
                actual: fixed_points.len(),
            });
        }
        let offsets = self.offsets();
        if offsets.len() != point_count + 1
            || offsets.first().copied() != Some(0)
            || offsets.last().copied() != Some(self.observation_count())
            || offsets.windows(2).any(|pair| pair[0] > pair[1])
        {
            return Err(MultiViewBundleAdjustmentError::InvalidTrackOffsets);
        }
        // Lenses and groups belong to the cameras observations name, or to their views.
        let named_count = if self.view_poses.is_empty() {
            camera_count
        } else {
            self.view_poses.len()
        };
        // Sensors belong to views: one sensor per view; their transforms are state, checked at a
        // solve ([`Self::validate_sensors`]).
        if !self.view_sensors.is_empty() && self.view_sensors.len() != self.view_poses.len() {
            return Err(MultiViewBundleAdjustmentError::ViewSensorCountMismatch {
                expected: self.view_poses.len(),
                actual: self.view_sensors.len(),
            });
        }
        if let Space::Pixel { lenses, .. } = self.space {
            match lenses {
                Lenses::Fixed { cameras } => {
                    let expected = named_count;
                    if cameras.len() != expected {
                        return Err(MultiViewBundleAdjustmentError::IntrinsicsCountMismatch {
                            expected,
                            actual: cameras.len(),
                        });
                    }
                }
                Lenses::Radial {
                    groups,
                    camera_to_group,
                    fixed,
                } => {
                    if !fixed.is_empty() && fixed.len() != groups.len() {
                        return Err(MultiViewBundleAdjustmentError::IntrinsicsCountMismatch {
                            expected: groups.len(),
                            actual: fixed.len(),
                        });
                    }
                    // Each lens is checked as what it is: a fixed camera or a radial lens.
                    let is_valid = |group: usize| match fixed.get(group) {
                        Some(Some(camera)) => Lens::Fixed(camera).is_valid(),
                        _ => groups[group].is_valid(),
                    };
                    match camera_to_group {
                        Some(camera_to_group) => validate_intrinsic_groups(
                            named_count,
                            groups.len(),
                            camera_to_group,
                            is_valid,
                        )?,
                        None => validate_cameras(named_count, groups.len(), is_valid)?,
                    }
                }
            }
        }
        for observation in 0..self.observation_count() {
            let named = self.named(observation);
            if !self.view_poses.is_empty() && named >= self.view_poses.len() {
                return Err(MultiViewBundleAdjustmentError::InvalidObservationCamera {
                    observation,
                    camera: named,
                });
            }
            let camera = self.camera(observation);
            if camera >= camera_count {
                return Err(MultiViewBundleAdjustmentError::InvalidObservationCamera {
                    observation,
                    camera,
                });
            }
            match self.space {
                Space::Angular(observations) => {
                    let bearing = observations[observation].bearing;
                    let norm_squared = dot(&bearing, &bearing);
                    if bearing.iter().any(|value| !value.is_finite())
                        || !(norm_squared.is_finite() && norm_squared > f64::MIN_POSITIVE)
                    {
                        return Err(MultiViewBundleAdjustmentError::InvalidBearing { observation });
                    }
                }
                Space::Pixel {
                    observations,
                    lenses,
                } => {
                    if observations[observation]
                        .point
                        .iter()
                        .any(|value| !value.is_finite())
                    {
                        return Err(MultiViewBundleAdjustmentError::NonFiniteMeasurement {
                            observation,
                        });
                    }
                    // A radial table was checked whole above; a fixed table checks the lens
                    // each observation sees through, which its size check above keeps in range.
                    if let Lenses::Fixed { .. } = lenses {
                        let Some(lens) = self.lens(observation) else {
                            return Err(MultiViewBundleAdjustmentError::InvalidObservationCamera {
                                observation,
                                camera: named,
                            });
                        };
                        if !lens.is_valid() {
                            return Err(MultiViewBundleAdjustmentError::InvalidIntrinsics {
                                camera: named,
                            });
                        }
                    }
                }
            }
        }
        for point in 0..point_count {
            let range = offsets[point]..offsets[point + 1];
            if range.len() < 2 && !fixed_points.get(point).copied().unwrap_or(false) {
                return Err(
                    MultiViewBundleAdjustmentError::InsufficientTrackObservations {
                        point,
                        actual: range.len(),
                    },
                );
            }
            // Rows are independent measurements: repeated poses are kept, and the summed
            // information decides a free point's depth.
        }
        Ok(())
    }
}

fn validate_intrinsic_groups(
    camera_count: usize,
    group_count: usize,
    camera_to_group: &[usize],
    is_valid: impl Fn(usize) -> bool,
) -> Result<(), MultiViewBundleAdjustmentError> {
    if camera_to_group.len() != camera_count {
        return Err(
            MultiViewBundleAdjustmentError::IntrinsicGroupMapCountMismatch {
                expected: camera_count,
                actual: camera_to_group.len(),
            },
        );
    }
    if group_count == 0 || group_count > camera_count {
        return Err(MultiViewBundleAdjustmentError::InvalidIntrinsicGroupCount {
            cameras: camera_count,
            groups: group_count,
        });
    }
    for group in 0..group_count {
        if !is_valid(group) {
            return Err(MultiViewBundleAdjustmentError::InvalidIntrinsics { camera: group });
        }
    }
    for (camera, &group) in camera_to_group.iter().enumerate() {
        if group >= group_count {
            return Err(MultiViewBundleAdjustmentError::InvalidIntrinsicGroup {
                camera,
                group,
                groups: group_count,
            });
        }
    }
    for group in 0..group_count {
        if !camera_to_group.contains(&group) {
            return Err(MultiViewBundleAdjustmentError::UnusedIntrinsicGroup { group });
        }
    }
    Ok(())
}

fn validate_cameras(
    expected: usize,
    actual: usize,
    is_valid: impl Fn(usize) -> bool,
) -> Result<(), MultiViewBundleAdjustmentError> {
    if actual != expected {
        return Err(MultiViewBundleAdjustmentError::IntrinsicsCountMismatch { expected, actual });
    }
    for camera in 0..actual {
        if !is_valid(camera) {
            return Err(MultiViewBundleAdjustmentError::InvalidIntrinsics { camera });
        }
    }
    Ok(())
}

#[inline(always)]
fn dot(left: &[f64; 3], right: &[f64; 3]) -> f64 {
    left[0] * right[0] + left[1] * right[1] + left[2] * right[2]
}

fn normalize(vector: &[f64; 3]) -> Option<[f64; 3]> {
    let magnitude = vector
        .iter()
        .zip(vector)
        .map(|(left, right)| left * right)
        .sum::<f64>()
        .sqrt();
    (magnitude.is_finite() && magnitude > f64::MIN_POSITIVE)
        .then(|| vector.map(|value| value / magnitude))
}

#[inline]
pub(super) fn rotate(pose: &RelativePose, point: &[f64; 3]) -> [f64; 3] {
    let rotation = &pose.rotation;
    [
        rotation[0][0] * point[0] + rotation[0][1] * point[1] + rotation[0][2] * point[2],
        rotation[1][0] * point[0] + rotation[1][1] * point[1] + rotation[1][2] * point[2],
        rotation[2][0] * point[0] + rotation[2][1] * point[1] + rotation[2][2] * point[2],
    ]
}

/// The world-to-camera pose of a camera mounted by `sensor` on a body at `body`: `R_s R_b`,
/// `R_s t_b + t_s`.
#[inline]
pub(super) fn compose(sensor: &RelativePose, body: &RelativePose) -> RelativePose {
    let rotation = std::array::from_fn(|row| {
        std::array::from_fn(|column| {
            sensor.rotation[row][0] * body.rotation[0][column]
                + sensor.rotation[row][1] * body.rotation[1][column]
                + sensor.rotation[row][2] * body.rotation[2][column]
        })
    });
    RelativePose::new(rotation, transform(sensor, &body.translation))
}

#[inline]
pub(super) fn transform(pose: &RelativePose, point: &[f64; 3]) -> [f64; 3] {
    let rotated = rotate(pose, point);
    [
        rotated[0] + pose.translation[0],
        rotated[1] + pose.translation[1],
        rotated[2] + pose.translation[2],
    ]
}

const INVERSE_RELATIVE_TOLERANCE: f64 = 1.0e-14;

#[derive(Clone, Copy)]
struct RadialTerms {
    normalized: [f64; 2],
    radius_squared: f64,
    radius_fourth: f64,
    distortion: f64,
    prediction: [f64; 2],
    inverse_depth: f64,
}

fn radial_terms(camera: RadialCamera, point: &[f64; 3]) -> Option<RadialTerms> {
    let scale = point.iter().map(|value| value.abs()).fold(0.0, f64::max);
    let depth_floor = 64.0 * f64::EPSILON * scale;
    if point.iter().any(|value| !value.is_finite()) || point[2] <= depth_floor {
        return None;
    }
    let inverse_depth = point[2].recip();
    let normalized = [point[0] * inverse_depth, point[1] * inverse_depth];
    let radius_squared = normalized[0] * normalized[0] + normalized[1] * normalized[1];
    if first_positive_radial_turn(camera).is_some_and(|bound| radius_squared >= bound) {
        return None;
    }
    let radius_fourth = radius_squared * radius_squared;
    let distortion = 1.0 + camera.k1 * radius_squared + camera.k2 * radius_fourth;
    let radial_derivative = camera.k1 + 2.0 * (camera.k2 * radius_squared);
    let radial_slope = distortion + 2.0 * radius_squared * radial_derivative;
    let determinant = distortion * radial_slope;
    if !determinant.is_finite() || determinant <= 1e-12 {
        return None;
    }
    let prediction = [
        camera.focal * distortion * normalized[0],
        camera.focal * distortion * normalized[1],
    ];
    prediction
        .iter()
        .chain([radius_squared, radius_fourth, distortion].iter())
        .all(|value| value.is_finite())
        .then_some(RadialTerms {
            normalized,
            radius_squared,
            radius_fourth,
            distortion,
            prediction,
            inverse_depth,
        })
}

fn radial_projection(
    camera: RadialCamera,
    observation: &[f64; 2],
    point: &[f64; 3],
) -> Option<Projection> {
    radial_projection_from_terms(camera, observation, radial_terms(camera, point)?)
}

fn radial_projection_from_terms(
    camera: RadialCamera,
    observation: &[f64; 2],
    terms: RadialTerms,
) -> Option<Projection> {
    let radial_derivative = camera.k1 + 2.0 * (camera.k2 * terms.radius_squared);
    let distortion_x = 2.0 * terms.normalized[0] * radial_derivative;
    let distortion_y = 2.0 * terms.normalized[1] * radial_derivative;
    let normalized_jacobian = [
        [
            camera.focal * (terms.distortion + terms.normalized[0] * distortion_x),
            camera.focal * terms.normalized[0] * distortion_y,
        ],
        [
            camera.focal * terms.normalized[1] * distortion_x,
            camera.focal * (terms.distortion + terms.normalized[1] * distortion_y),
        ],
    ];
    let jacobian = std::array::from_fn(|row| {
        [
            normalized_jacobian[row][0] * terms.inverse_depth,
            normalized_jacobian[row][1] * terms.inverse_depth,
            -(normalized_jacobian[row][0] * terms.normalized[0]
                + normalized_jacobian[row][1] * terms.normalized[1])
                * terms.inverse_depth,
        ]
    });
    let projection = Projection {
        residual: [
            terms.prediction[0] - observation[0],
            terms.prediction[1] - observation[1],
        ],
        jacobian,
    };
    projection
        .residual
        .iter()
        .chain(projection.jacobian.as_flattened())
        .all(|value| value.is_finite())
        .then_some(projection)
}

#[cfg_attr(not(feature = "faer"), allow(dead_code))]
fn radial_linearization(
    camera: RadialCamera,
    observation: &[f64; 2],
    point: &[f64; 3],
) -> Option<(Projection, [[f64; 3]; 2])> {
    radial_linearization_from_terms(camera, observation, radial_terms(camera, point)?)
}

fn radial_linearization_from_terms(
    camera: RadialCamera,
    observation: &[f64; 2],
    terms: RadialTerms,
) -> Option<(Projection, [[f64; 3]; 2])> {
    Some((
        radial_projection_from_terms(camera, observation, terms)?,
        radial_intrinsic_jacobian_from_terms(camera, terms)?,
    ))
}

/// Invert a finite centered radial measurement into a unit camera bearing.
///
/// The radial model preserves azimuth, so only the scalar distorted radius is
/// inverted. A reconstruction check rejects non-convergent or locally
/// singular inversions instead of returning an ambiguous ray.
pub(super) fn radial_bearing(camera: RadialCamera, measurement: &[f64; 2]) -> Option<[f64; 3]> {
    if !camera.is_valid() || measurement.iter().any(|value| !value.is_finite()) {
        return None;
    }
    let distorted = [measurement[0] / camera.focal, measurement[1] / camera.focal];
    let distorted_radius = distorted[0].hypot(distorted[1]);
    if !distorted_radius.is_finite() {
        return None;
    }
    if distorted_radius == 0.0 {
        return Some([0.0, 0.0, 1.0]);
    }

    let turning_radius = first_positive_radial_turn(camera).map(f64::sqrt);
    let mut upper = turning_radius.unwrap_or_else(|| distorted_radius.max(1.0));
    if turning_radius.is_some() {
        let maximum = radial_radius(camera, upper);
        let tolerance = 64.0 * f64::EPSILON * (1.0 + maximum.abs());
        if !maximum.is_finite() || distorted_radius >= maximum - tolerance {
            return None;
        }
    } else {
        loop {
            let projected = radial_radius(camera, upper);
            if !projected.is_finite() {
                return None;
            }
            if projected >= distorted_radius {
                break;
            }
            upper *= 2.0;
            if !upper.is_finite() {
                return None;
            }
        }
    }

    let tolerance = INVERSE_RELATIVE_TOLERANCE * (1.0 + distorted_radius);
    let mut lower = 0.0;
    let mut radius = distorted_radius.min(0.5 * upper);
    for _ in 0..48 {
        let value = radial_radius(camera, radius) - distorted_radius;
        if value.abs() <= tolerance {
            return bearing_from_radius(distorted, distorted_radius, radius);
        }
        if value < 0.0 {
            lower = radius;
        } else {
            upper = radius;
        }
        let radius_squared = radius * radius;
        let derivative = 1.0
            + 3.0 * camera.k1 * radius_squared
            + 5.0 * camera.k2 * radius_squared * radius_squared;
        let newton = radius - value / derivative;
        radius = if derivative.is_finite() && derivative > 0.0 && newton > lower && newton < upper {
            newton
        } else {
            0.5 * (lower + upper)
        };
    }
    None
}

fn bearing_from_radius(
    distorted: [f64; 2],
    distorted_radius: f64,
    radius: f64,
) -> Option<[f64; 3]> {
    let scale = radius / distorted_radius;
    let bearing = [distorted[0] * scale, distorted[1] * scale, 1.0];
    let norm = bearing
        .iter()
        .map(|value| value * value)
        .sum::<f64>()
        .sqrt();
    (norm.is_finite() && norm > f64::MIN_POSITIVE).then(|| bearing.map(|value| value / norm))
}

fn radial_radius(camera: RadialCamera, radius: f64) -> f64 {
    let radius_squared = radius * radius;
    radius * (1.0 + camera.k1 * radius_squared + camera.k2 * radius_squared * radius_squared)
}

fn first_positive_radial_turn(camera: RadialCamera) -> Option<f64> {
    let scale = camera.k1.abs().max(camera.k2.abs()).max(1.0);
    let (a, b, c) = (
        5.0 * (camera.k2 / scale),
        3.0 * (camera.k1 / scale),
        scale.recip(),
    );
    if a == 0.0 {
        let root = -c / b;
        return (b < 0.0 && root.is_finite() && root > 0.0).then_some(root);
    }
    let discriminant = b.mul_add(b, -4.0 * a * c);
    if discriminant < 0.0 || !discriminant.is_finite() {
        return None;
    }
    let square_root = discriminant.sqrt();
    let q = -0.5 * (b + square_root.copysign(b));
    let roots = if q == 0.0 {
        [-b / (2.0 * a), f64::NAN]
    } else {
        [q / a, c / q]
    };
    roots
        .into_iter()
        .filter(|value| value.is_finite() && *value > 0.0)
        .min_by(f64::total_cmp)
}

#[cfg(test)]
fn radial_intrinsic_jacobian(camera: RadialCamera, point: &[f64; 3]) -> Option<[[f64; 3]; 2]> {
    radial_intrinsic_jacobian_from_terms(camera, radial_terms(camera, point)?)
}

fn radial_intrinsic_jacobian_from_terms(
    camera: RadialCamera,
    terms: RadialTerms,
) -> Option<[[f64; 3]; 2]> {
    let jacobian: [[f64; 3]; 2] = std::array::from_fn(|row| {
        [
            terms.prediction[row],
            camera.focal * terms.radius_squared * terms.normalized[row],
            camera.focal * terms.radius_fourth * terms.normalized[row],
        ]
    });
    jacobian
        .iter()
        .flatten()
        .all(|value| value.is_finite())
        .then_some(jacobian)
}

impl RadialCamera {
    /// The lens one step `delta` of `(log f, k1, k2)` away: `f·exp(δ₀)`, `k1 + δ₁`, `k2 + δ₂`.
    #[cfg(any(test, feature = "faer"))]
    pub(super) fn plus(self, delta: &[f64; 3]) -> Self {
        Self::new(
            self.focal * delta[0].exp(),
            self.k1 + delta[1],
            self.k2 + delta[2],
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::numerics::jet::Jet;

    #[test]
    fn fixed_perspective_validation_preserves_short_fixed_tracks_and_model_identity() {
        use openmvg_core::camera::SphericalCamera;
        let cameras = [
            Camera::try_pinhole(800.0, 600.0, 320.0, 240.0).unwrap(),
            Camera::Spherical(SphericalCamera::try_new(1024).unwrap()),
        ];
        let observations = [PixelObservation::new(0, [320.0, 240.0])];
        let point_offsets = [0, 0, 1];
        let model = ObservationModel::from(MultiViewMeasurements::FixedPerspective {
            observations: &observations,
            point_offsets: &point_offsets,
            cameras: &cameras,
        });
        assert_eq!(model.identity(), ObservationModelIdentity::FixedPerspective);
        assert_eq!(model.intrinsic_group_count(), 0);
        assert!(matches!(
            model.linearize(0, &[0.0, 0.0, 1.0]),
            Some((_, None))
        ));
        assert!(
            model
                .validate_with_fixed_points(2, 2, &[true, true])
                .is_ok()
        );
        assert!(matches!(
            model.validate(2, 2),
            Err(
                MultiViewBundleAdjustmentError::InsufficientTrackObservations {
                    point: 0,
                    actual: 0
                }
            )
        ));
        assert!(matches!(
            model.validate_with_fixed_points(2, 2, &[true, false]),
            Err(
                MultiViewBundleAdjustmentError::InsufficientTrackObservations {
                    point: 1,
                    actual: 1
                }
            )
        ));
        assert!(matches!(
            model.validate_with_fixed_points(2, 2, &[true]),
            Err(MultiViewBundleAdjustmentError::FixedBlockCountMismatch { .. })
        ));
        // A spherical camera is a lens of its own, which validation accepts once observed.
        let wide_observation = [PixelObservation::new(1, [0.0, 0.0])];
        let observed_wide = ObservationModel::from(MultiViewMeasurements::FixedPerspective {
            observations: &wide_observation,
            point_offsets: &point_offsets,
            cameras: &cameras,
        });
        assert!(
            observed_wide
                .validate_with_fixed_points(2, 2, &[true, true])
                .is_ok()
        );
        let duplicates = [observations[0], observations[0]];
        let duplicate_offsets = [0, 2];
        let duplicate = ObservationModel::from(MultiViewMeasurements::FixedPerspective {
            observations: &duplicates,
            point_offsets: &duplicate_offsets,
            cameras: &cameras,
        });
        assert!(duplicate.validate_with_fixed_points(2, 1, &[true]).is_ok());
        assert_eq!(
            duplicate.observation_count(),
            2,
            "independent repeated rows remain represented"
        );
    }

    #[test]
    fn calibrated_models_preserve_measurement_topology() {
        let angular_observations = [
            AngularObservation::new(2, [0.0, 0.0, 1.0]),
            AngularObservation::new(0, [0.0, 1.0, 1.0]),
        ];
        let pixel_observations = [
            PixelObservation::new(1, [3.0, 4.0]),
            PixelObservation::new(2, [5.0, 6.0]),
        ];
        let point_offsets = [0, 2];
        let cameras = vec![Camera::try_pinhole(1.0, 1.0, 0.0, 0.0).unwrap(); 3];
        let angular_measurements = MultiViewMeasurements::Angular {
            observations: &angular_observations,
            point_offsets: &point_offsets,
        };
        let pixel_measurements = MultiViewMeasurements::FixedPerspective {
            observations: &pixel_observations,
            point_offsets: &point_offsets,
            cameras: &cameras,
        };

        for (measurements, expected_cameras) in
            [(angular_measurements, [2, 0]), (pixel_measurements, [1, 2])]
        {
            let model = ObservationModel::calibrated(measurements);
            assert_eq!(model.observation_count(), 2);
            assert_eq!(model.offsets(), point_offsets);
            assert_eq!(measurements.point_offsets(), point_offsets);
            for (observation, expected_camera) in expected_cameras.into_iter().enumerate() {
                assert_eq!(model.camera(observation), expected_camera);
            }
        }
    }

    #[test]
    fn bearing_and_depth_rules_are_owned_by_the_model() {
        let angular_observations = [AngularObservation::new(0, [0.0, 3.0, 4.0])];
        let pixel_observations = [PixelObservation::new(0, [16.0, 28.0])];
        let point_offsets = [0, 1];
        let cameras = [Camera::try_pinhole(2.0, 4.0, 10.0, 20.0).unwrap()];
        let angular = ObservationModel::calibrated(MultiViewMeasurements::Angular {
            observations: &angular_observations,
            point_offsets: &point_offsets,
        });
        let pixel = ObservationModel::calibrated(MultiViewMeasurements::FixedPerspective {
            observations: &pixel_observations,
            point_offsets: &point_offsets,
            cameras: &cameras,
        });

        assert_eq!(angular.observation_bearing(0), Some([0.0, 0.6, 0.8]));
        let pixel_bearing = pixel.observation_bearing(0).unwrap();
        let magnitude = 14.0_f64.sqrt();
        assert_eq!(
            pixel_bearing,
            [3.0 / magnitude, 2.0 / magnitude, 1.0 / magnitude]
        );
        assert_eq!(angular.positive_depth(0, &[0.0, 3.0, 4.0]), Some(true));
        assert_eq!(angular.positive_depth(0, &[0.0, -3.0, -4.0]), Some(false));
        assert_eq!(pixel.positive_depth(0, &[0.0, 0.0, 1.0]), Some(true));
        assert_eq!(pixel.positive_depth(0, &[0.0, 0.0, 0.0]), Some(false));
    }

    #[test]
    fn radial_constructors_keep_intrinsic_topology_private() {
        let observations = [PixelObservation::new(1, [0.0; 2])];
        let point_offsets = [0, 1];
        let cameras = [
            RadialCamera::new(400.0, 0.01, -0.001),
            RadialCamera::new(500.0, 0.02, -0.002),
        ];
        let camera_to_group = [1, 0, 1];
        let radial = ObservationModel::radial(&observations, &point_offsets, &cameras);
        let grouped = ObservationModel::radial_grouped(
            &observations,
            &point_offsets,
            &cameras,
            &camera_to_group,
        );

        assert_eq!(radial.observation_group(0), Some(1));
        assert_eq!(grouped.observation_group(0), Some(0));
        assert_eq!(grouped.intrinsic_value(0), Some(cameras[0]));
        assert_eq!(grouped.intrinsic_group_count(), 2);
        assert_eq!(grouped.observation_bearing(0), Some([0.0, 0.0, 1.0]));
        assert_eq!(grouped.positive_depth(0, &[0.0, 0.0, 1.0]), Some(true));
    }

    #[test]
    fn radial_model_counts_measurements_outside_the_central_inverse_branch() {
        let observations = [
            PixelObservation::new(0, [0.1, 0.0]),
            PixelObservation::new(0, [0.5, 0.0]),
        ];
        let offsets = [0, 2];
        let cameras = [RadialCamera::new(1.0, -1.0, 0.0)];
        let radial = ObservationModel::radial(&observations, &offsets, &cameras);

        assert!(radial.observation_bearing(0).is_some());
        assert!(radial.observation_bearing(1).is_none());
        assert_eq!(radial.noninvertible_measurement_count(), 1);
    }

    #[test]
    fn every_lens_counts_the_measurements_it_cannot_invert() {
        use openmvg_core::camera::{RadialDistortion, TangentialDistortion};
        // A valid pinhole inverts every finite pixel. A Brown-Conrady lens with k1 = -1 turns at
        // the normalized radius 1/√3, where its distorted radius peaks near 0.385, so a pixel at
        // 0.5 has no bearing on its principal branch. A bearing carries its own direction.
        let cameras = [
            Camera::try_pinhole(500.0, 500.0, 320.0, 240.0).unwrap(),
            Camera::try_brown_conrady(
                1.0,
                1.0,
                0.0,
                0.0,
                RadialDistortion::K1(-1.0),
                TangentialDistortion::None,
            )
            .unwrap(),
        ];
        let observations = [
            PixelObservation::new(0, [1.0e6, -1.0e6]),
            PixelObservation::new(1, [0.1, 0.0]),
            PixelObservation::new(1, [0.5, 0.0]),
        ];
        let pixel = ObservationModel::from(MultiViewMeasurements::FixedPerspective {
            observations: &observations,
            point_offsets: &[0, 3],
            cameras: &cameras,
        });
        assert!(pixel.observation_bearing(0).is_some());
        assert!(pixel.observation_bearing(1).is_some());
        assert!(pixel.observation_bearing(2).is_none());
        assert_eq!(pixel.noninvertible_measurement_count(), 1);
        let bearings = [AngularObservation::new(0, [0.0, 0.0, -1.0]); 2];
        let angular = ObservationModel::from(MultiViewMeasurements::Angular {
            observations: &bearings,
            point_offsets: &[0, 2],
        });
        assert_eq!(angular.noninvertible_measurement_count(), 0);
    }

    #[test]
    fn views_select_their_lens_and_ride_on_their_pose() {
        let cameras = [
            Camera::try_pinhole(500.0, 510.0, 10.0, 20.0).unwrap(),
            Camera::try_pinhole(730.0, 680.0, 30.0, 40.0).unwrap(),
        ];
        // Two views of pose 0, one observation each.
        let observations = [
            PixelObservation::new(0, [0.0; 2]),
            PixelObservation::new(1, [0.0; 2]),
        ];
        let model = ObservationModel::from(MultiViewMeasurements::FixedPerspectiveViews {
            observations: &observations,
            point_offsets: &[0, 2],
            cameras: &cameras,
            view_poses: &[0, 0],
            view_sensors: &[],
        });
        assert_eq!(model.identity(), ObservationModelIdentity::FixedPerspective);
        assert!(model.validate_with_fixed_points(1, 1, &[true]).is_ok());
        assert_eq!((model.camera(0), model.camera(1)), (0, 0));
        let point = [0.2, 0.1, 1.0];
        let first = model.project(0, &point).unwrap().residual;
        let second = model.project(1, &point).unwrap().residual;
        assert!((first[0] - 110.0).abs() < 1.0e-12 && (first[1] - 71.0).abs() < 1.0e-12);
        assert!((second[0] - 176.0).abs() < 1.0e-12 && (second[1] - 108.0).abs() < 1.0e-12);
        let missing_lens = ObservationModel::from(MultiViewMeasurements::FixedPerspectiveViews {
            observations: &observations,
            point_offsets: &[0, 2],
            cameras: &cameras[..1],
            view_poses: &[0, 0],
            view_sensors: &[],
        });
        assert!(matches!(
            missing_lens.validate_with_fixed_points(1, 1, &[true]),
            Err(MultiViewBundleAdjustmentError::IntrinsicsCountMismatch {
                expected: 2,
                actual: 1
            })
        ));
        let outside = [observations[0], PixelObservation::new(2, [0.0; 2])];
        let missing_view = ObservationModel::from(MultiViewMeasurements::FixedPerspectiveViews {
            observations: &outside,
            point_offsets: &[0, 2],
            cameras: &cameras,
            view_poses: &[0, 0],
            view_sensors: &[],
        });
        assert!(matches!(
            missing_view.validate_with_fixed_points(1, 1, &[true]),
            Err(MultiViewBundleAdjustmentError::InvalidObservationCamera {
                observation: 1,
                camera: 2
            })
        ));
        let missing_pose = ObservationModel::from(MultiViewMeasurements::FixedPerspectiveViews {
            observations: &observations,
            point_offsets: &[0, 2],
            cameras: &cameras,
            view_poses: &[0, 1],
            view_sensors: &[],
        });
        assert!(matches!(
            missing_pose.validate_with_fixed_points(1, 1, &[true]),
            Err(MultiViewBundleAdjustmentError::InvalidObservationCamera {
                observation: 1,
                camera: 1
            })
        ));
        // A view's sensor is one of the state's, checked as a camera pose is: finite, and its
        // rotation in SO(3). Measurements alone carry no sensor transforms.
        let identity = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let sheared = [[1.0, 0.1, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let mounted = ObservationModel::from(MultiViewMeasurements::FixedPerspectiveViews {
            observations: &observations,
            point_offsets: &[0, 2],
            cameras: &cameras,
            view_poses: &[0, 0],
            view_sensors: &[0, 1],
        });
        assert!(mounted.validate_with_fixed_points(1, 1, &[true]).is_ok());
        assert!(matches!(
            mounted.validate_sensors(),
            Err(MultiViewBundleAdjustmentError::InvalidViewSensor { view: 0 })
        ));
        for (sensor, valid) in [
            (RelativePose::new(identity, [0.1, 0.0, 0.0]), true),
            (RelativePose::new(sheared, [0.1, 0.0, 0.0]), false),
            (RelativePose::new(identity, [f64::NAN, 0.0, 0.0]), false),
        ] {
            let sensors = [RelativePose::new(identity, [0.0; 3]), sensor];
            let state = SensorState {
                sensors: &sensors,
                view_cameras: &[],
            };
            let result = mounted.with_sensors(&state).validate_sensors();
            if valid {
                assert!(result.is_ok());
            } else {
                assert!(matches!(
                    result,
                    Err(MultiViewBundleAdjustmentError::InvalidViewSensor { view: 1 })
                ));
            }
        }
    }

    fn assert_close(actual: f64, expected: f64, tolerance: f64) {
        assert!(
            (actual - expected).abs() <= tolerance * (1.0 + expected.abs()),
            "actual={actual:e}, expected={expected:e}"
        );
    }

    #[test]
    fn radial_projection_uses_inverse_principal_branch() {
        let camera = RadialCamera::new(500.0, -0.1, 0.0);
        let folded = [10.0_f64.sqrt(), 0.0, 1.0];
        assert!(radial_projection(camera, &[0.0, 0.0], &folded).is_none());
        assert!(radial_linearization(camera, &[0.0, 0.0], &folded).is_none());
        let point = [0.5, 0.2, 1.0];
        let prediction = radial_terms(camera, &point).unwrap().prediction;
        let bearing = radial_bearing(camera, &prediction).unwrap();
        let norm = (point[0] * point[0] + point[1] * point[1] + point[2] * point[2]).sqrt();
        for index in 0..3 {
            assert!((bearing[index] - point[index] / norm).abs() < 1e-12);
        }
        let extreme = RadialCamera::new(1.0, -1e308, 0.0);
        let bound = first_positive_radial_turn(extreme).unwrap();
        assert!(bound.is_finite() && bound > 0.0);
        assert!(radial_terms(extreme, &[(bound * 0.25).sqrt(), 0.0, 1.0]).is_some());
        assert!(radial_terms(extreme, &[(bound * 2.0).sqrt(), 0.0, 1.0]).is_none());
        let extreme_k2 = RadialCamera::new(1.0, 0.0, -1e308);
        let bound_k2 = first_positive_radial_turn(extreme_k2).unwrap();
        assert!(bound_k2.is_finite() && bound_k2 > 0.0);
        assert!(
            radial_projection(
                extreme_k2,
                &[0.0, 0.0],
                &[(bound_k2 * 0.25).sqrt(), 0.0, 1.0]
            )
            .is_some()
        );
    }

    #[test]
    fn point_jacobian_matches_central_differences() {
        let camera = RadialCamera::new(730.0, 0.08, -0.025);
        let observation = [17.0, -23.0];
        let point = [0.71, -0.43, 2.4];
        let analytic = radial_projection(camera, &observation, &point)
            .expect("positive-depth point must project")
            .jacobian;
        let epsilon: f64 = 1e-6;
        for coordinate in 0..3 {
            let mut plus = point;
            let mut minus = point;
            plus[coordinate] += epsilon;
            minus[coordinate] -= epsilon;
            let plus = radial_projection(camera, &observation, &plus)
                .expect("perturbed point must project")
                .residual;
            let minus = radial_projection(camera, &observation, &minus)
                .expect("perturbed point must project")
                .residual;
            for row in 0..2 {
                assert_close(
                    analytic[row][coordinate],
                    (plus[row] - minus[row]) / (2.0 * epsilon),
                    2e-8,
                );
            }
        }
    }

    #[test]
    fn intrinsic_jacobian_matches_log_focal_retraction() {
        let camera = RadialCamera::new(730.0, 0.08, -0.025);
        let point = [0.71, -0.43, 2.4];
        let analytic =
            radial_intrinsic_jacobian(camera, &point).expect("positive-depth point must project");
        let analytic_columns: [[f64; 2]; 3] =
            std::array::from_fn(|column| [analytic[0][column], analytic[1][column]]);
        let epsilon: f64 = 1e-6;
        for (parameter, analytic_column) in analytic_columns.iter().enumerate() {
            let mut plus = camera;
            let mut minus = camera;
            match parameter {
                0 => {
                    plus.focal *= epsilon.exp();
                    minus.focal *= (-epsilon).exp();
                }
                1 => {
                    plus.k1 += epsilon;
                    minus.k1 -= epsilon;
                }
                2 => {
                    plus.k2 += epsilon;
                    minus.k2 -= epsilon;
                }
                _ => unreachable!(),
            }
            let plus = radial_terms(plus, &point)
                .expect("perturbed camera must project")
                .prediction;
            let minus = radial_terms(minus, &point)
                .expect("perturbed camera must project")
                .prediction;
            for row in 0..2 {
                assert_close(
                    analytic_column[row],
                    (plus[row] - minus[row]) / (2.0 * epsilon),
                    2e-8,
                );
            }
        }
    }

    #[test]
    fn radial_bearing_inverts_projection_direction() {
        let camera = RadialCamera::new(730.0, 0.08, -0.025);
        let point = [0.71, -0.43, 2.4];
        let measurement = radial_projection(camera, &[0.0; 2], &point)
            .expect("positive-depth point must project")
            .residual;
        let actual = camera
            .bearing(measurement)
            .expect("radial inverse must converge");
        let norm = point.iter().map(|value| value * value).sum::<f64>().sqrt();
        let expected = point.map(|value| value / norm);
        for coordinate in 0..3 {
            assert_close(actual[coordinate], expected[coordinate], 2.0e-13);
        }
    }

    #[test]
    fn radial_bearing_rejects_a_folded_inverse() {
        let camera = RadialCamera::new(1.0, -1.0, 0.0);
        assert_eq!(camera.bearing([0.5, 0.0]), None);
    }

    #[test]
    fn radial_forward_inverse_property_sweep_covers_valid_domain_boundary() {
        let bounded = [
            RadialCamera::new(730.0, -1.0, 0.0),
            RadialCamera::new(730.0, 0.08, -0.025),
        ];
        let fractions = [0.0, 1.0e-6, 0.05, 0.25, 0.75, 0.95, 0.99, 0.999];
        let azimuths = [
            0.0,
            std::f64::consts::FRAC_PI_6,
            std::f64::consts::FRAC_PI_2,
            2.3,
        ];
        let depths = [0.2, 1.0, 17.0];
        for camera in bounded {
            let boundary = first_orientation_fold(camera)
                .expect("bounded test camera must have an orientation fold");
            for fraction in fractions {
                let radius = fraction * boundary;
                for azimuth in azimuths {
                    for depth in depths {
                        assert_round_trip(camera, radius, azimuth, depth, 2.0e-10);
                    }
                }
            }
        }

        for camera in [
            RadialCamera::new(500.0, 0.0, 0.0),
            RadialCamera::new(700.0, 0.12, 0.02),
        ] {
            for radius in [0.0, 1.0e-8, 0.1, 0.5, 1.0, 2.0, 4.0] {
                for azimuth in azimuths {
                    for depth in depths {
                        assert_round_trip(camera, radius, azimuth, depth, 2.0e-12);
                    }
                }
            }
        }
    }

    #[test]
    fn radial_inverse_accepts_just_inside_and_rejects_beyond_the_first_fold() {
        let camera = RadialCamera::new(1.0, -1.0, 0.0);
        let fold = first_orientation_fold(camera).unwrap();
        let inside = fold * (1.0 - 1.0e-6);
        let inside_measurement = inside * (1.0 + camera.k1 * inside * inside);
        assert!(radial_bearing(camera, &[inside_measurement, 0.0]).is_some());

        let maximum = fold * (1.0 + camera.k1 * fold * fold);
        assert_eq!(
            radial_bearing(camera, &[maximum * (1.0 + 1.0e-10), 0.0]),
            None
        );
    }

    fn assert_round_trip(
        camera: RadialCamera,
        radius: f64,
        azimuth: f64,
        depth: f64,
        tolerance: f64,
    ) {
        let point = [
            radius * azimuth.cos() * depth,
            radius * azimuth.sin() * depth,
            depth,
        ];
        let measurement = radial_projection(camera, &[0.0; 2], &point)
            .expect("valid property sample must project")
            .residual;
        let actual = radial_bearing(camera, &measurement)
            .expect("orientation-preserving property sample must invert");
        let norm = point.iter().map(|value| value * value).sum::<f64>().sqrt();
        let expected = point.map(|value| value / norm);
        for coordinate in 0..3 {
            assert_close(actual[coordinate], expected[coordinate], tolerance);
        }
    }

    fn first_orientation_fold(camera: RadialCamera) -> Option<f64> {
        let derivative = |radius: f64| {
            let radius_squared = radius * radius;
            1.0 + 3.0 * camera.k1 * radius_squared
                + 5.0 * camera.k2 * radius_squared * radius_squared
        };
        let mut lower = 0.0;
        let mut upper = 1.0;
        while derivative(upper) > 0.0 && upper < 1.0e6 {
            lower = upper;
            upper *= 2.0;
        }
        if derivative(upper) > 0.0 {
            return None;
        }
        for _ in 0..80 {
            let middle = 0.5 * (lower + upper);
            if derivative(middle) > 0.0 {
                lower = middle;
            } else {
                upper = middle;
            }
        }
        Some(0.5 * (lower + upper))
    }

    #[test]
    fn point_and_log_intrinsic_jacobians_match_dual_oracle() {
        const PARAMETERS: usize = 6;
        let camera = RadialCamera::new(730.0, 0.08, -0.025);
        let observation = [17.0, -23.0];
        let point = [0.71, -0.43, 2.4];
        let point_dual: [Jet<PARAMETERS>; 3] =
            std::array::from_fn(|coordinate| Jet::variable(point[coordinate], coordinate));
        let log_focal = Jet::variable(camera.focal.ln(), 3);
        let k1 = Jet::variable(camera.k1, 4);
        let k2 = Jet::variable(camera.k2, 5);
        let inverse_depth = point_dual[2].recip();
        let normalized = [point_dual[0] * inverse_depth, point_dual[1] * inverse_depth];
        let radius_squared = normalized[0] * normalized[0] + normalized[1] * normalized[1];
        let distortion =
            Jet::constant(1.0) + k1 * radius_squared + k2 * radius_squared * radius_squared;
        let focal = log_focal.exp();
        let residual = [
            focal * distortion * normalized[0] - Jet::constant(observation[0]),
            focal * distortion * normalized[1] - Jet::constant(observation[1]),
        ];
        let projection = radial_projection(camera, &observation, &point).unwrap();
        let intrinsic = radial_intrinsic_jacobian(camera, &point).unwrap();
        for row in 0..2 {
            assert_close(residual[row].value, projection.residual[row], 5e-12);
            for coordinate in 0..3 {
                assert_close(
                    residual[row].deriv[coordinate],
                    projection.jacobian[row][coordinate],
                    5e-12,
                );
            }
            for (parameter, expected) in intrinsic[row].iter().enumerate() {
                assert_close(residual[row].deriv[3 + parameter], *expected, 5e-12);
            }
        }
    }

    #[test]
    fn radial_derivative_overflow_fails_closed() {
        let overflowing_point_jacobian = RadialCamera::new(f64::MAX / 2.0, 100.0, 0.0);
        assert!(
            radial_projection(overflowing_point_jacobian, &[0.0; 2], &[0.1, 0.0, 1.0]).is_none()
        );

        let overflowing_intrinsic_jacobian = RadialCamera::new(f64::MAX / 8.0, 0.1, 0.0);
        assert!(
            radial_intrinsic_jacobian(overflowing_intrinsic_jacobian, &[2.0, 0.0, 1.0]).is_none()
        );
    }

    #[test]
    fn fused_analytic_linearization_preserves_projection_and_intrinsic_bits() {
        let camera = RadialCamera::new(730.0, 0.08, -0.025);
        let observation = [17.0, -23.0];
        let point = [0.71, -0.43, 2.4];
        let (fused_projection, fused_intrinsics) =
            radial_linearization(camera, &observation, &point).unwrap();
        let separate_projection = radial_projection(camera, &observation, &point).unwrap();
        let separate_intrinsics = radial_intrinsic_jacobian(camera, &point).unwrap();

        for (fused, separate) in fused_projection
            .residual
            .iter()
            .chain(fused_projection.jacobian.iter().flatten())
            .zip(
                separate_projection
                    .residual
                    .iter()
                    .chain(separate_projection.jacobian.iter().flatten()),
            )
        {
            assert_eq!(fused.to_bits(), separate.to_bits());
        }
        for (fused, separate) in fused_intrinsics
            .iter()
            .flatten()
            .zip(separate_intrinsics.iter().flatten())
        {
            assert_eq!(fused.to_bits(), separate.to_bits());
        }
    }

    #[test]
    fn radial_plus_preserves_retraction_bits() {
        let camera = RadialCamera::new(730.0, 0.08, -0.025);
        let delta = [0.013, -0.004, 0.0007];
        let actual = camera.plus(&delta);
        let expected = RadialCamera::new(
            camera.focal * delta[0].exp(),
            camera.k1 + delta[1],
            camera.k2 + delta[2],
        );

        assert_eq!(actual.focal.to_bits(), expected.focal.to_bits());
        assert_eq!(actual.k1.to_bits(), expected.k1.to_bits());
        assert_eq!(actual.k2.to_bits(), expected.k2.to_bits());
    }

    fn assert_projection_bits_equal(actual: Projection, expected: Projection) {
        for (actual, expected) in actual
            .residual
            .iter()
            .chain(actual.jacobian.as_flattened())
            .zip(
                expected
                    .residual
                    .iter()
                    .chain(expected.jacobian.as_flattened()),
            )
        {
            assert_eq!(actual.to_bits(), expected.to_bits());
        }
    }

    #[test]
    fn fixed_lens_preserves_core_projection_and_bearing() {
        use openmvg_core::camera::{RadialDistortion, TangentialDistortion};
        let brown_conrady = |radial, tangential| {
            Camera::try_brown_conrady(800.0, 600.0, 320.0, 240.0, radial, tangential).unwrap()
        };
        // Pinhole and undistorted Brown-Conrady cameras take Core's arithmetic as well.
        let cameras = [
            Camera::try_pinhole(800.0, 600.0, 320.0, 240.0).unwrap(),
            brown_conrady(RadialDistortion::None, TangentialDistortion::None),
            brown_conrady(
                RadialDistortion::K1K2K3(-0.08, 0.012, -0.001),
                TangentialDistortion::P1P2(0.0007, -0.0004),
            ),
        ];
        let point = [0.71, -0.43, 2.4];
        let observation = [17.0, -23.0];
        for camera in &cameras {
            let lens = Lens::Fixed(camera);
            assert!(lens.is_valid());
            let (pixel, jacobian) = camera.project_with_jacobian(&Vector3::from(point)).unwrap();
            let expected = Projection {
                residual: [pixel.x - observation[0], pixel.y - observation[1]],
                jacobian: std::array::from_fn(|row| {
                    std::array::from_fn(|column| jacobian[(row, column)])
                }),
            };
            assert_projection_bits_equal(lens.project(&observation, &point).unwrap(), expected);
            let (linearized, intrinsics) = lens.linearize(&observation, &point).unwrap();
            assert_projection_bits_equal(linearized, expected);
            assert!(
                intrinsics.is_none(),
                "a fixed lens has no intrinsic variables"
            );
            let bearing = lens.bearing(&[pixel.x, pixel.y]).unwrap();
            let core = camera.bearing(&Point2::new(pixel.x, pixel.y)).unwrap();
            assert_eq!(bearing, [core.x, core.y, core.z]);
            let direction = Vector3::from(point).normalize();
            assert!((Vector3::from(bearing) - direction).norm() < 1e-12);
            // Core's domain, with no relative depth floor of its own.
            let shallow = [1.0, 0.0, 1.0e-15];
            assert_eq!(
                lens.project(&observation, &shallow).is_some(),
                camera.project(&Vector3::from(shallow)).is_ok()
            );
            assert!(lens.project(&observation, &[0.1, 0.2, -1.0]).is_none());
            assert!(lens.project(&[f64::NAN, 0.0], &point).is_none());
        }

        // An independent one-axis derivative checks the k3 and unequal-focal contract.
        let radial = Camera::try_brown_conrady(
            800.0,
            600.0,
            0.0,
            0.0,
            RadialDistortion::K1K2K3(-0.08, 0.012, -0.001),
            TangentialDistortion::None,
        )
        .unwrap();
        let x = 0.4_f64;
        let q = x * x;
        let projection = Lens::Fixed(&radial)
            .project(&[0.0, 0.0], &[x, 0.0, 1.0])
            .unwrap();
        let factor = 1.0 - 0.08 * q + 0.012 * q * q - 0.001 * q * q * q;
        let slope = 1.0 - 3.0 * 0.08 * q + 5.0 * 0.012 * q * q - 7.0 * 0.001 * q * q * q;
        assert!((projection.residual[0] - 800.0 * x * factor).abs() < 1e-12);
        assert!((projection.jacobian[0][0] - 800.0 * slope).abs() < 1e-12);
        assert!((projection.jacobian[1][1] - 600.0 * factor).abs() < 1e-12);
    }

    #[test]
    fn a_fixed_lens_on_raw_pixels_matches_the_radial_lens_on_centered_pixels() {
        use openmvg_core::camera::{RadialDistortion, TangentialDistortion};
        // An isotropic K1K2 Brown-Conrady camera is the radial lens moved to its principal point.
        let principal = [320.0, 240.0];
        let camera = Camera::try_brown_conrady(
            730.0,
            730.0,
            principal[0],
            principal[1],
            RadialDistortion::K1K2(0.08, -0.025),
            TangentialDistortion::None,
        )
        .unwrap();
        let radial = RadialCamera::new(730.0, 0.08, -0.025);
        let point = [0.71, -0.43, 2.4];
        let centered = [17.0, -23.0];
        let raw = [centered[0] + principal[0], centered[1] + principal[1]];
        let fixed = Lens::Fixed(&camera).project(&raw, &point).unwrap();
        let expected = Lens::Radial(radial).project(&centered, &point).unwrap();
        for (actual, expected) in fixed
            .residual
            .iter()
            .chain(fixed.jacobian.as_flattened())
            .zip(
                expected
                    .residual
                    .iter()
                    .chain(expected.jacobian.as_flattened()),
            )
        {
            assert_close(*actual, *expected, 1e-12);
        }
        let measured = [raw[0] + fixed.residual[0], raw[1] + fixed.residual[1]];
        let fixed_bearing = Lens::Fixed(&camera).bearing(&measured).unwrap();
        let radial_bearing = Lens::Radial(radial)
            .bearing(&[measured[0] - principal[0], measured[1] - principal[1]])
            .unwrap();
        for coordinate in 0..3 {
            assert_close(fixed_bearing[coordinate], radial_bearing[coordinate], 1e-12);
        }

        // One table: group 0 sees through the fixed camera on raw pixels, group 1 keeps its
        // radial lens on centered pixels, and the radial value of group 0 is ignored.
        let observations = [
            PixelObservation::new(0, raw),
            PixelObservation::new(1, centered),
        ];
        let groups = [RadialCamera::new(1.0, 0.0, 0.0), radial];
        let lenses = [Some(camera.clone()), None];
        let model = ObservationModel::radial_grouped(&observations, &[0, 2], &groups, &[0, 1])
            .with_fixed_lenses(&lenses);
        assert!(model.has_fixed_lens(0) && !model.has_fixed_lens(1));
        assert_eq!(model.intrinsic_group_count(), 2);
        let (projection, intrinsics) = model.linearize(0, &point).unwrap();
        assert_projection_bits_equal(projection, fixed);
        assert!(
            intrinsics.is_none(),
            "a fixed camera has no intrinsic variables"
        );
        let (projection, intrinsics) = model.linearize(1, &point).unwrap();
        assert_projection_bits_equal(projection, expected);
        assert!(intrinsics.is_some());
        assert_eq!(model.noninvertible_measurement_count(), 0);
        assert!(model.validate(2, 1).is_ok());
    }

    #[test]
    fn a_group_seen_through_a_fixed_camera_must_be_a_valid_fixed_block() {
        use super::super::{BundleAdjustmentPriors, FixedVariableBlocks, ScaleGauge, validation};
        use openmvg_core::camera::{FisheyeCamera, FisheyeDistortion};
        let anisotropic = Camera::try_pinhole(730.0, 700.0, 320.0, 240.0).unwrap();
        let observations = [
            PixelObservation::new(0, [350.0, 260.0]),
            PixelObservation::new(1, [12.0, 9.0]),
        ];
        let groups = [
            RadialCamera::new(1.0, 0.0, 0.0),
            RadialCamera::new(700.0, 0.0, 0.0),
        ];
        let lenses = [Some(anisotropic), None];
        let model = ObservationModel::radial_grouped(&observations, &[0, 2], &groups, &[0, 1])
            .with_fixed_lenses(&lenses);
        let identity = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let poses = [
            RelativePose::new(identity, [0.0; 3]),
            RelativePose::new(identity, [-0.5, 0.0, 0.0]),
        ];
        let points = [[0.1, 0.2, 3.0]];
        let priors = BundleAdjustmentPriors::NONE;
        let free = FixedVariableBlocks::NONE;
        assert!(matches!(
            validation::factors(&poses, &points, model, ScaleGauge::Free, free, priors),
            Err(MultiViewBundleAdjustmentError::FixedLensNotHeld { group: 0 })
        ));
        let held = FixedVariableBlocks {
            intrinsics: &[true, false],
            ..FixedVariableBlocks::NONE
        };
        assert!(
            validation::factors(&poses, &points, model, ScaleGauge::Free, held, priors).is_ok()
        );
        assert!(model.validate(2, 1).is_ok());

        // The table has one entry per group, and holds only cameras the kernel projects through.
        assert!(matches!(
            model.with_fixed_lenses(&lenses[..1]).validate(2, 1),
            Err(MultiViewBundleAdjustmentError::IntrinsicsCountMismatch {
                expected: 2,
                actual: 1
            })
        ));
        // A fisheye camera is a fixed lens like the others: valid, and refused unless held.
        let fisheye = [
            Some(Camera::Fisheye(
                FisheyeCamera::try_with_focal(400.0, 320.0, 240.0, FisheyeDistortion::K1(-0.05))
                    .unwrap(),
            )),
            None,
        ];
        let wide = model.with_fixed_lenses(&fisheye);
        assert!(wide.validate(2, 1).is_ok());
        assert!(matches!(
            validation::factors(&poses, &points, wide, ScaleGauge::Free, free, priors),
            Err(MultiViewBundleAdjustmentError::FixedLensNotHeld { group: 0 })
        ));
        assert!(validation::factors(&poses, &points, wide, ScaleGauge::Free, held, priors).is_ok());
    }

    #[test]
    fn radial_lenses_preserve_projection_and_jacobian_bits() {
        let groups = [
            RadialCamera::new(410.0, -0.03, 0.004),
            RadialCamera::new(730.0, 0.08, -0.025),
        ];
        let observation = [17.0, -23.0];
        let point = [0.71, -0.43, 2.4];
        let expected_projection = radial_projection(groups[1], &observation, &point).unwrap();
        let expected_intrinsics = radial_intrinsic_jacobian(groups[1], &point).unwrap();
        // Camera 1 has lens 1 of its own; camera 2 shares group 1.
        let per_camera_observations = [PixelObservation::new(1, observation)];
        let grouped_observations = [PixelObservation::new(2, observation)];
        let offsets = [0, 1];
        let camera_to_group = [0, 0, 1];
        let per_camera = ObservationModel::radial(&per_camera_observations, &offsets, &groups);
        let grouped = ObservationModel::radial_grouped(
            &grouped_observations,
            &offsets,
            &groups,
            &camera_to_group,
        );
        assert_eq!(grouped.observation_group(0), Some(1));
        for model in [per_camera, grouped] {
            assert_projection_bits_equal(model.project(0, &point).unwrap(), expected_projection);
            let (projection, intrinsics) = model.linearize(0, &point).unwrap();
            assert_projection_bits_equal(projection, expected_projection);
            for (actual, expected) in intrinsics
                .unwrap()
                .iter()
                .flatten()
                .zip(expected_intrinsics.iter().flatten())
            {
                assert_eq!(actual.to_bits(), expected.to_bits());
            }
        }
        let lens = Lens::Radial(groups[1]);
        assert!(lens.is_valid());
        assert_projection_bits_equal(
            lens.project(&observation, &point).unwrap(),
            expected_projection,
        );
        assert_eq!(lens.bearing(&[0.0, 0.0]), Some([0.0, 0.0, 1.0]));
    }

    fn wide_angle_cameras() -> (Camera, Camera) {
        use openmvg_core::camera::{
            FisheyeCamera, FisheyeDistortion, PinholeCamera, SphericalCamera,
        };
        let fisheye = Camera::Fisheye(
            FisheyeCamera::try_new(
                PinholeCamera::try_new(300.0, 302.0, 512.0, 500.0).unwrap(),
                FisheyeDistortion::K1K2K3K4(0.02, -0.003, 0.0004, -0.00002),
            )
            .unwrap(),
        );
        let spherical = Camera::Spherical(SphericalCamera::try_new(2048).unwrap());
        (fisheye, spherical)
    }

    /// The camera-frame point at `angle` radians from the optical axis, at azimuth `azimuth`.
    fn ray_at(angle: f64, azimuth: f64, distance: f64) -> [f64; 3] {
        [
            distance * angle.sin() * azimuth.cos(),
            distance * angle.sin() * azimuth.sin(),
            distance * angle.cos(),
        ]
    }

    #[test]
    fn wide_angle_fixed_lenses_project_through_core_beyond_ninety_degrees() {
        let (fisheye, spherical) = wide_angle_cameras();
        // In front, at 90 degrees and behind the image plane, and all around for the sphere.
        let fisheye_points = [
            ray_at(0.3, 0.4, 2.0),
            ray_at(std::f64::consts::FRAC_PI_2, 2.0, 3.0),
            ray_at(1.9, -2.6, 5.0),
        ];
        let spherical_points = [
            ray_at(0.3, 0.4, 2.0),
            ray_at(2.4, 1.1, 3.0),
            ray_at(3.0, -2.6, 5.0),
            [-4.0, 0.5, -0.2],
        ];
        for (camera, points) in [
            (&fisheye, &fisheye_points[..]),
            (&spherical, &spherical_points),
        ] {
            let lens = Lens::Fixed(camera);
            assert!(lens.is_valid());
            for point in points {
                let (pixel, jacobian) = camera
                    .project_with_jacobian(&Vector3::from(*point))
                    .unwrap();
                let observation = [pixel.x + 0.75, pixel.y - 0.5];
                let projection = lens.project(&observation, point).unwrap();
                // Offsets shorter than half a spherical image keep Core's bits.
                assert_eq!(projection.residual[0], pixel.x - observation[0]);
                assert_eq!(projection.residual[1], pixel.y - observation[1]);
                for row in 0..2 {
                    for column in 0..3 {
                        assert_close(
                            projection.jacobian[row][column],
                            jacobian[(row, column)],
                            1e-12,
                        );
                    }
                }
                let (linearized, intrinsics) = lens.linearize(&observation, point).unwrap();
                assert_projection_bits_equal(linearized, projection);
                assert!(
                    intrinsics.is_none(),
                    "a fixed lens has no intrinsic variables"
                );
                // The measured ray inverts to the point's direction, behind the image plane too,
                // where the point lies in front of the lens.
                let bearing = lens.bearing(&[pixel.x, pixel.y]).unwrap();
                let direction = Vector3::from(*point).normalize();
                assert!((Vector3::from(bearing) - direction).norm() < 1e-12);
                assert!(lens.positive_depth(&[pixel.x, pixel.y], point));
                assert!(!lens.positive_depth(&[pixel.x, pixel.y], &point.map(|value| -value)));
            }
        }
        // Each lens's own domain: the fisheye axis behind the camera and a fisheye polynomial past
        // its turn, and the sphere's poles, where the longitude has no derivative.
        let observation = [400.0, 300.0];
        assert!(
            Lens::Fixed(&fisheye)
                .project(&observation, &[0.0, 0.0, -1.0])
                .is_none()
        );
        let folded = Camera::Fisheye(
            openmvg_core::camera::FisheyeCamera::try_with_focal(
                300.0,
                512.0,
                500.0,
                openmvg_core::camera::FisheyeDistortion::K1(-0.2),
            )
            .unwrap(),
        );
        assert!(
            Lens::Fixed(&folded)
                .project(&observation, &ray_at(1.6, 0.0, 1.0))
                .is_none()
        );
        assert!(
            Lens::Fixed(&folded)
                .project(&observation, &ray_at(0.6, 0.0, 1.0))
                .is_some()
        );
        for pole in [[0.0, 2.0, 0.0], [0.0, -2.0, 0.0]] {
            assert!(
                Lens::Fixed(&spherical)
                    .project(&observation, &pole)
                    .is_none()
            );
        }
        assert!(
            Lens::Fixed(&spherical)
                .project(&[f64::NAN, 0.0], &[1.0, 0.0, 1.0])
                .is_none()
        );
    }

    #[test]
    fn a_spherical_offset_takes_the_shorter_way_around_the_image() {
        let (_, spherical) = wide_angle_cameras();
        let lens = Lens::Fixed(&spherical);
        let width = 2048.0;
        // Just left of straight behind the camera, the prediction sits at the right edge of the
        // image; the same ray measured a pixel across the seam, at the left edge, is one pixel off.
        let point = [0.003, 0.2, -1.0];
        let pixel = spherical.project(&Vector3::from(point)).unwrap();
        assert!(pixel.x > width - 4.0);
        let across = [pixel.x + 1.0 - width, pixel.y];
        let projection = lens.project(&across, &point).unwrap();
        assert_close(projection.residual[0], -1.0, 1e-12);
        assert_eq!(projection.residual[1], 0.0);
        // A measurement given one turn away is the same pixel.
        let turned = lens
            .project(&[across[0] + 2.0 * width, across[1]], &point)
            .unwrap();
        assert_close(turned.residual[0], -1.0, 1e-9);
        // The wrapped offset is differentiable across the seam, with Core's Jacobian.
        let step = 1e-7;
        for coordinate in 0..3 {
            let mut plus = point;
            let mut minus = point;
            plus[coordinate] += step;
            minus[coordinate] -= step;
            let plus = lens.project(&across, &plus).unwrap().residual;
            let minus = lens.project(&across, &minus).unwrap().residual;
            for row in 0..2 {
                assert_close(
                    projection.jacobian[row][coordinate],
                    (plus[row] - minus[row]) / (2.0 * step),
                    1e-5,
                );
            }
        }
        // The shared residual leaves a short offset's bits and every other camera alone.
        let residual =
            |predicted| crate::kernel::pixel_residual(&spherical, predicted, &[3.0, 2.0]);
        assert_eq!(residual([1000.25, 7.5]), [997.25, 5.5]);
        assert_eq!(residual([2000.25, 7.5]), [1997.25 - width, 5.5]);
        let pinhole = Camera::try_pinhole(500.0, 500.0, 320.0, 240.0).unwrap();
        assert_eq!(
            crate::kernel::pixel_residual(&pinhole, [3000.0, 7.5], &[3.0, 2.0]),
            [2997.0, 5.5]
        );
    }

    #[test]
    fn wide_angle_lenses_count_the_measurements_they_cannot_invert() {
        let (fisheye, spherical) = wide_angle_cameras();
        let folded = Camera::Fisheye(
            openmvg_core::camera::FisheyeCamera::try_with_focal(
                300.0,
                512.0,
                500.0,
                openmvg_core::camera::FisheyeDistortion::K1(-0.2),
            )
            .unwrap(),
        );
        let cameras = [fisheye, spherical, folded];
        // A fisheye pixel 1.9 rad off axis inverts; the folded polynomial's distorted angle peaks
        // near 0.86, so a pixel one focal length off its center has no bearing. A spherical pixel
        // left of the seam wraps, and one above the top pole has no latitude.
        let observations = [
            PixelObservation::new(0, [512.0 + 300.0 * 1.9, 500.0]),
            PixelObservation::new(1, [-3.0, 100.0]),
            PixelObservation::new(1, [100.0, -1.0]),
            PixelObservation::new(2, [512.0 + 300.0, 500.0]),
        ];
        let model = ObservationModel::from(MultiViewMeasurements::FixedPerspective {
            observations: &observations,
            point_offsets: &[0, 4],
            cameras: &cameras,
        });
        assert!(model.observation_bearing(0).is_some());
        assert!(model.observation_bearing(1).is_some());
        assert!(model.observation_bearing(2).is_none());
        assert!(model.observation_bearing(3).is_none());
        assert_eq!(model.noninvertible_measurement_count(), 2);
        assert!(model.validate(3, 1).is_ok());
        #[cfg(feature = "faer")]
        {
            // A spherical pixel near the image origin carries the rounding of the full width.
            assert_eq!(model.measurement_magnitude(0), 512.0 + 300.0 * 1.9);
            assert_eq!(model.measurement_magnitude(1), 2048.0);
        }
    }
}
