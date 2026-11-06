// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Public data model for multi-view bundle adjustment.

#![deny(missing_docs)]

use std::error::Error;
use std::fmt;

use crate::numerics::refine::RefinementError;
#[cfg(feature = "unstable-internals")]
use crate::numerics::refine::{NoiseModel, RefinementStatus};

/// Which coordinates of every camera pose a solve refines.
///
/// The uniform workspace constructors hold camera 0 as the world anchor and use one Jacobian and
/// retraction for every camera of the solve. The per-camera-mask constructor can also free
/// camera 0 and hold individual rotation or center coordinates; the workspace's
/// `camera_pose_masks` getter returns those masks. Poses that
/// [`FixedVariableBlocks`](super::FixedVariableBlocks) fixes stay fixed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum CameraPoseVariables {
    /// Refine the rotation and the translation, six coordinates per pose.
    #[default]
    RotationAndTranslation,
    /// Keep every rotation bit-exact and refine only the translations.
    TranslationOnly,
}

/// Treatment of the monocular scale gauge.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScaleGauge {
    /// Do not constrain scale. The final camera Hessian is expected to have
    /// exactly one null direction unless fixed blocks or finite priors constrain
    /// scale. Ordinary covariance requires the resulting information to be full
    /// rank.
    Free,
    /// Preserve the translation norm of one non-anchor camera. That camera is
    /// refined on `SO(3) x S2`; every other variable camera uses `SO(3) x R3`.
    FixedBaseline {
        /// Non-anchor camera whose translation norm is preserved.
        camera: usize,
    },
}

/// Kind of bundle-adjustment variable block referenced by a typed error.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BundleAdjustmentBlock {
    /// Camera rotation and translation.
    WorldToCameraPose,
    /// Euclidean 3D point.
    Point,
    /// Radial `(log focal, k1, k2)` parameters.
    RadialIntrinsics,
}

impl fmt::Display for BundleAdjustmentBlock {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::WorldToCameraPose => "camera-pose",
            Self::Point => "point",
            Self::RadialIntrinsics => "radial-intrinsic",
        })
    }
}

/// One pixel observation in a point-major track array.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PixelObservation {
    /// Zero-based camera index.
    pub camera: usize,
    /// Measured pixel coordinates.
    pub point: [f64; 2],
}

impl PixelObservation {
    /// Construct a camera-indexed pixel observation.
    pub const fn new(camera: usize, point: [f64; 2]) -> Self {
        Self { camera, point }
    }
}

/// One calibrated bearing observation in a point-major track array.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AngularObservation {
    /// Zero-based camera index.
    pub camera: usize,
    /// Finite nonzero observed bearing.
    pub bearing: [f64; 3],
}

impl AngularObservation {
    /// Construct a camera-indexed bearing observation.
    pub const fn new(camera: usize, bearing: [f64; 3]) -> Self {
        Self { camera, bearing }
    }
}

/// Sparse visibility stored in compressed point-row form.
///
/// `point_offsets` has `points.len() + 1` entries. Observations for point `i`
/// occupy `point_offsets[i]..point_offsets[i + 1]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MultiViewMeasurements<'a> {
    /// Exact `S2` logarithm residuals in radians.
    Angular {
        /// Point-major bearing observations.
        observations: &'a [AngularObservation],
        /// Compressed point-row offsets into `observations`.
        point_offsets: &'a [usize],
    },
    /// Bearings of views that share camera poses, with the residual of
    /// [`Angular`](Self::Angular): `AngularObservation.camera` names a view, and `view_poses` the
    /// camera pose each view is taken from.
    AngularViews {
        /// Point-major bearing observations, indexed by view.
        observations: &'a [AngularObservation],
        /// Compressed point-row offsets into `observations`.
        point_offsets: &'a [usize],
        /// The camera pose of each view.
        view_poses: &'a [usize],
        /// The fixed body-to-sensor transform each view is seen through, composed with its pose
        /// (the identity for a view without a sensor); empty when no view has a sensor.
        view_sensors: &'a [crate::kernel::RelativePose],
    },
    /// Residuals in pixels through fixed Core cameras, pinhole, Brown-Conrady, fisheye or
    /// spherical, which every camera projects with Core's pixel model in its own domain; a
    /// spherical residual takes the shorter way around the image.
    FixedPerspective {
        /// Point-major pixel observations.
        observations: &'a [PixelObservation],
        /// Compressed point-row offsets into `observations`.
        point_offsets: &'a [usize],
        /// One fixed Core model per camera pose; only observed models must be valid.
        cameras: &'a [openmvg_core::camera::Camera],
    },
    /// Views that share camera poses, each through its own fixed Core camera, projecting like a
    /// [`FixedPerspective`](Self::FixedPerspective) camera: `PixelObservation.camera` names a
    /// view, and `view_poses` the camera pose each view is taken from. Repeated rows of one view
    /// and point are independent measurements, all kept.
    FixedPerspectiveViews {
        /// Point-major pixel observations, indexed by view.
        observations: &'a [PixelObservation],
        /// Compressed point-row offsets into `observations`.
        point_offsets: &'a [usize],
        /// One fixed Core model per view.
        cameras: &'a [openmvg_core::camera::Camera],
        /// The camera pose of each view.
        view_poses: &'a [usize],
        /// The fixed body-to-sensor transform each view is seen through, composed with its pose
        /// (the identity for a view without a sensor); empty when no view has a sensor.
        view_sensors: &'a [crate::kernel::RelativePose],
    },
}

impl<'a> MultiViewMeasurements<'a> {
    /// Number of camera observations across all tracks.
    pub const fn observation_count(self) -> usize {
        match self {
            Self::Angular { observations, .. } | Self::AngularViews { observations, .. } => {
                observations.len()
            }
            Self::FixedPerspective { observations, .. }
            | Self::FixedPerspectiveViews { observations, .. } => observations.len(),
        }
    }

    /// Number of point tracks represented by the CSR offsets.
    ///
    /// This is structural only: malformed offsets are reported when a
    /// workspace is constructed or a solve begins.
    #[cfg(feature = "unstable-internals")]
    pub const fn point_count(self) -> usize {
        self.point_offsets().len().saturating_sub(1)
    }

    pub(super) const fn point_offsets(self) -> &'a [usize] {
        match self {
            Self::Angular { point_offsets, .. }
            | Self::AngularViews { point_offsets, .. }
            | Self::FixedPerspective { point_offsets, .. }
            | Self::FixedPerspectiveViews { point_offsets, .. } => point_offsets,
        }
    }
}

/// Zero-copy calibrated multi-view problem description.
///
/// The view borrows point-major measurements and optional per-observation
/// noise. Poses, points, solver scratch, and LM controls remain explicit at
/// the solve call, so constructing or copying this value never allocates.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg(feature = "unstable-internals")]
pub struct CalibratedBundleAdjustmentProblem<'a> {
    measurements: MultiViewMeasurements<'a>,
    gauge: ScaleGauge,
    noise: NoiseModel<'a>,
}

#[cfg(feature = "unstable-internals")]
impl<'a> CalibratedBundleAdjustmentProblem<'a> {
    /// Borrow a calibrated problem with unit residual noise.
    #[cfg(feature = "unstable-internals")]
    pub const fn new(measurements: MultiViewMeasurements<'a>, gauge: ScaleGauge) -> Self {
        Self {
            measurements,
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

    /// Borrowed point-major measurements.
    #[cfg(feature = "unstable-internals")]
    pub const fn measurements(self) -> MultiViewMeasurements<'a> {
        self.measurements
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

    /// Number of point tracks described by the CSR offsets.
    #[cfg(feature = "unstable-internals")]
    pub const fn point_count(self) -> usize {
        self.measurements.point_count()
    }
}

/// Residual evidence for one point-major observation.
///
/// The residual is in the units of the measurement model: pixels for pixel measurements and
/// radians for angular measurements.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg(feature = "unstable-internals")]
pub struct MultiViewObservationResidual {
    /// Prediction minus measurement in the model's two residual coordinates.
    pub residual: [f64; 2],
    /// Euclidean residual norm divided by this observation's noise sigma.
    pub standardized_norm: f64,
}

/// Observation-only quality evidence for one 3D point track.
///
/// Conditioning uses the same analytic projection Jacobian, whitening, and robust IRLS weight as
/// bundle adjustment. Priors are excluded, so the diagnostics describe what the observations
/// alone determine.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg(feature = "unstable-internals")]
pub struct MultiViewTrackDiagnostics {
    /// Number of observations represented by these diagnostics.
    ///
    /// Ordinary problem evaluation uses the complete track. Lifecycle
    /// evaluation uses only observations retained by its residual gate.
    pub observation_count: usize,
    /// Root-mean-square of the track's raw residual coordinates.
    pub rmse: f64,
    /// Largest noise-standardized two-dimensional residual norm in the track.
    pub maximum_standardized_residual_norm: f64,
    /// Reciprocal infinity-norm condition estimate of the 3x3 point Hessian.
    pub point_hessian_reciprocal_condition_number: f64,
    /// Whether the point Hessian is singular at the solver's numerical threshold.
    pub weak: bool,
}

#[cfg(feature = "unstable-internals")]
impl Default for MultiViewTrackDiagnostics {
    fn default() -> Self {
        Self {
            observation_count: 0,
            rmse: 0.0,
            maximum_standardized_residual_norm: 0.0,
            point_hessian_reciprocal_condition_number: 0.0,
            // Empty or uninitialized evidence must never look well constrained.
            weak: true,
        }
    }
}

/// Aggregate observation and track quality at a fixed BA state.
#[must_use = "inspect residual and conditioning evidence before accepting tracks"]
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg(feature = "unstable-internals")]
pub struct MultiViewBundleAdjustmentEvaluation {
    /// Robust observation objective after noise whitening.
    pub robust_cost: f64,
    /// Root-mean-square of all raw residual coordinates.
    pub rmse: f64,
    /// Largest noise-standardized two-dimensional residual norm.
    pub maximum_standardized_residual_norm: f64,
    /// Number of numerically singular observation-only point Hessians.
    pub weak_point_count: usize,
    /// Worst reciprocal condition estimate among point Hessians.
    pub minimum_point_hessian_reciprocal_condition_number: f64,
}

/// Recommended lifecycle state for one point track after residual filtering.
///
/// This is evidence for an SfM controller; bundle adjustment never applies the
/// recommendation or changes the visibility graph itself.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg(feature = "unstable-internals")]
pub enum MultiViewTrackClassification {
    /// Every observation passed the residual gate and the point block is well
    /// conditioned.
    Stable,
    /// At least two observations remain after rejection, so the point should
    /// be triangulated again.
    Retriangulate,
    /// The current views do not geometrically constrain a stable triangulation.
    WeakGeometry,
    /// Fewer than two observations remain after residual filtering.
    #[default]
    InsufficientSupport,
}

/// Aggregate result of classifying observations and point-track lifecycle.
#[must_use = "inspect rejected observations and track recommendations"]
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg(feature = "unstable-internals")]
pub struct MultiViewTrackLifecycleSummary {
    /// Observations at or below the standardized-residual threshold.
    pub retained_observation_count: usize,
    /// Observations above the threshold or with non-finite diagnostics.
    pub rejected_observation_count: usize,
    /// Well-conditioned tracks whose observations all passed the gate.
    pub stable_track_count: usize,
    /// Supported tracks recommended for triangulation from retained
    /// observations.
    pub retriangulation_track_count: usize,
    /// Tracks whose point Hessian exposes numerically weak viewing geometry.
    pub weak_geometry_track_count: usize,
    /// Tracks with fewer than two retained observations.
    pub insufficient_support_track_count: usize,
}

/// Result and numerical evidence for one independently triangulated track.
///
/// The point is returned as a candidate; triangulation never changes the caller's map, which
/// leaves track lifecycle, cheirality and acceptance to the caller.
#[must_use = "inspect status and conditioning before inserting the point"]
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg(feature = "unstable-internals")]
pub struct MultiViewTriangulationReport {
    /// Candidate point in the world frame.
    pub point: [f64; 3],
    /// Convergence or degeneracy status.
    pub status: RefinementStatus,
    /// Number of retained observations used by the track.
    pub observation_count: usize,
    /// LM iterations attempted after the linear ray-intersection initializer.
    pub iteration_count: usize,
    /// Accepted nonlinear steps.
    pub accepted_step_count: usize,
    /// Rejected nonlinear steps.
    pub rejected_step_count: usize,
    /// Robust objective at the linear initializer.
    pub initial_cost: f64,
    /// Robust objective at the returned point.
    pub final_cost: f64,
    /// Final point-gradient norm scaled by diagonal curvature.
    pub gradient_inf_norm: f64,
    /// Final accepted step norm relative to the point magnitude.
    pub step_norm: f64,
    /// Reciprocal infinity-norm condition estimate of the final point Hessian.
    pub point_hessian_reciprocal_condition_number: f64,
}

#[cfg(feature = "unstable-internals")]
impl MultiViewTriangulationReport {
    /// Whether this candidate's status, finite values, point conditioning and non-increasing cost
    /// make it worth considering.
    ///
    /// The test is numerical only: cheirality, track identity, and map edits stay with the
    /// caller.
    #[cfg(feature = "unstable-internals")]
    pub fn is_usable_proposal(&self) -> bool {
        let status_usable = match self.status {
            RefinementStatus::Converged(_) => true,
            RefinementStatus::MaxIterations => {
                self.iteration_count > 0 && self.accepted_step_count > 0
            }
            RefinementStatus::Stalled | RefinementStatus::Degenerate => false,
        };
        let cost_tolerance =
            64.0 * f64::EPSILON * self.initial_cost.abs().max(self.final_cost.abs()).max(1.0);
        status_usable
            && self.observation_count >= 2
            && self.point.iter().all(|value| value.is_finite())
            && self.initial_cost.is_finite()
            && self.final_cost.is_finite()
            && self.gradient_inf_norm.is_finite()
            && self.step_norm.is_finite()
            && self.point_hessian_reciprocal_condition_number > 0.0
            && self.final_cost <= self.initial_cost + cost_tolerance
    }
}

#[cfg(feature = "unstable-internals")]
impl Default for MultiViewTriangulationReport {
    fn default() -> Self {
        Self {
            point: [0.0; 3],
            status: RefinementStatus::Degenerate,
            observation_count: 0,
            iteration_count: 0,
            accepted_step_count: 0,
            rejected_step_count: 0,
            initial_cost: f64::INFINITY,
            final_cost: f64::INFINITY,
            gradient_inf_norm: f64::INFINITY,
            step_norm: 0.0,
            point_hessian_reciprocal_condition_number: 0.0,
        }
    }
}

/// Residual evidence and retained-track lifecycle evidence from one pass.
#[must_use = "inspect both observation quality and track recommendations"]
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg(feature = "unstable-internals")]
pub struct MultiViewTrackLifecycleEvaluation {
    /// Quality of the complete, unfiltered observation set at the supplied
    /// state.
    pub evaluation: MultiViewBundleAdjustmentEvaluation,
    /// Classification after applying the standardized-residual gate.
    pub lifecycle: MultiViewTrackLifecycleSummary,
}

/// Rank and conditioning evidence for the final undamped, diagonally
/// equilibrated Schur system.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg(any(test, feature = "unstable-internals"))]
pub struct MultiViewBundleAdjustmentDiagnostics {
    /// Dimension of the reduced camera system.
    pub pose_dimension: usize,
    /// Whether the final undamped reduced camera Hessian rank was assessed.
    pub pose_rank_assessed: bool,
    /// Numerical rank of the final undamped reduced camera Hessian.
    ///
    /// This is zero when [`Self::pose_rank_assessed`] is false.
    pub pose_rank: usize,
    /// Null directions implied by the selected gauge, fixed blocks, and prior
    /// information at the final state.
    pub expected_gauge_nullity: usize,
    /// Smallest observable/largest eigenvalue ratio after diagonal
    /// equilibration and exclusion of expected gauge nulls.
    pub observable_camera_hessian_reciprocal_condition_number: f64,
    /// Whether final eliminated point-block ranks were assessed.
    pub point_rank_assessed: bool,
    /// Number of eliminated 3x3 point blocks that were numerically singular.
    ///
    /// This is zero when [`Self::point_rank_assessed`] is false.
    pub weak_point_count: usize,
    /// Worst reciprocal condition estimate among the point blocks.
    pub minimum_point_hessian_reciprocal_condition_number: f64,
}

#[cfg(feature = "unstable-internals")]
impl MultiViewBundleAdjustmentDiagnostics {
    /// Nullity beyond the direction implied by the selected gauge.
    ///
    /// This returns zero when camera rank was not assessed. Inspect
    /// [`Self::pose_rank_assessed`] when affirmative rank evidence is needed.
    pub const fn additional_camera_nullity(self) -> usize {
        if self.pose_rank_assessed {
            self.pose_dimension
                .saturating_sub(self.pose_rank + self.expected_gauge_nullity)
        } else {
            0
        }
    }

    /// Whether the camera Hessian contains only the expected gauge nullity.
    pub const fn camera_has_only_expected_nullity(self) -> bool {
        self.pose_rank_assessed
            && self.pose_rank
                == self
                    .pose_dimension
                    .saturating_sub(self.expected_gauge_nullity)
    }

    /// Whether no assessed camera or point degeneracy was detected.
    pub const fn is_well_constrained(self) -> bool {
        (!self.pose_rank_assessed || self.camera_has_only_expected_nullity())
            && (!self.point_rank_assessed || self.weak_point_count == 0)
    }
}

/// Invalid input or workspace for multi-view bundle adjustment.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MultiViewBundleAdjustmentError {
    /// Workspace camera dimensions overflowed `usize`.
    CameraCapacityOverflow,
    /// Too few cameras were supplied.
    InsufficientCameras {
        /// Minimum accepted camera count.
        required: usize,
        /// Supplied camera count.
        actual: usize,
    },
    /// Too few 3D points were supplied.
    InsufficientPoints {
        /// Minimum accepted point count.
        required: usize,
        /// Supplied point count.
        actual: usize,
    },
    /// A camera rotation is not a finite member of `SO(3)`.
    InvalidRotation {
        /// Invalid camera index.
        camera: usize,
    },
    /// A camera translation contains NaN or infinity.
    NonFiniteTranslation {
        /// Invalid camera index.
        camera: usize,
    },
    /// Camera zero is not the required identity world frame.
    AnchorCameraNotIdentity,
    /// A 3D point component contains NaN or infinity.
    NonFinitePoint {
        /// Invalid point index.
        point: usize,
        /// Invalid coordinate index.
        coordinate: usize,
    },
    /// CSR offsets are not monotone, bounded, or of the required length.
    InvalidTrackOffsets,
    /// A free point has fewer than two measurement rows.
    InsufficientTrackObservations {
        /// Track's point index.
        point: usize,
        /// Number of observations in the track.
        actual: usize,
    },
    /// An observation refers to a camera outside the pose slice, or to a view outside the view
    /// table, or its view's pose is outside the pose slice.
    InvalidObservationCamera {
        /// Invalid observation index.
        observation: usize,
        /// Out-of-range camera index: the view index when the view is missing, else the pose.
        camera: usize,
    },
    /// An observation component contains NaN or infinity.
    NonFiniteMeasurement {
        /// Invalid observation index.
        observation: usize,
    },
    /// An angular observation is zero length or otherwise invalid.
    InvalidBearing {
        /// Invalid observation index.
        observation: usize,
    },
    /// Fixed or per-view intrinsic count does not match the camera or view count, or a
    /// self-calibrating table of fixed lenses does not have one entry per intrinsic group.
    IntrinsicsCountMismatch {
        /// Required number of camera models, or of intrinsic groups for a fixed-lens table.
        expected: usize,
        /// Supplied number of camera models, or of fixed-lens entries.
        actual: usize,
    },
    /// The view sensor table does not have one transform per view.
    ViewSensorCountMismatch {
        /// Number of views.
        expected: usize,
        /// Number of sensor transforms.
        actual: usize,
    },
    /// A view's sensor transform has a non-finite translation or a rotation that
    /// [`InvalidRotation`](Self::InvalidRotation) would refuse for a camera pose.
    InvalidViewSensor {
        /// Index of the view.
        view: usize,
    },
    /// Grouped camera-to-intrinsic map does not match camera count.
    IntrinsicGroupMapCountMismatch {
        /// Required number of map entries.
        expected: usize,
        /// Supplied number of map entries.
        actual: usize,
    },
    /// Grouped self-calibration has zero or more groups than cameras.
    InvalidIntrinsicGroupCount {
        /// Number of camera poses.
        cameras: usize,
        /// Supplied number of intrinsic groups.
        groups: usize,
    },
    /// A camera refers to an intrinsic group outside the supplied slice.
    InvalidIntrinsicGroup {
        /// Camera containing the invalid map entry.
        camera: usize,
        /// Invalid group index.
        group: usize,
        /// Number of supplied groups.
        groups: usize,
    },
    /// An intrinsic group is not referenced by any camera.
    UnusedIntrinsicGroup {
        /// Unused group index.
        group: usize,
    },
    /// A pinhole or radial camera contains invalid intrinsic parameters.
    InvalidIntrinsics {
        /// Camera index, or intrinsic-group index for grouped calibration.
        camera: usize,
    },
    /// A self-calibrating group seen through a fixed lens is not a fixed intrinsic block: a fixed
    /// lens has no variable to refine.
    FixedLensNotHeld {
        /// Intrinsic-group index, or camera index for per-view calibration.
        group: usize,
    },
    /// The selected gauge camera is the anchor or outside the pose slice.
    InvalidGaugeCamera {
        /// Invalid gauge camera index.
        camera: usize,
    },
    /// The selected fixed baseline is zero length or non-finite.
    InvalidGaugeBaseline {
        /// Invalid gauge camera index.
        camera: usize,
    },
    /// A fixed-block mask is neither empty nor the required length.
    FixedBlockCountMismatch {
        /// Kind of fixed block.
        block: BundleAdjustmentBlock,
        /// Required number of entries.
        expected: usize,
        /// Supplied number of entries.
        actual: usize,
    },
    /// A radial intrinsic block frees a number of parameters outside `1..=3`.
    InvalidIntrinsicDimension {
        /// Invalid intrinsic block index.
        block: usize,
        /// Requested number of free `(log focal, k1, k2)` parameters.
        dimension: usize,
    },
    /// A gauge constraint targets an already fixed camera pose.
    GaugeCameraIsFixed {
        /// Redundantly constrained camera.
        camera: usize,
    },
    /// A prior refers to a missing or exactly fixed block.
    InvalidPriorTarget {
        /// Kind of prior block.
        block: BundleAdjustmentBlock,
        /// Invalid block index.
        index: usize,
    },
    /// A prior mean or square-root information matrix is invalid.
    InvalidPrior {
        /// Kind of prior block.
        block: BundleAdjustmentBlock,
        /// Invalid block index.
        index: usize,
    },
    /// Prior blocks are duplicated or not strictly increasing by index.
    PriorOrder {
        /// Kind of prior block.
        block: BundleAdjustmentBlock,
        /// Previous block index.
        previous: usize,
        /// Current block index, which must be greater than `previous`.
        current: usize,
    },
    /// A 3D point lies outside a camera's projection domain.
    PointNotProjectable {
        /// Point index.
        point: usize,
        /// Camera index.
        camera: usize,
    },
    /// An observation-residual slice does not match the observation count.
    #[cfg(feature = "unstable-internals")]
    ObservationResidualCountMismatch {
        /// Required output entries.
        expected: usize,
        /// Supplied output entries.
        actual: usize,
    },
    /// A track-diagnostic slice does not match the point count.
    #[cfg(feature = "unstable-internals")]
    TrackDiagnosticCountMismatch {
        /// Required output entries.
        expected: usize,
        /// Supplied output entries.
        actual: usize,
    },
    /// A triangulation-report slice does not match the point count.
    #[cfg(feature = "unstable-internals")]
    TriangulationReportCountMismatch {
        /// Required output entries.
        expected: usize,
        /// Supplied output entries.
        actual: usize,
    },
    /// Observation-inlier output length does not match the observation count.
    #[cfg(feature = "unstable-internals")]
    ObservationInlierMaskCountMismatch {
        /// Required output entries.
        expected: usize,
        /// Supplied output entries.
        actual: usize,
    },
    /// Track-classification output length does not match the point count.
    #[cfg(feature = "unstable-internals")]
    TrackClassificationCountMismatch {
        /// Required output entries.
        expected: usize,
        /// Supplied output entries.
        actual: usize,
    },
    /// Track-selection input length does not match the point count.
    #[cfg(feature = "unstable-internals")]
    TrackSelectionCountMismatch {
        /// Required selection entries.
        expected: usize,
        /// Supplied selection entries.
        actual: usize,
    },
    /// The workspace cannot hold all camera poses.
    WorkspaceCameraCapacity {
        /// Required camera capacity.
        required: usize,
        /// Allocated camera capacity.
        capacity: usize,
    },
    /// The workspace cannot hold all 3D points.
    WorkspacePointCapacity {
        /// Required point capacity.
        required: usize,
        /// Allocated point capacity.
        capacity: usize,
    },
    /// Shared refinement options or noise configuration are invalid.
    Configuration(RefinementError),
}

impl fmt::Display for MultiViewBundleAdjustmentError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::CameraCapacityOverflow => formatter.write_str("camera capacity is too large"),
            Self::InsufficientCameras { required, actual } => write!(
                formatter,
                "multi-view bundle adjustment requires at least {required} cameras, received {actual}"
            ),
            Self::InsufficientPoints { required, actual } => write!(
                formatter,
                "multi-view bundle adjustment requires at least {required} points, received {actual}"
            ),
            Self::InvalidRotation { camera } => {
                write!(formatter, "camera {camera} rotation is not in SO(3)")
            }
            Self::NonFiniteTranslation { camera } => {
                write!(formatter, "camera {camera} translation is not finite")
            }
            Self::AnchorCameraNotIdentity => formatter.write_str(
                "camera 0 is the fixed world frame and must have identity rotation and zero translation",
            ),
            Self::NonFinitePoint { point, coordinate } => write!(
                formatter,
                "3D point {point}, coordinate {coordinate} is not finite"
            ),
            Self::InvalidTrackOffsets => formatter.write_str(
                "point offsets must start at zero, be monotone, and end at the observation count",
            ),
            Self::InsufficientTrackObservations { point, actual } => write!(
                formatter,
                "point {point} requires at least two observations, received {actual}"
            ),
            Self::InvalidObservationCamera {
                observation,
                camera,
            } => write!(
                formatter,
                "observation {observation} refers to nonexistent camera {camera}"
            ),
            Self::NonFiniteMeasurement { observation } => {
                write!(formatter, "observation {observation} is not finite")
            }
            Self::InvalidBearing { observation } => write!(
                formatter,
                "observation {observation} bearing must be finite and nonzero"
            ),
            Self::IntrinsicsCountMismatch { expected, actual } => write!(
                formatter,
                "expected {expected} camera intrinsics, received {actual}"
            ),
            Self::ViewSensorCountMismatch { expected, actual } => write!(
                formatter,
                "expected {expected} view sensor transforms, received {actual}"
            ),
            Self::InvalidViewSensor { view } => {
                write!(formatter, "view {view} has an invalid sensor transform")
            }
            Self::IntrinsicGroupMapCountMismatch { expected, actual } => write!(
                formatter,
                "expected {expected} camera-to-intrinsic-group entries, received {actual}"
            ),
            Self::InvalidIntrinsicGroupCount { cameras, groups } => write!(
                formatter,
                "{cameras} cameras require between one and {cameras} intrinsic groups, received {groups}"
            ),
            Self::InvalidIntrinsicGroup {
                camera,
                group,
                groups,
            } => write!(
                formatter,
                "camera {camera} refers to intrinsic group {group}, but only {groups} groups exist"
            ),
            Self::UnusedIntrinsicGroup { group } => {
                write!(formatter, "intrinsic group {group} is not assigned to any camera")
            }
            Self::InvalidIntrinsics { camera } => write!(
                formatter,
                "camera {camera} intrinsics must be finite with positive focal lengths"
            ),
            Self::FixedLensNotHeld { group } => write!(
                formatter,
                "intrinsic group {group} is seen through a fixed lens and must be a fixed intrinsic block"
            ),
            Self::InvalidGaugeCamera { camera } => write!(
                formatter,
                "fixed-baseline camera {camera} must be a non-anchor camera in the pose slice"
            ),
            Self::InvalidGaugeBaseline { camera } => write!(
                formatter,
                "fixed-baseline camera {camera} must have a finite nonzero translation"
            ),
            Self::FixedBlockCountMismatch {
                block,
                expected,
                actual,
            } => write!(
                formatter,
                "expected either zero or {expected} {block} fixed-block flags, received {actual}"
            ),
            Self::InvalidIntrinsicDimension { block, dimension } => write!(
                formatter,
                "radial intrinsic block {block} frees {dimension} parameters; expected 1, 2, or 3"
            ),
            Self::GaugeCameraIsFixed { camera } => write!(
                formatter,
                "scale-gauge camera {camera} cannot also be an exactly fixed pose"
            ),
            Self::InvalidPriorTarget { block, index } => write!(
                formatter,
                "{block} prior target {index} is outside the problem or exactly fixed"
            ),
            Self::InvalidPrior { block, index } => {
                write!(formatter, "{block} prior {index} contains an invalid mean or square-root information matrix")
            }
            Self::PriorOrder {
                block,
                previous,
                current,
            } => write!(
                formatter,
                "{block} priors must be strictly ordered; index {current} follows {previous}"
            ),
            Self::PointNotProjectable { point, camera } => write!(
                formatter,
                "point {point} is outside the projection domain of camera {camera}"
            ),
            #[cfg(feature = "unstable-internals")]
            Self::ObservationResidualCountMismatch { expected, actual } => write!(
                formatter,
                "expected {expected} observation-residual outputs, received {actual}"
            ),
            #[cfg(feature = "unstable-internals")]
            Self::TrackDiagnosticCountMismatch { expected, actual } => write!(
                formatter,
                "expected {expected} track-diagnostic outputs, received {actual}"
            ),
            #[cfg(feature = "unstable-internals")]
            Self::TriangulationReportCountMismatch { expected, actual } => write!(
                formatter,
                "expected {expected} triangulation-report outputs, received {actual}"
            ),
            #[cfg(feature = "unstable-internals")]
            Self::ObservationInlierMaskCountMismatch { expected, actual } => write!(
                formatter,
                "expected {expected} observation-inlier outputs, received {actual}"
            ),
            #[cfg(feature = "unstable-internals")]
            Self::TrackClassificationCountMismatch { expected, actual } => write!(
                formatter,
                "expected {expected} track-classification outputs, received {actual}"
            ),
            #[cfg(feature = "unstable-internals")]
            Self::TrackSelectionCountMismatch { expected, actual } => write!(
                formatter,
                "expected {expected} track-selection entries, received {actual}"
            ),
            Self::WorkspaceCameraCapacity { required, capacity } => write!(
                formatter,
                "workspace camera capacity is {capacity}; solve requires {required}"
            ),
            Self::WorkspacePointCapacity { required, capacity } => write!(
                formatter,
                "workspace point capacity is {capacity}; solve requires {required}"
            ),
            Self::Configuration(error) => error.fmt(formatter),
        }
    }
}

impl Error for MultiViewBundleAdjustmentError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Configuration(error) => Some(error),
            _ => None,
        }
    }
}

impl From<RefinementError> for MultiViewBundleAdjustmentError {
    fn from(error: RefinementError) -> Self {
        Self::Configuration(error)
    }
}

/// Reusable storage for the dense reduced camera system of the covariance.
///
/// [`try_new`](Self::try_new) allocates once.
#[cfg(any(test, feature = "unstable-internals"))]
pub struct DenseBundleAdjustmentWorkspace {
    pub(super) camera_capacity: usize,
    pub(super) point_capacity: usize,
    pub(super) camera_offsets: Vec<usize>,
    pub(super) camera_dimensions: Vec<usize>,
    pub(super) camera_pose_dimensions: Vec<usize>,
    pub(super) intrinsic_offsets: Vec<usize>,
    pub(super) intrinsic_dimensions: Vec<usize>,
    pub(super) hessian: Vec<f64>,
    pub(super) factor: Vec<f64>,
    pub(super) gradient: Vec<f64>,
    pub(super) full_gradient: Vec<f64>,
    pub(super) step: Vec<f64>,
    pub(super) diagonal: Vec<f64>,
    pub(super) cross: Vec<f64>,
    pub(super) active_parameters: Vec<usize>,
    pub(super) parameter_marks: Vec<bool>,
}

#[cfg(any(test, feature = "unstable-internals"))]
impl DenseBundleAdjustmentWorkspace {
    /// Allocate scratch for calibrated BA up to the supplied capacities.
    #[cfg(any(test, feature = "unstable-internals"))]
    pub fn try_new(
        camera_capacity: usize,
        point_capacity: usize,
    ) -> Result<Self, MultiViewBundleAdjustmentError> {
        let camera_dimension = camera_capacity
            .saturating_sub(1)
            .checked_mul(6)
            .ok_or(MultiViewBundleAdjustmentError::CameraCapacityOverflow)?;
        Self::try_new_with_dimension(camera_capacity, point_capacity, camera_dimension)
    }

    #[cfg(any(test, feature = "unstable-internals"))]
    pub(super) fn try_new_with_dimension(
        camera_capacity: usize,
        point_capacity: usize,
        camera_dimension: usize,
    ) -> Result<Self, MultiViewBundleAdjustmentError> {
        let matrix_size = camera_dimension
            .checked_mul(camera_dimension)
            .ok_or(MultiViewBundleAdjustmentError::CameraCapacityOverflow)?;
        Ok(Self {
            camera_capacity,
            point_capacity,
            camera_offsets: vec![0; camera_capacity],
            camera_dimensions: vec![0; camera_capacity],
            camera_pose_dimensions: vec![0; camera_capacity],
            intrinsic_offsets: vec![0; camera_capacity],
            intrinsic_dimensions: vec![0; camera_capacity],
            hessian: vec![0.0; matrix_size],
            factor: vec![0.0; matrix_size],
            gradient: vec![0.0; camera_dimension],
            full_gradient: vec![0.0; camera_dimension],
            step: vec![0.0; camera_dimension],
            diagonal: vec![0.0; camera_dimension],
            cross: vec![0.0; camera_dimension * 3],
            active_parameters: vec![0; camera_dimension],
            parameter_marks: vec![false; camera_dimension],
        })
    }

    /// Maximum number of cameras accepted by this workspace.
    #[cfg(feature = "unstable-internals")]
    pub const fn camera_capacity(&self) -> usize {
        self.camera_capacity
    }

    /// Maximum number of points accepted by this workspace.
    #[cfg(feature = "unstable-internals")]
    pub const fn point_capacity(&self) -> usize {
        self.point_capacity
    }
}
