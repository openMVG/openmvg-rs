// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Marginal covariances from the exact sparse Schur information: the intrinsic-group marginals
//! that native certification reads and, behind `unstable-internals`, selected camera and point
//! marginals.

#![deny(missing_docs)]

use std::error::Error;
use std::fmt;

use crate::numerics::manifold::Mat3;
#[cfg(any(test, feature = "unstable-internals"))]
use crate::numerics::refine::UncertaintyModel;

use super::super::MultiViewBundleAdjustmentError;
use super::SparseBundleAdjustmentError;
#[cfg(any(test, feature = "unstable-internals"))]
use super::SparseCameraRankAssessment;
use super::assembly::assemble_sparse;
use super::direct::factor_camera_system;
#[cfg(any(test, feature = "unstable-internals"))]
use super::direct::{certify_camera_rank, solve_factored_right_hand_side};
#[cfg(any(test, feature = "unstable-internals"))]
use super::workspace::rank_certificate_len;
use super::workspace::{SparseWorkspace, SparseWorkspaceCore};
#[cfg(any(test, feature = "unstable-internals"))]
use super::{
    super::{CameraPoseVariables, MultiViewMeasurements, model::ObservationModel},
    assembly::assemble_sparse_with_prior_scale,
};
use crate::kernel::RelativePose;
use crate::kernel::multi_view::self_calibration::{
    RadialCamera, SelfCalibratingMeasurements, radial_model,
};
use crate::kernel::multi_view::{
    BundleAdjustmentPriors, FixedVariableBlocks, ScaleGauge,
    schur::{self, GaugeState},
    validation,
};
#[cfg(any(test, feature = "unstable-internals"))]
use crate::kernel::point_block::PointBlockFactor;
#[cfg(any(test, feature = "unstable-internals"))]
use crate::numerics::refine::covariance::uncertainty_model_for_loss;
use crate::numerics::refine::{Loss, NoiseModel};

/// Selected full six-coordinate camera-pose marginal.
///
/// Coordinates are three left-multiplicative rotation radians followed by
/// three translations, in the world units of the solved poses.
#[must_use = "camera marginal covariance should be inspected"]
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg(any(test, feature = "unstable-internals"))]
pub struct SparseCameraMarginalCovariance {
    /// Camera index in the caller's pose slice.
    pub camera: usize,
    /// Row-major 6x6 marginal covariance.
    pub matrix: [[f64; 6]; 6],
}

/// Selected three-coordinate Euclidean-point marginal.
///
/// Point coordinates are in the world units of the solved points.
#[must_use = "point marginal covariance should be inspected"]
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg(any(test, feature = "unstable-internals"))]
pub struct SparsePointMarginalCovariance {
    /// Point index in the caller's point slice.
    pub point: usize,
    /// Row-major 3x3 marginal covariance.
    pub matrix: Mat3,
}

/// Radial-intrinsic marginal of one free group of a self-calibrating sparse BA.
///
/// Coordinates are the group's free leading `(log focal, k1, k2)` parameters,
/// so focal uncertainty is relative. Only the leading `dimension` rows and
/// columns of `matrix` are populated; the rest are zero.
#[must_use = "intrinsic marginal covariance should be inspected"]
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct SparseIntrinsicMarginalCovariance {
    /// Intrinsic group index.
    pub group: usize,
    /// Number of free leading `(log focal, k1, k2)` parameters.
    pub dimension: usize,
    /// Row-major 3x3 marginal covariance, zero-padded beyond `dimension`.
    pub matrix: Mat3,
}

/// Opt-in selected marginals from exact final sparse BA information.
#[must_use = "marginal covariance and its statistical model should be inspected"]
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
#[cfg(any(test, feature = "unstable-internals"))]
pub struct SparseBundleAdjustmentMarginalCovariances {
    /// Camera marginals in caller selection order.
    pub cameras: Vec<SparseCameraMarginalCovariance>,
    /// Point marginals in caller selection order.
    pub points: Vec<SparsePointMarginalCovariance>,
    /// Statistical construction represented by the returned matrices.
    pub uncertainty_model: UncertaintyModel,
    /// Always `true`: the information includes the supplied observation noise.
    pub observation_noise_whitened: bool,
}

/// Failure to compute selected sparse BA marginal covariance.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SparseBundleAdjustmentCovarianceError {
    /// The supplied state, measurements, factors, loss, or noise are invalid.
    Problem(MultiViewBundleAdjustmentError),
    /// Measurements, gauge, or fixed blocks differ from workspace topology.
    TopologyMismatch,
    /// Ordinary covariance is undefined for a free scale gauge.
    FreeScaleGauge,
    /// A selected camera's pose mask frees only part of its pose, which has no six-coordinate
    /// marginal.
    #[cfg(any(test, feature = "unstable-internals"))]
    UnsupportedPoseMasks,
    /// A translation-only workspace has no six-coordinate camera marginal.
    #[cfg(any(test, feature = "unstable-internals"))]
    TranslationOnlyUnsupported,
    /// A camera selection is outside the pose slice.
    #[cfg(any(test, feature = "unstable-internals"))]
    SelectedCameraOutOfBounds {
        /// Position in the camera-selection slice.
        selection: usize,
        /// Invalid camera index.
        camera: usize,
        /// Available camera count.
        camera_count: usize,
    },
    /// A camera appears more than once in the selection.
    #[cfg(any(test, feature = "unstable-internals"))]
    DuplicateSelectedCamera {
        /// Repeated camera index.
        camera: usize,
    },
    /// A selected camera is exactly fixed and has no covariance coordinates.
    #[cfg(any(test, feature = "unstable-internals"))]
    SelectedCameraFixed {
        /// Fixed camera index.
        camera: usize,
    },
    /// A selected camera is the five-coordinate scale-gauge block.
    #[cfg(any(test, feature = "unstable-internals"))]
    SelectedCameraGaugeConstrained {
        /// Gauge-constrained camera index.
        camera: usize,
    },
    /// A point selection is outside the point slice.
    #[cfg(any(test, feature = "unstable-internals"))]
    SelectedPointOutOfBounds {
        /// Position in the point-selection slice.
        selection: usize,
        /// Invalid point index.
        point: usize,
        /// Available point count.
        point_count: usize,
    },
    /// A point appears more than once in the selection.
    #[cfg(any(test, feature = "unstable-internals"))]
    DuplicateSelectedPoint {
        /// Repeated point index.
        point: usize,
    },
    /// A selected point is exactly fixed and has no estimated covariance.
    #[cfg(any(test, feature = "unstable-internals"))]
    SelectedPointFixed {
        /// Fixed point index.
        point: usize,
    },
    /// Exact sparse pattern, factor, or numerical storage could not be prepared.
    SparseStorage(SparseBundleAdjustmentError),
    /// Final information contains NaN or infinity.
    NonFiniteInformation,
    /// Final information is rank deficient or indefinite.
    RankDeficientOrIndefinite,
    /// A selected point's three-coordinate information is singular.
    #[cfg(any(test, feature = "unstable-internals"))]
    PointRankDeficient {
        /// Singular selected point.
        point: usize,
    },
    /// A selected covariance solve produced NaN or infinity.
    NonFiniteResult,
    /// Returned selection storage could not be allocated.
    #[cfg(any(test, feature = "unstable-internals"))]
    OutputAllocation,
}

impl fmt::Display for SparseBundleAdjustmentCovarianceError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::Problem(error) => error.fmt(formatter),
            Self::TopologyMismatch => formatter.write_str(
                "measurements, gauge, or fixed blocks do not match the sparse covariance workspace",
            ),
            Self::FreeScaleGauge => formatter.write_str(
                "ordinary covariance is undefined with a free scale gauge; fix scale first",
            ),
            #[cfg(any(test, feature = "unstable-internals"))]
            Self::UnsupportedPoseMasks => formatter.write_str(
                "a selected camera's pose mask frees only part of its pose; only full 6-DOF camera marginals are supported",
            ),
            #[cfg(any(test, feature = "unstable-internals"))]
            Self::TranslationOnlyUnsupported => formatter.write_str(
                "translation-only sparse BA covariance is not supported; use a full-pose workspace",
            ),
            #[cfg(any(test, feature = "unstable-internals"))]
            Self::SelectedCameraOutOfBounds {
                selection,
                camera,
                camera_count,
            } => write!(
                formatter,
                "camera covariance selection {selection} refers to camera {camera}, but only {camera_count} cameras exist"
            ),
            #[cfg(any(test, feature = "unstable-internals"))]
            Self::DuplicateSelectedCamera { camera } => {
                write!(
                    formatter,
                    "camera covariance selects camera {camera} more than once"
                )
            }
            #[cfg(any(test, feature = "unstable-internals"))]
            Self::SelectedCameraFixed { camera } => {
                write!(
                    formatter,
                    "camera {camera} is exactly fixed and has no covariance block"
                )
            }
            #[cfg(any(test, feature = "unstable-internals"))]
            Self::SelectedCameraGaugeConstrained { camera } => write!(
                formatter,
                "camera {camera} carries the five-coordinate scale gauge; only full 6-DOF camera marginals are supported"
            ),
            #[cfg(any(test, feature = "unstable-internals"))]
            Self::SelectedPointOutOfBounds {
                selection,
                point,
                point_count,
            } => write!(
                formatter,
                "point covariance selection {selection} refers to point {point}, but only {point_count} points exist"
            ),
            #[cfg(any(test, feature = "unstable-internals"))]
            Self::DuplicateSelectedPoint { point } => {
                write!(
                    formatter,
                    "point covariance selects point {point} more than once"
                )
            }
            #[cfg(any(test, feature = "unstable-internals"))]
            Self::SelectedPointFixed { point } => {
                write!(
                    formatter,
                    "point {point} is exactly fixed and has no estimated covariance"
                )
            }
            Self::SparseStorage(error) => error.fmt(formatter),
            Self::NonFiniteInformation => {
                formatter.write_str("sparse BA covariance information is non-finite")
            }
            Self::RankDeficientOrIndefinite => formatter
                .write_str("sparse BA covariance requires full-rank fixed-gauge information"),
            #[cfg(any(test, feature = "unstable-internals"))]
            Self::PointRankDeficient { point } => {
                write!(formatter, "point {point} has singular marginal information")
            }
            Self::NonFiniteResult => {
                formatter.write_str("sparse BA covariance contains a non-finite value")
            }
            #[cfg(any(test, feature = "unstable-internals"))]
            Self::OutputAllocation => {
                formatter.write_str("sparse BA covariance output allocation failed")
            }
        }
    }
}

impl Error for SparseBundleAdjustmentCovarianceError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Problem(error) => Some(error),
            Self::SparseStorage(error) => Some(error),
            _ => None,
        }
    }
}

impl From<MultiViewBundleAdjustmentError> for SparseBundleAdjustmentCovarianceError {
    fn from(error: MultiViewBundleAdjustmentError) -> Self {
        Self::Problem(error)
    }
}

/// Compute selected calibrated sparse-BA marginal covariances.
///
/// The final undamped IRLS information is rebuilt at `poses` and `points`, certified full rank
/// by the camera-rank certificate of the solve, factored in the workspace's exact sparse LLT
/// storage, and solved only for the requested six-coordinate camera and three-coordinate point
/// blocks; no full inverse is formed. Results keep the selection order. Under a robust loss the
/// matrices are the uncertainty at the fixed final weights, normalized to one at zero residual
/// so that the information keeps its ordinary units. The query may allocate its returned
/// vectors and the lazy direct storage, and leaves the solve unchanged.
///
/// The pose chart is the solve's: under the uniform charts the scale gauge must be fixed, and
/// explicit per-camera masks are accepted with a free gauge when what they hold fixes the scale.
///
/// # Errors
///
/// - [`SparseBundleAdjustmentCovarianceError::FreeScaleGauge`] for a free gauge under the
///   uniform charts; this entry point takes no fixes or priors that could fix the scale.
/// - [`SparseBundleAdjustmentCovarianceError::RankDeficientOrIndefinite`] for information with
///   a null direction, rather than huge variances along it; masks that hold a single pose leave
///   the scale free and fail here.
/// - The selection errors for a duplicate or out-of-range selection, a fixed camera or point
///   (camera 0 under the uniform charts), the camera that carries the scale gauge, which has
///   only five coordinates, and a camera whose mask frees only part of its pose
///   ([`SparseBundleAdjustmentCovarianceError::UnsupportedPoseMasks`]).
#[allow(clippy::too_many_arguments)]
#[cfg(any(test, feature = "unstable-internals"))]
pub fn selected_marginal_covariances_ba_multi_view_sparse(
    poses: &[RelativePose],
    points: &[[f64; 3]],
    measurements: MultiViewMeasurements<'_>,
    gauge: ScaleGauge,
    selected_cameras: &[usize],
    selected_points: &[usize],
    workspace: &mut SparseWorkspace,
    loss: Loss,
    noise: NoiseModel<'_>,
) -> Result<SparseBundleAdjustmentMarginalCovariances, SparseBundleAdjustmentCovarianceError> {
    if gauge == ScaleGauge::Free && !workspace.core.signature.explicit_pose_masks() {
        return Err(SparseBundleAdjustmentCovarianceError::FreeScaleGauge);
    }
    selected_marginal_covariances_ba_multi_view_sparse_with_factors(
        poses,
        points,
        &[],
        measurements,
        gauge,
        FixedVariableBlocks::NONE,
        BundleAdjustmentPriors::NONE,
        selected_cameras,
        selected_points,
        workspace,
        loss,
        noise,
    )
}

/// Compute selected calibrated sparse-BA marginals with exact fixes and priors.
///
/// Priors contribute ordinary information. Exactly fixed blocks cannot be
/// selected. A free scale gauge is accepted when the supplied exact fixes,
/// priors or pose masks make the final information full rank, as the
/// camera-rank certificate judges it. The workspace must have been
/// built with the same fixed masks. Under explicit per-camera masks, every
/// pose prior must target a camera whose mask frees its whole pose, as in the
/// solve, and a selected camera must be such a camera.
#[allow(clippy::too_many_arguments)]
#[cfg(any(test, feature = "unstable-internals"))]
pub fn selected_marginal_covariances_ba_multi_view_sparse_with_factors(
    poses: &[RelativePose],
    points: &[[f64; 3]],
    sensors: &[RelativePose],
    measurements: MultiViewMeasurements<'_>,
    gauge: ScaleGauge,
    fixed: FixedVariableBlocks<'_>,
    priors: BundleAdjustmentPriors<'_>,
    selected_cameras: &[usize],
    selected_points: &[usize],
    workspace: &mut SparseWorkspace,
    loss: Loss,
    noise: NoiseModel<'_>,
) -> Result<SparseBundleAdjustmentMarginalCovariances, SparseBundleAdjustmentCovarianceError> {
    loss.try_validate()
        .map_err(MultiViewBundleAdjustmentError::Configuration)?;
    if matches!(
        workspace.core.signature.pose_variables(),
        CameraPoseVariables::TranslationOnly
    ) {
        return Err(SparseBundleAdjustmentCovarianceError::TranslationOnlyUnsupported);
    }
    if !workspace.matches_calibrated(poses.len(), measurements, gauge, fixed)
        || points.len() != workspace.point_count()
    {
        return Err(SparseBundleAdjustmentCovarianceError::TopologyMismatch);
    }
    let model = ObservationModel::from(measurements);
    let view_cameras = view_cameras_at(model, poses, sensors)?;
    let sensor_state = SensorState {
        sensors,
        view_cameras: &view_cameras,
    };
    let model = model.with_sensors(&sensor_state);
    noise
        .try_validate(model.observation_count())
        .map_err(MultiViewBundleAdjustmentError::Configuration)?;
    let explicit_pose_masks = workspace.core.signature.explicit_pose_masks();
    validation::problem_with_capacity_and_fixed(
        poses,
        points,
        model,
        gauge,
        workspace.camera_count(),
        workspace.point_count(),
        fixed.points,
        !explicit_pose_masks,
    )?;
    validation::factors(poses, points, model, gauge, fixed, priors)?;
    if explicit_pose_masks
        && let Some(prior) = priors.poses.iter().find(|prior| {
            workspace.core.signature.pose_masks()[prior.camera] != crate::PoseVariables::FREE
        })
    {
        return Err(MultiViewBundleAdjustmentError::InvalidPriorTarget {
            block: crate::kernel::multi_view::BundleAdjustmentBlock::WorldToCameraPose,
            index: prior.camera,
        }
        .into());
    }
    validation::projection_domain(model, poses, points)?;
    validate_selection(
        selected_cameras,
        selected_points,
        poses.len(),
        points.len(),
        workspace,
    )?;

    let mut camera_marginals = Vec::new();
    camera_marginals
        .try_reserve_exact(selected_cameras.len())
        .map_err(|_| SparseBundleAdjustmentCovarianceError::OutputAllocation)?;
    let mut point_marginals = Vec::new();
    point_marginals
        .try_reserve_exact(selected_points.len())
        .map_err(|_| SparseBundleAdjustmentCovarianceError::OutputAllocation)?;

    let gauge_state = GaugeState::new(gauge, poses);
    let zero_weight = loss.sqrt_weight(0.0);
    if !(zero_weight.is_finite() && zero_weight > 0.0) {
        return Err(SparseBundleAdjustmentCovarianceError::NonFiniteInformation);
    }
    workspace
        .ensure_direct_storage()
        .map_err(SparseBundleAdjustmentCovarianceError::SparseStorage)?;
    // A single-use workspace defers its factor storage; the covariance factors at once.
    workspace
        .core
        .ensure_factor_storage()
        .map_err(SparseBundleAdjustmentCovarianceError::SparseStorage)?;
    let assembly = assemble_sparse_with_prior_scale(
        model,
        poses,
        points,
        gauge_state,
        loss,
        noise,
        0.0,
        false,
        fixed,
        priors,
        zero_weight,
        &[],
        workspace,
    );
    if !information_is_finite(&workspace.core) {
        return Err(SparseBundleAdjustmentCovarianceError::NonFiniteInformation);
    }
    if !assembly.valid {
        return Err(SparseBundleAdjustmentCovarianceError::RankDeficientOrIndefinite);
    }
    let dimension = workspace.core.dimension();
    if dimension > 0 {
        // A bare LLT can factor an exact null direction, its last pivot being rounding, and
        // return huge variances along it; the certificate the solve runs refuses that.
        if certify_full_rank(&mut workspace.core, poses)? != SparseCameraRankAssessment::FullRank
            || !factor_camera_system(&mut workspace.core)
        {
            return Err(SparseBundleAdjustmentCovarianceError::RankDeficientOrIndefinite);
        }
    }

    let weight_normalization = zero_weight * zero_weight;
    for &camera in selected_cameras {
        let offset = workspace.core.layout.camera_offsets()[camera];
        let matrix = block_marginal(offset, 6, weight_normalization, &workspace.core)?;
        camera_marginals.push(SparseCameraMarginalCovariance { camera, matrix });
    }
    for &point in selected_points {
        let matrix = point_marginal(
            point,
            model,
            poses,
            points,
            gauge_state,
            loss,
            noise,
            priors,
            zero_weight,
            weight_normalization,
            &mut workspace.core,
        )?;
        point_marginals.push(SparsePointMarginalCovariance { point, matrix });
    }

    Ok(SparseBundleAdjustmentMarginalCovariances {
        cameras: camera_marginals,
        points: point_marginals,
        uncertainty_model: uncertainty_model_for_loss(loss),
        observation_noise_whitened: true,
    })
}

/// Run the camera-rank certificate on the assembled information, against an expected nullity of
/// zero.
///
/// It runs in the workspace's certificate scratch, or in a temporary one when the workspace was
/// built without exact rank diagnostics, and leaves the cameras the last solve's certificate
/// reported in place.
#[cfg(any(test, feature = "unstable-internals"))]
fn certify_full_rank(
    core: &mut SparseWorkspaceCore,
    poses: &[RelativePose],
) -> Result<SparseCameraRankAssessment, SparseBundleAdjustmentCovarianceError> {
    let scratch_len = rank_certificate_len(core.dimension());
    let borrowed = core.rank_certificate.len() != scratch_len;
    let mut workspace_scratch = Vec::new();
    if borrowed {
        workspace_scratch
            .try_reserve_exact(scratch_len)
            .map_err(|_| SparseBundleAdjustmentCovarianceError::OutputAllocation)?;
        workspace_scratch.resize(scratch_len, 0.0);
        std::mem::swap(&mut core.rank_certificate, &mut workspace_scratch);
    }
    let reported = std::mem::take(&mut core.rank_deficient_cameras);
    let reported_sensors = std::mem::take(&mut core.rank_deficient_sensors);
    let assessment = certify_camera_rank(core, poses, 0);
    core.rank_deficient_cameras = reported;
    core.rank_deficient_sensors = reported_sensors;
    if borrowed {
        std::mem::swap(&mut core.rank_certificate, &mut workspace_scratch);
    }
    Ok(assessment)
}

#[cfg(any(test, feature = "unstable-internals"))]
fn validate_selection(
    selected_cameras: &[usize],
    selected_points: &[usize],
    camera_count: usize,
    point_count: usize,
    workspace: &SparseWorkspace,
) -> Result<(), SparseBundleAdjustmentCovarianceError> {
    for (selection, &camera) in selected_cameras.iter().enumerate() {
        if camera >= camera_count {
            return Err(
                SparseBundleAdjustmentCovarianceError::SelectedCameraOutOfBounds {
                    selection,
                    camera,
                    camera_count,
                },
            );
        }
        if selected_cameras[..selection].contains(&camera) {
            return Err(SparseBundleAdjustmentCovarianceError::DuplicateSelectedCamera { camera });
        }
        match workspace.core.layout.camera_dimensions()[camera] {
            0 => return Err(SparseBundleAdjustmentCovarianceError::SelectedCameraFixed { camera }),
            5 => {
                return Err(
                    SparseBundleAdjustmentCovarianceError::SelectedCameraGaugeConstrained {
                        camera,
                    },
                );
            }
            6 => {}
            _ => return Err(SparseBundleAdjustmentCovarianceError::UnsupportedPoseMasks),
        }
    }
    for (selection, &point) in selected_points.iter().enumerate() {
        if point >= point_count {
            return Err(
                SparseBundleAdjustmentCovarianceError::SelectedPointOutOfBounds {
                    selection,
                    point,
                    point_count,
                },
            );
        }
        if selected_points[..selection].contains(&point) {
            return Err(SparseBundleAdjustmentCovarianceError::DuplicateSelectedPoint { point });
        }
        if workspace
            .core
            .signature
            .fixed_points()
            .get(point)
            .copied()
            .unwrap_or(false)
        {
            return Err(SparseBundleAdjustmentCovarianceError::SelectedPointFixed { point });
        }
    }
    Ok(())
}

/// Relative Marquardt damping of the information the certification factors.
///
/// Without it, a direction the observations leave unconstrained is a zero pivot: the factorization
/// fails, or returns rounding noise, and every group that requires certification is held. On
/// parameter `k` the damping acts as a prior of variance `1 / (CERTIFICATION_DAMPING · d_k)`, with
/// `d_k` its curvature, so an unconstrained direction gets a large but finite variance. Too small
/// a value fails safe, holding every group; too large a value lets the damping rather than the
/// observations bound a large group, which [`MAX_DAMPING_SHARE`] checks.
const CERTIFICATION_DAMPING: f64 = 1e-12;

/// Largest share of a certified parameter's precision that may come from
/// [`CERTIFICATION_DAMPING`] rather than from the observations: `λ · d_k · Var_k`. Above it the
/// group's marginal is reported as NaN, which holds it, whatever the size of its data.
const MAX_DAMPING_SHARE: f64 = 1e-2;

/// Marginal covariance of every free radial intrinsic group at the given state.
///
/// It uses the information of the problem that
/// [`refine_ba_multi_view_self_calibrating_grouped_sparse_with_factors`](super::refine_ba_multi_view_self_calibrating_grouped_sparse_with_factors)
/// solves without priors, usually at its solution, under [`CERTIFICATION_DAMPING`]; a group
/// that the damping rather than the observations bounds is NaN. Under a robust loss the result
/// is the uncertainty at the fixed final weights, normalized to one at zero residual.
///
/// Intrinsic coordinates are gauge invariant, so up to the damping the result does not depend
/// on which pose blocks anchor the gauge, but the gauge must leave no null space: the uniform
/// charts reject a free scale, and explicit pose masks, the chart of the solve, are taken to
/// leave none. Only the groups that `selected` marks are computed; groups with no free
/// parameter are omitted. The workspace must match the solve's topology, gauge, and fixed
/// masks; its direct storage is prepared on demand.
#[allow(clippy::too_many_arguments)]
pub(crate) fn intrinsic_marginal_covariances_self_calibrating_grouped_sparse(
    poses: &[RelativePose],
    points: &[[f64; 3]],
    sensors: &[RelativePose],
    intrinsic_groups: &[RadialCamera],
    selected: &[bool],
    camera_to_group: &[usize],
    measurements: SelfCalibratingMeasurements<'_>,
    gauge: ScaleGauge,
    fixed: FixedVariableBlocks<'_>,
    workspace: &mut SparseWorkspace,
    loss: Loss,
    noise: NoiseModel<'_>,
) -> Result<Vec<SparseIntrinsicMarginalCovariance>, SparseBundleAdjustmentCovarianceError> {
    loss.try_validate()
        .map_err(MultiViewBundleAdjustmentError::Configuration)?;
    if !workspace.matches_self_calibrating(
        poses.len(),
        intrinsic_groups.len(),
        camera_to_group,
        measurements,
        gauge,
        fixed,
    ) || points.len() != workspace.core.signature.point_count()
    {
        return Err(SparseBundleAdjustmentCovarianceError::TopologyMismatch);
    }
    let model = radial_model(measurements, intrinsic_groups, Some(camera_to_group));
    let view_cameras = view_cameras_at(model, poses, sensors)?;
    let sensor_state = SensorState {
        sensors,
        view_cameras: &view_cameras,
    };
    let model = model.with_sensors(&sensor_state);
    noise
        .try_validate(model.observation_count())
        .map_err(MultiViewBundleAdjustmentError::Configuration)?;
    let explicit_pose_masks = workspace.core.signature.explicit_pose_masks();
    validation::problem_with_capacity_and_fixed(
        poses,
        points,
        model,
        gauge,
        workspace.core.signature.camera_count(),
        workspace.core.signature.point_count(),
        fixed.points,
        !explicit_pose_masks,
    )?;
    let priors = BundleAdjustmentPriors::NONE;
    validation::factors(poses, points, model, gauge, fixed, priors)?;
    let fixed = if explicit_pose_masks {
        fixed.canonical_with_camera_zero()
    } else {
        fixed.canonical()
    };
    validation::projection_domain(model, poses, points)?;
    if !explicit_pose_masks
        && schur::expected_gauge_nullity(gauge, poses, points, fixed, priors) != 0
    {
        return Err(SparseBundleAdjustmentCovarianceError::FreeScaleGauge);
    }
    let zero_weight = loss.sqrt_weight(0.0);
    if !(zero_weight.is_finite() && zero_weight > 0.0) {
        return Err(SparseBundleAdjustmentCovarianceError::NonFiniteInformation);
    }
    workspace
        .ensure_direct_storage()
        .map_err(SparseBundleAdjustmentCovarianceError::SparseStorage)?;
    // A single-use workspace defers its factor storage; the covariance factors at once.
    workspace
        .core
        .ensure_factor_storage()
        .map_err(SparseBundleAdjustmentCovarianceError::SparseStorage)?;
    let assembly = assemble_sparse(
        model,
        poses,
        points,
        GaugeState::new(gauge, poses),
        loss,
        noise,
        CERTIFICATION_DAMPING,
        false,
        fixed,
        priors,
        workspace,
    );
    let core = &mut workspace.core;
    if !information_is_finite(core) {
        return Err(SparseBundleAdjustmentCovarianceError::NonFiniteInformation);
    }
    if !assembly.valid || (core.layout.dimension() > 0 && !factor_camera_system(core)) {
        return Err(SparseBundleAdjustmentCovarianceError::RankDeficientOrIndefinite);
    }
    let weight_normalization = zero_weight * zero_weight;
    let requests: Vec<(usize, usize, usize)> = (0..intrinsic_groups.len())
        .filter_map(|group| {
            let dimension = fixed.intrinsic_dimension(group);
            (dimension > 0 && selected.get(group).copied().unwrap_or(false))
                .then(|| (group, core.layout.intrinsic_offsets()[group], dimension))
        })
        .collect();
    // Each group's block is independent of the others, so they run concurrently and give the same
    // bits at any thread count. A block that fails, or that the damping bounds, is NaN, which holds
    // only its own group.
    let core = &*core;
    let marginal = |&(group, offset, dimension): &(usize, usize, usize)| {
        let matrix = block_marginal(offset, dimension, weight_normalization, core)
            .ok()
            .filter(|matrix| {
                (0..dimension).all(|parameter| {
                    CERTIFICATION_DAMPING
                        * core.diagonal[offset + parameter]
                        * matrix[parameter][parameter]
                        / weight_normalization
                        <= MAX_DAMPING_SHARE
                })
            });
        SparseIntrinsicMarginalCovariance {
            group,
            dimension,
            matrix: matrix.unwrap_or([[f64::NAN; 3]; 3]),
        }
    };
    #[cfg(feature = "parallel")]
    let marginals = {
        use rayon::prelude::*;
        requests.par_iter().map(marginal).collect()
    };
    #[cfg(not(feature = "parallel"))]
    let marginals = requests.iter().map(marginal).collect();
    Ok(marginals)
}

use crate::kernel::multi_view::model::SensorState;

/// Return the composed pose of each view of `model` at `poses` and `sensors`, after checking the
/// sensors; empty without sensors.
fn view_cameras_at(
    model: crate::kernel::multi_view::model::ObservationModel<'_>,
    poses: &[RelativePose],
    sensors: &[RelativePose],
) -> Result<Vec<RelativePose>, MultiViewBundleAdjustmentError> {
    if !model.has_sensors() {
        return Ok(Vec::new());
    }
    model
        .with_sensors(&SensorState {
            sensors,
            view_cameras: &[],
        })
        .validate_sensors()?;
    let mut view_cameras =
        vec![RelativePose::new([[0.0; 3]; 3], [0.0; 3]); model.view_sensor_map().len()];
    model.compose_view_cameras(poses, sensors, &mut view_cameras);
    Ok(view_cameras)
}

pub(super) fn information_is_finite(workspace: &SparseWorkspaceCore) -> bool {
    workspace.values.iter().all(|value| value.is_finite())
        && workspace.gradient.iter().all(|value| value.is_finite())
        && workspace
            .full_gradient
            .iter()
            .all(|value| value.is_finite())
        && workspace.diagonal.iter().all(|value| value.is_finite())
        && workspace.cross.iter().all(|value| value.is_finite())
}

/// Weight-normalized marginal of the `dimension` coordinates at `offset` of the factored camera
/// system, zero-padded beyond `dimension`.
///
/// It is the block of the inverse that [`SparseCholesky::inverse_block`] forms as a Gram matrix,
/// so no variance comes out negative. The workspace is only read, so groups can be evaluated
/// concurrently.
///
/// [`SparseCholesky::inverse_block`]: crate::numerics::sparse::SparseCholesky::inverse_block
pub(super) fn block_marginal<const N: usize>(
    offset: usize,
    dimension: usize,
    weight_normalization: f64,
    workspace: &SparseWorkspaceCore,
) -> Result<[[f64; N]; N], SparseBundleAdjustmentCovarianceError> {
    let cholesky = workspace
        .cholesky
        .as_ref()
        .ok_or(SparseBundleAdjustmentCovarianceError::RankDeficientOrIndefinite)?;
    let variables: Vec<usize> = (offset..offset + dimension).collect();
    let mut matrix = cholesky
        .inverse_block::<N>(&variables)
        .ok_or(SparseBundleAdjustmentCovarianceError::NonFiniteResult)?;
    matrix
        .iter_mut()
        .flatten()
        .for_each(|value| *value *= weight_normalization);
    if matrix.iter().flatten().all(|value| value.is_finite()) {
        Ok(matrix)
    } else {
        Err(SparseBundleAdjustmentCovarianceError::NonFiniteResult)
    }
}

/// Return the weight-normalized marginal of one point, `V⁻¹ + V⁻¹ Wᵀ S⁻¹ W V⁻¹`, with `V` its
/// 3×3 information, `W` its coupling to the camera coordinates and `S` the factored reduced
/// camera system.
#[allow(clippy::too_many_arguments)]
#[cfg(any(test, feature = "unstable-internals"))]
fn point_marginal(
    point_index: usize,
    model: ObservationModel<'_>,
    poses: &[RelativePose],
    points: &[[f64; 3]],
    gauge: GaugeState,
    loss: Loss,
    noise: NoiseModel<'_>,
    priors: BundleAdjustmentPriors<'_>,
    prior_sqrt_scale: f64,
    weight_normalization: f64,
    workspace: &mut SparseWorkspaceCore,
) -> Result<Mat3, SparseBundleAdjustmentCovarianceError> {
    let dimension = workspace.dimension();
    workspace.cross[..dimension * 3].fill(0.0);
    let mut local = schur::linearize_point(
        model,
        poses,
        &points[point_index],
        point_index,
        gauge,
        loss,
        noise,
        workspace.layout.variable_layout(&workspace.signature),
        &mut workspace.cross,
    )
    .ok_or(SparseBundleAdjustmentCovarianceError::NonFiniteInformation)?;
    if let Ok(prior_index) = priors
        .points
        .binary_search_by_key(&point_index, |prior| prior.point)
    {
        schur::accumulate_point_prior(
            &mut local,
            &points[point_index],
            &priors.points[prior_index],
            prior_sqrt_scale,
        );
    }
    let factor = PointBlockFactor::new(&local.hessian, 0.0)
        .ok_or(SparseBundleAdjustmentCovarianceError::PointRankDeficient { point: point_index })?;
    let inverse_columns: Mat3 = std::array::from_fn(|column| {
        let mut basis = [0.0; 3];
        basis[column] = 1.0;
        factor.solve(&basis)
    });
    let inverse: Mat3 =
        std::array::from_fn(|row| std::array::from_fn(|column| inverse_columns[column][row]));
    let mut matrix = inverse;
    if dimension > 0 {
        for column in 0..3 {
            workspace.step.fill(0.0);
            for row in 0..dimension {
                workspace.step[row] = (0..3)
                    .map(|coordinate| {
                        workspace.cross[row * 3 + coordinate] * inverse[coordinate][column]
                    })
                    .sum();
            }
            if !solve_factored_right_hand_side(workspace) {
                return Err(SparseBundleAdjustmentCovarianceError::NonFiniteResult);
            }
            let projected = std::array::from_fn(|coordinate| {
                (0..dimension)
                    .map(|row| workspace.cross[row * 3 + coordinate] * workspace.step[row])
                    .sum()
            });
            let correction = factor.solve(&projected);
            for row in 0..3 {
                matrix[row][column] += correction[row];
            }
        }
    }
    for row in &mut matrix {
        for value in row {
            *value *= weight_normalization;
        }
    }
    symmetrize(&mut matrix);
    if matrix.iter().flatten().all(|value| value.is_finite()) {
        Ok(matrix)
    } else {
        Err(SparseBundleAdjustmentCovarianceError::NonFiniteResult)
    }
}

#[cfg(any(test, feature = "unstable-internals"))]
fn symmetrize<const N: usize>(matrix: &mut [[f64; N]; N]) {
    for row in 0..N {
        let (previous_rows, current_and_after) = matrix.split_at_mut(row);
        let current_row = &mut current_and_after[0];
        for (column, previous_row) in previous_rows.iter_mut().enumerate() {
            let symmetric = 0.5 * (current_row[column] + previous_row[row]);
            current_row[column] = symmetric;
            previous_row[row] = symmetric;
        }
    }
}
