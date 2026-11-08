// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Cost metrics, gauge nullity, and observability diagnostics.

#[cfg(any(test, feature = "unstable-internals"))]
use super::assembly::Assembly;
#[cfg(feature = "faer")]
use super::layout::is_inactive;
#[cfg(feature = "faer")]
use super::{multiply_matrix_vector, norm, squared_vector_norm};
#[cfg(feature = "faer")]
use crate::kernel::RelativePose;
#[cfg(any(test, feature = "unstable-internals"))]
use crate::kernel::multi_view::MultiViewBundleAdjustmentDiagnostics;
#[cfg(any(test, feature = "unstable-internals"))]
use crate::kernel::multi_view::dense::{self, DenseBundleAdjustmentWorkspace};
#[cfg(feature = "faer")]
use crate::kernel::multi_view::model::{ObservationModel, transform};
#[cfg(feature = "faer")]
use crate::kernel::multi_view::{BundleAdjustmentPriors, FixedVariableBlocks, ScaleGauge};
#[cfg(feature = "faer")]
use crate::numerics::refine::{Loss, NoiseModel};

/// Robust cost and RMSE per residual component of the observations of the points
/// `inactive_points` leaves active (an empty slice leaves all active), the domain an assembly
/// sums. Both are infinite when an observation does not project or no observation is active.
#[cfg(feature = "faer")]
pub(in crate::kernel::multi_view) fn metrics(
    model: ObservationModel<'_>,
    poses: &[RelativePose],
    points: &[[f64; 3]],
    loss: Loss,
    noise: NoiseModel<'_>,
    inactive_points: &[bool],
) -> (f64, f64) {
    let mut total = 0.0;
    let mut squared = 0.0;
    for (point_index, point) in points.iter().enumerate() {
        if is_inactive(inactive_points, point_index) {
            continue;
        }
        let track = model.offsets()[point_index]..model.offsets()[point_index + 1];
        for observation in track {
            let camera_point = transform(model.observation_pose(observation, poses), point);
            let Some(projection) = model.project(observation, &camera_point) else {
                return (f64::INFINITY, f64::INFINITY);
            };
            let residual_norm = norm(&projection.residual);
            total += loss.cost(residual_norm * noise.inverse_standard_deviation(observation));
            squared += residual_norm * residual_norm;
        }
    }
    match active_observation_count(model, inactive_points) {
        0 => (f64::INFINITY, f64::INFINITY),
        count => (total, (squared / (2 * count) as f64).sqrt()),
    }
}

/// The number of observations of the points `inactive_points` leaves active (an empty slice
/// leaves all active): the denominator of the RMSE over the domain an assembly sums.
#[cfg(feature = "faer")]
pub(in crate::kernel::multi_view) fn active_observation_count(
    model: ObservationModel<'_>,
    inactive_points: &[bool],
) -> usize {
    if inactive_points.is_empty() {
        return model.observation_count();
    }
    model
        .offsets()
        .windows(2)
        .zip(inactive_points)
        .filter(|&(_, &inactive)| !inactive)
        .map(|(track, _)| track[1] - track[0])
        .sum()
}

/// Robust cost of the observations of the points that `position` places, at `poses`: the sum
/// [`metrics`] forms, over those points alone, each at the position `position` gives it.
/// Infinite when an observation does not project.
#[cfg(feature = "faer")]
pub(in crate::kernel::multi_view) fn observation_cost<'a>(
    model: ObservationModel<'_>,
    poses: &[RelativePose],
    position: impl Fn(usize) -> Option<&'a [f64; 3]>,
    loss: Loss,
    noise: NoiseModel<'_>,
) -> f64 {
    let mut total = 0.0;
    for (point_index, track) in model.offsets().windows(2).enumerate() {
        let Some(point) = position(point_index) else {
            continue;
        };
        for observation in track[0]..track[1] {
            let camera_point = transform(model.observation_pose(observation, poses), point);
            let Some(projection) = model.project(observation, &camera_point) else {
                return f64::INFINITY;
            };
            let residual_norm = norm(&projection.residual);
            total += loss.cost(residual_norm * noise.inverse_standard_deviation(observation));
        }
    }
    total
}

#[cfg(any(test, feature = "unstable-internals"))]
pub(in crate::kernel::multi_view) fn diagnostics_with_expected_nullity(
    workspace: &mut DenseBundleAdjustmentWorkspace,
    dimension: usize,
    expected_gauge_nullity: usize,
    assembly: &Assembly,
) -> MultiViewBundleAdjustmentDiagnostics {
    let assessed = assembly.valid;
    let (rank, rcond) = if assessed {
        dense::spectral_diagnostics(workspace, dimension).unwrap_or((0, 0.0))
    } else {
        (0, 0.0)
    };
    MultiViewBundleAdjustmentDiagnostics {
        pose_dimension: dimension,
        pose_rank_assessed: assessed,
        pose_rank: rank,
        expected_gauge_nullity,
        observable_camera_hessian_reciprocal_condition_number: rcond,
        // Point-block conditioning is accumulated even when the assembled camera system is
        // invalid, because weak blocks are often why it failed: report it as assessed.
        point_rank_assessed: true,
        weak_point_count: assembly.weak_point_count,
        minimum_point_hessian_reciprocal_condition_number: assembly.minimum_point_rcond,
    }
}

#[cfg(feature = "faer")]
pub(in crate::kernel::multi_view) fn expected_gauge_nullity(
    gauge: ScaleGauge,
    poses: &[RelativePose],
    points: &[[f64; 3]],
    fixed: FixedVariableBlocks<'_>,
    priors: BundleAdjustmentPriors<'_>,
) -> usize {
    if !matches!(gauge, ScaleGauge::Free) {
        return 0;
    }
    let fixed_pose_constrains_scale = fixed
        .camera_poses
        .iter()
        .enumerate()
        .skip(1)
        .any(|(camera, &fixed)| fixed && squared_vector_norm(&poses[camera].translation) > 0.0);
    let fixed_point_constrains_scale = fixed
        .points
        .iter()
        .enumerate()
        .any(|(point, &fixed)| fixed && squared_vector_norm(&points[point]) > 0.0);
    let pose_prior_constrains_scale = priors.poses.iter().any(|prior| {
        let Some(pose) = poses.get(prior.camera) else {
            return false;
        };
        let direction = [
            0.0,
            0.0,
            0.0,
            pose.translation[0],
            pose.translation[1],
            pose.translation[2],
        ];
        squared_vector_norm(&multiply_matrix_vector(&prior.sqrt_information, &direction)) > 0.0
    });
    let point_prior_constrains_scale = priors.points.iter().any(|prior| {
        points.get(prior.point).is_some_and(|point| {
            squared_vector_norm(&multiply_matrix_vector(&prior.sqrt_information, point)) > 0.0
        })
    });
    usize::from(
        !(fixed_pose_constrains_scale
            || fixed_point_constrains_scale
            || pose_prior_constrains_scale
            || point_prior_constrains_scale),
    )
}
