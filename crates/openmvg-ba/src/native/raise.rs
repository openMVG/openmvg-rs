// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The solution of a checked problem at the state a native multi-view solve reached.

use super::NativePreflight;
use super::gauge::observed_cameras;
use super::lower::Lowered;
use super::reporting::{map_solution_error, solve_report};
use super::self_calibration::with_radial_parameters;
use super::world_rebase::WorldRebase;
use crate::kernel::RelativePose;
use crate::kernel::multi_view::sparse::{SparseBundleAdjustmentReport, SparseWorkspace};
use crate::{BundleProblem, BundleState, Solution, SolveError};
use nalgebra::{Matrix3, Matrix6, Vector3};
use openmvg_core::model::{CameraIntrinsics, WorldToCameraPose};

/// The solution of `problem` at the state of `lowered` after the solve `native_report`
/// describes.
///
/// A fixed pose, a pose no observation sees and a fixed point keep their input values, a pose
/// keeps the components its mask holds, and a refined intrinsic group is written back into its
/// declared camera model; a group outside the lowered tables keeps its input values. The report
/// lists `unconstrained_intrinsics` as the free groups nothing constrained.
pub(super) fn raise<O>(
    problem: &BundleProblem,
    lowered: &Lowered<O>,
    native_report: &SparseBundleAdjustmentReport,
    preflight: Option<NativePreflight>,
    unconstrained_intrinsics: Vec<usize>,
) -> Result<Solution, SolveError> {
    let mut poses = problem
        .poses()
        .iter()
        .map(|camera| camera.pose().clone())
        .collect::<Vec<_>>();
    let observed = observed_cameras(problem);
    for (native, &source) in lowered
        .poses
        .iter()
        .copied()
        .zip(&lowered.camera_source_order)
    {
        let input = &problem.poses()[source];
        if input.variables().is_fixed() || !observed[source] {
            continue;
        }
        let candidate = lowered.rebase.pose_from_native(native)?;
        poses[source] = WorldToCameraPose::from_rotation_center(
            if input.variables().rotation() {
                *candidate.rotation()
            } else {
                *input.pose().rotation()
            },
            if input.variables().translation() {
                *candidate.center()
            } else {
                *input.pose().center()
            },
        )
        .map_err(|error| SolveError::Numerical(error.to_string()))?;
    }
    let points = lowered
        .points
        .iter()
        .copied()
        .enumerate()
        .map(|(index, point)| {
            if problem.points()[index].is_fixed() {
                Ok(*problem.points()[index].position())
            } else {
                lowered.rebase.point_from_native(point)
            }
        })
        .collect::<Result<Vec<_>, _>>()?;
    let intrinsics = problem
        .intrinsics()
        .iter()
        .enumerate()
        .map(|(source, input)| match lowered.intrinsic_group(source) {
            Some(group) if !lowered.fixed_intrinsics[group] => {
                let (width, height) = input.intrinsics().dimensions();
                CameraIntrinsics::try_new(
                    with_radial_parameters(input.intrinsics().camera(), lowered.intrinsics[group])
                        .map_err(|error| SolveError::Numerical(error.to_string()))?,
                    width,
                    height,
                )
                .map_err(|error| SolveError::Numerical(error.to_string()))
            }
            _ => Ok(input.intrinsics().clone()),
        })
        .collect::<Result<Vec<_>, _>>()?;
    let report = solve_report(native_report, preflight)?;
    let mut rescaled_held = vec![false; problem.sensors().len()];
    if lowered.rebase.scale() != 1.0 && !lowered.sensors.is_empty() {
        for sensor in problem.observed_views().filter_map(|view| view.sensor()) {
            rescaled_held[sensor] = !problem.sensors()[sensor].variables().is_fixed();
        }
    }
    Solution::try_new(
        problem,
        BundleState {
            poses,
            intrinsics,
            points,
            // A free sensor takes its refined transform; the others keep their input.
            sensors: problem
                .sensors()
                .iter()
                .enumerate()
                .map(|(index, sensor)| match lowered.free_sensors.get(index) {
                    Some(true) => WorldRebase::sensor_from_native(lowered.sensors[index]),
                    // A sensor held for its rig's body frame is free in the problem: a rescale
                    // moved its lever arm with the scene.
                    _ if rescaled_held[index] => {
                        WorldRebase::sensor_from_native(lowered.sensors[index])
                    }
                    _ => Ok(sensor.body_to_sensor().clone()),
                })
                .collect::<Result<Vec<_>, _>>()?,
        },
        report
            .with_unconstrained_intrinsics(unconstrained_intrinsics)
            .with_unconstrained_sensors(unobserved_free_sensors(problem)),
    )
    .map_err(map_solution_error)
}

/// The free sensors no observed view is seen through, which the solve holds at their input.
fn unobserved_free_sensors(problem: &BundleProblem) -> Vec<usize> {
    if problem.sensors().is_empty() {
        return Vec::new();
    }
    let mut observed = vec![false; problem.sensors().len()];
    for sensor in problem.observed_views().filter_map(|view| view.sensor()) {
        observed[sensor] = true;
    }
    (problem.sensors().iter().zip(&observed).enumerate())
        .filter_map(|(index, (sensor, &observed))| {
            (!observed && !sensor.variables().is_fixed()).then_some(index)
        })
        .collect()
}

/// The problem poses, ascending, on which the failed rank certificate of the solve `workspace`
/// ran on `lowered` found its near-null direction.
pub(super) fn rank_deficient_poses<O>(
    lowered: &Lowered<O>,
    workspace: &SparseWorkspace,
) -> Vec<usize> {
    let mut poses: Vec<usize> = (workspace.rank_deficient_cameras().iter())
        .filter_map(|&camera| lowered.camera_source_order.get(camera).copied())
        .collect();
    poses.sort_unstable();
    poses
}

/// What a solve's rank certificate found about the free sensors of `lowered`: the sensors its
/// near-null direction moves when it failed, and, when it passed, each problem sensor's marginal
/// covariance in the public chart ([`sensor_covariance`]), `None` for a fixed or held one; `None`
/// without free sensors.
pub(super) type SensorCertificate = Option<(Vec<usize>, Vec<Option<Matrix6<f64>>>)>;

/// The [`SensorCertificate`] of the solve `workspace` ran on `lowered`, the lowering of `problem`.
pub(super) fn sensor_certificate<O>(
    problem: &BundleProblem,
    lowered: &Lowered<O>,
    workspace: &SparseWorkspace,
) -> SensorCertificate {
    if lowered.free_sensors.is_empty() {
        return None;
    }
    // The kernel's sensors are the problem's, then the identity of the views seen without one,
    // which is never free.
    let mut blocks = workspace.sensor_covariances().iter();
    let covariances = if blocks.len() == 0 {
        Vec::new()
    } else {
        (0..problem.sensors().len())
            .map(|sensor| {
                lowered.free_sensors[sensor]
                    .then(|| blocks.next())
                    .flatten()
                    .map(|block| sensor_covariance(&lowered.sensors[sensor], block))
            })
            .collect()
    };
    Some((workspace.rank_deficient_sensors().to_vec(), covariances))
}

/// `solution` with its sensor `certificate`; the covariances only when the solution reports full
/// rank, which a self-calibrating solve denies when a free pose no observation sees was held.
pub(super) fn with_sensor_certificate(
    solution: Solution,
    certificate: SensorCertificate,
) -> Solution {
    match certificate {
        Some((rank_deficient, mut covariances)) => {
            if solution.report().diagnostics().observability() != crate::Observability::FullRank {
                covariances.clear();
            }
            solution.with_sensor_certificate(rank_deficient, covariances)
        }
        None => solution,
    }
}

/// A free sensor's marginal covariance in the public chart of
/// [`SolveReport::sensor_covariance`](crate::SolveReport::sensor_covariance), from the kernel's
/// row-major `block` over its chart at the refined transform `sensor` (`R`, `t`).
///
/// The kernel moves the sensor as `R ← exp([w]×) R`, `t ← t + d`. With `Q = Rᵀ`, the sensor-to-body
/// rotation, and `c = −Q t`, the center, `Q ← exp(−[Q w]×) Q` turns the axes by `δθ = −Q w`, and
/// `c ← c + [c]× Q w − Q d` to first order, so `J = [[−Q, 0], [[c]× Q, −Q]]` and the covariance
/// is `J C Jᵀ`.
fn sensor_covariance(sensor: &RelativePose, block: &[f64; 36]) -> Matrix6<f64> {
    let jacobian = public_sensor_jacobian(sensor);
    let covariance = Matrix6::from_row_slice(block);
    let public = jacobian * covariance * jacobian.transpose();
    // Symmetric by construction up to rounding: keep it exactly symmetric.
    (public + public.transpose()) * 0.5
}

/// The `J` of [`sensor_covariance`]: the public `(δθ, δc)` of a kernel step `(w, d)`.
fn public_sensor_jacobian(sensor: &RelativePose) -> Matrix6<f64> {
    let rotation = Matrix3::from_fn(|row, column| sensor.rotation[row][column]);
    let q = rotation.transpose();
    let center = -(q * Vector3::from(sensor.translation));
    let mut jacobian = Matrix6::zeros();
    jacobian.fixed_view_mut::<3, 3>(0, 0).copy_from(&(-q));
    jacobian
        .fixed_view_mut::<3, 3>(3, 0)
        .copy_from(&(center.cross_matrix() * q));
    jacobian.fixed_view_mut::<3, 3>(3, 3).copy_from(&(-q));
    jacobian
}

#[cfg(test)]
mod tests {
    use super::{RelativePose, public_sensor_jacobian};
    use nalgebra::{Matrix3, Rotation3, Vector3};

    /// The public chart's Jacobian matches central differences of the kernel's retraction
    /// `R ← exp([w]×) R`, `t ← t + d`, read as the turn `Q' Qᵀ` of the sensor-to-body
    /// rotation `Q = Rᵀ` and the change of the center `c = −Q t`.
    #[test]
    fn the_public_sensor_chart_matches_finite_differences() {
        let rotation = Rotation3::from_euler_angles(0.3, -0.7, 1.1);
        let translation = Vector3::new(0.12, -0.4, 0.25);
        let rows = |matrix: &Matrix3<f64>| {
            std::array::from_fn(|row| std::array::from_fn(|column| matrix[(row, column)]))
        };
        let sensor = RelativePose::new(rows(rotation.matrix()), translation.into());
        let public = |step: &[f64; 6]| {
            let turned = Rotation3::new(Vector3::new(step[0], step[1], step[2])) * rotation;
            let moved = translation + Vector3::new(step[3], step[4], step[5]);
            // The turn's rotation vector from the antisymmetric part, which keeps the precision
            // of a tiny turn that an arccosine of the trace loses.
            let turn = turned.inverse() * rotation;
            let skew = (turn.matrix() - turn.matrix().transpose()) * 0.5;
            let turn = Vector3::new(skew[(2, 1)], skew[(0, 2)], skew[(1, 0)]);
            let center = -(turned.inverse() * moved) + rotation.inverse() * translation;
            [turn.x, turn.y, turn.z, center.x, center.y, center.z]
        };
        let analytic = public_sensor_jacobian(&sensor);
        let epsilon = 1e-6;
        for column in 0..6 {
            let mut forward = [0.0; 6];
            forward[column] = epsilon;
            let mut backward = [0.0; 6];
            backward[column] = -epsilon;
            let (plus, minus) = (public(&forward), public(&backward));
            for row in 0..6 {
                let numeric = (plus[row] - minus[row]) / (2.0 * epsilon);
                let difference = (numeric - analytic[(row, column)]).abs();
                assert!(
                    difference < 1e-9,
                    "({row}, {column}): {numeric} vs {}",
                    analytic[(row, column)]
                );
            }
        }
    }
}
