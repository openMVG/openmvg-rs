// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The solution of a checked problem at the state a native multi-view solve reached.

use super::NativePreflight;
use super::gauge::observed_cameras;
use super::lower::Lowered;
use super::reporting::{map_solution_error, solve_report};
use super::self_calibration::with_radial_parameters;
use crate::kernel::multi_view::sparse::SparseBundleAdjustmentReport;
use crate::{BundleProblem, BundleState, Solution, SolveError};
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
    Solution::try_new(
        problem,
        BundleState {
            poses,
            intrinsics,
            points,
            // Native solves hold every sensor fixed.
            sensors: problem
                .sensors()
                .iter()
                .map(|sensor| sensor.body_to_sensor().clone())
                .collect(),
        },
        report.with_unconstrained_intrinsics(unconstrained_intrinsics),
    )
    .map_err(map_solution_error)
}
