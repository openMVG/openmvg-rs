// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Calibrated pixel and angular solves over fixed intrinsics.

use super::gauge::calibrated_gauge_plan;
use super::lower::Lowered;
use super::raise::{raise, rank_deficient_poses, sensor_certificate, with_sensor_certificate};
use super::reporting::map_native_error;
use super::{check_workspace_budget, has_free_intrinsics, solver_options, workspace_options};
use crate::kernel::multi_view::sparse::{
    SparseTopology, SparseWorkspace, refine_ba_multi_view_sparse_with_factors,
};
use crate::kernel::multi_view::{
    AngularObservation, BundleAdjustmentPriors, FixedVariableBlocks, MultiViewMeasurements,
    PixelObservation,
};
use crate::{BundleProblem, ResidualSpace, Solution, SolveConfig, SolveError};

impl Lowered<AngularObservation> {
    /// Lower an angular problem: every observation becomes the bearing of its measured pixel.
    fn try_angular(problem: &BundleProblem) -> Result<Self, SolveError> {
        if has_free_intrinsics(problem) {
            return Err(SolveError::Unsupported(
                "angular BA requires fixed intrinsics".to_owned(),
            ));
        }
        // A bearing carries its lens, so the kernel cameras stay the poses, unless a view is seen
        // through a sensor.
        Self::try_new(
            problem,
            calibrated_gauge_plan(problem)?,
            problem.has_observed_sensors(),
            |row, camera| {
                let model = problem.intrinsics()[problem.view_of(row).intrinsic()]
                    .intrinsics()
                    .camera();
                let bearing = model
                    .bearing(row.pixel())
                    .map_err(|error| SolveError::Numerical(error.to_string()))?;
                Ok(AngularObservation::new(
                    camera,
                    [bearing.x, bearing.y, bearing.z],
                ))
            },
        )
    }
}

/// Solve an angular problem: the sparse multi-view solve over the bearings of the measured
/// pixels, with fixed intrinsics.
pub(super) fn solve_angular(
    problem: &BundleProblem,
    config: &SolveConfig,
) -> Result<Solution, SolveError> {
    let mut lowered = Lowered::try_angular(problem)?;
    let measurements = if lowered.view_poses.is_empty() {
        MultiViewMeasurements::Angular {
            observations: &lowered.observations,
            point_offsets: &lowered.point_offsets,
        }
    } else {
        MultiViewMeasurements::AngularViews {
            observations: &lowered.observations,
            point_offsets: &lowered.point_offsets,
            view_poses: &lowered.view_poses,
            view_sensors: &lowered.view_sensors,
        }
    };
    let fixed = FixedVariableBlocks {
        camera_poses: &lowered.fixed_poses,
        points: &lowered.fixed_points,
        intrinsics: &[],
        intrinsic_dimensions: &[],
    };
    let mut workspace = SparseWorkspace::try_new(
        SparseTopology::calibrated_with_pose_masks(
            lowered.poses.len(),
            measurements,
            lowered.gauge,
            &lowered.pose_masks,
        )
        .with_fixed_blocks(fixed)
        .with_free_sensors(&lowered.free_sensors),
        workspace_options(config),
    )
    .map_err(map_native_error)?
    .single_use()
    .resuming(config.resumes());
    let options = solver_options(problem, config)?;
    workspace = workspace.with_input_copy_for(options);
    check_workspace_budget(
        "native angular BA",
        workspace.execution_decision().budgeted_workspace_bytes(),
        config,
    )?;
    let report = refine_ba_multi_view_sparse_with_factors(
        &mut lowered.poses,
        &mut lowered.points,
        &mut lowered.sensors,
        measurements,
        lowered.gauge,
        fixed,
        BundleAdjustmentPriors::NONE,
        &mut workspace,
        options,
        crate::numerics::refine::NoiseModel::Unit,
    )
    .map_err(map_native_error)?;
    // The solve's final rank certificate is the last to read the workspace storage: keep what the
    // solution reads from it and release the workspace before the solution is built.
    let rank_deficient_poses = rank_deficient_poses(&lowered, &workspace);
    let sensor_certificate = sensor_certificate(problem, &lowered, &workspace);
    drop(workspace);
    let solution = raise(
        problem,
        &lowered,
        &report,
        None,
        super::unobserved_free_intrinsics(problem),
    )?
    .with_rank_deficient_poses(rank_deficient_poses);
    Ok(with_sensor_certificate(solution, sensor_certificate))
}

impl Lowered {
    /// Lower a pixel problem with fixed intrinsics and its table of fixed cameras: pinhole,
    /// Brown-Conrady, fisheye or spherical, each projecting over its `openmvg-core` domain.
    pub(super) fn try_calibrated(problem: &BundleProblem) -> Result<Self, SolveError> {
        if !matches!(problem.residual_space(), ResidualSpace::Pixels) {
            return Err(SolveError::Unsupported(
                "fixed-intrinsics pixel BA requires pixel residuals".to_owned(),
            ));
        }
        if has_free_intrinsics(problem) {
            return Err(SolveError::Unsupported(
                "fixed-intrinsics pixel BA requires every observed intrinsic to be fixed"
                    .to_owned(),
            ));
        }
        // The kernel cameras are the views when a pose is seen through several lenses or a view
        // through a sensor.
        let pose_intrinsics = problem
            .pose_intrinsics()
            .filter(|_| !problem.has_observed_sensors());
        let mut lowered = Self::try_new(
            problem,
            calibrated_gauge_plan(problem)?,
            pose_intrinsics.is_none(),
            |row, camera| {
                Ok(PixelObservation::new(
                    camera,
                    [row.pixel().x, row.pixel().y],
                ))
            },
        )?;
        lowered.lower_fixed_cameras(problem, pose_intrinsics.as_deref())?;
        Ok(lowered)
    }

    /// Fill the table of fixed cameras: the lens of each lowered camera's pose, from
    /// `pose_intrinsics`, or of each view when the observations name views. A pose no observation
    /// sees takes the first observation's lens, which nothing projects through.
    fn lower_fixed_cameras(
        &mut self,
        problem: &BundleProblem,
        pose_intrinsics: Option<&[Option<usize>]>,
    ) -> Result<(), SolveError> {
        let lens = |intrinsic: usize| {
            problem.intrinsics()[intrinsic]
                .intrinsics()
                .camera()
                .clone()
        };
        self.cameras = match pose_intrinsics {
            Some(pose_intrinsics) => {
                let fallback = problem
                    .observations()
                    .first()
                    .map(|row| problem.view_of(row).intrinsic())
                    .ok_or_else(|| {
                        SolveError::Internal("calibrated problem has no observations".to_owned())
                    })?;
                self.camera_source_order
                    .iter()
                    .map(|&source| lens(pose_intrinsics[source].unwrap_or(fallback)))
                    .collect()
            }
            None => problem
                .views()
                .iter()
                .map(|view| lens(view.intrinsic()))
                .collect(),
        };
        Ok(())
    }
}
