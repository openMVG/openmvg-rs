// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Calibrated pixel and angular solves over fixed intrinsics.

use super::gauge::calibrated_gauge_plan;
use super::lower::Lowered;
use super::raise::raise;
use super::reporting::map_native_error;
use super::two_view::{can_use_two_view, solve_two_view};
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
        Self::try_new(
            problem,
            calibrated_gauge_plan(problem)?,
            true,
            |row, camera| {
                let model = problem.intrinsics()[row.intrinsic()].intrinsics().camera();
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

pub(super) fn solve_angular(
    problem: &BundleProblem,
    config: &SolveConfig,
) -> Result<Solution, SolveError> {
    if can_use_two_view(problem) {
        return solve_two_view(problem, config);
    }
    let mut lowered = Lowered::try_angular(problem)?;
    let measurements = MultiViewMeasurements::Angular {
        observations: &lowered.observations,
        point_offsets: &lowered.point_offsets,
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
        .with_fixed_blocks(fixed),
        workspace_options(config),
    )
    .map_err(map_native_error)?;
    check_workspace_budget(
        "native angular BA",
        workspace.execution_decision().budgeted_workspace_bytes(),
        config,
    )?;
    let report = refine_ba_multi_view_sparse_with_factors(
        &mut lowered.poses,
        &mut lowered.points,
        measurements,
        lowered.gauge,
        fixed,
        BundleAdjustmentPriors::NONE,
        &mut workspace,
        solver_options(problem, config)?,
        crate::numerics::refine::NoiseModel::Unit,
    )
    .map_err(map_native_error)?;
    raise(
        problem,
        &lowered,
        &report,
        None,
        None,
        super::unobserved_free_intrinsics(problem),
    )
}

impl Lowered {
    /// Lower a pixel problem with fixed intrinsics and its table of fixed cameras: pinhole,
    /// Brown-Conrady, fisheye or spherical, each projecting in its own Core domain.
    pub(super) fn try_calibrated(problem: &BundleProblem) -> Result<Self, SolveError> {
        if !matches!(problem.residual_space(), ResidualSpace::Pixels) {
            return Err(SolveError::Unsupported(
                "direct native lowering supports pixel residuals only".to_owned(),
            ));
        }
        if has_free_intrinsics(problem) {
            return Err(SolveError::Unsupported(
                "direct native lowering does not support self-calibration".to_owned(),
            ));
        }
        let mut lowered = Self::try_new(
            problem,
            calibrated_gauge_plan(problem)?,
            true,
            |row, camera| {
                Ok(PixelObservation::new(
                    camera,
                    [row.pixel().x, row.pixel().y],
                ))
            },
        )?;
        lowered.lower_fixed_cameras(problem)?;
        Ok(lowered)
    }

    /// Fill the table of fixed cameras: the model of each camera, or of each used intrinsic block
    /// when a pose observes through several.
    fn lower_fixed_cameras(&mut self, problem: &BundleProblem) -> Result<(), SolveError> {
        let observed = super::gauge::observed_cameras(problem);
        let pose_intrinsics = super::single_pose_intrinsics(problem);
        let indexed_models = pose_intrinsics.is_none();
        let mut model_destination = vec![usize::MAX; problem.intrinsics().len()];
        self.cameras = if let Some(mapping) = pose_intrinsics.as_ref() {
            // A pose without observations contributes no projection: it takes the first
            // observation's model, which nothing projects through. Its declared variables
            // remain in the final information and rank assessment.
            let fallback = problem
                .observations()
                .first()
                .ok_or_else(|| {
                    SolveError::Internal("calibrated problem has no observations".to_owned())
                })?
                .intrinsic();
            self.camera_source_order
                .iter()
                .map(|&source| {
                    let intrinsic = if observed[source] {
                        mapping[source]
                    } else {
                        fallback
                    };
                    problem.intrinsics()[intrinsic]
                        .intrinsics()
                        .camera()
                        .clone()
                })
                .collect()
        } else {
            let used = problem
                .observations()
                .iter()
                .map(|row| row.intrinsic())
                .collect::<std::collections::BTreeSet<_>>();
            used.into_iter()
                .enumerate()
                .map(|(destination, source)| {
                    model_destination[source] = destination;
                    problem.intrinsics()[source].intrinsics().camera().clone()
                })
                .collect()
        };
        if indexed_models {
            self.observation_intrinsics = self
                .observation_source_order
                .iter()
                .map(|&source| model_destination[problem.observations()[source].intrinsic()])
                .collect();
        }
        Ok(())
    }
}
