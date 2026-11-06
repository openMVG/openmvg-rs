// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The Levenberg-Marquardt driver of sparse multi-view bundle adjustment, shared by calibrated
//! and self-calibrating solves.
//!
//! The loop is the one the sparse module docs draw. A calibrated solve is a self-calibrating one
//! with no intrinsic block: [`ModelSource`] gives the observation model at the current lens
//! values, and the differences that remain come from the workspace:
//!
//! - each kind's execution estimates and Auto speed frontier;
//! - the point work the shards balance: calibrated retained shards the observations and direct
//!   ones the distinct cameras of each point, self-calibrating retained shards the cross rows and
//!   direct ones the observations;
//! - the retained operator preconditions calibrated cameras with block Jacobi and a coarse
//!   correction on the similarity motions, and stops PCG on the preconditioned residual norm;
//!   with intrinsic groups it keeps block Jacobi alone and stops on the Euclidean norm, each
//!   translation residual weighted by its camera's depth;
//! - both certify their rank by one shifted sparse LLT; a self-calibrating workspace reserves the
//!   reduced values for it at construction, a calibrated one at its first solve.
//!
//! Both kinds solve every direct step of a retained workspace from its retained state, and
//! assemble the exact information of the final diagnostics afresh in `f64`.
//!
//! Every entry point checks its input in this order, and an error leaves the caller's state
//! unchanged:
//!
//! 1. the options, then the workspace's initial damping;
//! 2. the topology against the workspace: a self-calibrating solve first checks its fixed-block
//!    masks against its lens groups, which a calibrated workspace checked at construction;
//! 3. the noise model against the observations;
//! 4. the problem: the camera and point counts and the gauge camera, the tracks and the cameras
//!    or lens groups they observe through, the poses, the anchor and the gauge baseline, then
//!    the workspace capacities and finite points;
//! 5. the factors: the fixed blocks and every prior, then, under explicit pose masks, that every
//!    pose prior targets a free pose;
//! 6. that every observed point projects;
//! 7. the direct storage the exact final rank certificate needs.

use super::api::{
    SparseBundleAdjustmentDiagnostics, SparseBundleAdjustmentError, SparseBundleAdjustmentReport,
    SparseCameraRankAssessment, SparseCameraSolver,
};
use super::assembly::assemble_sparse;
use super::camera_step::{CameraSolveStatistics, CameraStep, CameraStepOutcome, solve_camera_step};
use super::candidate::{CandidateInputs, EvaluatedCandidate, evaluate_candidate};
use super::direct::certify_camera_rank;
use super::prediction::model_reduction;
use super::retained::RecomputedSchurContext;
use super::stop::{StopTolerances, TrialStep, cost_floor, relative_step};
use super::workspace::SparseWorkspace;
use crate::kernel::RelativePose;
use crate::kernel::multi_view::model::ObservationModel;
use crate::kernel::multi_view::schur::{self, GaugeState};
use crate::kernel::multi_view::self_calibration::{
    RadialCamera, SelfCalibratingMeasurements, radial_model,
};
use crate::kernel::multi_view::{
    BundleAdjustmentBlock, BundleAdjustmentPriors, FixedVariableBlocks,
    MultiViewBundleAdjustmentError, MultiViewMeasurements, ScaleGauge, optimizer, validation,
};
use crate::numerics::refine::nonlinear::{LmRunState, StepRejection, final_stage_index, stages};
use crate::numerics::refine::{ConvergenceCriterion, NoiseModel, Options};

/// Upper bound on the relative PCG residual, in the solve's stop measure, that confirms a
/// convergence an iterative step met. The solve tightens it to `√relative_cost` when smaller: the
/// error of the quadratic model is second order in the linear residual.
const MAXIMUM_ITERATIVE_CONVERGENCE_RELATIVE_TOLERANCE: f64 = 1e-6;

/// Where a sparse solve takes its observation model from.
#[derive(Clone, Copy)]
pub(super) enum ModelSource<'a> {
    /// Calibrated cameras: one model for every state.
    Calibrated(MultiViewMeasurements<'a>),
    /// Radial lens groups that the solve refines: the model at the current lens values.
    Grouped {
        measurements: SelfCalibratingMeasurements<'a>,
        camera_to_group: &'a [usize],
    },
}

impl<'a> ModelSource<'a> {
    /// The observation model at `lenses`, which a calibrated source ignores.
    fn model<'b>(self, lenses: &'b [RadialCamera]) -> ObservationModel<'b>
    where
        'a: 'b,
    {
        match self {
            Self::Calibrated(measurements) => ObservationModel::from(measurements),
            Self::Grouped {
                measurements,
                camera_to_group,
            } => radial_model(measurements, lenses, Some(camera_to_group)),
        }
    }

    /// Check that `workspace` was built for this problem's topology, gauge and fixed blocks.
    fn check_topology(
        self,
        workspace: &SparseWorkspace,
        state: &BundleState<'_>,
        gauge: ScaleGauge,
        fixed: FixedVariableBlocks<'_>,
    ) -> Result<(), SparseBundleAdjustmentError> {
        let (camera_count, point_count) = (state.poses.len(), state.points.len());
        let matches = match self {
            Self::Calibrated(measurements) => {
                workspace.matches_calibrated(camera_count, measurements, gauge, fixed)
            }
            Self::Grouped {
                measurements,
                camera_to_group,
            } => {
                let group_count = state.lenses.len();
                validation::fixed_topology(camera_count, point_count, group_count, gauge, fixed)?;
                workspace.matches_self_calibrating(
                    camera_count,
                    group_count,
                    camera_to_group,
                    measurements,
                    gauge,
                    fixed,
                )
            }
        };
        if !matches || point_count != workspace.core.signature.point_count() {
            return Err(SparseBundleAdjustmentError::TopologyMismatch);
        }
        Ok(())
    }
}

/// The caller's state a solve refines in place.
pub(super) struct BundleState<'a> {
    pub(super) poses: &'a mut [RelativePose],
    pub(super) points: &'a mut [[f64; 3]],
    /// The radial lens groups of a self-calibrating solve; empty for calibrated cameras.
    pub(super) lenses: &'a mut [RadialCamera],
}

/// What a solve minimizes: the measurements, the gauge, the fixed blocks, the priors and the
/// observation noise.
#[derive(Clone, Copy)]
pub(super) struct SparseProblem<'a> {
    pub(super) source: ModelSource<'a>,
    pub(super) gauge: ScaleGauge,
    pub(super) fixed: FixedVariableBlocks<'a>,
    pub(super) priors: BundleAdjustmentPriors<'a>,
    pub(super) noise: NoiseModel<'a>,
}

/// Refine `state` with the workspace's sparse Schur solver.
///
/// The workspace must have been built for the problem's topology, gauge, fixed blocks and, for
/// self-calibration, intrinsic grouping. An error leaves `state` unchanged, except the storage
/// error of a single-use workspace ([`SparseWorkspace::single_use`]) after an accepted step.
///
/// The solve runs on the workspace's worker pool when it has one, so its parallel phases run in
/// place: a call queues one job on the pool, not one per phase.
pub(super) fn refine(
    state: BundleState<'_>,
    problem: SparseProblem<'_>,
    workspace: &mut SparseWorkspace,
    options: Options,
) -> Result<SparseBundleAdjustmentReport, SparseBundleAdjustmentError> {
    workspace.install(|workspace| refine_in_place(state, problem, workspace, options))
}

/// [`refine`] on the calling thread.
fn refine_in_place(
    state: BundleState<'_>,
    problem: SparseProblem<'_>,
    workspace: &mut SparseWorkspace,
    options: Options,
) -> Result<SparseBundleAdjustmentReport, SparseBundleAdjustmentError> {
    let SparseProblem {
        source,
        gauge,
        fixed,
        priors,
        noise,
    } = problem;
    options
        .try_validate()
        .map_err(MultiViewBundleAdjustmentError::from)?;
    if !(workspace.core.initial_damping.is_finite() && workspace.core.initial_damping > 0.0) {
        return Err(SparseBundleAdjustmentError::InitialDampingInvalid);
    }
    source.check_topology(workspace, &state, gauge, fixed)?;
    let BundleState {
        poses,
        points,
        lenses,
    } = state;
    let model = source.model(lenses);
    noise
        .try_validate(model.observation_count())
        .map_err(MultiViewBundleAdjustmentError::from)?;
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
    validation::factors(poses, points, model, gauge, fixed, priors)?;
    if explicit_pose_masks
        && let Some(prior) = priors.poses.iter().find(|prior| {
            workspace.core.signature.pose_masks()[prior.camera] != crate::PoseVariables::FREE
        })
    {
        return Err(MultiViewBundleAdjustmentError::InvalidPriorTarget {
            block: BundleAdjustmentBlock::WorldToCameraPose,
            index: prior.camera,
        }
        .into());
    }
    let fixed = if explicit_pose_masks {
        fixed.canonical_with_camera_zero()
    } else {
        fixed.canonical()
    };
    validation::projection_domain(model, poses, points)?;
    // Exact final rank assessment is a configured part of this solve. Prepare its fallible
    // symbolic and numeric storage before an accepted LM step can mutate caller-owned state.
    // Retained-only workspaces keep this storage lazy when exact rank diagnostics are explicitly
    // disabled.
    if workspace.core.exact_camera_rank_diagnostics {
        workspace.ensure_direct_storage()?;
    }
    if workspace.core.single_use {
        let core = &mut workspace.core;
        let rows = core.point_cross_offsets.last().copied().unwrap_or(0);
        core.point_inverse_cross_values.restore(rows)?;
    }
    let dimension = workspace.core.layout.dimension();
    let scene_length = model.scene_length(poses, points);
    let core = &mut workspace.core;
    model.camera_depths(
        poses,
        points,
        &mut core.camera_depths,
        &mut core.camera_depth_counts,
    );
    let schedule = stages(options);
    let reuse_initial_assembly = schedule
        .iter()
        .find(|stage| stage.max_iterations > 0)
        .is_some_and(|stage| stage.loss == options.loss);
    let mut initial_metrics = None;
    if !reuse_initial_assembly {
        let (observation_cost, initial_rmse) =
            schur::metrics(model, poses, points, options.loss, noise);
        let initial_cost = observation_cost
            + schur::prior_cost(model, poses, points, priors).unwrap_or(f64::INFINITY);
        initial_metrics = Some((initial_cost, initial_rmse));
    }
    // The baseline `rho0` is read once: every iteration charts and retracts the baseline camera
    // at this distance.
    let rho0 = GaugeState::new(gauge, poses).baseline;
    let fixed_baseline = match gauge {
        ScaleGauge::Free => None,
        ScaleGauge::FixedBaseline { camera } => Some(optimizer::norm(&poses[camera].translation)),
    };
    let target_stage = final_stage_index(&schedule);
    let tolerances = StopTolerances::from(options.convergence);
    let cost_floor = cost_floor(model, schedule[target_stage].loss, noise);
    let iterative_convergence_tolerance = options
        .convergence
        .relative_cost
        .sqrt()
        .min(MAXIMUM_ITERATIVE_CONVERGENCE_RELATIVE_TOLERANCE);
    // The workspace holds the initial damping: the same on both camera solvers unless the
    // workspace overrode it.
    let mut run = LmRunState::with_initial_damping(workspace.core.initial_damping);
    let mut convergence_confirmation_relative_residual = None;
    let mut camera_solve_statistics = CameraSolveStatistics::default();

    'optimization: for (stage_index, stage) in schedule.into_iter().enumerate() {
        let mut failed_retained_lambda: Option<f64> = None;
        let mut confirm_iterative_convergence = false;
        for _ in 0..stage.max_iterations {
            run.begin_iteration();
            let gauge_state = GaugeState::new(gauge, poses)
                .with_scene_length(scene_length)
                .with_baseline(rho0);
            let model = source.model(lenses);
            let context = RecomputedSchurContext {
                model,
                poses,
                points,
                gauge: gauge_state,
                loss: stage.loss,
                noise,
            };
            let retain_schur = workspace.camera_solver() == SparseCameraSolver::IterativeSchur;
            // At or below the damping of a retained attempt that failed since the last
            // accepted step, a retained workspace retries with a direct step from its retained
            // state.
            let attempt_retained =
                retain_schur && failed_retained_lambda.is_none_or(|failed| run.damping() > failed);
            let assembly = assemble_sparse(
                model,
                poses,
                points,
                gauge_state,
                stage.loss,
                noise,
                run.damping(),
                retain_schur,
                fixed,
                priors,
                workspace,
            );
            if initial_metrics.is_none() {
                initial_metrics = assembly.objective_metrics(model.observation_count());
            }
            if !assembly.valid {
                run.reject_failure(StepRejection::Linearization);
                continue;
            }
            let current_cost = assembly.cost;
            if stage_index == target_stage
                && tolerances.gradient_converged(
                    assembly.scaled_gradient_inf_norm,
                    current_cost,
                    cost_floor,
                )
            {
                run.certify_convergence(Some(ConvergenceCriterion::Gradient));
                break 'optimization;
            }
            // A cost at the rounding level of the measurements is a minimum no step can
            // lower: the gradient test, relative to that cost, cannot pass there, and the cost
            // test reads only accepted steps, so a solve that starts there would reject every
            // step and stall.
            if stage_index == target_stage && current_cost <= cost_floor {
                run.certify_convergence(Some(ConvergenceCriterion::Cost));
                break 'optimization;
            }
            let confirmation_tolerance = (confirm_iterative_convergence
                && workspace.camera_solver() == SparseCameraSolver::IterativeSchur)
                .then(|| {
                    workspace
                        .iterative_schur_relative_tolerance()
                        .unwrap_or(iterative_convergence_tolerance)
                        .min(iterative_convergence_tolerance)
                });
            let camera_step = match solve_camera_step(
                context,
                workspace,
                attempt_retained,
                confirmation_tolerance,
            ) {
                CameraStepOutcome::Step(step) => step,
                CameraStepOutcome::Rejected => {
                    run.reject_failure(StepRejection::StepSolve);
                    continue;
                }
                CameraStepOutcome::IterativeRetry(evidence) => {
                    camera_solve_statistics.retry(evidence);
                    run.reject_failure(StepRejection::StepSolve);
                    continue;
                }
                CameraStepOutcome::DirectFallbackUnavailable(evidence) => {
                    camera_solve_statistics.unavailable_fallback(evidence);
                    run.reject_failure(StepRejection::StepSolve);
                    continue;
                }
                CameraStepOutcome::StorageUnavailable(error) => {
                    return Err(error);
                }
            };
            match camera_step {
                CameraStep::Direct => {}
                CameraStep::Iterative(result) => {
                    camera_solve_statistics.accept(result);
                }
                CameraStep::DirectFallback(evidence) => {
                    failed_retained_lambda = Some(run.damping());
                    camera_solve_statistics.fallback(evidence);
                }
            }
            let SparseWorkspace {
                core,
                lenses: candidate_lenses,
                ..
            } = &mut *workspace;
            let step_factor = optimizer::bound_camera_step(
                core.layout.variable_layout(&core.signature),
                gauge_state,
                &core.camera_depths,
                &mut core.step,
            );
            optimizer::retract(
                core.layout.variable_layout(&core.signature),
                gauge_state,
                &core.step,
                poses,
                &mut core.candidate_poses,
                candidate_lenses
                    .as_mut()
                    .map(|candidates| (&*lenses, candidates.candidates.as_mut_slice())),
            );
            let route = workspace.candidate_route();
            let candidate = evaluate_candidate(
                route.core,
                CandidateInputs {
                    current: context,
                    candidate_model: source.model(route.lenses),
                    damping: run.damping(),
                    fixed_points: fixed.points,
                    priors,
                },
                route.executor,
            );
            let Some(EvaluatedCandidate {
                point_damping_norm,
                held_energy,
                held_gradient_step,
                cost: candidate_cost,
            }) = candidate
            else {
                run.reject_failure(StepRejection::Candidate);
                continue;
            };
            // The damping adapts to the model's reduction for the step it solved, every point
            // at its conditional step. A step that realizes little of it because it holds
            // points then raises the damping until they can move, where the applied step's own
            // ratio would lower it. The step test reads the applied step's reduction: the
            // model's, less the held energy that the points the candidate kept in place gave up.
            let model_reduction = model_reduction(
                &workspace.core,
                &workspace.backend,
                camera_step,
                step_factor,
                assembly.point_model_reduction,
                run.damping(),
                point_damping_norm,
            );
            let predicted_reduction = model_reduction - held_energy;
            let reduction = current_cost - candidate_cost;
            let core = &workspace.core;
            let step = TrialStep {
                cost: current_cost,
                reduction,
                predicted_reduction,
                gradient_reduction: 2.0 * assembly.point_model_reduction
                    - core
                        .gradient
                        .iter()
                        .zip(&core.step)
                        .map(|(gradient, step)| gradient * step)
                        .sum::<f64>()
                    + held_gradient_step,
                held_energy,
            };
            let is_target = stage_index == target_stage;
            if run.accept_gain(reduction, model_reduction) {
                poses.copy_from_slice(&workspace.core.candidate_poses);
                points.copy_from_slice(&workspace.core.candidate_points);
                if let Some(candidates) = &workspace.lenses {
                    lenses.copy_from_slice(&candidates.candidates);
                }
                // A failed retained attempt described the previous state. Once any step is
                // accepted, the next iteration attempts retained Schur on the new state,
                // whatever its damping, instead of pinning every later iteration of the stage
                // to a direct step.
                failed_retained_lambda = None;
                run.record_accepted(relative_step(step, cost_floor), is_target);
                let candidate_convergence = is_target
                    .then(|| tolerances.accepted_step_converged(step, cost_floor))
                    .flatten();
                if is_target {
                    let converged = match camera_step {
                        CameraStep::Iterative(result)
                            if candidate_convergence.is_some()
                                && result.relative_residual > iterative_convergence_tolerance =>
                        {
                            confirm_iterative_convergence = true;
                            run.certify_convergence(None)
                        }
                        CameraStep::Iterative(_)
                        | CameraStep::Direct
                        | CameraStep::DirectFallback(_) => {
                            confirm_iterative_convergence = false;
                            run.certify_convergence(candidate_convergence)
                        }
                    };
                    if converged {
                        if let CameraStep::Iterative(result) = camera_step {
                            convergence_confirmation_relative_residual =
                                Some(result.relative_residual);
                        }
                        break 'optimization;
                    }
                }
            } else if is_target
                && let Some(convergence) = tolerances.rejected_step_converged(step, cost_floor)
            {
                // A step lost in the rounding of the cost ends the solve at the current state,
                // once an iterative step was solved to the confirmation tolerance.
                match camera_step {
                    CameraStep::Iterative(result)
                        if result.relative_residual > iterative_convergence_tolerance =>
                    {
                        confirm_iterative_convergence = true;
                    }
                    CameraStep::Iterative(_)
                    | CameraStep::Direct
                    | CameraStep::DirectFallback(_) => {
                        run.certify_convergence(Some(convergence));
                        if let CameraStep::Iterative(result) = camera_step {
                            convergence_confirmation_relative_residual =
                                Some(result.relative_residual);
                        }
                        break 'optimization;
                    }
                }
            }
        }
    }

    let model = source.model(lenses);
    let final_gauge = GaugeState::new(gauge, poses).with_baseline(rho0);
    // Exact diagnostics use a fresh f64 assembly, whatever precision the retained steps used, so
    // a rounded cross-row cache cannot add curvature to a null direction and certify its rank.
    let final_assembly = assemble_sparse(
        model,
        poses,
        points,
        final_gauge,
        options.loss,
        noise,
        0.0,
        !workspace.core.exact_camera_rank_diagnostics,
        fixed,
        priors,
        workspace,
    );
    // The final assembly is the last to read the retained rows: a single-use workspace frees them
    // before the rank certificate reserves its factor.
    if workspace.core.single_use {
        workspace.core.point_inverse_cross_values.release();
    }
    let expected_gauge_nullity = if explicit_pose_masks {
        // Explicit masks are the chart: they hold what the caller's gauge plan fixes, so the
        // expected nullity is zero and any remaining null direction belongs to requested
        // coordinates.
        0
    } else {
        schur::expected_gauge_nullity(gauge, poses, points, fixed, priors)
    };
    let camera_rank = if !workspace.core.exact_camera_rank_diagnostics {
        SparseCameraRankAssessment::NotAssessed
    } else if final_assembly.valid {
        // A single-use workspace reserves its factor storage here, once the retained rows are
        // freed.
        if workspace.core.single_use
            && let Err(error) = workspace.core.ensure_factor_storage()
        {
            return Err(error);
        }
        certify_camera_rank(&mut workspace.core, poses, expected_gauge_nullity)
    } else {
        SparseCameraRankAssessment::RankDeficientOrIndefinite
    };
    let diagnostics = SparseBundleAdjustmentDiagnostics {
        pose_dimension: dimension,
        reduced_nonzero_count: workspace.reduced_nonzero_count(),
        pose_rank: camera_rank,
        weak_point_count: final_assembly.weak_point_count,
        minimum_point_hessian_reciprocal_condition_number: final_assembly.minimum_point_rcond,
        minimum_reduced_diagonal: final_assembly.minimum_reduced_diagonal,
        maximum_reduced_diagonal: final_assembly.maximum_reduced_diagonal,
        damping_floor_clamp_count: final_assembly.damping_floor_clamp_count,
    };
    let status = run.status(diagnostics.is_well_constrained());
    // A singular undamped point or camera block invalidates observability, not necessarily the
    // objective at the accepted state.
    let (final_cost, final_rmse) = if final_assembly.valid {
        final_assembly
            .objective_metrics(model.observation_count())
            .unwrap_or((f64::INFINITY, f64::INFINITY))
    } else {
        let (observation_cost, final_rmse) =
            schur::metrics(model, poses, points, options.loss, noise);
        let final_cost = observation_cost
            + schur::prior_cost(model, poses, points, priors).unwrap_or(f64::INFINITY);
        (final_cost, final_rmse)
    };
    let gradient_inf_norm = if final_assembly.valid {
        final_assembly.scaled_gradient_inf_norm
    } else {
        let core = &workspace.core;
        schur::unreduced_scaled_gradient_inf_norm(
            schur::BaProblemView {
                model,
                poses,
                points,
                fixed,
                priors,
            },
            schur::LinearizationPolicy {
                gauge: final_gauge,
                loss: options.loss,
                noise,
                damping: 0.0,
                prior_sqrt_scale: 1.0,
            },
            dimension,
            core.layout.variable_layout(&core.signature),
        )
    };
    #[cfg(feature = "parallel")]
    let noninvertible_measurement_count = workspace
        .backend
        .install_parallel(|| model.noninvertible_measurement_count_parallel())
        .unwrap_or_else(|| model.noninvertible_measurement_count());
    #[cfg(not(feature = "parallel"))]
    let noninvertible_measurement_count = model.noninvertible_measurement_count();
    let (initial_cost, initial_rmse) = initial_metrics.unwrap_or((f64::INFINITY, f64::INFINITY));

    Ok(SparseBundleAdjustmentReport {
        loss: options.loss,
        status,
        scale_gauge: gauge,
        camera_pose_variables: workspace.camera_pose_variables(),
        fixed_baseline,
        pose_count: poses.len(),
        point_count: points.len(),
        observation_count: model.observation_count(),
        noninvertible_measurement_count,
        iteration_count: run.iterations(),
        accepted_step_count: run.accepted_steps(),
        rejected_step_count: run.rejected_steps(),
        step_rejections: run.rejections(),
        initial_cost,
        final_cost,
        initial_rmse,
        final_rmse,
        gradient_inf_norm,
        step_norm: run.step_norm(),
        initial_damping: workspace.core.initial_damping,
        final_damping: run.damping(),
        last_gain_ratio: run.last_gain_ratio(),
        camera_solve_quality: camera_solve_statistics.quality(workspace.camera_solver()),
        retained_camera_steps: camera_solve_statistics.accepted_steps,
        direct_fallback_steps: camera_solve_statistics.fallback_steps,
        iterative_retry_steps: camera_solve_statistics.retry_steps,
        unavailable_direct_fallback_steps: camera_solve_statistics
            .unavailable_direct_fallback_steps,
        retained_inner_iterations: camera_solve_statistics.terms,
        maximum_retained_relative_residual: camera_solve_statistics.maximum_relative_residual,
        convergence_confirmation_relative_residual,
        maximum_rejected_iterative_relative_residual: camera_solve_statistics
            .maximum_rejected_relative_residual,
        diagnostics,
        execution_decision: workspace.execution_decision(),
        solver_working_set_bytes: workspace.solver_specific_working_set_bytes(),
    })
}
