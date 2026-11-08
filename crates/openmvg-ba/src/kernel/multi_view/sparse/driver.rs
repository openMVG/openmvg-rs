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
//!    masks against its lens groups, which a calibrated workspace checked at construction; then
//!    the sensors of a rig;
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
use super::assembly::assemble_sparse_without;
use super::camera_step::{CameraSolveStatistics, CameraStep, CameraStepOutcome, solve_camera_step};
use super::candidate::{
    CandidateInputs, EvaluatedCandidate, PointStepScratch, evaluate_candidate, visit_held_points,
    visit_vetoing_points,
};
use super::deactivation::{Returned, SolveState, StateView, objective};
use super::direct::{certify_camera_rank, sensor_marginals};
use super::prediction::model_reduction;
use super::retained::RecomputedSchurContext;
use super::stop::{StopTolerances, TrialStep, cost_floor, relative_step};
use super::workspace::{RigBuffers, SparseWorkspace, SparseWorkspaceCore};
use crate::kernel::RelativePose;
use crate::kernel::multi_view::model::{ObservationModel, SensorState};
use crate::kernel::multi_view::schur::{self, GaugeState};
use crate::kernel::multi_view::self_calibration::{
    RadialCamera, SelfCalibratingMeasurements, radial_model,
};
use crate::kernel::multi_view::{
    BundleAdjustmentBlock, BundleAdjustmentPriors, FixedVariableBlocks,
    MultiViewBundleAdjustmentError, MultiViewMeasurements, ScaleGauge, optimizer, validation,
};
use crate::numerics::refine::nonlinear::{
    LmRunState, Stage, StepRejection, final_stage_index, stages,
};
use crate::numerics::refine::{ConvergenceCriterion, NoiseModel, Options};

/// Upper bound on the relative PCG residual, in the solve's stop measure, that confirms a
/// convergence an iterative step met. The solve tightens it to `√relative_cost` when smaller: the
/// error of the quadratic model is second order in the linear residual.
const MAXIMUM_ITERATIVE_CONVERGENCE_RELATIVE_TOLERANCE: f64 = 1e-6;

/// Whether a solve of `options` runs a warm-up stage before its final loss stage: the L2 warm-up
/// of a Cauchy loss, unless the solve resumes, which runs the final stage alone.
pub(super) fn runs_warm_up(options: Options, resumes: bool) -> bool {
    let schedule = stages(options);
    !resumes
        && schedule[..final_stage_index(&schedule)]
            .iter()
            .any(|stage| stage.max_iterations > 0)
}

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
    pub(super) fn model<'b>(self, lenses: &'b [RadialCamera]) -> ObservationModel<'b>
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
    /// The body-to-sensor transforms the views are seen through; empty without sensors.
    pub(super) sensors: &'a mut [RelativePose],
}

/// `model` at the sensor state `state`, or as it is without sensors.
fn at_sensors<'b>(model: ObservationModel<'b>, state: &'b SensorState<'b>) -> ObservationModel<'b> {
    if model.has_sensors() {
        model.with_sensors(state)
    } else {
        model
    }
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
    workspace.install(|workspace| {
        // The view poses of a rig leave the workspace for the solve, so the models of the current
        // and the candidate state can borrow them while the solve uses the workspace.
        let mut rig = workspace.rig.take();
        let report = refine_in_place(state, problem, workspace, rig.as_mut(), options);
        workspace.rig = rig;
        report
    })
}

/// [`refine`] on the calling thread, with the view poses `rig` of a workspace with sensors.
fn refine_in_place(
    state: BundleState<'_>,
    problem: SparseProblem<'_>,
    workspace: &mut SparseWorkspace,
    rig: Option<&mut RigBuffers>,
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
        sensors,
    } = state;
    let model = source.model(lenses);
    // A rig's sensors are checked, then composed with the poses once per state: every model of
    // the solve reads each view's pose from its state's composition.
    if model.has_sensors() != rig.is_some() {
        return Err(SparseBundleAdjustmentError::TopologyMismatch);
    }
    let mut no_rig = RigBuffers::default();
    let RigBuffers {
        view_cameras,
        candidate_view_cameras,
        candidate_sensors,
    } = rig.unwrap_or(&mut no_rig);
    let free_sensors = workspace.core.signature.free_sensors();
    if !free_sensors.is_empty() && free_sensors.len() != sensors.len() {
        return Err(SparseBundleAdjustmentError::TopologyMismatch);
    }
    if model.has_sensors() {
        model
            .with_sensors(&SensorState {
                sensors,
                view_cameras: &[],
            })
            .validate_sensors()?;
        if candidate_sensors.len() != sensors.len() {
            candidate_sensors.clear();
            candidate_sensors.extend_from_slice(sensors);
        }
        model.compose_view_cameras(poses, sensors, view_cameras);
    }
    let rig_views = model.has_sensors();
    let start = SensorState {
        sensors,
        view_cameras,
    };
    let model = at_sensors(model, &start);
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
    // A free sensor's depth follows the cameras'.
    model.camera_depths(
        poses,
        points,
        &mut core.camera_depths,
        &mut core.camera_depth_counts,
    );
    let mut schedule = stages(options);
    if workspace.core.resumes {
        let target = final_stage_index(&schedule);
        schedule = schedule.map(|stage| Stage {
            max_iterations: 0,
            ..stage
        });
        schedule[target].max_iterations = options.max_iterations;
    }
    let reuse_initial_assembly = schedule
        .iter()
        .find(|stage| stage.max_iterations > 0)
        .is_some_and(|stage| stage.loss == options.loss);
    let mut initial_metrics = None;
    if !reuse_initial_assembly {
        let (observation_cost, initial_rmse) =
            schur::metrics(model, poses, points, options.loss, noise, &[]);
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
    // Descent bounds each stage's own loss, and nothing across stages: after the L2 warm-up of a
    // Cauchy loss, or with points out of the objective, the end can cost more than the input in
    // the loss the solve minimizes. Such a solve keeps a copy of its input to return to; the
    // first solve that needs the copy reserves it, unless the workspace reserved it already
    // (`SparseWorkspace::with_input_copy_for`, `SparseWorkspace::with_point_deactivation`).
    let warm_up = runs_warm_up(options, workspace.core.resumes);
    let keeps_input = warm_up || workspace.core.deactivation.is_some();
    // The final stage's cost at the current iterate, as its last linearization or accepted
    // candidate scored it: the end's cost, once the loop is done.
    let mut final_stage_cost = None;
    if keeps_input {
        let state = StateView {
            poses,
            points,
            lenses,
            sensors,
            view_cameras,
        };
        let core = &mut workspace.core;
        if core.input.is_none() {
            let input = SolveState::try_for(state)
                .ok_or(SparseBundleAdjustmentError::NumericalWorkspaceAllocation)?;
            let decision = &mut core.execution_decision;
            for bytes in [
                &mut decision.selected_workspace_bytes,
                &mut decision.budgeted_workspace_bytes,
            ] {
                *bytes = bytes.saturating_add(input.bytes());
            }
            core.input = Some(input);
        }
        if let Some(input) = core.input.as_mut() {
            input.copy_from(state);
        }
    }
    // In-solve deactivation, when the workspace enables it, runs on storage that leaves the
    // workspace for the solve and comes back before the report.
    let mut deactivation = workspace.core.deactivation.take();
    let mut inactive = Vec::new();
    if let Some(deactivation) = deactivation.as_mut() {
        deactivation.reset(model, fixed, workspace.core.layout.camera_dimensions());
        inactive = std::mem::take(&mut deactivation.inactive);
    }

    // The rounds: the schedule, then at most one warm round after a reactivation.
    let mut round_schedule = schedule;
    let mut reactivated = false;
    'rounds: loop {
        'optimization: for (stage_index, stage) in round_schedule.into_iter().enumerate() {
            if stage_index == target_stage
                && !reactivated
                && let Some(deactivation) = deactivation.as_mut()
            {
                let state = StateView {
                    poses,
                    points,
                    lenses,
                    sensors,
                    view_cameras,
                };
                deactivation.begin_final_stage(state);
            }
            let mut failed_retained_lambda: Option<f64> = None;
            let mut confirm_iterative_convergence = false;
            for _ in 0..stage.max_iterations {
                run.begin_iteration();
                let gauge_state = GaugeState::new(gauge, poses)
                    .with_scene_length(scene_length)
                    .with_baseline(rho0);
                let now = SensorState {
                    sensors,
                    view_cameras,
                };
                let model = at_sensors(source.model(lenses), &now);
                let context = RecomputedSchurContext {
                    model,
                    poses,
                    points,
                    gauge: gauge_state,
                    loss: stage.loss,
                    noise,
                    inactive_points: &inactive,
                };
                let retain_schur = workspace.camera_solver() == SparseCameraSolver::IterativeSchur;
                // At or below the damping of a retained attempt that failed since the last
                // accepted step, a retained workspace retries with a direct step from its retained
                // state.
                let attempt_retained = retain_schur
                    && failed_retained_lambda.is_none_or(|failed| run.damping() > failed);
                let assembly = assemble_sparse_without(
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
                    &inactive,
                    workspace,
                );
                if initial_metrics.is_none() {
                    initial_metrics = assembly
                        .objective_metrics(schur::active_observation_count(model, &inactive));
                }
                if !assembly.valid {
                    run.reject_failure(StepRejection::Linearization);
                    continue;
                }
                let current_cost = assembly.cost;
                if stage_index == target_stage {
                    final_stage_cost = Some(current_cost);
                }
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
                        workspace.core.deactivation = deactivation.map(|mut deactivation| {
                            deactivation.inactive = inactive;
                            deactivation
                        });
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
                    (sensors, candidate_sensors),
                );
                // A rig's candidate views follow its candidate poses and sensors.
                if rig_views {
                    model.compose_view_cameras(
                        &workspace.core.candidate_poses,
                        candidate_sensors,
                        candidate_view_cameras,
                    );
                }
                let route = workspace.candidate_route();
                let candidate_state = SensorState {
                    sensors: candidate_sensors,
                    view_cameras: candidate_view_cameras,
                };
                let candidate_model = at_sensors(source.model(route.lenses), &candidate_state);
                let inputs = CandidateInputs {
                    current: context,
                    candidate_model,
                    damping: run.damping(),
                    fixed_points: fixed.points,
                    priors,
                };
                let candidate = evaluate_candidate(route.core, inputs, route.executor);
                let Some(EvaluatedCandidate {
                    point_damping_norm,
                    held_energy,
                    held_gradient_step,
                    cost: candidate_cost,
                }) = candidate
                else {
                    if let Some(deactivation) = deactivation.as_mut() {
                        let SparseWorkspace {
                            core,
                            lenses: candidates,
                            ..
                        } = &mut *workspace;
                        let candidate_lenses = candidates
                            .as_ref()
                            .map_or(&[][..], |lenses| lenses.candidates.as_slice());
                        let inputs = CandidateInputs {
                            current: context,
                            candidate_model: at_sensors(
                                source.model(candidate_lenses),
                                &candidate_state,
                            ),
                            damping: run.damping(),
                            fixed_points: fixed.points,
                            priors,
                        };
                        visit_vetoing_points(core, &inputs, |point| {
                            deactivation.offer(point, context, fixed, priors);
                        });
                        let state = StateView {
                            poses,
                            points,
                            lenses,
                            sensors,
                            view_cameras,
                        };
                        if deactivation.deactivate_selected(model, &mut inactive, state) {
                            deactivation.vetoed = true;
                            continue;
                        }
                    }
                    run.reject_failure(StepRejection::Candidate);
                    continue;
                };
                // The gain ratio reads the model's reduction for the step it solved, every point
                // at its conditional step, so a step that holds points raises the damping until
                // they can move; the applied step's own ratio would lower it. The stop tests read
                // the applied step's reduction: the model's, less the held energy.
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
                if let Some(deactivation) = deactivation.as_mut()
                    && !run.would_accept(reduction, model_reduction)
                {
                    let inputs = CandidateInputs {
                        current: context,
                        candidate_model: model,
                        damping: run.damping(),
                        fixed_points: fixed.points,
                        priors,
                    };
                    visit_held_points(&workspace.core, &inputs, |point| {
                        deactivation.offer(point, context, fixed, priors);
                    });
                    let state = StateView {
                        poses,
                        points,
                        lenses,
                        sensors,
                        view_cameras,
                    };
                    if deactivation.deactivate_selected(model, &mut inactive, state) {
                        continue;
                    }
                }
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
                    if rig_views {
                        sensors.copy_from_slice(candidate_sensors);
                        std::mem::swap(view_cameras, candidate_view_cameras);
                    }
                    // A failed retained attempt described the previous state: the next iteration
                    // attempts retained Schur on the new state, whatever its damping.
                    failed_retained_lambda = None;
                    run.record_accepted(relative_step(step, cost_floor), is_target);
                    if is_target {
                        final_stage_cost = Some(candidate_cost);
                    }
                    let candidate_convergence = is_target
                        .then(|| tolerances.accepted_step_converged(step, cost_floor))
                        .flatten();
                    if is_target {
                        let converged = match camera_step {
                            CameraStep::Iterative(result)
                                if candidate_convergence.is_some()
                                    && result.relative_residual
                                        > iterative_convergence_tolerance =>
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
        // The deactivated points that reach their conditional minimum at the final cameras and
        // are not weak there come back for one warm round of the final stage, which takes no
        // point out.
        if reactivated {
            break 'rounds;
        }
        let Some(deactivation) = deactivation.as_mut() else {
            break 'rounds;
        };
        if !deactivation.reactivates || deactivation.deactivated().is_empty() {
            break 'rounds;
        }
        let SparseWorkspaceCore {
            signature,
            layout,
            cross,
            active_parameters,
            parameter_marks,
            ..
        } = &mut workspace.core;
        let end = SensorState {
            sensors,
            view_cameras,
        };
        let came_back = deactivation.reactivate(
            at_sensors(source.model(lenses), &end),
            poses,
            points,
            GaugeState::new(gauge, poses)
                .with_scene_length(scene_length)
                .with_baseline(rho0),
            schedule[target_stage].loss,
            noise,
            layout.variable_layout(signature),
            PointStepScratch {
                cross,
                active_parameters,
                parameter_marks,
            },
            &mut inactive,
        );
        if !came_back {
            break 'rounds;
        }
        // The warm round takes the iterations the schedule left, but at least
        // `quarantine::RESOLVE_ITERATIONS`, the budget of the native adjuster's warm-started
        // re-solve: after a schedule that used its whole budget the points that came back still
        // need iterations with the cameras, so one solve runs at most `max_iterations + 8`. Its
        // outcome decides the status: the convergence the schedule certified is withdrawn, and a
        // warm round that does not converge ends the solve with MaxIterations (Stalled if the
        // final stage never accepted a step).
        reactivated = true;
        run.certify_convergence(None);
        convergence_confirmation_relative_residual = None;
        round_schedule = schedule.map(|stage| Stage {
            max_iterations: 0,
            ..stage
        });
        round_schedule[target_stage].max_iterations = options
            .max_iterations
            .saturating_sub(run.iterations())
            .max(crate::quarantine::RESOLVE_ITERATIONS.min(options.max_iterations));
    }

    // A solve with a copy of its input returns the state it ended at only when that state costs
    // no more than the input in its loss, over the points it keeps, and, when a point left its
    // objective, no more than the iterate before the first deactivation of the final stage.
    // Otherwise it returns that iterate when it costs no more than the input, every point back
    // in its objective but those that left during the warm-up, and the input otherwise, every
    // point back; such a solve did not converge.
    if keeps_input && let Some(input) = workspace.core.input.as_ref() {
        let end = StateView {
            poses,
            points,
            lenses,
            sensors,
            view_cameras,
        };
        let returned = match deactivation.as_ref() {
            Some(deactivation) if deactivation.left() => deactivation.returned(
                source,
                end,
                input.view(),
                &inactive,
                options.loss,
                noise,
                priors,
            ),
            // With every point in the objective throughout, a solve without a warm-up descended
            // from its input in its own loss: its end costs no more.
            _ if !warm_up => Returned::End,
            // After a warm-up, the end costs what the final stage last scored it, and the input
            // what the solve scored before its first iteration, both over every point.
            _ => {
                let cost = |state| objective(source, state, |_| true, options.loss, noise, priors);
                let end_cost = final_stage_cost.unwrap_or_else(|| cost(end));
                let input_cost =
                    initial_metrics.map_or_else(|| cost(input.view()), |(cost, _)| cost);
                if end_cost <= input_cost {
                    Returned::End
                } else {
                    Returned::Input
                }
            }
        };
        match (returned, deactivation.as_mut()) {
            (Returned::End, _) => {}
            (Returned::Before, Some(deactivation)) => deactivation.restore_before(
                poses,
                points,
                lenses,
                sensors,
                view_cameras,
                &mut inactive,
            ),
            (Returned::Before | Returned::Input, deactivation) => {
                // `Before` names a copy that only point deactivation takes.
                let input = input.view();
                poses.copy_from_slice(input.poses);
                points.copy_from_slice(input.points);
                lenses.copy_from_slice(input.lenses);
                sensors.copy_from_slice(input.sensors);
                view_cameras.copy_from_slice(input.view_cameras);
                if let Some(deactivation) = deactivation {
                    deactivation.bring_back_all(&mut inactive);
                }
            }
        }
        if !matches!(returned, Returned::End) {
            run.certify_convergence(None);
            convergence_confirmation_relative_residual = None;
        }
    }

    let end = SensorState {
        sensors,
        view_cameras,
    };
    let model = at_sensors(source.model(lenses), &end);
    let final_gauge = GaugeState::new(gauge, poses).with_baseline(rho0);
    // Exact diagnostics use a fresh f64 assembly, whatever precision the retained steps used, so
    // a rounded cross-row cache cannot add curvature to a null direction and certify its rank.
    let final_assembly = assemble_sparse_without(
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
        &inactive,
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
    workspace.core.sensor_covariances.clear();
    let camera_rank = if !workspace.core.exact_camera_rank_diagnostics {
        SparseCameraRankAssessment::NotAssessed
    } else if final_assembly.valid {
        // A single-use workspace reserves its factor storage here, once the retained rows are
        // freed.
        if workspace.core.single_use
            && let Err(error) = workspace.core.ensure_factor_storage()
        {
            workspace.core.deactivation = deactivation.map(|mut deactivation| {
                deactivation.inactive = inactive;
                deactivation
            });
            return Err(error);
        }
        let assessment = certify_camera_rank(&mut workspace.core, poses, expected_gauge_nullity);
        if matches!(assessment, SparseCameraRankAssessment::FullRank)
            && workspace.core.layout.has_free_sensors()
        {
            sensor_marginals(&mut workspace.core);
        }
        assessment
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
    // objective at the accepted state. Both branches measure the points still active, the
    // domain the final assembly sums.
    let (final_cost, final_rmse) = if final_assembly.valid {
        final_assembly
            .objective_metrics(schur::active_observation_count(model, &inactive))
            .unwrap_or((f64::INFINITY, f64::INFINITY))
    } else {
        let (observation_cost, final_rmse) =
            schur::metrics(model, poses, points, options.loss, noise, &inactive);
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
                inactive_points: &inactive,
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

    if let Some(mut deactivation) = deactivation {
        deactivation.inactive = inactive;
        workspace.core.deactivation = Some(deactivation);
    }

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
