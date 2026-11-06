// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The camera step of one LM iteration: the direct solve, or a retained PCG attempt with its
//! exact fallback, and the linear-solve evidence of one solve.
//!
//! ```text
//! direct workspace, or retained attempt off  ->  LLT of the materialized system
//! retained attempt  ->  PCG on the retained operator
//!   accepted  ->  iterative step
//!   rejected  ->  no fallback configured        ->  retry with more damping
//!                 direct storage unavailable    ->  rejected step, reported
//!                 materialize the system, LLT   ->  direct fallback step
//! ```

use super::api::{SparseBundleAdjustmentError, SparseCameraSolveQuality, SparseCameraSolver};
use super::assembly::assemble_sparse;
use super::direct::{factor_camera_system, solve_factored_camera_system};
use super::quirks::{PredictionArm, RetainedDirect};
use super::retained::{RecomputedSchurContext, RejectedSchurSolve, SchurAttempt, SchurSolve};
use super::workspace::{SparseBackend, SparseWorkspace, SparseWorkspaceCore};
use crate::kernel::multi_view::{BundleAdjustmentPriors, FixedVariableBlocks};

/// How the camera step of one LM iteration was solved.
#[derive(Clone, Copy)]
pub(super) enum CameraStep {
    /// Exact LLT of the materialized reduced system.
    Direct,
    /// Retained Schur-PCG within its residual bound.
    Iterative(SchurSolve),
    /// Exact LLT replacing the rejected retained attempt it carries.
    DirectFallback(RejectedSchurSolve),
}

/// The camera step of one LM iteration, or why it has none.
pub(super) enum CameraStepOutcome {
    /// A camera step for the candidate.
    Step(CameraStep),
    /// The linear solve failed.
    Rejected,
    /// The retained attempt failed and the workspace has no direct fallback, so LM retries with
    /// more damping.
    IterativeRetry(RejectedSchurSolve),
    /// The retained attempt failed and the storage of its direct fallback was unavailable.
    DirectFallbackUnavailable(RejectedSchurSolve),
}

/// Linear camera-step evidence accumulated over one solve.
#[derive(Default)]
pub(super) struct CameraSolveStatistics {
    pub(super) accepted_steps: usize,
    pub(super) fallback_steps: usize,
    pub(super) retry_steps: usize,
    pub(super) unavailable_direct_fallback_steps: usize,
    /// PCG iterations, rejected attempts included.
    pub(super) terms: usize,
    pub(super) maximum_relative_residual: Option<f64>,
    pub(super) maximum_rejected_relative_residual: Option<f64>,
}

impl CameraSolveStatistics {
    pub(super) fn accept(&mut self, result: SchurSolve) {
        self.accepted_steps += 1;
        self.terms += result.terms;
        self.record_residual(result.relative_residual);
    }

    pub(super) fn fallback(&mut self, evidence: RejectedSchurSolve) {
        self.fallback_steps += 1;
        self.record_rejection(evidence);
    }

    pub(super) fn retry(&mut self, evidence: RejectedSchurSolve) {
        self.retry_steps += 1;
        self.record_rejection(evidence);
    }

    pub(super) fn unavailable_fallback(&mut self, evidence: RejectedSchurSolve) {
        self.unavailable_direct_fallback_steps += 1;
        self.record_rejection(evidence);
    }

    fn record_rejection(&mut self, evidence: RejectedSchurSolve) {
        self.terms += evidence.terms;
        if let Some(residual) = evidence.relative_residual {
            self.record_residual(residual);
            self.maximum_rejected_relative_residual = Some(
                self.maximum_rejected_relative_residual
                    .map_or(residual, |maximum| maximum.max(residual)),
            );
        }
    }

    fn record_residual(&mut self, residual: f64) {
        self.maximum_relative_residual = Some(
            self.maximum_relative_residual
                .map_or(residual, |maximum| maximum.max(residual)),
        );
    }

    pub(super) fn quality(&self, solver: SparseCameraSolver) -> SparseCameraSolveQuality {
        if solver == SparseCameraSolver::DirectLlt
            || (self.accepted_steps == 0 && self.fallback_steps == 0)
        {
            SparseCameraSolveQuality::Direct
        } else if self.fallback_steps > 0 {
            SparseCameraSolveQuality::IterativeSchurWithDirectFallback
        } else {
            SparseCameraSolveQuality::ResidualBoundedIterativeSchur
        }
    }
}

/// Factor the materialized reduced camera system and solve it for the camera step; false when
/// the factorization or the solve fails.
pub(super) fn solve_direct_camera_step(core: &mut SparseWorkspaceCore) -> bool {
    factor_camera_system(core) && solve_factored_camera_system(core)
}

/// Solve the camera step of the system assembled at `context` with `damping`, into
/// `workspace.core.step`: by the retained solver when `attempt_retained`, to
/// `relative_tolerance` when PCG confirms a convergence candidate.
pub(super) fn solve_camera_step(
    context: RecomputedSchurContext<'_>,
    fixed: FixedVariableBlocks<'_>,
    priors: BundleAdjustmentPriors<'_>,
    workspace: &mut SparseWorkspace,
    damping: f64,
    attempt_retained: bool,
    relative_tolerance: Option<f64>,
) -> CameraStepOutcome {
    let SparseWorkspace { core, backend, .. } = &mut *workspace;
    let retained = match backend {
        SparseBackend::Retained(retained) if attempt_retained => retained,
        SparseBackend::Retained(_) | SparseBackend::Direct(_) => {
            return if solve_direct_camera_step(core) {
                CameraStepOutcome::Step(CameraStep::Direct)
            } else {
                CameraStepOutcome::Rejected
            };
        }
    };
    match retained.solve(context, core, relative_tolerance) {
        SchurAttempt::Accepted(result) => {
            retained.copy_step_to(&mut core.step);
            CameraStepOutcome::Step(CameraStep::Iterative(result))
        }
        SchurAttempt::Rejected(evidence) => {
            if !core.iterative_direct_fallback {
                return CameraStepOutcome::IterativeRetry(evidence);
            }
            // A retained-only workspace keeps exact storage lazy. If the direct fallback storage
            // cannot be prepared after an earlier accepted step, reject this linear attempt and
            // report it instead of returning a non-atomic error after mutating caller state.
            match materialize_fallback(context, fixed, priors, damping, workspace) {
                Ok(true) if solve_direct_camera_step(&mut workspace.core) => {
                    CameraStepOutcome::Step(CameraStep::DirectFallback(evidence))
                }
                Ok(_) => CameraStepOutcome::Rejected,
                Err(_) => CameraStepOutcome::DirectFallbackUnavailable(evidence),
            }
        }
    }
}

/// Materialize the direct system of a retained workspace for its exact fallback; false when the
/// system is not finite.
///
/// The retained state gives the system, cached rows and, for self-calibration, recomputed ones;
/// calibrated recomputed rows reassemble fresh `f64` Schur terms at `context` instead.
fn materialize_fallback(
    context: RecomputedSchurContext<'_>,
    fixed: FixedVariableBlocks<'_>,
    priors: BundleAdjustmentPriors<'_>,
    damping: f64,
    workspace: &mut SparseWorkspace,
) -> Result<bool, SparseBundleAdjustmentError> {
    workspace.ensure_direct_storage()?;
    let column_owned = matches!(
        workspace.quirks().retained_direct,
        RetainedDirect::ColumnOwned
    );
    let SparseWorkspace { core, backend, .. } = &mut *workspace;
    let SparseBackend::Retained(retained) = backend else {
        return Ok(false);
    };
    if !(column_owned && retained.uses_recomputed_cross_rows()) {
        return Ok(retained.materialize_schur(context, core, column_owned));
    }
    let RecomputedSchurContext {
        model,
        poses,
        points,
        gauge,
        loss,
        noise,
    } = context;
    Ok(assemble_sparse(
        model, poses, points, gauge, loss, noise, damping, false, fixed, priors, workspace,
    )
    .valid)
}

/// Materialize the cached retained rows of a calibrated workspace into its direct storage.
#[cfg(test)]
pub(super) fn materialize_retained_schur(
    context: RecomputedSchurContext<'_>,
    workspace: &mut SparseWorkspace,
) -> Result<bool, SparseBundleAdjustmentError> {
    workspace.ensure_direct_storage()?;
    let SparseWorkspace { core, backend, .. } = workspace;
    let SparseBackend::Retained(retained) = backend else {
        return Ok(false);
    };
    Ok(retained.materialize_schur(context, core, true))
}

/// The retained backend's damped model reduction of an iterative camera step, in the form
/// `prediction` gives: the operator applied to the step again, or the product PCG leaves.
pub(super) fn retained_damped_reduction(
    prediction: PredictionArm,
    context: RecomputedSchurContext<'_>,
    point_model_reduction: f64,
    core: &SparseWorkspaceCore,
    backend: &mut SparseBackend,
) -> Option<f64> {
    let SparseBackend::Retained(retained) = backend else {
        return None;
    };
    match prediction {
        PredictionArm::QuadraticForm => {
            retained.reapplied_reduction(context, core, &core.step, point_model_reduction)
        }
        PredictionArm::HalfGradient => {
            retained.solve_product_reduction(&core.gradient, point_model_reduction, &core.step)
        }
    }
}
