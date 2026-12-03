// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The camera step of one LM iteration: the direct solve, or a retained PCG attempt with its
//! exact fallback, and the linear-solve evidence of one solve.
//!
//! ```text
//! direct workspace  ->  LLT of the assembled system
//! retained workspace, at or below the damping of an attempt that failed since the last
//! accepted step
//!                   ->  materialize the retained system, LLT  ->  direct step
//! retained attempt  ->  PCG on the retained operator
//!   accepted  ->  iterative step
//!   rejected  ->  no fallback configured        ->  retry with more damping
//!                 direct storage unavailable    ->  rejected step, reported
//!                 materialize the system, LLT   ->  direct fallback step
//! ```
//!
//! Every direct step of a retained workspace solves the system its retained state gives at the
//! current state and damping: the blocks and edges, and the point coupling from the cached rows,
//! column-owned on the operator's pool when it has one and serially otherwise, or from rows
//! recomputed at the current state.

use super::api::{SparseBundleAdjustmentError, SparseCameraSolveQuality, SparseCameraSolver};
use super::direct::{factor_camera_system, solve_factored_camera_system};
use super::retained::{RecomputedSchurContext, RejectedSchurSolve, SchurAttempt, SchurSolve};
use super::workspace::{SparseBackend, SparseWorkspace, SparseWorkspaceCore};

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
    /// A single-use workspace could not reserve its factor storage for a direct step: the solve
    /// fails with this error.
    StorageUnavailable(SparseBundleAdjustmentError),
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

/// The direct camera step of the materialized system, or its rejection. A single-use workspace
/// reserves its factor storage here, right before its first factorization.
fn direct_camera_step(core: &mut SparseWorkspaceCore) -> CameraStepOutcome {
    if core.single_use
        && let Err(error) = core.ensure_factor_storage()
    {
        return CameraStepOutcome::StorageUnavailable(error);
    }
    if solve_direct_camera_step(core) {
        CameraStepOutcome::Step(CameraStep::Direct)
    } else {
        CameraStepOutcome::Rejected
    }
}

/// Solve the camera step of the system assembled at `context` into `workspace.core.step`: by PCG
/// when `attempt_retained`, to `relative_tolerance` when it confirms a convergence an earlier
/// step met, and by LLT otherwise.
pub(super) fn solve_camera_step(
    context: RecomputedSchurContext<'_>,
    workspace: &mut SparseWorkspace,
    attempt_retained: bool,
    relative_tolerance: Option<f64>,
) -> CameraStepOutcome {
    let SparseWorkspace { core, backend, .. } = &mut *workspace;
    let retained = match backend {
        SparseBackend::Retained(retained) if attempt_retained => retained,
        SparseBackend::Direct(_) => return direct_camera_step(core),
        SparseBackend::Retained(_) => {
            return match materialize_retained_schur(context, workspace) {
                Ok(true) => direct_camera_step(&mut workspace.core),
                Ok(false) | Err(_) => CameraStepOutcome::Rejected,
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
            // A retained-only workspace keeps exact storage lazy. If the direct fallback storage,
            // or the materializer of cached rows on a pool, cannot be prepared after an earlier
            // accepted step, reject this linear attempt and report it instead of returning a
            // non-atomic error after mutating caller state.
            match materialize_retained_schur(context, workspace) {
                Ok(true) => match direct_camera_step(&mut workspace.core) {
                    CameraStepOutcome::Step(_) => {
                        CameraStepOutcome::Step(CameraStep::DirectFallback(evidence))
                    }
                    outcome => outcome,
                },
                Ok(false) => CameraStepOutcome::Rejected,
                Err(_) => CameraStepOutcome::DirectFallbackUnavailable(evidence),
            }
        }
    }
}

/// Materialize the system the retained state of `workspace` gives at `context` into its direct
/// storage, for a direct step (module docs); false when the system is not finite or the workspace
/// has no retained operator, and an error when the storage of the step cannot be prepared.
pub(super) fn materialize_retained_schur(
    context: RecomputedSchurContext<'_>,
    workspace: &mut SparseWorkspace,
) -> Result<bool, SparseBundleAdjustmentError> {
    workspace.ensure_direct_step_storage()?;
    let SparseWorkspace { core, backend, .. } = workspace;
    let SparseBackend::Retained(retained) = backend else {
        return Ok(false);
    };
    Ok(retained.materialize_schur(context, core))
}
