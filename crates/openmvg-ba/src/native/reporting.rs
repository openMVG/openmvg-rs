// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Conversion of kernel reports and errors into the checked solve report.

use super::{NativePreflight, NativePreflightStatus};
use crate::kernel::multi_view::ScaleGauge;
use crate::kernel::multi_view::sparse::{
    SparseBundleAdjustmentReport, SparseCameraRankAssessment, SparseExecutionBackend,
};
use crate::numerics::refine::RefinementStatus;
use crate::{
    ConvergenceReason, LinearSolver, Observability, ObservabilityDiagnostics, SolveDiagnostics,
    SolveError, SolveReport, SolveStatus, StationarityAudit,
};

/// The solve error of a failed [`crate::Solution`] construction: a gauge that rounding keeps from
/// its requested precision is numerical, anything else internal.
pub(super) fn map_solution_error(error: crate::SolutionError) -> SolveError {
    match error {
        crate::SolutionError::GaugePrecisionLimited => SolveError::Numerical(error.to_string()),
        _ => SolveError::Internal(error.to_string()),
    }
}

/// The checked report of a kernel solve, with the observability details of the post-solve
/// `preflight` when one ran, else of the kernel's exact rank assessment.
pub(super) fn solve_report(
    report: &SparseBundleAdjustmentReport,
    preflight: Option<NativePreflight>,
) -> Result<SolveReport, SolveError> {
    let status = map_refinement_status(report.status);
    let observability =
        certified_observability(report.diagnostics.pose_rank, preflight, report.scale_gauge);
    let stationarity = StationarityAudit::try_from_fresh_zero_damping(report.gradient_inf_norm)
        .map_err(|error| SolveError::Numerical(error.to_string()))?;
    let mut diagnostics = SolveDiagnostics::new(
        report.accepted_step_count,
        report.rejected_step_count,
        stationarity,
        observability,
        report.diagnostics.weak_point_count,
        report.noninvertible_measurement_count,
    )
    .with_step_rejections(report.step_rejections)
    .with_linear_solver(linear_solver(report.execution_decision.selected_backend()));
    if let Some(details) = observability_details(
        preflight,
        observability,
        report.diagnostics.pose_dimension,
        report.diagnostics.weak_point_count,
    )? {
        diagnostics = diagnostics.with_observability_details(details);
    }
    // The kernel's RMSE averages over residual components, two per observation; the report's
    // averages over observations.
    SolveReport::try_new(
        status,
        report.iteration_count,
        report.initial_cost,
        report.final_cost,
        report.initial_rmse * 2.0_f64.sqrt(),
        report.final_rmse * 2.0_f64.sqrt(),
        diagnostics,
    )
    .map_err(|error| SolveError::Internal(error.to_string()))
}

/// The observability details of a solve whose certified `observability` is known: those of the
/// post-solve `preflight` when it ran and certified its track subset, else those of the exact
/// rank assessment of the final reduced camera system, of `reduced_dimension` coordinates with
/// `weak_point_count` weak points. A probe that did not certify its subset measured no rank: its
/// details are not reported, and the solve's own assessment supplies them when it ran.
pub(super) fn observability_details(
    preflight: Option<NativePreflight>,
    observability: Observability,
    reduced_dimension: usize,
    weak_point_count: usize,
) -> Result<Option<ObservabilityDiagnostics>, SolveError> {
    if let Some(preflight) = preflight {
        let pose_dimension = preflight.pose_dimension.ok_or_else(|| {
            SolveError::Internal("fixed-rotation probe omitted pose dimension".to_owned())
        })?;
        let probe_weak_point_count = preflight.weak_point_count.ok_or_else(|| {
            SolveError::Internal("fixed-rotation probe omitted weak-point count".to_owned())
        })?;
        let subset_certified = matches!(preflight.status, NativePreflightStatus::Proceed)
            && (!preflight.dense_observability_escalation
                || matches!(
                    observability,
                    Observability::FullRank | Observability::OnlyExpectedGauge
                ));
        if subset_certified {
            return ObservabilityDiagnostics::try_new(
                pose_dimension,
                pose_dimension,
                probe_weak_point_count,
            )
            .map(Some)
            .map_err(|error| SolveError::Internal(error.to_string()));
        }
    }
    Ok(assessed_observability_details(
        observability,
        reduced_dimension,
        weak_point_count,
    ))
}

/// Observability details from the exact rank assessment of a final reduced camera system of
/// `reduced` coordinates, for a solve that ran no fixed-rotation probe, such as one over angular
/// residuals, or whose probe did not certify its subset.
///
/// The reduced dimension drops the independent scale null that a free gauge leaves. `None` when
/// the assessment was disabled or the system is empty.
fn assessed_observability_details(
    observability: Observability,
    reduced: usize,
    weak_point_count: usize,
) -> Option<ObservabilityDiagnostics> {
    let (rank, dimension) = match observability {
        Observability::FullRank => (reduced, reduced),
        Observability::OnlyExpectedGauge => (reduced.checked_sub(1)?, reduced.checked_sub(1)?),
        Observability::RankDeficient => (0, reduced),
        Observability::NotAssessed => return None,
    };
    ObservabilityDiagnostics::try_new(rank, dimension, weak_point_count).ok()
}

/// The observability of a solve whose exact rank assessment is `rank`, or, when that did not run,
/// of its `post_solve_probe`, through the scale gauge the solve held, `gauge`, as the exact
/// assessment reads it: a solve that holds a baseline under [`crate::Gauge::Free`] has full rank.
pub(super) fn certified_observability(
    rank: SparseCameraRankAssessment,
    post_solve_probe: Option<NativePreflight>,
    gauge: ScaleGauge,
) -> Observability {
    let primary = match rank {
        SparseCameraRankAssessment::FullRank => Observability::FullRank,
        SparseCameraRankAssessment::OnlyExpectedScaleGauge => Observability::OnlyExpectedGauge,
        SparseCameraRankAssessment::RankDeficientOrIndefinite => Observability::RankDeficient,
        SparseCameraRankAssessment::NotAssessed => Observability::NotAssessed,
    };
    if !matches!(primary, Observability::NotAssessed) {
        return primary;
    }
    let Some(probe) = post_solve_probe else {
        return primary;
    };
    // The probe runs on the accepted geometry. Its selected tracks form a
    // positive-definite gauge-reduced Schur system; adding the omitted
    // positive-semidefinite track contributions cannot destroy that rank.
    let subset_certifies_full_reduced_rank = matches!(probe.status, NativePreflightStatus::Proceed)
        && !probe.dense_observability_escalation
        && probe.weak_point_count == Some(0);
    if !subset_certifies_full_reduced_rank {
        return primary;
    }
    match gauge {
        ScaleGauge::FixedBaseline { .. } => Observability::FullRank,
        ScaleGauge::Free => Observability::OnlyExpectedGauge,
    }
}

/// The public status of a kernel refinement status.
pub(super) fn map_refinement_status(status: RefinementStatus) -> SolveStatus {
    match status {
        RefinementStatus::Converged(reason) => SolveStatus::Converged(match reason {
            crate::numerics::refine::ConvergenceCriterion::Cost => ConvergenceReason::Objective,
            crate::numerics::refine::ConvergenceCriterion::Gradient => ConvergenceReason::Gradient,
            crate::numerics::refine::ConvergenceCriterion::Step => ConvergenceReason::Step,
        }),
        RefinementStatus::MaxIterations => SolveStatus::MaxIterations,
        RefinementStatus::Stalled => SolveStatus::Stalled,
        RefinementStatus::Degenerate => SolveStatus::Degenerate,
    }
}

/// The public linear-solver choice that a sparse backend implements.
fn linear_solver(backend: SparseExecutionBackend) -> LinearSolver {
    match backend {
        SparseExecutionBackend::DirectLlt => LinearSolver::Direct,
        SparseExecutionBackend::CachedIterativeSchur
        | SparseExecutionBackend::RecomputedIterativeSchur => LinearSolver::Iterative,
    }
}

/// The solve error of a kernel error: resource exhaustion, or a numerical failure.
pub(super) fn map_native_error(
    error: crate::kernel::multi_view::sparse::SparseBundleAdjustmentError,
) -> SolveError {
    if error.is_resource_exhausted() {
        SolveError::ResourceExhausted(error.to_string())
    } else {
        SolveError::Numerical(error.to_string())
    }
}
