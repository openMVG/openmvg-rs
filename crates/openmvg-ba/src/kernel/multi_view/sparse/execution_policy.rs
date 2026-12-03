// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Construction-time sparse backend selection and its immutable receipt.

use super::api::{
    RetainedCrossPrecision, SparseBundleAdjustmentError, SparseExecutionBackend,
    SparseExecutionDecision, SparseExecutionReason, SparseWorkspaceMemoryBudget,
};

/// Values per reduced entry that the direct estimate charges: the reduced values, the factor's
/// fill and the factor and solve scratch, estimated without building a pattern Auto may reject.
const DIRECT_NUMERIC_ESTIMATE_MULTIPLIER: usize = 4;
/// The share of the budget, four fifths, that the direct estimate must fit.
const DIRECT_BUDGET_UTILIZATION_NUMERATOR: usize = 4;
const DIRECT_BUDGET_UTILIZATION_DENOMINATOR: usize = 5;
// Auto's speed frontier: the iterative camera solver is taken once one factorization of the
// reduced camera system costs more than this many multiply-adds per cross-row column, the
// point-camera coupling that every PCG iteration reads.
//
// Measured as paired wall times of both solvers at 12 threads, on 13 BAL problems and seeded
// synthetic scenes from 89 to 20,000 camera unknowns. Calibrated and translation-only problems
// flip at one place: every direct win was at 1,911 or below, every iterative win at 2,327 or
// above but one, at 1,777. Intrinsic groups slow PCG several times over, so self-calibration
// flips between a direct win at 3,065 (BAL 394) and an iterative win at 12,450; 8,000 lies in
// that bracket and is the less certain of the two constants. Only cached `f64` rows were timed.
//
// The rule reads the topology alone, so it decides alike on every host and pool width. The
// sparse factorization is serial while PCG and the assembly scale with the threads, so on one
// thread, as in every serial or WASM build, the rule can take the iterative solver where the
// exact one is faster.
const CALIBRATED_FACTOR_WORK_PER_CROSS_COLUMN: f64 = 2_000.0;
const SELF_CALIBRATING_FACTOR_WORK_PER_CROSS_COLUMN: f64 = 8_000.0;

/// What Auto's speed frontier reads from the topology: the multiply-adds of one factorization of
/// the reduced camera system, from the symbolic analysis of its pattern, the columns of the cross
/// rows, one per free pose or intrinsic coordinate that each point couples to, and whether any
/// intrinsic coordinate is free.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct SpeedWorkload {
    pub(super) factor_work: f64,
    pub(super) cross_columns: usize,
    pub(super) self_calibrating: bool,
}

impl SpeedWorkload {
    /// Whether the iterative camera solver is the faster one: whether one factorization costs
    /// more than the frontier's multiply-adds per cross-row column. Without cross-row columns,
    /// when no free camera sees a free point, the reduced system holds only each camera's own
    /// block and the direct solver stays.
    fn prefers_retained(self) -> bool {
        let per_column = if self.self_calibrating {
            SELF_CALIBRATING_FACTOR_WORK_PER_CROSS_COLUMN
        } else {
            CALIBRATED_FACTOR_WORK_PER_CROSS_COLUMN
        };
        self.cross_columns > 0 && self.factor_work > per_column * self.cross_columns as f64
    }
}

/// Auto's topology estimates of each backend's workspace, the retained ones without the direct
/// storage of their exact systems, which `exact_systems` estimates apart: the reduced values, the
/// factor and its scratch that the rank certificate and the exact fallback steps use, by
/// [`estimated_direct_bytes`] of the reduced pattern alone. That estimate reads no symbolic
/// factor, so the fill can exceed it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ExecutionEstimates {
    pub(super) direct: usize,
    pub(super) cached_retained: usize,
    pub(super) cached_retained_f32: Option<usize>,
    pub(super) recomputed_retained: Option<usize>,
    pub(super) exact_systems: usize,
}

impl ExecutionEstimates {
    /// The estimates Auto compares under `budget`: each retained backend with the direct storage
    /// of its exact systems, unless the budget refuses that storage to the exact fallback steps
    /// ([`budget_excludes_direct_storage`]). The rank certificate then keeps it only when it fits
    /// ([`AutomaticExecutionPlan::rank_certificate_fits`]), so the backend fits without it.
    fn compared_under(self, budget: SparseWorkspaceMemoryBudget) -> Self {
        if budget_excludes_direct_storage(budget, self.direct) {
            return self;
        }
        let with_exact_systems = |bytes: usize| bytes.saturating_add(self.exact_systems);
        Self {
            cached_retained: with_exact_systems(self.cached_retained),
            cached_retained_f32: self.cached_retained_f32.map(with_exact_systems),
            recomputed_retained: self.recomputed_retained.map(with_exact_systems),
            ..self
        }
    }
}

/// The backend Auto selected, why, and the estimates it compared.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct AutomaticExecutionPlan {
    pub(super) budget: SparseWorkspaceMemoryBudget,
    pub(super) selected: SparseExecutionBackend,
    pub(super) reason: SparseExecutionReason,
    pub(super) retained_cross_precision: RetainedCrossPrecision,
    pub(super) estimates: ExecutionEstimates,
}

impl AutomaticExecutionPlan {
    /// Whether the selected iterative strategy keeps the final exact camera-rank certificate,
    /// which factors the reduced camera system once after the solve.
    ///
    /// A commit needs that certificate, and the automatic budget only guides the choice of
    /// strategy, so under it the certificate always runs. An explicit byte budget keeps it when
    /// the selected strategy's estimate with the certificate's storage, the direct storage of its
    /// exact systems, fits comfortably, as the direct solver must.
    pub(super) fn rank_certificate_fits(&self) -> bool {
        let SparseWorkspaceMemoryBudget::Bytes(limit) = self.budget else {
            return true;
        };
        let backend = match (self.selected, self.retained_cross_precision) {
            (SparseExecutionBackend::DirectLlt, _) => return true,
            (SparseExecutionBackend::CachedIterativeSchur, RetainedCrossPrecision::F64) => {
                Some(self.estimates.cached_retained)
            }
            (SparseExecutionBackend::CachedIterativeSchur, RetainedCrossPrecision::F32) => {
                self.estimates.cached_retained_f32
            }
            (SparseExecutionBackend::RecomputedIterativeSchur, _) => {
                self.estimates.recomputed_retained
            }
        };
        backend.is_some_and(|bytes| {
            direct_fits_budget(bytes.saturating_add(self.estimates.exact_systems), limit)
        })
    }

    /// Whether the direct storage of a workspace without the rank certificate is excluded: an
    /// explicit byte budget that the direct estimate does not fit refuses it to an exact step,
    /// which would otherwise allocate what the selection ruled out.
    pub(super) fn excludes_lazy_direct_storage(&self) -> bool {
        lazy_direct_storage_excluded(
            true,
            self.selected,
            self.budget,
            Some(self.estimates.direct),
        )
    }
}

/// Whether a workspace refuses to build its direct storage after construction: only an
/// automatic selection of an iterative backend under a budget that excludes it does.
pub(super) fn lazy_direct_storage_excluded(
    automatic: bool,
    selected: SparseExecutionBackend,
    budget: SparseWorkspaceMemoryBudget,
    estimated_direct_bytes: Option<usize>,
) -> bool {
    automatic
        && selected != SparseExecutionBackend::DirectLlt
        && estimated_direct_bytes
            .is_some_and(|estimate| budget_excludes_direct_storage(budget, estimate))
}

/// Whether `budget` excludes the direct storage whose estimate is `estimated_direct_bytes`: an
/// explicit byte budget that the estimate does not fit comfortably does, which keeps that storage
/// from an iterative backend's exact fallback steps. The automatic budget only guides the choice
/// of strategy, so it excludes nothing.
fn budget_excludes_direct_storage(
    budget: SparseWorkspaceMemoryBudget,
    estimated_direct_bytes: usize,
) -> bool {
    matches!(budget, SparseWorkspaceMemoryBudget::Bytes(limit)
        if !direct_fits_budget(estimated_direct_bytes, limit))
}

/// Bytes of the point caches: the cross-row offsets, the cached point steps when
/// `retain_point_steps`, and the cached rows in `retained_cross_precision`.
pub(super) fn estimated_point_cache_bytes(
    point_count: usize,
    point_cross_count: usize,
    retain_point_steps: bool,
    retained_cross_precision: Option<RetainedCrossPrecision>,
) -> usize {
    let offsets = point_count
        .saturating_add(1)
        .saturating_mul(std::mem::size_of::<usize>());
    let point_steps = if retain_point_steps {
        point_count
            .saturating_mul(std::mem::size_of::<bool>() + 2 * std::mem::size_of::<[f64; 3]>())
    } else {
        0
    };
    let cross_rows = match retained_cross_precision {
        Some(RetainedCrossPrecision::F64) => {
            point_cross_count.saturating_mul(std::mem::size_of::<[f64; 3]>())
        }
        Some(RetainedCrossPrecision::F32) => {
            point_cross_count.saturating_mul(std::mem::size_of::<[f32; 3]>())
        }
        None => 0,
    };
    offsets
        .saturating_add(point_steps)
        .saturating_add(cross_rows)
}

/// The direct solver's workspace estimate: four values per reduced entry, the point caches and
/// the assembly buffers. It builds no symbolic factor, which would cost the memory the budget
/// protects only to reject the direct solver, so a factor with more fill exceeds the estimate.
pub(super) fn estimated_direct_bytes(
    reduced_nonzero_count: usize,
    point_cache_bytes: usize,
    direct_assembly_bytes: usize,
) -> usize {
    let numeric = reduced_nonzero_count
        .saturating_mul(std::mem::size_of::<f64>())
        .saturating_mul(DIRECT_NUMERIC_ESTIMATE_MULTIPLIER);
    numeric
        .saturating_add(point_cache_bytes)
        .saturating_add(direct_assembly_bytes)
}

/// Whether Auto consults its speed frontier under `budget`: only when the direct estimate fits
/// it, since otherwise memory alone decides. The frontier then needs the symbolic analysis of the
/// reduced pattern, which the budget admits with the direct storage.
pub(super) fn speed_frontier_applies(
    budget: SparseWorkspaceMemoryBudget,
    estimated_direct_bytes: usize,
) -> bool {
    budget
        .effective_bytes()
        .is_some_and(|limit| direct_fits_budget(estimated_direct_bytes, limit))
}

/// Auto's choice for either kind of solve. Without a bound the direct solver is preferred.
///
/// Under a bound Auto prefers, among the backends that fit, the first that keeps the final rank
/// certificate ([`AutomaticExecutionPlan::rank_certificate_fits`]), which a commit needs:
///
/// - when the speed frontier of `workload` prefers the iterative solver (only where the direct
///   estimate fits), the cached rows in `f64` then `f32`, and else the direct solver, which
///   always keeps the certificate;
/// - otherwise the direct solver when it fits; else the cached rows in `f64` then `f32`, then the
///   recomputed rows. Only when none of them keeps the certificate does Auto take the largest
///   that fits, and when none fits, the lowest-memory backend the problem supports
///   ([`SparseExecutionReason::LowestMemoryBackend`]): the recomputed rows, or the cached rows for
///   self-calibration.
///
/// Whether a backend keeps the certificate grows with the budget, so a larger budget never loses
/// a certificate that a smaller one keeps. `workload` is `None` where the frontier does not apply
/// ([`speed_frontier_applies`]).
pub(super) fn select(
    budget: SparseWorkspaceMemoryBudget,
    estimates: ExecutionEstimates,
    workload: Option<SpeedWorkload>,
) -> Result<AutomaticExecutionPlan, SparseBundleAdjustmentError> {
    validate_budget(budget)?;
    let plan = |selected, reason, retained_cross_precision| AutomaticExecutionPlan {
        budget,
        selected,
        reason,
        retained_cross_precision,
        estimates,
    };
    let Some(limit) = budget.effective_bytes() else {
        return Ok(plan(
            SparseExecutionBackend::DirectLlt,
            SparseExecutionReason::UnboundedPrefersDirect,
            RetainedCrossPrecision::F64,
        ));
    };
    let direct = plan(
        SparseExecutionBackend::DirectLlt,
        SparseExecutionReason::DirectFitsBudget,
        RetainedCrossPrecision::F64,
    );
    let direct_fits = direct_fits_budget(estimates.direct, limit);
    let compared = estimates.compared_under(budget);
    let fits = |estimate: Option<usize>| estimate.is_some_and(|bytes| bytes <= limit);
    let cached = |reason, precision| {
        plan(
            SparseExecutionBackend::CachedIterativeSchur,
            reason,
            precision,
        )
    };
    let cached_f64 = |reason| {
        (
            fits(Some(compared.cached_retained)),
            cached(reason, RetainedCrossPrecision::F64),
        )
    };
    let cached_f32 = (
        fits(compared.cached_retained_f32),
        cached(
            SparseExecutionReason::CompressedCachedRetainedFitsBudget,
            RetainedCrossPrecision::F32,
        ),
    );
    let keeps_certificate =
        |&(fits, plan): &(bool, AutomaticExecutionPlan)| fits && plan.rank_certificate_fits();
    if direct_fits && workload.is_some_and(SpeedWorkload::prefers_retained) {
        let speed = [
            cached_f64(SparseExecutionReason::WorkloadPrefersCachedRetained),
            cached_f32,
        ];
        return Ok(speed
            .iter()
            .find(|candidate| keeps_certificate(candidate))
            .map_or(direct, |&(_, plan)| plan));
    }
    if direct_fits {
        return Ok(direct);
    }
    let recomputed = |reason| {
        plan(
            SparseExecutionBackend::RecomputedIterativeSchur,
            reason,
            RetainedCrossPrecision::F64,
        )
    };
    let memory = [
        cached_f64(SparseExecutionReason::DirectExceedsBudget),
        cached_f32,
        (
            fits(compared.recomputed_retained),
            recomputed(SparseExecutionReason::CachedRetainedExceedsBudget),
        ),
    ];
    // When nothing fits, the lowest-memory backend the problem supports: the recomputed rows, the
    // smallest, or the cached rows for self-calibration, which has no recomputed ones.
    let lowest_memory = if estimates.recomputed_retained.is_some() {
        recomputed(SparseExecutionReason::LowestMemoryBackend)
    } else {
        cached(
            SparseExecutionReason::LowestMemoryBackend,
            RetainedCrossPrecision::F64,
        )
    };
    Ok(memory
        .iter()
        .find(|candidate| keeps_certificate(candidate))
        .or_else(|| memory.iter().find(|(fits, _)| *fits))
        .map_or(lowest_memory, |&(_, plan)| plan))
}

/// The receipt of an automatic selection. `unallocated_worker_bytes` is the scratch of the
/// Auto workers that the topology admits beyond the pool width, which a budget check counts.
pub(super) fn finish_automatic_decision(
    plan: AutomaticExecutionPlan,
    selected_workspace_bytes: usize,
    unallocated_worker_bytes: usize,
    direct_assembly_threads: Option<usize>,
    retained_threads: Option<usize>,
) -> SparseExecutionDecision {
    let compared = plan.estimates.compared_under(plan.budget);
    let estimated_cached_retained_bytes = match plan.retained_cross_precision {
        RetainedCrossPrecision::F64 => Some(compared.cached_retained),
        RetainedCrossPrecision::F32 => compared.cached_retained_f32,
    };
    SparseExecutionDecision {
        automatic: true,
        memory_budget: plan.budget,
        selected_backend: plan.selected,
        reason: plan.reason,
        estimated_direct_bytes: Some(plan.estimates.direct),
        estimated_cached_retained_bytes,
        estimated_recomputed_retained_bytes: compared.recomputed_retained,
        selected_workspace_bytes,
        budgeted_workspace_bytes: selected_workspace_bytes.saturating_add(unallocated_worker_bytes),
        direct_assembly_threads,
        retained_threads,
    }
}

/// The receipt of an explicit backend; `unallocated_worker_bytes` as for
/// [`finish_automatic_decision`].
pub(super) fn explicit_decision(
    selected_backend: SparseExecutionBackend,
    selected_workspace_bytes: usize,
    unallocated_worker_bytes: usize,
    direct_assembly_threads: Option<usize>,
    retained_threads: Option<usize>,
) -> SparseExecutionDecision {
    SparseExecutionDecision {
        automatic: false,
        memory_budget: SparseWorkspaceMemoryBudget::Unbounded,
        selected_backend,
        reason: SparseExecutionReason::ExplicitBackend,
        estimated_direct_bytes: None,
        estimated_cached_retained_bytes: None,
        estimated_recomputed_retained_bytes: None,
        selected_workspace_bytes,
        budgeted_workspace_bytes: selected_workspace_bytes.saturating_add(unallocated_worker_bytes),
        direct_assembly_threads,
        retained_threads,
    }
}

fn validate_budget(budget: SparseWorkspaceMemoryBudget) -> Result<(), SparseBundleAdjustmentError> {
    if matches!(budget, SparseWorkspaceMemoryBudget::Bytes(0)) {
        return Err(SparseBundleAdjustmentError::WorkspaceMemoryBudgetMustBePositive);
    }
    Ok(())
}

/// Whether `estimate` fits four fifths of `limit`, computed without overflow.
pub(super) fn direct_fits_budget(estimate: usize, limit: usize) -> bool {
    let guarded_limit = limit / DIRECT_BUDGET_UTILIZATION_DENOMINATOR
        * DIRECT_BUDGET_UTILIZATION_NUMERATOR
        + limit % DIRECT_BUDGET_UTILIZATION_DENOMINATOR * DIRECT_BUDGET_UTILIZATION_NUMERATOR
            / DIRECT_BUDGET_UTILIZATION_DENOMINATOR;
    estimate <= guarded_limit
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A calibrated workload just beyond the speed frontier, or on it.
    fn calibrated_workload(beyond: bool) -> Option<SpeedWorkload> {
        let cross_columns = 6_000;
        let frontier = CALIBRATED_FACTOR_WORK_PER_CROSS_COLUMN * cross_columns as f64;
        Some(SpeedWorkload {
            factor_work: if beyond { frontier.next_up() } else { frontier },
            cross_columns,
            self_calibrating: false,
        })
    }

    #[test]
    fn calibrated_auto_degrades_monotonically_with_budget() {
        let estimates = ExecutionEstimates {
            direct: 300,
            cached_retained: 200,
            cached_retained_f32: None,
            recomputed_retained: Some(100),
            exact_systems: 0,
        };
        let selected = |budget| {
            select(budget, estimates, None)
                .expect("positive budget")
                .selected
        };
        assert_eq!(
            selected(SparseWorkspaceMemoryBudget::Bytes(375)),
            SparseExecutionBackend::DirectLlt
        );
        assert_eq!(
            selected(SparseWorkspaceMemoryBudget::Bytes(250)),
            SparseExecutionBackend::CachedIterativeSchur
        );
        assert_eq!(
            selected(SparseWorkspaceMemoryBudget::Bytes(150)),
            SparseExecutionBackend::RecomputedIterativeSchur
        );
        assert_eq!(
            select(
                SparseWorkspaceMemoryBudget::Unbounded,
                estimates,
                calibrated_workload(true)
            )
            .expect("unbounded policy")
            .reason,
            SparseExecutionReason::UnboundedPrefersDirect
        );
    }

    #[test]
    fn self_calibrating_auto_falls_back_to_the_cached_rows() {
        // Self-calibration has neither compact nor recomputed rows: below the cached estimate it
        // still takes the cached rows, its lowest-memory backend.
        let estimates = ExecutionEstimates {
            direct: 300,
            cached_retained: 200,
            cached_retained_f32: None,
            recomputed_retained: None,
            exact_systems: 0,
        };
        let plan = |bytes| {
            select(SparseWorkspaceMemoryBudget::Bytes(bytes), estimates, None)
                .expect("positive budget")
        };
        assert_eq!(plan(375).selected, SparseExecutionBackend::DirectLlt);
        assert_eq!(plan(250).reason, SparseExecutionReason::DirectExceedsBudget);
        assert_eq!(
            plan(150).selected,
            SparseExecutionBackend::CachedIterativeSchur
        );
        assert_eq!(plan(150).reason, SparseExecutionReason::LowestMemoryBackend);
    }

    #[test]
    fn direct_selection_reserves_twenty_percent_of_the_budget() {
        let fits = ExecutionEstimates {
            direct: 800,
            cached_retained: 700,
            cached_retained_f32: Some(600),
            recomputed_retained: Some(600),
            exact_systems: 0,
        };
        let exceeds = ExecutionEstimates {
            direct: 801,
            ..fits
        };
        let budget = SparseWorkspaceMemoryBudget::Bytes(1_000);
        assert!(speed_frontier_applies(budget, fits.direct));
        assert!(!speed_frontier_applies(budget, exceeds.direct));
        assert_eq!(
            select(budget, fits, None)
                .expect("positive budget")
                .selected,
            SparseExecutionBackend::DirectLlt
        );
        assert_eq!(
            select(budget, exceeds, None)
                .expect("positive budget")
                .selected,
            SparseExecutionBackend::CachedIterativeSchur
        );
    }

    #[test]
    fn zero_budget_is_rejected() {
        let estimates = ExecutionEstimates {
            direct: 3,
            cached_retained: 2,
            cached_retained_f32: Some(1),
            recomputed_retained: Some(1),
            exact_systems: 0,
        };
        assert_eq!(
            select(SparseWorkspaceMemoryBudget::Bytes(0), estimates, None),
            Err(SparseBundleAdjustmentError::WorkspaceMemoryBudgetMustBePositive)
        );
    }

    #[test]
    fn the_speed_frontier_compares_factor_work_with_cross_columns() {
        let estimates = ExecutionEstimates {
            direct: 300,
            cached_retained: 200,
            cached_retained_f32: Some(150),
            recomputed_retained: Some(100),
            exact_systems: 0,
        };
        let plan = |workload| {
            select(
                SparseWorkspaceMemoryBudget::Bytes(1_000),
                estimates,
                workload,
            )
            .expect("positive budget")
        };
        let on = plan(calibrated_workload(true));
        assert_eq!(on.selected, SparseExecutionBackend::CachedIterativeSchur);
        assert_eq!(
            on.reason,
            SparseExecutionReason::WorkloadPrefersCachedRetained
        );
        assert_eq!(on.retained_cross_precision, RetainedCrossPrecision::F64);
        assert_eq!(
            plan(calibrated_workload(false)).selected,
            SparseExecutionBackend::DirectLlt
        );
        // Without free cameras there is nothing to factor and nothing for PCG to read; with every
        // point fixed the cameras' own blocks are factored, and PCG reads no cross row either.
        for factor_work in [0.0, 1e9] {
            let no_cross_rows = Some(SpeedWorkload {
                factor_work,
                cross_columns: 0,
                self_calibrating: false,
            });
            assert_eq!(
                plan(no_cross_rows).selected,
                SparseExecutionBackend::DirectLlt
            );
        }
        // The same work per column is below a self-calibrating frontier.
        let self_calibrating = |work_per_column: f64| {
            plan(Some(SpeedWorkload {
                factor_work: (work_per_column * 9_000.0).next_up(),
                cross_columns: 9_000,
                self_calibrating: true,
            }))
            .selected
        };
        assert_eq!(
            self_calibrating(CALIBRATED_FACTOR_WORK_PER_CROSS_COLUMN),
            SparseExecutionBackend::DirectLlt
        );
        assert_eq!(
            self_calibrating(SELF_CALIBRATING_FACTOR_WORK_PER_CROSS_COLUMN),
            SparseExecutionBackend::CachedIterativeSchur
        );
    }

    #[test]
    fn speed_frontier_does_not_override_cached_workspace_budget() {
        let estimates = ExecutionEstimates {
            direct: 300,
            cached_retained: 1_001,
            cached_retained_f32: None,
            recomputed_retained: Some(100),
            exact_systems: 0,
        };
        let plan = select(
            SparseWorkspaceMemoryBudget::Bytes(1_000),
            estimates,
            calibrated_workload(true),
        )
        .expect("positive budget");
        assert_eq!(plan.selected, SparseExecutionBackend::DirectLlt);
        assert_eq!(plan.reason, SparseExecutionReason::DirectFitsBudget);
    }

    #[test]
    fn the_speed_frontier_takes_the_cached_rows_that_keep_the_rank_certificate() {
        // The certificate's storage, the exact systems, must fit comfortably with the rows: the
        // 64-bit rows keep it up to 600 bytes of it, the 32-bit rows up to 650; beyond, the direct
        // solver, which fits and always keeps it, wins over rows that would drop it.
        let estimates = ExecutionEstimates {
            direct: 300,
            cached_retained: 200,
            cached_retained_f32: Some(150),
            recomputed_retained: Some(100),
            exact_systems: 0,
        };
        for (exact_systems, selected, precision) in [
            (
                600,
                SparseExecutionBackend::CachedIterativeSchur,
                RetainedCrossPrecision::F64,
            ),
            (
                601,
                SparseExecutionBackend::CachedIterativeSchur,
                RetainedCrossPrecision::F32,
            ),
            (
                650,
                SparseExecutionBackend::CachedIterativeSchur,
                RetainedCrossPrecision::F32,
            ),
            (
                651,
                SparseExecutionBackend::DirectLlt,
                RetainedCrossPrecision::F64,
            ),
        ] {
            let plan = select(
                SparseWorkspaceMemoryBudget::Bytes(1_000),
                ExecutionEstimates {
                    exact_systems,
                    ..estimates
                },
                calibrated_workload(true),
            )
            .expect("positive budget");
            assert_eq!(
                (plan.selected, plan.retained_cross_precision),
                (selected, precision),
                "{exact_systems} bytes of exact systems"
            );
            assert!(plan.rank_certificate_fits(), "{exact_systems}");
        }
    }

    #[test]
    fn a_larger_budget_never_loses_the_rank_certificate() {
        // Every backend, the cached rows alone (self-calibration), and a direct estimate below
        // the rows', each with and without the speed frontier: once a budget keeps the
        // certificate, every larger one does.
        let shapes = [
            ExecutionEstimates {
                direct: 1_000,
                cached_retained: 700,
                cached_retained_f32: Some(500),
                recomputed_retained: Some(300),
                exact_systems: 250,
            },
            ExecutionEstimates {
                direct: 1_000,
                cached_retained: 700,
                cached_retained_f32: None,
                recomputed_retained: None,
                exact_systems: 250,
            },
            ExecutionEstimates {
                direct: 400,
                cached_retained: 900,
                cached_retained_f32: Some(450),
                recomputed_retained: Some(150),
                exact_systems: 100,
            },
        ];
        for estimates in shapes {
            for workload in [None, calibrated_workload(true)] {
                let mut kept_at = None;
                for bytes in 1..=2_000 {
                    let plan = select(
                        SparseWorkspaceMemoryBudget::Bytes(bytes),
                        estimates,
                        workload,
                    )
                    .expect("positive budget");
                    match (plan.rank_certificate_fits(), kept_at) {
                        (true, None) => kept_at = Some(bytes),
                        (false, Some(first)) => panic!(
                            "{estimates:?} {workload:?}: kept at {first} bytes, lost at {bytes}"
                        ),
                        _ => {}
                    }
                }
                assert!(kept_at.is_some(), "{estimates:?} {workload:?}");
            }
        }
    }

    #[test]
    fn recomputed_rows_keep_a_rank_certificate_that_fits_with_them() {
        let estimates = ExecutionEstimates {
            direct: 300,
            cached_retained: 200,
            cached_retained_f32: None,
            recomputed_retained: Some(100),
            exact_systems: 0,
        };
        for (exact_systems, keeps_certificate) in [(20, true), (21, false)] {
            let plan = select(
                SparseWorkspaceMemoryBudget::Bytes(150),
                ExecutionEstimates {
                    exact_systems,
                    ..estimates
                },
                None,
            )
            .expect("positive budget");
            assert_eq!(
                plan.selected,
                SparseExecutionBackend::RecomputedIterativeSchur
            );
            assert_eq!(plan.rank_certificate_fits(), keeps_certificate);
        }
    }

    #[test]
    fn a_budget_that_excludes_the_exact_systems_compares_the_rows_without_them() {
        // The direct estimate does not fit 400 bytes, so the exact fallback steps are refused and
        // the exact systems would exist only with the certificate. With 200 bytes of them only
        // the recomputed rows keep the certificate, and Auto takes them. With 300 bytes no
        // backend keeps it, and the largest that fits without them wins: the 64-bit rows. Under a
        // budget the direct estimate fits, or the automatic one, the fallback can build them, so
        // they count.
        let estimates = ExecutionEstimates {
            direct: 1_000,
            cached_retained: 300,
            cached_retained_f32: Some(200),
            recomputed_retained: Some(100),
            exact_systems: 200,
        };
        let budget = SparseWorkspaceMemoryBudget::Bytes(400);
        let plan = select(budget, estimates, None).expect("positive budget");
        assert_eq!(
            plan.selected,
            SparseExecutionBackend::RecomputedIterativeSchur
        );
        assert_eq!(
            plan.reason,
            SparseExecutionReason::CachedRetainedExceedsBudget
        );
        assert!(plan.rank_certificate_fits());
        let without_room = ExecutionEstimates {
            exact_systems: 300,
            ..estimates
        };
        let plan = select(budget, without_room, None).expect("positive budget");
        assert_eq!(plan.selected, SparseExecutionBackend::CachedIterativeSchur);
        assert_eq!(plan.retained_cross_precision, RetainedCrossPrecision::F64);
        assert!(!plan.rank_certificate_fits());
        let decision = finish_automatic_decision(plan, 300, 0, None, None);
        assert_eq!(decision.estimated_cached_retained_bytes, Some(300));
        assert_eq!(decision.estimated_recomputed_retained_bytes, Some(100));

        let fitting = ExecutionEstimates {
            direct: 320,
            ..estimates
        };
        let plan = select(budget, fitting, None).expect("positive budget");
        assert_eq!(plan.selected, SparseExecutionBackend::DirectLlt);
        let plan = select(budget, fitting, calibrated_workload(true)).expect("positive budget");
        assert_eq!(plan.selected, SparseExecutionBackend::DirectLlt);
        assert_eq!(
            finish_automatic_decision(plan, 320, 0, None, None).estimated_cached_retained_bytes,
            Some(500)
        );
    }

    #[test]
    fn the_automatic_budget_always_keeps_the_rank_certificate() {
        // Rows too large for the automatic budget select the recomputed strategy, the lowest-memory
        // one; a commit still needs the certificate, and the automatic budget only guides the
        // strategy.
        let too_large = SparseWorkspaceMemoryBudget::AUTO_BYTES + 1;
        let estimates = ExecutionEstimates {
            direct: too_large,
            cached_retained: too_large,
            cached_retained_f32: Some(too_large),
            recomputed_retained: Some(too_large),
            exact_systems: 0,
        };
        let plan =
            select(SparseWorkspaceMemoryBudget::Auto, estimates, None).expect("automatic budget");
        assert_eq!(
            plan.selected,
            SparseExecutionBackend::RecomputedIterativeSchur
        );
        assert_eq!(plan.reason, SparseExecutionReason::LowestMemoryBackend);
        assert!(plan.rank_certificate_fits());
    }

    #[test]
    fn the_speed_frontier_prefers_compact_cached_rows_to_direct() {
        // The direct estimate fits but the 64-bit rows do not: the frontier takes the compact
        // rows; without it the direct solver stays.
        let estimates = ExecutionEstimates {
            direct: 700,
            cached_retained: 1_100,
            cached_retained_f32: Some(700),
            recomputed_retained: Some(200),
            exact_systems: 0,
        };
        let budget = SparseWorkspaceMemoryBudget::Bytes(1_000);
        let plan = select(budget, estimates, calibrated_workload(true)).expect("positive budget");
        assert_eq!(plan.selected, SparseExecutionBackend::CachedIterativeSchur);
        assert_eq!(
            plan.reason,
            SparseExecutionReason::CompressedCachedRetainedFitsBudget
        );
        assert_eq!(plan.retained_cross_precision, RetainedCrossPrecision::F32);
        let decision = finish_automatic_decision(plan, 650, 30, None, Some(4));
        assert_eq!(decision.estimated_cached_retained_bytes(), Some(700));
        assert_eq!(decision.selected_workspace_bytes(), 650);
        assert_eq!(decision.budgeted_workspace_bytes(), 680);
        assert_eq!(
            select(budget, estimates, calibrated_workload(false))
                .expect("positive budget")
                .selected,
            SparseExecutionBackend::DirectLlt
        );
    }
}
