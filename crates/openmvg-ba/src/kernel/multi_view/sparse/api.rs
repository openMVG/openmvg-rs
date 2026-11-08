// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Public sparse Schur policies, results, and error types.

#![deny(missing_docs)]

use std::error::Error;
use std::fmt;

use crate::numerics::refine::nonlinear::DEFAULT_INITIAL_DAMPING;
use crate::numerics::refine::{Loss, RefinementStatus, StepRejections};

use super::super::{CameraPoseVariables, MultiViewBundleAdjustmentError, ScaleGauge};

/// Soft memory budget that Auto selects a sparse camera solver under.
///
/// The budget covers the solver-specific workspace this crate allocates and reports. It is not
/// a process-memory limit: allocator metadata, thread stacks, faer's symbolic-factor internals
/// and the caller's problem storage are left out. When Auto selects an iterative solver because
/// the direct estimate does not fit an explicit [`Self::Bytes`] budget, the workspace also
/// refuses to build that direct storage later, for an exact fallback, a rank certificate or a
/// covariance, and returns [`SparseBundleAdjustmentError::DirectStorageExceedsMemoryBudget`].
/// [`Self::Auto`] only guides the choice: it keeps the rank certificate and refuses nothing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum SparseWorkspaceMemoryBudget {
    /// The default budget, [`Self::AUTO_BYTES`] on every platform.
    #[default]
    Auto,
    /// Prefer strategies whose estimated solver-specific workspace fits this
    /// positive byte count.
    Bytes(usize),
    /// Do not constrain automatic selection by workspace memory.
    Unbounded,
}

impl SparseWorkspaceMemoryBudget {
    /// The budget of [`Self::Auto`]: 1 GiB.
    pub const AUTO_BYTES: usize = 1024 * 1024 * 1024;

    /// Return the byte limit, or `None` for [`Self::Unbounded`].
    pub const fn effective_bytes(self) -> Option<usize> {
        match self {
            Self::Auto => Some(Self::AUTO_BYTES),
            Self::Bytes(bytes) => Some(bytes),
            Self::Unbounded => None,
        }
    }
}

/// Camera solver of a sparse workspace, selected at construction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum SparseExecutionBackend {
    /// Materialized sparse Schur complement solved by exact LLT.
    DirectLlt,
    /// Matrix-free retained Schur-PCG with cached transformed cross rows.
    CachedIterativeSchur,
    /// Matrix-free Schur-PCG that recomputes transformed cross rows.
    RecomputedIterativeSchur,
}

/// Why a sparse workspace runs its camera solver.
///
/// Under an explicit byte budget, Auto prefers a retained backend that fits with the storage of
/// the final rank certificate beside it, and the reasons below read "fits" in that sense; a
/// backend that fits only without that storage is taken only when none keeps the certificate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum SparseExecutionReason {
    /// The caller explicitly selected the backend.
    ExplicitBackend,
    /// Exact LLT was preferred and its estimate fits within four fifths of
    /// the effective budget.
    DirectFitsBudget,
    /// The budget is [`SparseWorkspaceMemoryBudget::Unbounded`], so Auto keeps exact LLT.
    UnboundedPrefersDirect,
    /// Direct storage exceeded the budget, while cached retained Schur fit.
    DirectExceedsBudget,
    /// Full-precision cached rows exceeded the budget, while compact `f32`
    /// rows fit and avoid analytic recomputation during every PCG iteration.
    CompressedCachedRetainedFitsBudget,
    /// One factorization of the reduced camera system costs more multiply-adds per cross-row
    /// column than Auto's speed frontier, measured on paired timings of both solvers, so PCG is
    /// the faster one; its cached workspace fits the budget.
    WorkloadPrefersCachedRetained,
    /// Cached retained storage also exceeded the budget, so calibrated BA
    /// selected analytic recomputation, which fits it.
    CachedRetainedExceedsBudget,
    /// The lowest-memory backend supported by this problem was selected even
    /// though its estimate exceeds the soft budget.
    LowestMemoryBackend,
}

impl SparseExecutionReason {
    /// Return a short explanation for reports and logs.
    #[cfg(feature = "unstable-internals")]
    pub const fn description(self) -> &'static str {
        match self {
            Self::ExplicitBackend => "the caller explicitly selected this backend",
            Self::DirectFitsBudget => "the exact direct workspace estimate fits the memory budget",
            Self::UnboundedPrefersDirect => {
                "the automatic memory policy is unbounded, so exact direct LLT is preferred"
            }
            Self::DirectExceedsBudget => {
                "the direct workspace estimate exceeds the budget and cached retained Schur fits"
            }
            Self::CompressedCachedRetainedFitsBudget => {
                "compact cached retained Schur fits the budget and avoids cross-row recomputation"
            }
            Self::WorkloadPrefersCachedRetained => {
                "the workload crosses the measured retained-Schur speed frontier"
            }
            Self::CachedRetainedExceedsBudget => {
                "cached retained Schur also exceeds the budget or leaves no room for the rank \
                 certificate, so cross rows are recomputed within it"
            }
            Self::LowestMemoryBackend => {
                "the lowest-memory supported backend was selected despite exceeding the soft budget"
            }
        }
    }
}

/// How a sparse workspace solves its camera systems, decided once at construction.
///
/// Every iteration of every solve uses the selected backend. The exact LLT fallback of an
/// iterative backend, taken when a PCG solve fails its residual or curvature check, does not
/// change it. The byte counts grow when point deactivation or a solve's copy of its input
/// reserves storage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SparseExecutionDecision {
    pub(super) automatic: bool,
    pub(super) memory_budget: SparseWorkspaceMemoryBudget,
    pub(super) selected_backend: SparseExecutionBackend,
    pub(super) reason: SparseExecutionReason,
    pub(super) estimated_direct_bytes: Option<usize>,
    pub(super) estimated_cached_retained_bytes: Option<usize>,
    pub(super) estimated_recomputed_retained_bytes: Option<usize>,
    pub(super) selected_workspace_bytes: usize,
    pub(super) budgeted_workspace_bytes: usize,
    pub(super) direct_assembly_threads: Option<usize>,
    pub(super) retained_threads: Option<usize>,
}

impl SparseExecutionDecision {
    /// Whether the primary backend was selected automatically.
    #[cfg(feature = "unstable-internals")]
    pub const fn is_automatic(self) -> bool {
        self.automatic
    }

    /// Requested memory budget; [`SparseWorkspaceMemoryBudget::Unbounded`] for an explicit
    /// backend.
    #[cfg(feature = "unstable-internals")]
    pub const fn memory_budget(self) -> SparseWorkspaceMemoryBudget {
        self.memory_budget
    }

    /// Selected primary sparse backend.
    pub const fn selected_backend(self) -> SparseExecutionBackend {
        self.selected_backend
    }

    /// Reason for the selection.
    #[cfg(feature = "unstable-internals")]
    pub const fn reason(self) -> SparseExecutionReason {
        self.reason
    }

    /// Direct-workspace estimate used by Auto, when available: the fill of the reduced pattern
    /// alone, which the exact factor can exceed.
    #[cfg(feature = "unstable-internals")]
    pub const fn estimated_direct_bytes(self) -> Option<usize> {
        self.estimated_direct_bytes
    }

    /// Cached retained-Schur estimate used by Auto, when available, with the direct storage of its
    /// exact systems unless the budget refuses that storage to the exact fallback steps.
    #[cfg(any(test, feature = "unstable-internals"))]
    pub const fn estimated_cached_retained_bytes(self) -> Option<usize> {
        self.estimated_cached_retained_bytes
    }

    /// Recomputed retained-Schur estimate used by Auto, with the direct storage of its exact
    /// systems as for [`Self::estimated_cached_retained_bytes`]; `None` for self-calibration,
    /// which has no recomputed backend.
    #[cfg(feature = "unstable-internals")]
    pub const fn estimated_recomputed_retained_bytes(self) -> Option<usize> {
        self.estimated_recomputed_retained_bytes
    }

    /// Solver-specific workspace bytes reserved by construction.
    #[cfg(any(test, feature = "unstable-internals"))]
    pub const fn selected_workspace_bytes(self) -> usize {
        self.selected_workspace_bytes
    }

    /// Bytes the budget checks compare, so that they decide alike on every host.
    ///
    /// This is [`Self::selected_workspace_bytes`] plus what construction counts without
    /// allocating it: the scratch of every Auto worker the topology admits, which a narrower
    /// pool leaves out, and what a retained operator allocates later, the column-owned
    /// materializer of its cached rows on a pool and the direct storage of its exact systems
    /// (the reduced values, the factor and its scratch), unless an explicit budget excluded that
    /// storage. It leaves out the index structures of the exact system (the reduced pattern, its
    /// assembly scatter and faer's symbolic factor), so a solve's working set can exceed it.
    pub const fn budgeted_workspace_bytes(self) -> usize {
        self.budgeted_workspace_bytes
    }

    /// Column-owned direct-assembly worker count, or `None` for serial assembly.
    #[cfg(feature = "unstable-internals")]
    pub const fn direct_assembly_threads(self) -> Option<usize> {
        self.direct_assembly_threads
    }

    /// Parallel retained-Schur worker count, or `None` for a serial operator.
    #[cfg(any(all(test, feature = "parallel"), feature = "unstable-internals"))]
    pub const fn retained_threads(self) -> Option<usize> {
        self.retained_threads
    }
}

/// How the eliminated point steps are recovered after the camera solve.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SparsePointBackSubstitution {
    /// Cache `V̂⁻¹ g` and the rows of `V̂⁻¹ Wᵀ` during assembly, which saves a second point
    /// linearization; the default.
    #[default]
    Cached,
    /// Re-linearize each track after the camera solve, which uses less memory.
    Recompute,
}

/// How the direct solver assembles the reduced camera system.
///
/// This policy affects the assembly only. The reduced system is factored by faer's sparse
/// Cholesky on the calling thread or, from 512 rows when its factor is nearly dense, as dense
/// tiles on the current Rayon pool (`SparseCholesky::analyze_tiled`). Both give the same bits at
/// every thread count, which faer's own parallel factorization does not; the solves run on the
/// calling thread.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DirectSchurAssembly {
    /// Assemble serially in point-major order.
    #[default]
    Serial,
    /// Use a fixed positive worker count for deterministic parallel assembly.
    ///
    /// Workers own disjoint reduced-matrix block columns. Point contributions
    /// within each column are accumulated in point order, so scheduling does
    /// not affect the assembled matrix.
    ///
    /// Builds without the `parallel` feature preserve the indexed arithmetic
    /// and execute it on the calling thread.
    #[cfg_attr(
        not(any(test, feature = "unstable-internals")),
        allow(dead_code, reason = "selected by the oracle and parallel benches")
    )]
    Parallel {
        /// Fixed positive worker count.
        threads: usize,
    },
    /// Choose serial or column-owned assembly once, from the topology and a memory cap.
    ///
    /// Auto runs at most 16 workers, or 32 for large coupling or observation counts, and never
    /// more than the active Rayon pool has. It reduces the worker count, or assembles serially,
    /// rather than exceed 256 MiB of assembly buffers; thread stacks and Rayon's own state are
    /// not counted. Column-owned assembly beats serial assembly even on one worker, so builds
    /// without the `parallel` feature apply the same rules with one worker. The result does not
    /// depend on the worker count.
    Auto,
}

/// Camera solver of a sparse workspace.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SparseCameraSolver {
    /// Exact sparse Cholesky through faer; the default.
    #[default]
    DirectLlt,
    /// Retained Schur-PCG to a relative residual, with an exact LLT fallback.
    ///
    /// The solver keeps the point and camera blocks and does not form `S` when PCG succeeds.
    /// By default it runs at most 600 iterations and accepts a recomputed residual of at most
    /// 1e-2, relative in the preconditioned norm for calibrated cameras and as `‖r‖/‖b‖` with
    /// intrinsic groups ([`IterativeSchurOptions`]). A step the gain test rejects is retried at
    /// higher damping; only a PCG solve that fails its residual or curvature check falls back
    /// to LLT. The direct storage of that fallback and of the final rank certificate is
    /// allocated at first use and then reused; the budget counts it from construction. Call
    /// `SparseWorkspace::try_reserve_direct_storage` before solving to keep the solve
    /// allocation-free. When that storage cannot be allocated after an accepted step, the
    /// attempt is rejected rather than returning an error with the caller's state already
    /// changed, and [`SparseBundleAdjustmentReport::unavailable_direct_fallback_steps`] counts
    /// it.
    IterativeSchur,
}

impl SparseCameraSolver {
    /// Whether this solver applies `S` without forming it.
    pub const fn uses_retained_schur(self) -> bool {
        !matches!(self, Self::DirectLlt)
    }

    /// Return the initial dimensionless LM damping, `1e-4` for both solvers, so the solver
    /// choice does not change where Levenberg-Marquardt starts.
    pub const fn default_initial_damping(self) -> f64 {
        match self {
            Self::DirectLlt | Self::IterativeSchur => DEFAULT_INITIAL_DAMPING,
        }
    }
}

/// How the retained operator of [`SparseCameraSolver::IterativeSchur`] applies `S`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RetainedSchurMatvec {
    /// Serial fused point-major operator; the default.
    #[default]
    Fused,
    /// Recompute the point-camera cross rows from the tracks on every product instead of
    /// caching the rows of `V̂⁻¹ Wᵀ`.
    ///
    /// This serial operator needs the least point storage and re-evaluates projections and
    /// Jacobians on every product. It ignores [`RetainedCrossPrecision`], and self-calibration
    /// supports it through the same analytic radial linearization. [`Self::Auto`] never
    /// resolves to it; Auto's calibrated plan selects it, or [`Self::RecomputedParallel`], when
    /// the cached rows exceed the memory budget.
    Recomputed,
    /// Parallel recomputation, with a preallocated camera accumulator and Jacobian scratch per
    /// shard; calibrated cameras only.
    ///
    /// The shards are observation-balanced point ranges that the topology alone defines,
    /// reduced in shard order, so the result does not depend on `threads`. With the `parallel`
    /// feature a persistent pool of `threads` workers runs them; without it they run in order.
    /// [`Self::Auto`] never resolves to it; Auto's calibrated plan selects it under the memory
    /// budget when parallel workers fit. `threads` must be positive.
    RecomputedParallel {
        /// Fixed positive worker count.
        threads: usize,
    },
    /// Lock-free point-major operator with reusable camera accumulators.
    ///
    /// It runs topology-defined logical shards, each with its own
    /// preallocated blocks, and reduces them in a fixed order, independent of
    /// the executor width. The same shards assemble the retained blocks. With
    /// the `parallel` feature, a fixed-size pool executes them; without it
    /// they run in order. It does not construct a second visibility index.
    /// `threads` must be positive.
    #[cfg_attr(
        not(any(test, feature = "unstable-internals")),
        allow(dead_code, reason = "selected by the oracle and parallel benches")
    )]
    PointMajorParallel {
        /// Fixed positive worker count.
        threads: usize,
    },
    /// Choose once at construction: fused below 32 768 observations, point-major from there.
    ///
    /// A point-major problem keeps the same shards at one thread, so its arithmetic does not
    /// depend on the executor width. With the `parallel` feature the executor runs at most 32
    /// workers, no more than the active Rayon pool, within 128 MiB of scratch. Without that
    /// feature Auto stays fused, and explicit parallel policies run their shards in order.
    Auto,
}

/// Storage precision of the cached rows of `V̂⁻¹ Wᵀ`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RetainedCrossPrecision {
    /// Full `f64` rows; the default.
    #[default]
    F64,
    /// Rows stored as `f32` and widened to `f64` in each product.
    ///
    /// Gradients, point and camera blocks, Krylov vectors, reductions, damping and the state
    /// stay `f64`. The rows take half the memory; PCG convergence and the LM trajectory can
    /// change slightly. The final rank certificate reassembles in `f64`.
    F32,
}

/// Construction-time controls of retained Schur-PCG.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IterativeSchurOptions {
    maximum_iterations: usize,
    relative_tolerance_bits: u64,
    direct_fallback: bool,
    matvec: RetainedSchurMatvec,
    cross_precision: RetainedCrossPrecision,
    exact_camera_rank_diagnostics: bool,
}

impl IterativeSchurOptions {
    /// Default PCG iteration budget.
    pub const DEFAULT_MAXIMUM_ITERATIONS: usize = 600;
    /// Default accepted relative PCG residual.
    pub const DEFAULT_RELATIVE_TOLERANCE: f64 = 1e-2;

    /// Return the default options: 600 PCG iterations, a relative residual of 1e-2, the LLT
    /// fallback, the fused operator, `f64` rows, and the final camera-rank certificate.
    pub const fn new() -> Self {
        Self {
            maximum_iterations: Self::DEFAULT_MAXIMUM_ITERATIONS,
            relative_tolerance_bits: Self::DEFAULT_RELATIVE_TOLERANCE.to_bits(),
            direct_fallback: true,
            matvec: RetainedSchurMatvec::Fused,
            cross_precision: RetainedCrossPrecision::F64,
            exact_camera_rank_diagnostics: true,
        }
    }

    /// Set the PCG iteration budget; zero is rejected at workspace construction.
    #[cfg(any(test, feature = "unstable-internals"))]
    pub const fn with_maximum_iterations(mut self, maximum_iterations: usize) -> Self {
        self.maximum_iterations = maximum_iterations;
        self
    }

    /// Set the accepted relative PCG residual for ordinary LM steps.
    ///
    /// For calibrated cameras the recomputed residual `r = b − S x` is
    /// measured as `√(rᵀM⁻¹r / bᵀM⁻¹b)`, with `M` the block-diagonal
    /// preconditioner; with intrinsic groups as `‖r‖/‖b‖`.
    ///
    /// Values must be finite and strictly between zero and one; workspace construction rejects
    /// others. A step that meets the outer step or cost test with a looser residual is confirmed
    /// by a solve to `min(1e-6, √relative_cost)`, or to this tolerance when it is smaller.
    pub const fn with_relative_tolerance(mut self, relative_tolerance: f64) -> Self {
        self.relative_tolerance_bits = relative_tolerance.to_bits();
        self
    }

    /// Set whether a PCG solve that fails its residual or curvature check falls back to the
    /// exact system at the same damping.
    ///
    /// Without the fallback, that solve rejects the LM step, which raises the damping before
    /// PCG runs again, so a memory-constrained problem never materializes or factors `S` for a
    /// step.
    pub const fn with_direct_fallback(mut self, enabled: bool) -> Self {
        self.direct_fallback = enabled;
        self
    }

    /// Set the retained operator.
    #[cfg(any(test, feature = "unstable-internals", feature = "parallel"))]
    pub const fn with_matvec(mut self, matvec: RetainedSchurMatvec) -> Self {
        self.matvec = matvec;
        self
    }

    /// Set the storage precision of the cached rows.
    #[cfg(any(test, feature = "unstable-internals"))]
    pub const fn with_cross_precision(mut self, cross_precision: RetainedCrossPrecision) -> Self {
        self.cross_precision = cross_precision;
        self
    }

    /// Set whether the solve ends with the camera-rank certificate
    /// ([`SparseCameraRankAssessment`]), one sparse LLT of the undamped reduced system.
    ///
    /// Without it, a solve whose PCG attempts all succeed needs no direct storage, and reports
    /// [`SparseCameraRankAssessment::NotAssessed`]. The LLT fallback still allocates that
    /// storage when it runs, and the point-block diagnostics stay.
    #[cfg(any(test, feature = "unstable-internals"))]
    pub const fn with_exact_camera_rank_diagnostics(mut self, enabled: bool) -> Self {
        self.exact_camera_rank_diagnostics = enabled;
        self
    }

    /// Configured PCG iteration budget.
    pub const fn maximum_iterations(self) -> usize {
        self.maximum_iterations
    }

    /// Configured accepted relative PCG residual.
    pub const fn relative_tolerance(self) -> f64 {
        f64::from_bits(self.relative_tolerance_bits)
    }

    /// Whether a failed PCG solve falls back to exact LLT.
    pub const fn direct_fallback(self) -> bool {
        self.direct_fallback
    }

    /// Configured retained operator.
    pub const fn matvec(self) -> RetainedSchurMatvec {
        self.matvec
    }

    /// Configured storage precision of the cached rows.
    pub const fn cross_precision(self) -> RetainedCrossPrecision {
        self.cross_precision
    }

    /// Whether the solve ends with the camera-rank certificate.
    pub const fn exact_camera_rank_diagnostics(self) -> bool {
        self.exact_camera_rank_diagnostics
    }
}

impl Default for IterativeSchurOptions {
    fn default() -> Self {
        Self::new()
    }
}

/// Camera solver and its controls for a sparse workspace.
///
/// Each variant holds only the controls its solver uses.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SparseWorkspaceOptions {
    /// Exact LLT, cached retained Schur, or recomputed rows (calibrated cameras only), chosen
    /// once from the topology and a memory budget.
    Auto {
        /// Memory budget of the choice.
        memory_budget: SparseWorkspaceMemoryBudget,
        /// Bits of the relative PCG residual used when Auto selects retained Schur.
        iterative_relative_tolerance_bits: u64,
    },
    /// Exact sparse Cholesky with an explicit point recovery policy.
    Direct {
        /// Recovery of the point steps.
        point_back_substitution: SparsePointBackSubstitution,
    },
    /// Exact sparse Cholesky with an explicit direct-assembly policy.
    DirectWithAssembly {
        /// Recovery of the point steps.
        point_back_substitution: SparsePointBackSubstitution,
        /// Serial, fixed-worker, or topology-selected assembly.
        assembly: DirectSchurAssembly,
    },
    /// Retained Schur-PCG.
    IterativeSchur(IterativeSchurOptions),
}

impl SparseWorkspaceOptions {
    /// Return Auto under the default memory budget.
    #[cfg(feature = "unstable-internals")]
    pub const fn auto() -> Self {
        Self::Auto {
            memory_budget: SparseWorkspaceMemoryBudget::Auto,
            iterative_relative_tolerance_bits: IterativeSchurOptions::DEFAULT_RELATIVE_TOLERANCE
                .to_bits(),
        }
    }

    /// Return Auto under `memory_budget`.
    #[cfg(any(all(test, feature = "parallel"), feature = "unstable-internals"))]
    pub const fn auto_with_memory_budget(memory_budget: SparseWorkspaceMemoryBudget) -> Self {
        Self::Auto {
            memory_budget,
            iterative_relative_tolerance_bits: IterativeSchurOptions::DEFAULT_RELATIVE_TOLERANCE
                .to_bits(),
        }
    }

    /// Return Auto under `memory_budget`, with `relative_tolerance` for retained Schur.
    pub const fn auto_with_iterative_relative_tolerance(
        memory_budget: SparseWorkspaceMemoryBudget,
        relative_tolerance: f64,
    ) -> Self {
        Self::Auto {
            memory_budget,
            iterative_relative_tolerance_bits: relative_tolerance.to_bits(),
        }
    }

    /// Return exact LLT with cached point steps.
    pub const fn direct() -> Self {
        Self::Direct {
            point_back_substitution: SparsePointBackSubstitution::Cached,
        }
    }

    /// Return exact LLT with `point_back_substitution`.
    #[cfg(feature = "unstable-internals")]
    pub const fn direct_with_point_back_substitution(
        point_back_substitution: SparsePointBackSubstitution,
    ) -> Self {
        Self::Direct {
            point_back_substitution,
        }
    }

    /// Return exact LLT with `point_back_substitution` and `assembly`.
    pub const fn direct_with_assembly(
        point_back_substitution: SparsePointBackSubstitution,
        assembly: DirectSchurAssembly,
    ) -> Self {
        Self::DirectWithAssembly {
            point_back_substitution,
            assembly,
        }
    }

    /// Return exact LLT with cached point steps and `threads` assembly workers.
    #[cfg(any(test, feature = "unstable-internals"))]
    pub const fn direct_parallel(threads: usize) -> Self {
        Self::direct_with_assembly(
            SparsePointBackSubstitution::Cached,
            DirectSchurAssembly::Parallel { threads },
        )
    }

    /// Return exact LLT with cached point steps and [`DirectSchurAssembly::Auto`].
    #[cfg(any(feature = "unstable-internals", feature = "parallel"))]
    pub const fn direct_auto() -> Self {
        Self::direct_with_assembly(
            SparsePointBackSubstitution::Cached,
            DirectSchurAssembly::Auto,
        )
    }

    /// Return retained Schur-PCG with `options`.
    pub const fn iterative_schur(options: IterativeSchurOptions) -> Self {
        Self::IterativeSchur(options)
    }

    /// Return low-memory retained Schur-PCG for calibrated cameras on `threads` workers.
    ///
    /// This is [`Self::iterative_schur`] with [`RetainedSchurMatvec::RecomputedParallel`] and
    /// without the camera-rank certificate: the cross rows and the point steps are recomputed
    /// rather than cached, and a solve whose PCG attempts all succeed reports
    /// [`SparseCameraRankAssessment::NotAssessed`]. The LLT fallback can still allocate the
    /// direct storage. `threads` sets the executor width only and must be positive. A caller
    /// that needs the rank certificate, or other PCG controls, builds
    /// [`IterativeSchurOptions`] itself.
    #[cfg(feature = "unstable-internals")]
    pub const fn low_memory(threads: usize) -> Self {
        Self::IterativeSchur(
            IterativeSchurOptions::new()
                .with_matvec(RetainedSchurMatvec::RecomputedParallel { threads })
                .with_exact_camera_rank_diagnostics(false),
        )
    }

    /// Return the requested camera solver, or `None` for [`Self::Auto`], whose choice depends
    /// on the topology: read it from the workspace's [`SparseExecutionDecision`].
    #[cfg(feature = "unstable-internals")]
    pub const fn camera_solver(self) -> Option<SparseCameraSolver> {
        match self {
            Self::Auto { .. } => None,
            Self::Direct { .. } | Self::DirectWithAssembly { .. } => {
                Some(SparseCameraSolver::DirectLlt)
            }
            Self::IterativeSchur(_) => Some(SparseCameraSolver::IterativeSchur),
        }
    }
}

impl Default for SparseWorkspaceOptions {
    fn default() -> Self {
        Self::direct()
    }
}

/// How the camera steps of one sparse solve were computed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SparseCameraSolveQuality {
    /// Every camera step passed to nonlinear acceptance used exact LLT, or no
    /// camera step was produced.
    Direct,
    /// Every camera step was a PCG solve within its residual bound.
    ResidualBoundedIterativeSchur,
    /// At least one PCG attempt was replaced by exact LLT.
    IterativeSchurWithDirectFallback,
}

/// Final rank evidence of the reduced camera system.
///
/// The evidence is an inertia test. The undamped system, scaled to a unit diagonal, is factored
/// after a downward shift of 64·ε·D·λmax, so it counts as full rank only when every eigenvalue
/// exceeds that cutoff: an exact null direction is reported whatever the rounding of the
/// factorization. λmax is an estimate, not a bound: a Lanczos iteration from a fixed
/// pseudo-random start approaches the largest eigenvalue from below, and falls more than 13%
/// short only for a start that a random draw picks with probability below 10⁻⁶. The cutoff can
/// then lie up to 13% below the one the exact λmax gives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SparseCameraRankAssessment {
    /// The certificate did not run: [`IterativeSchurOptions`] disabled it.
    NotAssessed,
    /// The fixed-gauge reduced camera system is numerically full rank.
    FullRank,
    /// A free-gauge system has only the expected independent scale null.
    OnlyExpectedScaleGauge,
    /// The reduced system is singular or indefinite after accounting for the
    /// selected gauge.
    RankDeficientOrIndefinite,
}

/// Final structural and numerical evidence of a sparse solve.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SparseBundleAdjustmentDiagnostics {
    /// Dimension of the Schur-reduced camera-side system.
    ///
    /// For self-calibration this includes free pose and intrinsic parameters.
    /// [`Self::reduced_dimension`] returns the same value.
    pub pose_dimension: usize,
    /// Stored scalar entries in the lower triangle of that system.
    pub reduced_nonzero_count: usize,
    /// Exact reduced-system rank assessment.
    ///
    /// [`Self::reduced_rank_assessment`] returns the same value. It is a rank
    /// assessment, not a spectral condition number.
    pub pose_rank: SparseCameraRankAssessment,
    /// Number of eliminated point blocks that were numerically singular.
    pub weak_point_count: usize,
    /// Worst reciprocal condition estimate among eliminated point blocks.
    pub minimum_point_hessian_reciprocal_condition_number: f64,
    /// Smallest final undamped camera curvature used to construct the LM
    /// damping diagonal.
    ///
    /// Despite the field name, this is measured before point Schur
    /// elimination.
    pub minimum_reduced_diagonal: f64,
    /// Largest final undamped camera curvature used to construct the LM
    /// damping diagonal.
    pub maximum_reduced_diagonal: f64,
    /// Number of camera damping-diagonal entries raised by the selected
    /// damping-floor policy before point Schur elimination.
    pub damping_floor_clamp_count: usize,
}

impl SparseBundleAdjustmentDiagnostics {
    /// Dimension of the camera-side reduced system.
    ///
    /// This includes variable radial-intrinsic groups for self-calibration.
    #[cfg(feature = "unstable-internals")]
    pub const fn reduced_dimension(self) -> usize {
        self.pose_dimension
    }

    /// Exact rank assessment of the reduced system.
    #[cfg(feature = "unstable-internals")]
    pub const fn reduced_rank_assessment(self) -> SparseCameraRankAssessment {
        self.pose_rank
    }

    /// Whether no camera or point degeneracy was detected.
    ///
    /// This returns true for [`SparseCameraRankAssessment::NotAssessed`] when every point block
    /// is valid; read [`Self::pose_rank`] when the camera rank must be certified.
    pub const fn is_well_constrained(self) -> bool {
        !matches!(
            self.pose_rank,
            SparseCameraRankAssessment::RankDeficientOrIndefinite
        ) && self.weak_point_count == 0
    }
}

/// Outcome of an in-place sparse multi-view solve.
#[must_use = "inspect status and diagnostics before accepting the BA solution"]
#[non_exhaustive]
#[derive(Clone, Copy, Debug)]
pub struct SparseBundleAdjustmentReport {
    /// Loss used by the solve.
    pub loss: Loss,
    /// Explicit numerical solution status.
    pub status: RefinementStatus,
    /// Scale-gauge treatment used by the solve.
    pub scale_gauge: ScaleGauge,
    /// Camera-pose coordinates active in the solve.
    pub camera_pose_variables: CameraPoseVariables,
    /// Preserved baseline norm, or `None` for another gauge choice.
    pub fixed_baseline: Option<f64>,
    /// Number of camera poses.
    pub pose_count: usize,
    /// Number of refined 3D points.
    pub point_count: usize,
    /// Number of camera observations.
    pub observation_count: usize,
    /// Final measurements outside the camera model's unambiguous inverse
    /// domain.
    ///
    /// A nonzero count does not invalidate the forward BA objective: robust
    /// outliers may legitimately remain. Downstream triangulation should use
    /// lifecycle decisions or otherwise exclude these measurements.
    pub noninvertible_measurement_count: usize,
    /// LM iterations attempted.
    pub iteration_count: usize,
    /// Trial steps accepted.
    pub accepted_step_count: usize,
    /// Trial steps rejected.
    pub rejected_step_count: usize,
    /// The rejected steps by reason; their total is `rejected_step_count`.
    pub step_rejections: StepRejections,
    /// Initial robust objective. Under point deactivation it counts the points the solve took
    /// out later, which `final_cost` leaves out.
    pub initial_cost: f64,
    /// Final robust objective, without the points the solve took out of its objective.
    pub final_cost: f64,
    /// Initial unweighted residual root-mean-square, over the observations `initial_cost` counts.
    pub initial_rmse: f64,
    /// Final unweighted residual root-mean-square, over the observations `final_cost` counts.
    pub final_rmse: f64,
    /// Maximum diagonal-curvature-scaled camera-or-point gradient from a fresh
    /// final-state linearization with zero LM damping.
    pub gradient_inf_norm: f64,
    /// Size of the last accepted step that the step stop test measures: the square root of its
    /// Gauss-Newton energy `ΔᵀHΔ` over twice the cost (or the cost floor, if larger).
    pub step_norm: f64,
    /// Initial dimensionless Nielsen damping value used by this solve.
    pub initial_damping: f64,
    /// Final dimensionless Nielsen damping value.
    pub final_damping: f64,
    /// Gain ratio from the last evaluated finite trial step, if available.
    pub last_gain_ratio: Option<f64>,
    /// How camera-system steps passed to nonlinear acceptance were computed.
    /// Rejected iterative attempts remain visible through the iteration,
    /// residual, and unavailable-fallback evidence below.
    pub camera_solve_quality: SparseCameraSolveQuality,
    /// Retained-Schur camera steps passed to the nonlinear acceptance test.
    pub retained_camera_steps: usize,
    /// Iterative attempts replaced by exact LLT at the same damping.
    pub direct_fallback_steps: usize,
    /// Failed iterative attempts rejected so LM could increase damping instead
    /// of materializing an exact direct fallback.
    pub iterative_retry_steps: usize,
    /// Iterative attempts whose exact LLT fallback storage was unavailable.
    ///
    /// These attempts are rejected and retried by LM without propagating an
    /// error after earlier accepted steps have mutated caller-owned state.
    /// They are not included in [`Self::direct_fallback_steps`]. Call
    /// `try_reserve_direct_storage` before solving to make storage failure an
    /// early, explicit error instead.
    pub unavailable_direct_fallback_steps: usize,
    /// Total retained inner iterations evaluated, including rejected attempts.
    pub retained_inner_iterations: usize,
    /// Largest finite relative camera residual among completed attempts, in the
    /// solve's stop measure.
    pub maximum_retained_relative_residual: Option<f64>,
    /// Relative camera residual, in the solve's stop measure, that confirmed
    /// outer step or cost convergence, if iterative Schur supplied the
    /// terminating step.
    pub convergence_confirmation_relative_residual: Option<f64>,
    /// Largest finite residual reported by a linear-guard rejection.
    pub maximum_rejected_iterative_relative_residual: Option<f64>,
    /// Final sparse rank and point-block evidence.
    pub diagnostics: SparseBundleAdjustmentDiagnostics,
    /// The workspace's backend, memory and worker decision.
    pub execution_decision: SparseExecutionDecision,
    /// Solver-specific storage reserved after the solve completes.
    ///
    /// Unlike the construction-time execution estimate, this includes storage
    /// allocated lazily for the direct fallback or exact diagnostics. Common
    /// pose, point, and symbolic-topology storage is excluded.
    pub solver_working_set_bytes: usize,
}

impl PartialEq for SparseBundleAdjustmentReport {
    fn eq(&self, other: &Self) -> bool {
        self.loss == other.loss
            && self.status == other.status
            && self.scale_gauge == other.scale_gauge
            && self.camera_pose_variables == other.camera_pose_variables
            && self.fixed_baseline == other.fixed_baseline
            && self.pose_count == other.pose_count
            && self.point_count == other.point_count
            && self.observation_count == other.observation_count
            && self.noninvertible_measurement_count == other.noninvertible_measurement_count
            && self.iteration_count == other.iteration_count
            && self.accepted_step_count == other.accepted_step_count
            && self.rejected_step_count == other.rejected_step_count
            && self.step_rejections == other.step_rejections
            && self.initial_cost == other.initial_cost
            && self.final_cost == other.final_cost
            && self.initial_rmse == other.initial_rmse
            && self.final_rmse == other.final_rmse
            && self.gradient_inf_norm == other.gradient_inf_norm
            && self.step_norm == other.step_norm
            && self.initial_damping == other.initial_damping
            && self.final_damping == other.final_damping
            && self.last_gain_ratio == other.last_gain_ratio
            && self.camera_solve_quality == other.camera_solve_quality
            && self.retained_camera_steps == other.retained_camera_steps
            && self.direct_fallback_steps == other.direct_fallback_steps
            && self.iterative_retry_steps == other.iterative_retry_steps
            && self.unavailable_direct_fallback_steps == other.unavailable_direct_fallback_steps
            && self.retained_inner_iterations == other.retained_inner_iterations
            && self.maximum_retained_relative_residual == other.maximum_retained_relative_residual
            && self.convergence_confirmation_relative_residual
                == other.convergence_confirmation_relative_residual
            && self.maximum_rejected_iterative_relative_residual
                == other.maximum_rejected_iterative_relative_residual
            && self.diagnostics == other.diagnostics
            && self.execution_decision == other.execution_decision
            && self.solver_working_set_bytes == other.solver_working_set_bytes
    }
}

impl SparseBundleAdjustmentReport {
    /// This solve's report with the work of the `earlier` solves added: their iterations, accepted
    /// and rejected steps, and rejection reasons. Everything else, the state metrics, the status
    /// and the certificate, stays this solve's.
    pub(crate) fn with_earlier_work(mut self, earlier: &Self) -> Self {
        self.iteration_count += earlier.iteration_count;
        self.accepted_step_count += earlier.accepted_step_count;
        self.rejected_step_count += earlier.rejected_step_count;
        self.step_rejections = self.step_rejections.plus(earlier.step_rejections);
        self
    }

    /// Retained iterative camera steps passed to nonlinear acceptance testing.
    #[cfg(feature = "unstable-internals")]
    pub const fn retained_camera_steps(&self) -> usize {
        self.retained_camera_steps
    }

    /// Total inner iterations for any retained Schur solver.
    #[cfg(feature = "unstable-internals")]
    pub const fn retained_inner_iterations(&self) -> usize {
        self.retained_inner_iterations
    }

    /// Largest finite residual reported by any retained Schur solver.
    #[cfg(feature = "unstable-internals")]
    pub const fn maximum_retained_relative_residual(&self) -> Option<f64> {
        self.maximum_retained_relative_residual
    }

    /// Iterative Schur camera steps passed to the nonlinear acceptance test.
    #[cfg(feature = "unstable-internals")]
    pub const fn iterative_camera_steps(&self) -> usize {
        match self.camera_solve_quality {
            SparseCameraSolveQuality::ResidualBoundedIterativeSchur
            | SparseCameraSolveQuality::IterativeSchurWithDirectFallback => {
                self.retained_camera_steps
            }
            SparseCameraSolveQuality::Direct => 0,
        }
    }

    /// Total retained inner iterations, including rejected attempts.
    #[cfg(any(test, feature = "unstable-internals"))]
    pub const fn iterative_inner_iterations(&self) -> usize {
        match self.camera_solve_quality {
            SparseCameraSolveQuality::ResidualBoundedIterativeSchur
            | SparseCameraSolveQuality::IterativeSchurWithDirectFallback => {
                self.retained_inner_iterations
            }
            SparseCameraSolveQuality::Direct if self.unavailable_direct_fallback_steps > 0 => {
                self.retained_inner_iterations
            }
            SparseCameraSolveQuality::Direct => 0,
        }
    }

    /// Largest finite relative residual among iterative Schur attempts, in the
    /// solve's stop measure.
    #[cfg(feature = "unstable-internals")]
    pub const fn maximum_iterative_relative_residual(&self) -> Option<f64> {
        match self.camera_solve_quality {
            SparseCameraSolveQuality::ResidualBoundedIterativeSchur
            | SparseCameraSolveQuality::IterativeSchurWithDirectFallback => {
                self.maximum_retained_relative_residual
            }
            SparseCameraSolveQuality::Direct if self.unavailable_direct_fallback_steps > 0 => {
                self.maximum_retained_relative_residual
            }
            SparseCameraSolveQuality::Direct => None,
        }
    }

    /// Relative residual, in the solve's stop measure, of the iterative step
    /// that confirmed outer convergence, if any.
    #[cfg(feature = "unstable-internals")]
    pub const fn iterative_convergence_confirmation_relative_residual(&self) -> Option<f64> {
        self.convergence_confirmation_relative_residual
    }
}

/// Failure to construct or use a sparse backend.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SparseBundleAdjustmentError {
    /// The ordinary multi-view problem is invalid.
    Problem(MultiViewBundleAdjustmentError),
    /// The solve topology differs from the graph used to construct the
    /// workspace.
    ///
    /// Self-calibration topology also includes intrinsic grouping and the
    /// fixed-block layout.
    TopologyMismatch,
    /// A translation-norm gauge requires the reference camera center to be held.
    GaugeReferenceCenterIsFree,
    /// Faer could not analyze the reduced sparsity pattern.
    SymbolicFactorization,
    /// Faer's reusable numerical factor or solve buffer could not be
    /// allocated.
    NumericalWorkspaceAllocation,
    /// An automatic workspace policy requested a zero-byte budget.
    WorkspaceMemoryBudgetMustBePositive,
    /// An exact fallback, rank certificate, or covariance needs the direct storage that the
    /// automatic plan excluded because its estimate exceeds the memory budget.
    DirectStorageExceedsMemoryBudget,
    /// A fixed parallel direct-Schur policy requested zero workers.
    DirectSchurThreadsMustBePositive,
    /// Parallel direct assembly requires cached point back-substitution rows.
    DirectSchurParallelRequiresCachedPoints,
    /// The compact direct-assembly index exceeded its 32-bit fields.
    DirectSchurIndexCapacityOverflow,
    /// The persistent direct-Schur worker pool could not be constructed.
    #[cfg_attr(
        not(any(feature = "parallel", feature = "unstable-internals")),
        allow(dead_code, reason = "reachable only through a parallel policy")
    )]
    DirectSchurThreadPoolBuild,
    /// A parallel retained Schur operator was requested with zero workers.
    RetainedSchurThreadsMustBePositive,
    /// The compact retained index exceeded its 32-bit point or cross-row fields.
    RetainedSchurIndexCapacityOverflow,
    /// The persistent retained-Schur worker pool could not be constructed.
    #[cfg_attr(
        not(any(feature = "parallel", feature = "unstable-internals")),
        allow(dead_code, reason = "reachable only through a parallel policy")
    )]
    RetainedSchurThreadPoolBuild,
    /// Parallel recomputed cross rows require fixed intrinsics.
    RecomputedSchurUnsupportedForSelfCalibration,
    /// A zero PCG iteration guard was requested.
    IterativeSchurIterationsMustBePositive,
    /// The requested PCG relative residual was not finite and in `(0, 1)`.
    IterativeSchurToleranceInvalid,
    /// The configured initial LM damping was not finite and positive.
    InitialDampingInvalid,
}

impl SparseBundleAdjustmentError {
    /// Whether retrying after reducing memory pressure or concurrency may
    /// succeed without changing the numerical problem.
    pub const fn is_resource_exhausted(self) -> bool {
        matches!(
            self,
            Self::NumericalWorkspaceAllocation
                | Self::DirectStorageExceedsMemoryBudget
                | Self::DirectSchurIndexCapacityOverflow
                | Self::DirectSchurThreadPoolBuild
                | Self::RetainedSchurIndexCapacityOverflow
                | Self::RetainedSchurThreadPoolBuild
        )
    }
}

impl fmt::Display for SparseBundleAdjustmentError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Problem(error) => error.fmt(formatter),
            Self::TopologyMismatch => formatter.write_str(
                "measurements, counts, gauge, intrinsic grouping, or fixed blocks do not match the sparse workspace topology",
            ),
            Self::GaugeReferenceCenterIsFree => formatter.write_str(
                "a translation-norm gauge requires the center of camera zero to be fixed",
            ),
            Self::SymbolicFactorization => {
                formatter.write_str("faer could not analyze the reduced camera sparsity pattern")
            }
            Self::NumericalWorkspaceAllocation => {
                formatter.write_str("faer numerical workspace allocation failed")
            }
            Self::WorkspaceMemoryBudgetMustBePositive => {
                formatter.write_str("the sparse workspace memory budget must be positive")
            }
            Self::DirectStorageExceedsMemoryBudget => formatter.write_str(
                "exact direct storage exceeds the sparse workspace memory budget",
            ),
            Self::DirectSchurThreadsMustBePositive => {
                formatter.write_str("parallel direct Schur requires at least one worker thread")
            }
            Self::DirectSchurParallelRequiresCachedPoints => formatter.write_str(
                "parallel direct Schur requires cached point back-substitution rows",
            ),
            Self::DirectSchurIndexCapacityOverflow => formatter
                .write_str("the compact direct Schur index exceeds 32-bit capacity"),
            Self::DirectSchurThreadPoolBuild => {
                formatter.write_str("the direct Schur worker pool could not be constructed")
            }
            Self::RetainedSchurThreadsMustBePositive => {
                formatter.write_str("parallel retained Schur requires at least one worker thread")
            }
            Self::RetainedSchurIndexCapacityOverflow => {
                formatter.write_str("the compact retained Schur index exceeds 32-bit capacity")
            }
            Self::RetainedSchurThreadPoolBuild => {
                formatter.write_str("the retained Schur worker pool could not be constructed")
            }
            Self::RecomputedSchurUnsupportedForSelfCalibration => formatter.write_str(
                "parallel recomputed Schur cross rows require fixed intrinsics",
            ),
            Self::IterativeSchurIterationsMustBePositive => {
                formatter.write_str("iterative Schur requires at least one PCG iteration")
            }
            Self::IterativeSchurToleranceInvalid => formatter
                .write_str("iterative Schur relative tolerance must be finite and in (0, 1)"),
            Self::InitialDampingInvalid => {
                formatter.write_str("initial LM damping must be finite and positive")
            }
        }
    }
}

impl Error for SparseBundleAdjustmentError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Problem(error) => Some(error),
            _ => None,
        }
    }
}

impl From<MultiViewBundleAdjustmentError> for SparseBundleAdjustmentError {
    fn from(error: MultiViewBundleAdjustmentError) -> Self {
        Self::Problem(error)
    }
}
