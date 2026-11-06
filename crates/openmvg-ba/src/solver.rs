// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

use nalgebra::{Matrix2x3, Matrix3, Matrix6, Point3};
use openmvg_core::camera::{Camera, CameraModel, PinholeCamera};
use openmvg_core::model::{CameraIntrinsics, WorldToCameraPose};

use crate::numerics::refine::StepRejections;
use crate::{
    BundleObservation, BundleProblem, BundleState, IntrinsicVariables, ResidualScale, ResidualSpace,
};

/// How the native adjuster solves the linear system of each step.
///
/// Each Levenberg-Marquardt step solves a linear system over every pose, intrinsic and point.
/// The native adjuster first eliminates the points: each point's 3 × 3 block is independent, so
/// the points drop out and leave a much smaller system over the camera parameters alone, the
/// reduced camera system (the Schur complement). The policy chooses how to solve that system;
/// the points then follow by back-substitution.
///
/// # When to change it
///
/// Keep [`Auto`](Self::Auto): it factors the camera system exactly on small and medium
/// problems, and switches to the iterative solver on large, densely connected ones or when the
/// factorization does not fit the workspace budget. Choose [`Direct`](Self::Direct) to force the
/// exact factorization, raising [`SolveConfig::with_workspace_budget_bytes`] if it does not fit.
/// Choose [`Iterative`](Self::Iterative) to keep memory low even when the factorization would
/// fit; its steps are approximate, so it usually needs more iterations. Each choice is
/// deterministic, but the two take different steps, so their results can differ within the
/// convergence tolerances. [`SolveDiagnostics::linear_solver`] reports the one that ran.
///
/// Every solve ends with an exact rank check of the camera system, which
/// [`Solution::audit_for_commit`] needs, even when the iterative solver took the steps. Only
/// `Auto` under an explicit [`SolveConfig::with_workspace_budget_bytes`] can skip it, when no
/// storage of the iterative solver within the budget leaves room for the check. `Auto` prefers a
/// smaller storage that leaves room for the check, so a larger budget never loses a check that a
/// smaller one keeps. A skipped check reports
/// [`Observability::NotAssessed`](crate::Observability::NotAssessed), and the audit fails: raise
/// the budget, or choose `Iterative`, which always keeps the check. The budget is not the only
/// cause: a [`SolveStatus::Skipped`] result whose solve had moved reports `NotAssessed` too.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum LinearSolver {
    /// Choose the solver from the problem's structure and the workspace budget
    /// ([`SolveConfig::workspace_budget_bytes`]). A problem whose exact factorization would cost
    /// much more than the conjugate gradients that replace it, typically thousands of camera
    /// parameters on a densely connected camera graph, gets the iterative solver. Otherwise the
    /// exact factorization runs when it fits comfortably within the budget, and the iterative
    /// solver when it does not. The choice is made once, when the workspace is built, and kept
    /// for every iteration. It depends on the problem alone, not on the machine or its threads,
    /// so it is the same on every host. The sparse factorization runs on one thread (only a nearly
    /// dense one is split into tiles across threads), while the iterative solver uses every
    /// thread; so in serial and WASM builds `Direct` can be the faster choice for a problem on
    /// which `Auto` picks the iterative solver.
    #[default]
    Auto,
    /// Exact sparse factorization of the reduced camera system.
    Direct,
    /// Conjugate gradients on the reduced camera system, preconditioned by its per-camera
    /// diagonal blocks (block Jacobi), plus a correction on the seven motions that move the whole
    /// scene when intrinsics are fixed; it needs less memory than the factorization on large
    /// problems.
    Iterative,
}

/// Iteration limit, stopping tolerances and linear-solver settings of a solve; they do not change
/// the objective.
///
/// Start from [`SolveConfig::default`] and override fields with the `with_*` methods.
/// [`SolveConfig::validate`] checks the values when a solve starts. The defaults are 50
/// iterations, a function tolerance of `1e-6`, a gradient tolerance of `1e-10`, a parameter
/// tolerance of `1e-8`, [`LinearSolver::Auto`], and an automatic workspace budget
/// (`NativeBundleAdjuster::AUTO_WORKSPACE_BYTES`, 1 GiB). Each tolerance says what its stop
/// rule measures; the exact tests may change between releases. The defaults suit most problems:
/// loosen a tolerance to stop sooner, or tighten it to settle closer to the minimum, within the
/// iteration limit.
///
/// It is `Copy`, so the same `config` can go to a solve and then to
/// [`Solution::audit_for_commit`].
///
/// ```
/// use openmvg_ba::SolveConfig;
///
/// let config = SolveConfig::default().with_max_iterations(100);
/// assert!(config.validate().is_ok());
/// assert_eq!(config.max_iterations(), 100);
/// ```
#[derive(Clone, Copy, Debug)]
pub struct SolveConfig {
    max_iterations: usize,
    function_tolerance: f64,
    gradient_tolerance: f64,
    parameter_tolerance: f64,
    linear_solver: LinearSolver,
    workspace_budget_bytes: Option<u128>,
    /// Whether the solve starts where a solve of the same problem in the same loss ended, as the
    /// native adjuster's re-solves do; set only inside the crate.
    #[cfg(feature = "faer")]
    resumes: bool,
}

config_accessors!(SolveConfig {
    /// Iteration limit of each solve; must be positive.
    ///
    /// When a native solve with fixed intrinsics takes weak points out and brings them back at
    /// the end, it runs one more round with the iterations left, at least eight, so it can run up
    /// to eight iterations past the limit. The native adjuster can also solve again, to hold
    /// intrinsic blocks or quarantine points; [`SolveReport::iteration_count`] counts the
    /// iterations of every solve.
    copy max_iterations, with_max_iterations: usize;
    /// Relative cost tolerance: how small the relative decrease of the objective over an
    /// accepted step must be to stop; must be finite and positive.
    copy function_tolerance, with_function_tolerance: f64;
    /// Relative gradient tolerance: how small the gradient must be, relative to the objective,
    /// to stop; must be finite and positive.
    copy gradient_tolerance, with_gradient_tolerance: f64;
    /// Step tolerance: how small a step must be to stop; must be finite and positive.
    copy parameter_tolerance, with_parameter_tolerance: f64;
    /// Linear-solver policy of the native adjuster.
    copy linear_solver, with_linear_solver: LinearSolver;
});

impl SolveConfig {
    /// This configuration for a re-solve that starts where a solve in the same loss ended.
    #[cfg(feature = "faer")]
    pub(crate) const fn resuming(mut self) -> Self {
        self.resumes = true;
        self
    }

    /// Whether the solve starts where a solve in the same loss ended ([`Self::resuming`]).
    #[cfg(feature = "faer")]
    pub(crate) const fn resumes(&self) -> bool {
        self.resumes
    }

    /// Bound the linear-solver workspace, in bytes; must be positive.
    ///
    /// The native adjuster selects its linear-solver strategy against this budget and refuses,
    /// before iterating, a solve whose workspace exceeds it
    /// ([`SolveError::ResourceExhausted`]). The count includes every worker thread the problem
    /// size admits, even on a smaller thread pool, so the same budget makes the same decision on
    /// every machine, and the numeric storage a solve allocates after it starts, such as the
    /// factorization behind the iterative solver's exact steps and final rank check. It leaves
    /// out the index structures of the exact system (its sparsity pattern, its assembly map and
    /// its symbolic factorization), so the memory a solve holds can exceed the budget by them.
    #[must_use]
    pub const fn with_workspace_budget_bytes(mut self, workspace_budget_bytes: u128) -> Self {
        self.workspace_budget_bytes = Some(workspace_budget_bytes);
        self
    }

    /// Linear-solver workspace budget in bytes.
    ///
    /// `None`, the default, selects the budget automatically: the native adjuster plans its
    /// linear-solver strategy against `NativeBundleAdjuster::AUTO_WORKSPACE_BYTES` and still
    /// runs a problem whose smallest strategy exceeds it.
    #[must_use]
    pub const fn workspace_budget_bytes(&self) -> Option<u128> {
        self.workspace_budget_bytes
    }

    /// Check the iteration limit, tolerances and workspace budget.
    ///
    /// Bundle adjusters call this when a solve starts.
    ///
    /// # Errors
    ///
    /// [`SolveError::InvalidConfig`] naming the first setting that is zero, negative or not
    /// finite.
    pub fn validate(&self) -> Result<(), SolveError> {
        if self.max_iterations == 0 {
            return Err(SolveError::InvalidConfig("max_iterations must be positive"));
        }
        for (name, value) in [
            ("function_tolerance", self.function_tolerance),
            ("gradient_tolerance", self.gradient_tolerance),
            ("parameter_tolerance", self.parameter_tolerance),
        ] {
            if !value.is_finite() || value <= 0.0 {
                return Err(SolveError::InvalidConfig(name));
            }
        }
        if self.workspace_budget_bytes == Some(0) {
            return Err(SolveError::InvalidConfig(
                "workspace_budget_bytes must be positive",
            ));
        }
        Ok(())
    }
}

impl Default for SolveConfig {
    fn default() -> Self {
        Self {
            max_iterations: 50,
            function_tolerance: 1.0e-6,
            gradient_tolerance: 1.0e-10,
            parameter_tolerance: 1.0e-8,
            linear_solver: LinearSolver::Auto,
            workspace_budget_bytes: None,
            #[cfg(feature = "faer")]
            resumes: false,
        }
    }
}

/// Reason a converged solve stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ConvergenceReason {
    /// The objective stopped decreasing, within [`SolveConfig::function_tolerance`].
    Objective,
    /// The gradient vanished, within [`SolveConfig::gradient_tolerance`].
    Gradient,
    /// The steps became negligible, within [`SolveConfig::parameter_tolerance`].
    Step,
}

/// How a solve ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum SolveStatus {
    /// A [`SolveConfig`] tolerance was satisfied.
    Converged(ConvergenceReason),
    /// No tolerance was satisfied at the returned state within [`SolveConfig::max_iterations`]:
    /// the iterations ran out, or the native adjuster returned its input or an earlier iterate
    /// that fitted better than the state the iterations ended at. A returned input fails
    /// [`Solution::audit_for_commit`], since the objective did not drop.
    MaxIterations,
    /// No acceptable finite step could be found.
    Stalled,
    /// The final local information is rank deficient.
    Degenerate,
    /// The input state is returned unchanged, for example when a converged solve only raised the
    /// objective by round-off. The iteration and step counts still count the work done. When the
    /// solve had moved, its checks described the discarded result, so they are dropped and
    /// [`Solution::audit_for_commit`] refuses the result
    /// ([`AuditError::ObservabilityNotAssessed`]); a solve that never moved keeps them.
    Skipped,
}

/// Rank evidence from the final undamped normal equations: whether the observations determine
/// every free camera coordinate once the gauge is fixed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum Observability {
    /// The gauge-reduced camera system has full rank, the usual report. Under
    /// [`Gauge::Free`](crate::Gauge::Free) with nothing that fixes the scale, the native adjuster
    /// holds the scale at its starting value, so a full rank there means the scale came from the
    /// start, not from the observations.
    FullRank,
    /// The only rank deficiency is the scale direction left free by
    /// [`Gauge::Free`](crate::Gauge::Free). Read it as [`Self::FullRank`] under a free gauge. The
    /// native adjuster does not report it: it holds or fixes the scale of every solve, so its
    /// rank checks, including the one it runs on a subset of the tracks when the full camera
    /// system does not fit the workspace budget, find full rank.
    OnlyExpectedGauge,
    /// The camera system is rank deficient beyond the expected gauge, or indefinite. A direction
    /// whose curvature is at rounding level counts as deficient.
    RankDeficient,
    /// Rank was not assessed, under an explicit workspace budget too small for the check
    /// ([`LinearSolver`]) or after a [`SolveStatus::Skipped`] solve that had moved;
    /// [`Solution::audit_for_commit`] rejects this.
    #[default]
    NotAssessed,
}

/// Rank, dimension and weak-point count of the final undamped reduced camera system.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ObservabilityDiagnostics {
    pose_rank: usize,
    pose_dimension: usize,
    weak_point_count: usize,
}

impl ObservabilityDiagnostics {
    /// For adjuster implementers: record the rank evidence of the reduced camera system.
    ///
    /// Fails with [`SolutionError::InvalidReport`] when `pose_dimension` is zero or `pose_rank`
    /// exceeds it.
    pub fn try_new(
        pose_rank: usize,
        pose_dimension: usize,
        weak_point_count: usize,
    ) -> Result<Self, SolutionError> {
        if pose_dimension == 0 || pose_rank > pose_dimension {
            return Err(SolutionError::InvalidReport);
        }
        Ok(Self {
            pose_rank,
            pose_dimension,
            weak_point_count,
        })
    }

    /// Rank of the undamped gauge-reduced camera system, whose size is [`Self::pose_dimension`].
    ///
    /// The native adjuster reports [`Self::pose_dimension`] when the system has full rank and 0
    /// when it finds any deficiency; it does not count the missing directions.
    #[must_use]
    pub const fn pose_rank(self) -> usize {
        self.pose_rank
    }

    /// Free coordinates of the camera system after gauge removal; positive. They are the free
    /// pose coordinates, plus the free intrinsic coordinates when intrinsics are refined. Four
    /// free poses under a fixed baseline, for example, have 4 × 6 = 24 pose coordinates, of
    /// which the gauge fixes 7, leaving 17.
    #[must_use]
    pub const fn pose_dimension(self) -> usize {
        self.pose_dimension
    }

    /// Points left in the solved system whose 3 × 3 block the solver could not eliminate: the
    /// weakest of the points the crate documentation's
    /// [weak and quarantined points](crate#weak-and-quarantined-points) section defines.
    #[must_use]
    pub const fn weak_point_count(self) -> usize {
        self.weak_point_count
    }
}

/// Stationarity of the returned state, measured from a fresh linearization with zero
/// Levenberg-Marquardt damping.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StationarityAudit {
    scaled_gradient_inf_norm: f64,
}

impl StationarityAudit {
    /// For adjuster implementers: record the scaled gradient computed at the returned state with
    /// zero damping.
    ///
    /// Fails with [`SolutionError::InvalidStationarityAudit`] when it is negative or not finite.
    pub fn try_from_fresh_zero_damping(
        scaled_gradient_inf_norm: f64,
    ) -> Result<Self, SolutionError> {
        if !scaled_gradient_inf_norm.is_finite() || scaled_gradient_inf_norm < 0.0 {
            return Err(SolutionError::InvalidStationarityAudit);
        }
        Ok(Self {
            scaled_gradient_inf_norm,
        })
    }

    /// Largest gradient coordinate divided by the square root of its diagonal
    /// Gauss-Newton curvature; finite and non-negative.
    ///
    /// Read it against [`SolveConfig::gradient_tolerance`]: a solve that stopped on its gradient
    /// passes [`Solution::audit_for_commit`] only when this is at most the gradient tolerance
    /// times one plus the final objective.
    #[must_use]
    pub const fn scaled_gradient_inf_norm(self) -> f64 {
        self.scaled_gradient_inf_norm
    }
}

/// Diagnostics of the final state: step counts, rank, weak points and stationarity, which
/// [`Solution::audit_for_commit`] reads.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SolveDiagnostics {
    accepted_step_count: usize,
    rejected_step_count: usize,
    step_rejections: StepRejections,
    stationarity: Option<StationarityAudit>,
    observability: Observability,
    weak_point_count: Option<usize>,
    quarantined_point_count: usize,
    noninvertible_observation_count: Option<usize>,
    observability_details: Option<ObservabilityDiagnostics>,
    linear_solver: Option<LinearSolver>,
}

impl SolveDiagnostics {
    /// For adjuster implementers: record final-state diagnostics; each argument is read back by
    /// the getter of the same name. Observability details stay unset until
    /// [`Self::with_observability_details`].
    #[must_use]
    pub const fn new(
        accepted_step_count: usize,
        rejected_step_count: usize,
        stationarity: StationarityAudit,
        observability: Observability,
        weak_point_count: usize,
        noninvertible_observation_count: usize,
    ) -> Self {
        Self {
            accepted_step_count,
            rejected_step_count,
            step_rejections: StepRejections {
                linearization: 0,
                step_solve: 0,
                candidate: 0,
                insufficient_reduction: 0,
            },
            stationarity: Some(stationarity),
            observability,
            weak_point_count: Some(weak_point_count),
            quarantined_point_count: 0,
            noninvertible_observation_count: Some(noninvertible_observation_count),
            observability_details: None,
            linear_solver: None,
        }
    }

    /// For adjuster implementers: record why the solve rejected its trial steps.
    #[must_use]
    pub const fn with_step_rejections(mut self, step_rejections: StepRejections) -> Self {
        self.step_rejections = step_rejections;
        self
    }

    /// For adjuster implementers: record how many points the solver held out (quarantined).
    #[must_use]
    pub const fn with_quarantined_point_count(mut self, quarantined_point_count: usize) -> Self {
        self.quarantined_point_count = quarantined_point_count;
        self
    }

    /// For adjuster implementers: attach the rank evidence of the reduced camera system.
    #[must_use]
    pub const fn with_observability_details(mut self, details: ObservabilityDiagnostics) -> Self {
        self.observability_details = Some(details);
        self
    }

    /// For adjuster implementers: record the linear solver that solved the camera system,
    /// [`LinearSolver::Direct`] or [`LinearSolver::Iterative`].
    #[must_use]
    pub const fn with_linear_solver(mut self, linear_solver: LinearSolver) -> Self {
        self.linear_solver = Some(linear_solver);
        self
    }

    /// The linear solver that solved the camera system, [`LinearSolver::Direct`] or
    /// [`LinearSolver::Iterative`]: under [`LinearSolver::Auto`], the one it chose. `None` when
    /// the adjuster does not report it.
    #[must_use]
    pub const fn linear_solver(self) -> Option<LinearSolver> {
        self.linear_solver
    }

    /// Nonlinear steps accepted, including those discarded when the adjuster returned the input
    /// state instead ([`SolveStatus::Skipped`]).
    #[must_use]
    pub const fn accepted_step_count(self) -> usize {
        self.accepted_step_count
    }

    /// Trial steps rejected.
    #[must_use]
    pub const fn rejected_step_count(self) -> usize {
        self.rejected_step_count
    }

    /// The rejected trial steps by reason; all zero when the adjuster did not record them.
    #[must_use]
    pub const fn step_rejections(self) -> StepRejections {
        self.step_rejections
    }

    /// Stationarity of the returned state; `None` when the adjuster returned the input state
    /// instead of its result and did not assess it again.
    #[must_use]
    pub const fn stationarity(self) -> Option<StationarityAudit> {
        self.stationarity
    }

    /// Rank classification of the final undamped system.
    #[must_use]
    pub const fn observability(self) -> Observability {
        self.observability
    }

    /// Points left in the final solved system whose 3 × 3 block the solver could not eliminate,
    /// when assessed: [`Solution::audit_for_commit`] rejects a missing or nonzero count. These
    /// are the weakest of the points the crate documentation's
    /// [weak and quarantined points](crate#weak-and-quarantined-points) section defines; the
    /// native adjuster quarantines the others while its re-solves last, and
    /// [`Solution::weak_points`] lists them all.
    #[must_use]
    pub const fn weak_point_count(self) -> Option<usize> {
        self.weak_point_count
    }

    /// Weak points the solver quarantined: held out of the solve and left at their input
    /// position, as the crate documentation's
    /// [weak and quarantined points](crate#weak-and-quarantined-points) section explains.
    /// [`Solution::quarantined_points`] lists them; do not trust their landmarks.
    #[must_use]
    pub const fn quarantined_point_count(self) -> usize {
        self.quarantined_point_count
    }

    /// Observations whose pixel the final camera model cannot unproject to a unique bearing.
    ///
    /// `None` when the returned state was not reassessed. A nonzero count does not fail the
    /// audit: such observations can be outliers that the robust loss set aside.
    #[must_use]
    pub const fn noninvertible_observation_count(self) -> Option<usize> {
        self.noninvertible_observation_count
    }

    /// Rank evidence of the reduced camera system, when the adjuster measured it.
    #[must_use]
    pub const fn observability_details(self) -> Option<ObservabilityDiagnostics> {
        self.observability_details
    }

    /// Discard the certificates, which describe a state other than the returned one.
    #[cfg(feature = "faer")]
    fn invalidate_returned_state(&mut self) {
        self.stationarity = None;
        self.observability = Observability::NotAssessed;
        self.weak_point_count = None;
        self.noninvertible_observation_count = None;
        self.observability_details = None;
    }
}

/// What one solve did: its status, its objectives and errors before and after, and the
/// diagnostics of the returned state. [Accepting a result](crate#accepting-a-result) lists what
/// to check before using the solution.
#[derive(Clone, Debug, PartialEq)]
pub struct SolveReport {
    status: SolveStatus,
    iteration_count: usize,
    initial_objective: f64,
    final_objective: f64,
    initial_rmse: f64,
    final_rmse: f64,
    diagnostics: SolveDiagnostics,
    unconstrained_intrinsics: Vec<usize>,
    rank_deficient_poses: Vec<usize>,
    /// What the solve found about the sensors; `None` when it found nothing, so that a report
    /// without sensors stays small.
    sensors: Option<Box<SensorEvidence>>,
    observation_count: Option<usize>,
    inlier_count: Option<usize>,
    final_inlier_rmse: Option<f64>,
}

impl SolveReport {
    /// For adjuster implementers: record one solve's evidence; each argument is read back by the
    /// getter of the same name.
    ///
    /// Fails with [`SolutionError::InvalidReport`] when an objective or RMSE is negative or
    /// not finite, or when more steps were accepted than iterations ran.
    #[allow(clippy::too_many_arguments)]
    pub fn try_new(
        status: SolveStatus,
        iteration_count: usize,
        initial_objective: f64,
        final_objective: f64,
        initial_rmse: f64,
        final_rmse: f64,
        diagnostics: SolveDiagnostics,
    ) -> Result<Self, SolutionError> {
        if [initial_objective, final_objective, initial_rmse, final_rmse]
            .into_iter()
            .any(|value| !value.is_finite() || value < 0.0)
        {
            return Err(SolutionError::InvalidReport);
        }
        if diagnostics.accepted_step_count > iteration_count {
            return Err(SolutionError::InvalidReport);
        }
        Ok(Self {
            status,
            iteration_count,
            initial_objective,
            final_objective,
            initial_rmse,
            final_rmse,
            diagnostics,
            unconstrained_intrinsics: Vec::new(),
            rank_deficient_poses: Vec::new(),
            sensors: None,
            observation_count: None,
            inlier_count: None,
            final_inlier_rmse: None,
        })
    }

    /// For adjuster implementers: record the free intrinsic blocks the solve held at their input
    /// values ([`Self::unconstrained_intrinsics`]).
    #[must_use]
    pub fn with_unconstrained_intrinsics(mut self, intrinsics: Vec<usize>) -> Self {
        self.unconstrained_intrinsics = intrinsics;
        self
    }

    /// Add the work of an earlier solve, and take its initial objective and RMSE. When the two
    /// solves cover different points, [`Solution::lifted`] recomputes both metrics over the
    /// observations it keeps.
    #[cfg(feature = "faer")]
    pub(crate) fn continued_from(mut self, first: &Self) -> Self {
        self.initial_objective = first.initial_objective;
        self.initial_rmse = first.initial_rmse;
        self.iteration_count += first.iteration_count;
        self.diagnostics.accepted_step_count += first.diagnostics.accepted_step_count;
        self.diagnostics.rejected_step_count += first.diagnostics.rejected_step_count;
        self.diagnostics.step_rejections = self
            .diagnostics
            .step_rejections
            .plus(first.diagnostics.step_rejections);
        self
    }

    /// Termination state.
    #[must_use]
    pub const fn status(&self) -> SolveStatus {
        self.status
    }

    /// Nonlinear iterations run.
    #[must_use]
    pub const fn iteration_count(&self) -> usize {
        self.iteration_count
    }

    /// Objective at the input state, over the same observations as [`Self::final_objective`].
    ///
    /// Both leave out the observations of the [quarantined points](Solution::quarantined_points);
    /// [`Self::observation_count`] counts the rest.
    #[must_use]
    pub const fn initial_objective(&self) -> f64 {
        self.initial_objective
    }

    /// Objective at the returned state, over the same observations as
    /// [`Self::initial_objective`].
    #[must_use]
    pub const fn final_objective(&self) -> f64 {
        self.final_objective
    }

    /// Root mean square of the residual norms at the input state, without robust weighting, in
    /// the problem's residual unit, over the same observations as [`Self::final_rmse`].
    #[must_use]
    pub const fn initial_rmse(&self) -> f64 {
        self.initial_rmse
    }

    /// Root mean square of the residual norms at the returned state, without robust weighting,
    /// in the problem's residual unit.
    #[must_use]
    pub const fn final_rmse(&self) -> f64 {
        self.final_rmse
    }

    /// Observations behind the initial and final metrics: every observation but those of
    /// quarantined points.
    ///
    /// `None` until a [`Solution`] is built against its problem; always `Some` in the report of a
    /// returned solution.
    #[must_use]
    pub const fn observation_count(&self) -> Option<usize> {
        self.observation_count
    }

    /// Observations counted by [`Self::observation_count`] whose final residual is within the
    /// robust-loss scale; all of them under
    /// [`RobustLoss::Squared`](crate::RobustLoss::Squared).
    ///
    /// `None` until a [`Solution`] is built against its problem; also `None` when some counted
    /// observation cannot be evaluated at the returned state, such as a point behind its camera.
    #[must_use]
    pub const fn inlier_count(&self) -> Option<usize> {
        self.inlier_count
    }

    /// Root mean square of the final residuals within the robust-loss scale, in pixels or
    /// radians; `None` before a [`Solution`] is built, when no observation is within the scale,
    /// or when some counted observation cannot be evaluated at the returned state.
    ///
    /// [`Self::final_rmse`] counts every observation, so a few wrong matches dominate it
    /// even when a robust loss kept them from pulling the solution. This figure keeps only the
    /// observations within the loss scale, the ones [`Self::inlier_count`] counts, and equals
    /// [`Self::final_rmse`] under [`RobustLoss::Squared`](crate::RobustLoss::Squared). Under a
    /// robust loss it cannot exceed the scale, by construction, so judge the fit from
    /// [`Self::inlier_count`] against [`Self::observation_count`] first.
    #[must_use]
    pub const fn final_inlier_rmse(&self) -> Option<f64> {
        self.final_inlier_rmse
    }

    /// Final-state diagnostics.
    #[must_use]
    pub const fn diagnostics(&self) -> SolveDiagnostics {
        self.diagnostics
    }

    /// Free intrinsic blocks the solve held at their input values, as indices into
    /// [`BundleProblem::intrinsics`], in ascending order: no observation uses them, their
    /// observations do not constrain them, or their refined values do not unproject every pixel
    /// of the image.
    ///
    /// The list describes the solve, so it stays when the adjuster returns the input state
    /// instead of its result.
    #[must_use]
    pub fn unconstrained_intrinsics(&self) -> &[usize] {
        &self.unconstrained_intrinsics
    }

    /// The poses that the weakest direction of a rank-deficient solve moves, as indices into
    /// [`BundleProblem::poses`] in ascending order.
    ///
    /// A solve whose observations leave a camera direction undetermined ends with
    /// [`Observability::RankDeficient`]: along a near-null direction of the camera system the
    /// objective hardly changes, so the solution can drift along it. Such directions often lie on
    /// a few weakly attached cameras, such as a camera whose points all lie on one line, or two
    /// cameras that share few points with the rest of the scene. The native solve with fixed
    /// intrinsics locates the weakest one, the eigenvector of the smallest eigenvalue of the
    /// camera system scaled to a unit diagonal, and lists the poses it moves most: as many as its
    /// participation ratio 1 / Σ eᵢ² (the effective number of poses it moves) rounded to the
    /// nearest integer, largest share eᵢ of its energy first. This selection rule may change.
    ///
    /// The list names where the weakest direction lies, not every weak pose. A short list means
    /// the rest of the scene is better determined: remove these poses, with the points only they
    /// see, and solve again ([`RobustLoss`](crate::RobustLoss) says how to start from a result),
    /// which locates the next weak direction if one remains. A list that
    /// covers most poses means the weak spot is the anchor or the gauge: the direction moves
    /// nearly every camera together against what the solve holds, and removing them does not
    /// help.
    ///
    /// The list is empty when the observability is not [`Observability::RankDeficient`]. A
    /// self-calibrating native solve locates the direction only for its free sensors
    /// ([`Self::rank_deficient_sensors`]); this list then holds only the free poses no
    /// observation sees. Only the native adjuster fills it; a report built by another
    /// [`BundleAdjuster`] leaves it empty.
    #[must_use]
    pub fn rank_deficient_poses(&self) -> &[usize] {
        &self.rank_deficient_poses
    }

    /// Record the poses that a rank deficiency lies on.
    #[cfg(feature = "faer")]
    pub(crate) fn with_rank_deficient_poses(mut self, poses: Vec<usize>) -> Self {
        self.rank_deficient_poses = poses;
        self
    }

    /// Free sensors the solve held at their input values because no observed view is seen
    /// through them, as indices into [`BundleProblem::sensors`] in ascending order.
    ///
    /// A sensor held to fix a rig's body frame, as [`Gauge`](crate::Gauge) explains, is not
    /// listed: like the anchor pose, it is a choice of reference, not a failure. Only the native
    /// adjuster fills it; a report built by another [`BundleAdjuster`] leaves it empty.
    #[must_use]
    pub fn unconstrained_sensors(&self) -> &[usize] {
        self.sensors
            .as_ref()
            .map_or(&[], |sensors| &sensors.unconstrained)
    }

    /// The free sensors that the weakest direction of a rank-deficient solve moves, as indices
    /// into [`BundleProblem::sensors`] in ascending order.
    ///
    /// The native solve, calibrated or self-calibrating, locates the weakest direction as
    /// [`Self::rank_deficient_poses`] describes, and selects the free sensors it moves by the
    /// same participation ratio over the poses and the sensors. A mounting the motion cannot
    /// reveal appears here: the rotation about the axis of a body that only turns about one axis,
    /// or the lever arm of a camera that shares no point with the others on a body that only
    /// translates. A sensor listed here needs more varied motion, or a fixed mounting.
    ///
    /// The list is empty when the observability is not [`Observability::RankDeficient`], and
    /// when the weakest direction moves no free sensor. Only the native adjuster fills it; a
    /// report built by another [`BundleAdjuster`] leaves it empty.
    #[must_use]
    pub fn rank_deficient_sensors(&self) -> &[usize] {
        self.sensors
            .as_ref()
            .map_or(&[], |sensors| &sensors.rank_deficient)
    }

    /// The marginal covariance of free sensor `sensor`'s mounting at the returned state, or
    /// `None` when the solve did not assess it.
    ///
    /// The six coordinates are the turn of the sensor's axes, a rotation vector in body axes,
    /// then its center (the lever arm) in body coordinates: a small change `(δθ, δc)` turns the
    /// sensor-to-body rotation `Rᵀ` into `exp([δθ]×) Rᵀ` and moves the center to `c + δc`. The
    /// matrix is the sensor's block of the inverse of the Gauss-Newton information of the camera
    /// system at the returned state, with the points eliminated and the robust loss's weights,
    /// for residuals of unit standard deviation: multiply it by the variance of a residual, in
    /// pixels² or radians², for a measured noise level. It answers how well the observations
    /// determine the mounting given what the solve holds: the anchor, the scale baseline and any
    /// sensor held for the rig's body frame. A mounting the observations nearly cannot determine
    /// shows a large variance along its weak direction; one they cannot determine at all fails
    /// the rank check instead ([`Self::rank_deficient_sensors`]).
    ///
    /// The native solve, calibrated or self-calibrating, computes it for each refined sensor when
    /// the rank check of its [certificate](crate#accepting-a-result) finds full rank, from the
    /// factorization of that check. It is `None` for a fixed or held sensor, when the rank check
    /// failed or did not run, when the camera system lies so near the check's cutoff that the
    /// matrix would be inaccurate or not positive definite, and when the returned state is not
    /// the state the check assessed. Only the native adjuster fills it; a report built by another
    /// [`BundleAdjuster`] gives `None`.
    #[must_use]
    pub fn sensor_covariance(&self, sensor: usize) -> Option<&Matrix6<f64>> {
        self.sensors.as_ref()?.covariances.get(sensor)?.as_ref()
    }

    /// Record the free sensors that the solve held for want of observations.
    #[cfg(feature = "faer")]
    pub(crate) fn with_unconstrained_sensors(mut self, sensors: Vec<usize>) -> Self {
        if !sensors.is_empty() || self.sensors.is_some() {
            self.sensors.get_or_insert_default().unconstrained = sensors;
        }
        self
    }

    /// Forget the sensor covariances, which describe a state other than the returned one.
    #[cfg(feature = "faer")]
    fn clear_sensor_covariances(&mut self) {
        if let Some(sensors) = self.sensors.as_mut() {
            sensors.covariances.clear();
        }
    }
}

/// What a solve found about the sensors: the free ones it held for want of observations, those a
/// rank deficiency lies on, and each sensor's marginal covariance, one per problem sensor or none
/// at all.
#[derive(Clone, Debug, Default, PartialEq)]
struct SensorEvidence {
    unconstrained: Vec<usize>,
    rank_deficient: Vec<usize>,
    covariances: Vec<Option<Matrix6<f64>>>,
}

/// Whether two poses have the same rotation and center bits.
#[cfg(feature = "faer")]
fn same_pose_bits(left: &WorldToCameraPose, right: &WorldToCameraPose) -> bool {
    fn bits(pose: &WorldToCameraPose) -> impl Iterator<Item = u64> + '_ {
        let values = pose
            .rotation()
            .matrix()
            .iter()
            .chain(pose.center().coords.iter());
        values.map(|value| value.to_bits())
    }
    bits(left).eq(bits(right))
}

fn validate_solution_blocks(
    problem: &BundleProblem,
    poses: &[WorldToCameraPose],
    intrinsics: &[CameraIntrinsics],
    points: &[Point3<f64>],
    sensors: &[WorldToCameraPose],
) -> Result<(), SolutionError> {
    if poses.len() != problem.poses().len()
        || intrinsics.len() != problem.intrinsics().len()
        || points.len() != problem.points().len()
        || sensors.len() != problem.sensors().len()
    {
        return Err(SolutionError::ShapeMismatch);
    }
    // Every `WorldToCameraPose` constructor validates, so poses and sensors need only the mask
    // checks.
    for (index, (sensor, initial)) in sensors.iter().zip(problem.sensors()).enumerate() {
        let input = initial.body_to_sensor();
        if (!initial.variables().rotation() && sensor.rotation() != input.rotation())
            || (!initial.variables().translation() && sensor.center() != input.center())
        {
            return Err(SolutionError::FixedSensorChanged { sensor: index });
        }
    }
    for (index, (pose, initial)) in poses.iter().zip(problem.poses()).enumerate() {
        if (!initial.variables().rotation() && pose.rotation() != initial.pose().rotation())
            || (!initial.variables().translation() && pose.center() != initial.pose().center())
        {
            return Err(SolutionError::FixedPoseChanged { pose: index });
        }
    }
    for (intrinsic, (data, initial)) in intrinsics.iter().zip(problem.intrinsics()).enumerate() {
        data.validate_camera_domain()
            .map_err(|_| SolutionError::InvalidIntrinsic { intrinsic })?;
        if data.dimensions() != initial.intrinsics().dimensions()
            || data.is_fixed() != initial.intrinsics().is_fixed()
            || !intrinsic_variables_respected(
                initial.intrinsics().camera(),
                data.camera(),
                initial.variables(),
            )
        {
            return Err(SolutionError::FixedIntrinsicChanged { intrinsic });
        }
    }
    for (point, (position, initial)) in points.iter().zip(problem.points()).enumerate() {
        if !position.coords.iter().all(|value| value.is_finite()) {
            return Err(SolutionError::InvalidPoint { point });
        }
        if initial.is_fixed() && position != initial.position() {
            return Err(SolutionError::FixedPointChanged { point });
        }
    }
    if let crate::Gauge::FixedBaseline {
        first,
        second,
        distance,
    } = problem.gauge()
    {
        if &poses[first] != problem.poses()[first].pose() {
            return Err(SolutionError::GaugeChanged);
        }
        let actual = center_distance(poses[first].center(), poses[second].center());
        let baseline_scale = actual.max(distance);
        let relative_tolerance = 512.0 * f64::EPSILON * baseline_scale;
        let rounding_bound = center_rounding_bound(poses[first].center(), poses[second].center());
        let error = (actual - distance).abs();
        if !actual.is_finite() || !error.is_finite() {
            return Err(SolutionError::GaugeChanged);
        }
        if actual <= 0.0 || error > relative_tolerance {
            // A few coordinate ulps can explain an unattainable requested metric
            // baseline, but they do not authorize a less precise gauge certificate.
            return Err(if error <= relative_tolerance + rounding_bound {
                SolutionError::GaugePrecisionLimited
            } else {
                SolutionError::GaugeChanged
            });
        }
    }
    Ok(())
}

fn center_distance(first: &Point3<f64>, second: &Point3<f64>) -> f64 {
    let offset = second - first;
    let scale = offset.iter().map(|value| value.abs()).fold(0.0, f64::max);
    if scale > 0.0 {
        scale
            * offset
                .iter()
                .map(|value| (value / scale).powi(2))
                .sum::<f64>()
                .sqrt()
    } else {
        0.0
    }
}

fn center_rounding_bound(first: &Point3<f64>, second: &Point3<f64>) -> f64 {
    let mut spacing = [0.0; 3];
    for axis in 0..3 {
        spacing[axis] = coordinate_spacing(first[axis]) + coordinate_spacing(second[axis]);
    }
    let scale = spacing.iter().copied().fold(0.0, f64::max);
    if scale == 0.0 {
        return 0.0;
    }
    // Two center roundings per axis and a small margin for inverse frame conversion.
    2.0 * scale
        * spacing
            .iter()
            .map(|value| (value / scale).powi(2))
            .sum::<f64>()
            .sqrt()
}

fn coordinate_spacing(value: f64) -> f64 {
    let value = value.abs();
    let upper = value.next_up();
    if upper.is_finite() {
        upper - value
    } else {
        value - value.next_down()
    }
}

fn intrinsic_variables_respected(
    initial: &Camera,
    candidate: &Camera,
    variables: IntrinsicVariables,
) -> bool {
    match (initial, candidate) {
        (Camera::Pinhole(initial), Camera::Pinhole(candidate)) => {
            pinhole_variables_respected(initial, candidate, variables)
        }
        (Camera::BrownConrady(initial), Camera::BrownConrady(candidate)) => {
            pinhole_variables_respected(initial.pinhole(), candidate.pinhole(), variables)
                && std::mem::discriminant(initial.radial_distortion())
                    == std::mem::discriminant(candidate.radial_distortion())
                && std::mem::discriminant(initial.tangential_distortion())
                    == std::mem::discriminant(candidate.tangential_distortion())
                && (variables.radial()
                    || initial.radial_distortion() == candidate.radial_distortion())
                && (variables.tangential()
                    || initial.tangential_distortion() == candidate.tangential_distortion())
        }
        (Camera::Fisheye(initial), Camera::Fisheye(candidate)) => {
            pinhole_variables_respected(initial.pinhole(), candidate.pinhole(), variables)
                && std::mem::discriminant(initial.fisheye_distortion())
                    == std::mem::discriminant(candidate.fisheye_distortion())
                && (variables.radial()
                    || initial.fisheye_distortion() == candidate.fisheye_distortion())
        }
        (Camera::Spherical(initial), Camera::Spherical(candidate)) => initial == candidate,
        _ => false,
    }
}

fn pinhole_variables_respected(
    initial: &PinholeCamera,
    candidate: &PinholeCamera,
    variables: IntrinsicVariables,
) -> bool {
    (variables.focal()
        || (initial.focal_x() == candidate.focal_x() && initial.focal_y() == candidate.focal_y()))
        && (variables.principal_point()
            || (initial.principal_x() == candidate.principal_x()
                && initial.principal_y() == candidate.principal_y()))
}

/// The refined state a bundle adjuster returns, and the [`SolveReport`] of its solve.
///
/// Check it before you use it, as [Accepting a result](crate#accepting-a-result) lists.
#[derive(Clone, Debug, PartialEq)]
pub struct Solution {
    poses: Vec<WorldToCameraPose>,
    intrinsics: Vec<CameraIntrinsics>,
    points: Vec<Point3<f64>>,
    sensors: Vec<WorldToCameraPose>,
    residual_space: ResidualSpace,
    report: SolveReport,
    quarantined_points: Vec<usize>,
}

impl Solution {
    /// This solution, its report listing the poses that its rank deficiency lies on.
    #[cfg(feature = "faer")]
    pub(crate) fn with_rank_deficient_poses(mut self, poses: Vec<usize>) -> Self {
        self.report = self.report.with_rank_deficient_poses(poses);
        self
    }

    /// This solution, its report listing the sensors that its rank deficiency lies on and each
    /// sensor's marginal covariance, one per problem sensor or none at all.
    #[cfg(feature = "faer")]
    pub(crate) fn with_sensor_certificate(
        mut self,
        rank_deficient: Vec<usize>,
        covariances: Vec<Option<Matrix6<f64>>>,
    ) -> Self {
        if !rank_deficient.is_empty() || !covariances.is_empty() || self.report.sensors.is_some() {
            let sensors = self.report.sensors.get_or_insert_default();
            sensors.rank_deficient = rank_deficient;
            sensors.covariances = covariances;
        }
        self
    }

    /// For adjuster implementers: check the returned state against the problem's shape and its
    /// fixed blocks, and build the solution.
    ///
    /// Start `state` from [`BundleProblem::initial_state`] and overwrite the blocks the adjuster
    /// refined; a block left alone returns its input value. A report that counts quarantined
    /// points needs [`Self::try_new_with_quarantined_points`], which takes their indices.
    ///
    /// # Errors
    ///
    /// A [`SolutionError`] when the state's shape differs from the problem's, a value is invalid,
    /// a fixed block changed, or the report's quarantine count is not zero.
    pub fn try_new(
        problem: &BundleProblem,
        state: BundleState,
        report: SolveReport,
    ) -> Result<Self, SolutionError> {
        Self::try_new_with_quarantined_points(problem, state, report, Vec::new())
    }

    /// For adjuster implementers: build the solution of a solve that held some points out
    /// (quarantined them).
    ///
    /// `quarantined_points` are indices into [`BundleProblem::points`]: distinct, in range, as many
    /// as the report's quarantine count, and each at its exact input position in `state`. With
    /// quarantined points, the initial and final objective and RMSE are recomputed over the
    /// other observations, so that both compare the same observations; without any, the
    /// adjuster's own metrics are kept. The report's rank and stationarity must describe the
    /// system without the quarantined points.
    ///
    /// # Errors
    ///
    /// The errors of [`Self::try_new`], and [`SolutionError::InvalidQuarantine`] when the indices
    /// break a rule above.
    pub fn try_new_with_quarantined_points(
        problem: &BundleProblem,
        state: BundleState,
        mut report: SolveReport,
        mut quarantined_points: Vec<usize>,
    ) -> Result<Self, SolutionError> {
        let BundleState {
            poses,
            intrinsics,
            points,
            sensors,
        } = state;
        validate_solution_blocks(problem, &poses, &intrinsics, &points, &sensors)?;
        quarantined_points.sort_unstable();
        if quarantined_points.len() != report.diagnostics.quarantined_point_count
            || quarantined_points.windows(2).any(|pair| pair[0] == pair[1])
            || quarantined_points.iter().any(|&point| {
                point >= points.len() || points[point] != *problem.points()[point].position()
            })
        {
            return Err(SolutionError::InvalidQuarantine);
        }
        let mut active = vec![true; points.len()];
        for &point in &quarantined_points {
            active[point] = false;
        }
        report.observation_count = Some(
            problem
                .observations()
                .iter()
                .filter(|observation| active[observation.point()])
                .count(),
        );
        let mut solution = Self {
            poses,
            intrinsics,
            points,
            sensors,
            residual_space: problem.residual_space(),
            report,
            quarantined_points,
        };
        if !solution.quarantined_points.is_empty() {
            let initial = active_objective_metrics(problem, &active, None)?;
            let final_metrics = active_objective_metrics(problem, &active, Some(&solution))?;
            solution.report.initial_objective = initial.0;
            solution.report.initial_rmse = initial.1;
            solution.report.final_objective = final_metrics.0;
            solution.report.final_rmse = final_metrics.1;
        }
        solution.refresh_inlier_metrics(problem, &active);
        Ok(solution)
    }

    /// Recompute [`SolveReport::inlier_count`] and [`SolveReport::final_inlier_rmse`] at this
    /// state, over the observations of `active` points. A state that cannot be evaluated leaves
    /// both unset; the other report checks reject it.
    fn refresh_inlier_metrics(&mut self, problem: &BundleProblem, active: &[bool]) {
        let (count, rmse) = inlier_metrics(problem, active, self).unwrap_or((None, None));
        self.report.inlier_count = count;
        self.report.final_inlier_rmse = rmse;
    }

    /// Lift this solution of a restricted problem back to `original`: `kept[i]` is the index in
    /// `original` of this solution's point `i`, and every other point keeps its input position and
    /// counts as quarantined. `origin`, when given, is the report of the earlier solves this one continued.
    #[cfg(feature = "faer")]
    pub(crate) fn lifted(
        self,
        original: &BundleProblem,
        kept: &[usize],
        origin: Option<&SolveReport>,
        quarantined: usize,
    ) -> Result<Self, SolutionError> {
        let mut points: Vec<Point3<f64>> = original
            .points()
            .iter()
            .map(|point| *point.position())
            .collect();
        if kept.len() != self.points.len() || !self.quarantined_points.is_empty() {
            return Err(SolutionError::InvalidQuarantine);
        }
        let mut retained = vec![false; points.len()];
        for (restricted, &index) in kept.iter().enumerate() {
            if index >= points.len() || retained[index] {
                return Err(SolutionError::InvalidQuarantine);
            }
            retained[index] = true;
            points[index] = self.points[restricted];
        }
        let quarantined_points: Vec<_> = retained
            .iter()
            .enumerate()
            .filter_map(|(point, &retained)| (!retained).then_some(point))
            .collect();
        if quarantined_points.len() != quarantined {
            return Err(SolutionError::InvalidQuarantine);
        }
        let mut report = match origin {
            Some(origin) => self.report.continued_from(origin),
            None => self.report,
        };
        report.diagnostics = report.diagnostics.with_quarantined_point_count(quarantined);
        Self::try_new_with_quarantined_points(
            original,
            BundleState {
                poses: self.poses,
                intrinsics: self.intrinsics,
                points,
                sensors: self.sensors,
            },
            report,
            quarantined_points,
        )
    }

    /// This solution without the points its solve took out of the objective, as a solution of
    /// `restricted`, the problem without them: `kept[i]` is the index here of `restricted`'s point
    /// `i`, which keeps its input position from the problem this solution answers. The initial and
    /// final objective and RMSE are recomputed on `restricted`'s observations, at its input and at
    /// this state, so that they compare the same observations; the rank and stationarity, which
    /// the solve certified without those points, stay.
    #[cfg(feature = "faer")]
    pub(crate) fn restricted(
        mut self,
        restricted: &BundleProblem,
        kept: &[usize],
    ) -> Result<Self, SolutionError> {
        if !self.quarantined_points.is_empty()
            || kept.len() != restricted.points().len()
            || kept.iter().any(|&point| point >= self.points.len())
        {
            return Err(SolutionError::InvalidQuarantine);
        }
        self.points = kept.iter().map(|&point| self.points[point]).collect();
        validate_solution_blocks(
            restricted,
            &self.poses,
            &self.intrinsics,
            &self.points,
            &self.sensors,
        )?;
        let active = vec![true; self.points.len()];
        let initial = active_objective_metrics(restricted, &active, None)?;
        let final_metrics = active_objective_metrics(restricted, &active, Some(&self))?;
        self.report.observation_count = Some(restricted.observations().len());
        self.report.initial_objective = initial.0;
        self.report.initial_rmse = initial.1;
        self.report.final_objective = final_metrics.0;
        self.report.final_rmse = final_metrics.1;
        self.refresh_inlier_metrics(restricted, &active);
        Ok(self)
    }

    /// Returned world-to-camera poses, one per problem pose, in problem order.
    #[must_use]
    pub fn poses(&self) -> &[WorldToCameraPose] {
        &self.poses
    }

    /// Returned intrinsics, one per problem intrinsic block, in problem order.
    #[must_use]
    pub fn intrinsics(&self) -> &[CameraIntrinsics] {
        &self.intrinsics
    }

    /// Returned body-to-sensor transforms, one per problem sensor, in problem order; empty without
    /// rigs.
    #[must_use]
    pub fn sensors(&self) -> &[WorldToCameraPose] {
        &self.sensors
    }

    /// The returned world-to-camera pose of every view of `problem`, in problem order: its pose,
    /// or, through a sensor, the sensor composed with it.
    ///
    /// # Errors
    ///
    /// [`SolutionError::ShapeMismatch`] if `problem`'s pose, intrinsic, point or sensor count
    /// differs from this solution's: `problem` must be the problem this solution answers.
    /// [`SolutionError::InvalidPose`], naming the view's pose, if a composed camera center is not
    /// finite.
    pub fn view_poses(
        &self,
        problem: &BundleProblem,
    ) -> Result<Vec<WorldToCameraPose>, SolutionError> {
        if self.poses.len() != problem.poses().len()
            || self.intrinsics.len() != problem.intrinsics().len()
            || self.points.len() != problem.points().len()
            || self.sensors.len() != problem.sensors().len()
        {
            return Err(SolutionError::ShapeMismatch);
        }
        problem
            .view_poses(&self.poses, &self.sensors)
            .map_err(|view| SolutionError::InvalidPose {
                pose: problem.views()[view].pose(),
            })
    }

    /// Returned world-frame points, one per problem point, in problem order.
    #[must_use]
    pub fn points(&self) -> &[Point3<f64>] {
        &self.points
    }

    /// Indices of the points held out of the solve (quarantined), in ascending order.
    ///
    /// They keep their input positions. Do not trust them, even when the returned cameras would
    /// place them well. The metrics of [`Self::report`] leave out their observations.
    #[must_use]
    pub fn quarantined_points(&self) -> &[usize] {
        &self.quarantined_points
    }

    /// Residual space of the problem this solution answers.
    #[must_use]
    pub const fn residual_space(&self) -> ResidualSpace {
        self.residual_space
    }

    /// Report of the solve that returned this solution.
    #[must_use]
    pub const fn report(&self) -> &SolveReport {
        &self.report
    }

    /// The residual norm of every observation at this state, in [`BundleProblem::observations`]
    /// order and in the problem's residual space: pixels, or radians for angular residuals.
    ///
    /// Compare each with the robust loss scale to find the observations the loss treated as
    /// outliers: a wrong match that the loss rejected keeps a large residual, while the report's
    /// [`SolveReport::final_inlier_rmse`] cannot show it. An entry is `None` when its point is
    /// quarantined ([`Self::quarantined_points`]), since the point kept its input position, or
    /// when the observation cannot be evaluated at this state, for example a point behind its
    /// camera.
    ///
    /// # Errors
    ///
    /// [`SolutionError::ResidualSpaceMismatch`] if `problem` uses another residual space, and the
    /// errors of [`Self::view_poses`]: `problem` must be the problem this solution answers.
    pub fn observation_residuals(
        &self,
        problem: &BundleProblem,
    ) -> Result<Vec<Option<f64>>, SolutionError> {
        if self.residual_space != problem.residual_space() {
            return Err(SolutionError::ResidualSpaceMismatch);
        }
        let view_poses = self.view_poses(problem)?;
        let mut quarantined = vec![false; self.points.len()];
        for &point in &self.quarantined_points {
            if let Some(flag) = quarantined.get_mut(point) {
                *flag = true;
            }
        }
        Ok(problem
            .observations()
            .iter()
            .map(|observation| {
                if quarantined[observation.point()] {
                    return None;
                }
                residual_norm(
                    self.residual_space,
                    observation,
                    &view_poses[observation.view()],
                    self.intrinsics[problem.view_of(observation).intrinsic()].camera(),
                    &self.points[observation.point()],
                )
            })
            .collect())
    }

    #[cfg(feature = "faer")]
    pub(crate) fn canonicalize_roundoff_non_descent(mut self, problem: &BundleProblem) -> Self {
        if let crate::Gauge::FixedBaseline {
            first,
            second,
            distance,
        } = problem.gauge()
        {
            let initial = center_distance(
                problem.poses()[first].pose().center(),
                problem.poses()[second].pose().center(),
            );
            if !initial.is_finite()
                || (initial - distance).abs() > 512.0 * f64::EPSILON * initial.max(distance)
            {
                // Restoring the original physical scale would violate the requested gauge.
                return self;
            }
        }
        let increase = self.report.final_objective - self.report.initial_objective;
        let tolerance = 2.0 * f64::EPSILON.sqrt() * self.report.initial_objective.abs().max(1.0);
        if !(increase > 0.0
            && increase <= tolerance
            && matches!(self.report.status, SolveStatus::Converged(_))
            && !matches!(
                self.report.diagnostics.observability,
                Observability::RankDeficient
            ))
        {
            return self;
        }
        let mut active = vec![true; problem.points().len()];
        for &point in &self.quarantined_points {
            let Some(retained) = active.get_mut(point) else {
                return self;
            };
            *retained = false;
        }
        let Ok((input_objective, input_rmse)) = active_objective_metrics(problem, &active, None)
        else {
            // A finite proposal must not be replaced by unprojectable input geometry.
            return self;
        };
        if !self.has_input_geometry(problem) {
            self.poses = problem
                .poses()
                .iter()
                .map(|camera| camera.pose().clone())
                .collect();
            self.intrinsics = problem
                .intrinsics()
                .iter()
                .map(|intrinsic| intrinsic.intrinsics().clone())
                .collect();
            self.points = problem
                .points()
                .iter()
                .map(|point| *point.position())
                .collect();
            self.sensors = problem
                .sensors()
                .iter()
                .map(|sensor| sensor.body_to_sensor().clone())
                .collect();
            // The certificates describe the proposal, not the input. The quarantine and the held
            // intrinsic groups describe the solve, so they stay.
            self.report.diagnostics.invalidate_returned_state();
            self.report.clear_sensor_covariances();
        }
        // A proposal with the input's exact geometry keeps its certificates. Either way the
        // report gives the input's metrics and keeps the counts of the work done.
        self.report.initial_objective = input_objective;
        self.report.final_objective = input_objective;
        self.report.initial_rmse = input_rmse;
        self.report.final_rmse = input_rmse;
        self.report.status = SolveStatus::Skipped;
        self.refresh_inlier_metrics(problem, &active);
        self
    }

    /// Conservative equality for reusing a certificate without reassessment: poses, sensors and
    /// points compare by bits.
    #[cfg(feature = "faer")]
    fn has_input_geometry(&self, problem: &BundleProblem) -> bool {
        self.poses.len() == problem.poses().len()
            && self.intrinsics.len() == problem.intrinsics().len()
            && self.points.len() == problem.points().len()
            && self.sensors.len() == problem.sensors().len()
            && (self.poses.iter().zip(problem.poses()))
                .all(|(pose, input)| same_pose_bits(pose, input.pose()))
            && self
                .intrinsics
                .iter()
                .zip(problem.intrinsics())
                .all(|(intrinsic, input)| intrinsic == input.intrinsics())
            && self
                .points
                .iter()
                .zip(problem.points())
                .all(|(point, input)| {
                    point
                        .coords
                        .iter()
                        .zip(input.position().coords.iter())
                        .all(|(value, initial)| value.to_bits() == initial.to_bits())
                })
            && (self.sensors.iter().zip(problem.sensors()))
                .all(|(sensor, input)| same_pose_bits(sensor, input.body_to_sensor()))
    }

    /// Weak points of this solution, in ascending order: points seen by cameras that cannot
    /// project them, sitting on an observing camera center, seen along a single ray, or so poorly
    /// constrained that eliminating them would cost the camera system its precision.
    ///
    /// The list includes the quarantined points and never a fixed point. A weak point carries no
    /// usable depth, so do not trust a landmark built from it. The crate documentation's
    /// [weak and quarantined points](crate#weak-and-quarantined-points) section explains them.
    ///
    /// # Errors
    ///
    /// The errors of [`Self::view_poses`]: `problem` must be the problem this solution answers.
    pub fn weak_points(&self, problem: &BundleProblem) -> Result<Vec<usize>, SolutionError> {
        let view_poses = self.view_poses(problem)?;
        let loss = problem.robust_loss().kernel_loss();
        let mut blocks = vec![Some(Matrix3::zeros()); self.points.len()];
        for observation in problem.observations() {
            let Some(block) = blocks[observation.point()].as_mut() else {
                continue;
            };
            let pose = &view_poses[observation.view()];
            let camera = self.intrinsics[problem.view_of(observation).intrinsic()].camera();
            let camera_point = pose
                .project_to_camera(&self.points[observation.point()])
                .coords;
            let linearized = match self.residual_space {
                ResidualSpace::Pixels => {
                    camera
                        .project_with_jacobian(&camera_point)
                        .ok()
                        .map(|(pixel, jacobian)| {
                            let residual = crate::kernel::pixel_residual(
                                camera,
                                [pixel.x, pixel.y],
                                &[observation.pixel().x, observation.pixel().y],
                            );
                            (nalgebra::Vector2::from(residual).norm(), jacobian)
                        })
                }
                ResidualSpace::Angular => {
                    camera
                        .bearing(observation.pixel())
                        .ok()
                        .and_then(|bearing| {
                            crate::kernel::angular_projection(
                                &[bearing.x, bearing.y, bearing.z],
                                &[camera_point.x, camera_point.y, camera_point.z],
                            )
                            .map(|projection| {
                                let [row_x, row_y] = projection.jacobian;
                                (
                                    projection.residual[0].hypot(projection.residual[1]),
                                    Matrix2x3::from_rows(&[row_x.into(), row_y.into()]),
                                )
                            })
                        })
                }
            };
            match linearized {
                Some((residual, jacobian)) if residual.is_finite() => {
                    let jacobian = jacobian * pose.rotation().matrix();
                    *block += loss.sqrt_weight(residual).powi(2) * jacobian.transpose() * jacobian;
                }
                _ => blocks[observation.point()] = None,
            }
        }
        let mut degenerate = vec![false; self.points.len()];
        for &point in &self.quarantined_points {
            degenerate[point] = true;
        }
        for point in crate::quarantine::degenerate_points(
            problem,
            &view_poses,
            &self.points,
            &self.quarantined_points,
        ) {
            if !problem.points()[point].is_fixed() {
                degenerate[point] = true;
            }
        }
        Ok(blocks
            .iter()
            .enumerate()
            .filter(|(point, block)| {
                degenerate[*point]
                    || (!problem.points()[*point].is_fixed()
                        && block.is_none_or(|block| {
                            crate::kernel::point_block_eigenvalue_ratio(&std::array::from_fn(
                                |row| std::array::from_fn(|column| block[(row, column)]),
                            )) <= crate::kernel::POINT_BLOCK_QUARANTINE_RCOND
                        }))
            })
            .map(|(point, _)| point)
            .collect())
    }

    /// Check that this solution of `problem` is safe to use.
    ///
    /// The audit checks that the result is safe to use, not that it is good: the blocks match
    /// the problem, the objective did not increase, every point and camera is observable, the
    /// gauge matches, and the solve neither stalled nor degenerated. A solve that hit
    /// [`SolveConfig::max_iterations`] after lowering the objective passes. Judge quality from
    /// [`SolveReport::status`], [`SolveReport::final_inlier_rmse`] and the poses themselves.
    /// Pass the `config` of the solve: a convergence on the gradient is checked against its
    /// [`SolveConfig::gradient_tolerance`].
    ///
    /// # Errors
    ///
    /// The [`AuditError`] of the first failed check.
    pub fn audit_for_commit(
        &self,
        problem: &BundleProblem,
        config: &SolveConfig,
    ) -> Result<(), AuditError> {
        if self.residual_space != problem.residual_space() {
            return Err(AuditError::InvalidSolution(
                SolutionError::ResidualSpaceMismatch,
            ));
        }
        validate_solution_blocks(
            problem,
            &self.poses,
            &self.intrinsics,
            &self.points,
            &self.sensors,
        )
        .map_err(AuditError::InvalidSolution)?;
        if self.quarantined_points.iter().any(|&point| {
            point >= problem.points().len()
                || self.points[point] != *problem.points()[point].position()
        }) || self.quarantined_points.len() != self.report.diagnostics.quarantined_point_count
        {
            return Err(AuditError::InvalidSolution(
                SolutionError::InvalidQuarantine,
            ));
        }
        let expected_observations = problem
            .observations()
            .iter()
            .filter(|observation| {
                self.quarantined_points
                    .binary_search(&observation.point())
                    .is_err()
            })
            .count();
        if self.report.observation_count != Some(expected_observations) {
            return Err(AuditError::InvalidSolution(
                SolutionError::InvalidQuarantine,
            ));
        }
        let report = &self.report;
        let diagnostics = report.diagnostics;
        if report.final_objective
            > report.initial_objective + 64.0 * f64::EPSILON * report.initial_objective.abs()
        {
            return Err(AuditError::ObjectiveIncreased);
        }
        let weak_point_count = diagnostics
            .weak_point_count
            .ok_or(AuditError::ObservabilityNotAssessed)?;
        if weak_point_count > 0 {
            return Err(AuditError::WeakPoints {
                count: weak_point_count,
            });
        }
        if diagnostics.noninvertible_observation_count.is_none() {
            return Err(AuditError::ObservabilityNotAssessed);
        }
        match diagnostics.observability {
            Observability::RankDeficient => return Err(AuditError::RankDeficient),
            Observability::NotAssessed => return Err(AuditError::ObservabilityNotAssessed),
            Observability::OnlyExpectedGauge if !matches!(problem.gauge(), crate::Gauge::Free) => {
                return Err(AuditError::GaugeMismatch);
            }
            Observability::FullRank | Observability::OnlyExpectedGauge => {}
        }
        let stationarity = diagnostics
            .stationarity
            .ok_or(AuditError::StationarityNotCertified)?;
        match report.status {
            // A config that no adjuster would accept cannot certify gradient convergence.
            SolveStatus::Converged(ConvergenceReason::Gradient)
                if config.validate().is_err()
                    || stationarity.scaled_gradient_inf_norm
                        > config.gradient_tolerance * (1.0 + report.final_objective) =>
            {
                Err(AuditError::StationarityNotCertified)
            }
            SolveStatus::Converged(_) | SolveStatus::Skipped => Ok(()),
            SolveStatus::MaxIterations
                if diagnostics.accepted_step_count > 0
                    && report.final_objective < report.initial_objective =>
            {
                Ok(())
            }
            SolveStatus::MaxIterations => Err(AuditError::NoAcceptedProgress),
            SolveStatus::Stalled | SolveStatus::Degenerate => {
                Err(AuditError::Status(report.status))
            }
        }
    }
}

/// The objective and RMSE, in the problem's residual unit, over the observations of `active`
/// points, at the input state or at `solution`'s state.
fn active_objective_metrics(
    problem: &BundleProblem,
    active: &[bool],
    solution: Option<&Solution>,
) -> Result<(f64, f64), SolutionError> {
    let loss = problem.robust_loss().kernel_loss();
    let mut cost = 0.0;
    let mut residual_scale = 0.0;
    let mut scaled_squared_residual = 1.0;
    let mut count = 0usize;
    visit_residual_norms(problem, active, solution, |norm| {
        // The problem has no noise model: every residual has unit weight before the loss.
        cost += loss.cost(norm);
        // A running sum of squares scaled by the largest norm so far, which cannot overflow.
        if norm > 0.0 {
            if residual_scale < norm {
                scaled_squared_residual =
                    1.0 + scaled_squared_residual * (residual_scale / norm).powi(2);
                residual_scale = norm;
            } else {
                scaled_squared_residual += (norm / residual_scale).powi(2);
            }
        }
        count += 1;
    })?;
    if count == 0 || !cost.is_finite() || cost < 0.0 {
        return Err(SolutionError::InvalidReport);
    }
    let rmse = residual_scale * (scaled_squared_residual / count as f64).sqrt();
    if !rmse.is_finite() {
        return Err(SolutionError::InvalidReport);
    }
    Ok((cost, rmse))
}

/// The count and root mean square of the residuals at `solution` within the robust-loss scale,
/// over the observations of `active` points.
fn inlier_metrics(
    problem: &BundleProblem,
    active: &[bool],
    solution: &Solution,
) -> Result<(Option<usize>, Option<f64>), SolutionError> {
    let limit = problem
        .robust_loss()
        .scale()
        .map_or(f64::INFINITY, ResidualScale::value);
    let (mut count, mut squared_sum) = (0usize, 0.0);
    visit_residual_norms(problem, active, Some(solution), |norm| {
        if norm <= limit {
            count += 1;
            squared_sum += norm * norm;
        }
    })?;
    let rmse = (count > 0).then(|| (squared_sum / count as f64).sqrt());
    Ok((Some(count), rmse.filter(|rmse| rmse.is_finite())))
}

/// Call `visit` with the residual norm, in the problem's residual space, of every observation of
/// an `active` point, at the input state or at `solution`'s state.
fn visit_residual_norms(
    problem: &BundleProblem,
    active: &[bool],
    solution: Option<&Solution>,
    mut visit: impl FnMut(f64),
) -> Result<(), SolutionError> {
    let view_poses = match solution {
        None => problem.input_view_poses(),
        Some(solution) => problem.view_poses(&solution.poses, &solution.sensors),
    }
    .map_err(|_| SolutionError::InvalidReport)?;
    for observation in problem.observations() {
        if !active[observation.point()] {
            continue;
        }
        let pose = &view_poses[observation.view()];
        let intrinsic = problem.view_of(observation).intrinsic();
        let camera = solution.map_or(
            problem.intrinsics()[intrinsic].intrinsics().camera(),
            |solution| solution.intrinsics[intrinsic].camera(),
        );
        let point = solution.map_or(
            problem.points()[observation.point()].position(),
            |solution| &solution.points[observation.point()],
        );
        let norm = residual_norm(problem.residual_space(), observation, pose, camera, point)
            .ok_or(SolutionError::InvalidReport)?;
        visit(norm);
    }
    Ok(())
}

/// Residual norm of `observation` in `space` for a camera at `pose` with `camera`, seeing `point`,
/// or `None` when the observation cannot be evaluated there.
fn residual_norm(
    space: ResidualSpace,
    observation: &BundleObservation,
    pose: &WorldToCameraPose,
    camera: &Camera,
    point: &Point3<f64>,
) -> Option<f64> {
    let camera_point = pose.project_to_camera(point).coords;
    let norm = match space {
        ResidualSpace::Pixels => camera.project(&camera_point).ok().map(|pixel| {
            let [x, y] = crate::kernel::pixel_residual(
                camera,
                [pixel.x, pixel.y],
                &[observation.pixel().x, observation.pixel().y],
            );
            x.hypot(y)
        }),
        ResidualSpace::Angular => camera
            .bearing(observation.pixel())
            .ok()
            .and_then(|bearing| {
                crate::kernel::angular_projection(
                    &[bearing.x, bearing.y, bearing.z],
                    &[camera_point.x, camera_point.y, camera_point.z],
                )
                .map(|projection| projection.residual[0].hypot(projection.residual[1]))
            }),
    }?;
    norm.is_finite().then_some(norm)
}

/// Reason [`Solution::audit_for_commit`] rejects a solution.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum AuditError {
    /// The solution does not match the audited problem: its shape, residual space, fixed blocks,
    /// gauge or quarantine.
    #[error("bundle-adjustment proposal violates the problem: {0}")]
    InvalidSolution(#[source] SolutionError),
    /// The final objective exceeds the initial one by more than round-off.
    #[error("bundle-adjustment objective increased")]
    ObjectiveIncreased,
    /// The report is [`Observability::RankDeficient`].
    #[error("bundle-adjustment result is rank deficient")]
    RankDeficient,
    /// The report does not carry the rank check, the weak-point count or the count of
    /// noninvertible observations of the returned state: [`Observability::NotAssessed`], or no
    /// [`SolveDiagnostics::weak_point_count`] or
    /// [`SolveDiagnostics::noninvertible_observation_count`].
    #[error("bundle-adjustment observability was not assessed")]
    ObservabilityNotAssessed,
    /// The report is [`Observability::OnlyExpectedGauge`] but the problem's gauge fixes
    /// the scale.
    #[error("bundle-adjustment observability is inconsistent with its gauge")]
    GaugeMismatch,
    /// The final undamped system has numerically singular point blocks.
    #[error("bundle-adjustment result contains {count} weak point blocks")]
    WeakPoints {
        /// Number of weak point blocks.
        count: usize,
    },
    /// The report carries no stationarity check, or it claims convergence on the gradient while
    /// the config is invalid or the zero-damping stationarity exceeds
    /// [`SolveConfig::gradient_tolerance`].
    #[error("zero-damping stationarity does not satisfy the convergence tolerance")]
    StationarityNotCertified,
    /// The iteration budget ran out without an accepted step that lowered the objective.
    #[error("bundle adjustment made no accepted progress")]
    NoAcceptedProgress,
    /// The solve ended [`SolveStatus::Stalled`] or [`SolveStatus::Degenerate`].
    #[error("bundle-adjustment status {0:?} does not permit commit")]
    Status(SolveStatus),
}

/// Error of a [`BundleAdjuster::solve`].
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum SolveError {
    /// The [`SolveConfig`] failed [`SolveConfig::validate`]; names the rejected setting.
    #[error("invalid solve config: {0}")]
    InvalidConfig(&'static str),
    /// The implementation does not support this problem, for example its camera model,
    /// loss or variable layout; carries the reason.
    #[error("unsupported bundle-adjustment problem: {0}")]
    Unsupported(String),
    /// The solver workspace exceeds [`SolveConfig::workspace_budget_bytes`] or could not be
    /// allocated; retrying with less memory pressure may succeed.
    #[error("bundle-adjustment workspace is unavailable: {0}")]
    ResourceExhausted(String),
    /// The solve failed numerically, for example on a non-finite value or a failed
    /// factorization; carries the details.
    #[error("bundle adjustment failed numerically: {0}")]
    Numerical(String),
    /// The implementation broke one of its own invariants; this is a bug.
    #[error("bundle-adjustment implementation failed: {0}")]
    Internal(String),
}

/// Reason a bundle adjuster's returned state or report is rejected.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum SolutionError {
    /// The returned state moved the anchor pose of a
    /// [`Gauge::FixedBaseline`](crate::Gauge::FixedBaseline) or missed its distance.
    #[error("solution changed its fixed-baseline gauge")]
    GaugeChanged,
    /// The solved distance misses the requested baseline by more than the tolerance, but within
    /// the rounding of the two camera centers' coordinates: the scene is too far from the
    /// origin for that distance.
    #[error("solution coordinates cannot represent its fixed-baseline gauge precisely enough")]
    GaugePrecisionLimited,
    /// The solution's residual space differs from the problem's.
    #[error("solution residual units do not match the problem")]
    ResidualSpaceMismatch,
    /// The quarantined point indices are duplicated, out of range, moved from their input
    /// positions, or disagree with the report.
    #[error("solution quarantine identities do not match the problem or report")]
    InvalidQuarantine,
    /// The pose, intrinsic, point or sensor count differs from the problem's.
    #[error("solution shape does not match the problem")]
    ShapeMismatch,
    /// A view's pose composed from a returned pose and its sensor has no finite camera center
    /// ([`Solution::view_poses`]). Every returned pose and sensor is itself a valid rigid
    /// transform, since every `WorldToCameraPose` constructor checks it, but two finite centers
    /// can add up to an infinite one.
    #[error("the camera center of a view of solution pose {pose} is not finite")]
    InvalidPose {
        /// Index of the pose in [`BundleProblem::poses`].
        pose: usize,
    },
    /// A returned intrinsic is outside its camera model's domain.
    #[error("solution intrinsic {intrinsic} is invalid")]
    InvalidIntrinsic {
        /// Index of the intrinsic block in the problem.
        intrinsic: usize,
    },
    /// A rotation or center held fixed by a sensor's [`PoseVariables`](crate::PoseVariables)
    /// changed.
    #[error("solution changed fixed sensor {sensor}")]
    FixedSensorChanged {
        /// Index of the sensor in [`BundleProblem::sensors`].
        sensor: usize,
    },
    /// A returned point has a non-finite coordinate.
    #[error("solution point {point} is non-finite")]
    InvalidPoint {
        /// Index of the point in the problem.
        point: usize,
    },
    /// A rotation or translation held fixed by its [`PoseVariables`](crate::PoseVariables)
    /// changed.
    #[error("solution changed fixed pose {pose}")]
    FixedPoseChanged {
        /// Index of the pose in [`BundleProblem::poses`].
        pose: usize,
    },
    /// An intrinsic changed its model, image metadata, or coordinates outside its variable mask.
    #[error("solution changed intrinsic {intrinsic} outside its variables or image domain")]
    FixedIntrinsicChanged {
        /// Index of the intrinsic block in the problem.
        intrinsic: usize,
    },
    /// A fixed point moved.
    #[error("solution changed fixed point {point}")]
    FixedPointChanged {
        /// Index of the point in the problem.
        point: usize,
    },
    /// Report values are negative, not finite or mutually inconsistent.
    #[error("solution report contains invalid numerical evidence")]
    InvalidReport,
    /// A stationarity norm is negative or not finite.
    #[error("stationarity audit must be finite and non-negative")]
    InvalidStationarityAudit,
}

/// A bundle adjustment solver: refines a [`BundleProblem`] into a [`Solution`].
///
/// The crate's own implementation is `NativeBundleAdjuster` (feature `faer`); another solver
/// implements this trait to replace it. Implementations reject a config that fails
/// [`SolveConfig::validate`] with that error, and build their result with [`Solution::try_new`]
/// or [`Solution::try_new_with_quarantined_points`], which check it against the problem.
pub trait BundleAdjuster: Send {
    /// Stable implementation identifier, recorded in SfM reports.
    fn name(&self) -> &'static str;

    /// Refine `problem` from its initial state and return the solution; the problem is not
    /// changed.
    fn solve(
        &mut self,
        problem: &BundleProblem,
        config: SolveConfig,
    ) -> Result<Solution, SolveError>;
}

#[cfg(all(test, feature = "faer"))]
#[path = "solver/rollback_tests.rs"]
mod rollback_tests;
