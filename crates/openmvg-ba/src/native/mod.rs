// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The native bundle adjuster: how a checked [`BundleProblem`] becomes kernel solves.
//!
//! [`NativeBundleAdjuster`] carries the method for users; this map is for contributors.
//! [`solve_with_quarantine`] sets aside the points the input cannot place, then runs rounds.
//! Each round:
//!
//! 1. `gauge` plans what the solve holds: the anchor, the scale gauge, the pose masks and each
//!    rig's sensor holds.
//! 2. `lower` moves the problem into the anchor's frame at the requested scale (`world_rebase`),
//!    puts the anchor camera first, groups the observations by point and builds the calibration
//!    tables.
//! 3. The sparse Levenberg-Marquardt kernel solves it: `calibrated` for pixels or bearings with
//!    fixed intrinsics, `self_calibration` when intrinsic groups are free.
//! 4. `raise` writes the state back into the problem's frame; fixed blocks and masked components
//!    keep their input values.
//! 5. The certificate (`reporting`, and the intrinsic marginals of `self_calibration`) decides
//!    whether the round stands, or whether the next round holds intrinsic groups or quarantines
//!    weak points.
//!
//! Every round lowers the problem it solves afresh, so a hold or a quarantined point changes the
//! gauge plan and the tables of the rounds after it.

mod calibrated;
mod fixed_rotation;
mod gauge;
mod lower;
mod raise;
mod reporting;
mod self_calibration;
#[cfg(test)]
mod tests;
mod world_rebase;

use std::collections::BTreeSet;

#[cfg(feature = "parallel")]
use crate::kernel::multi_view::sparse::RetainedSchurMatvec;
use crate::kernel::multi_view::sparse::{
    IterativeSchurOptions, SparseBundleAdjustmentReport, SparseTopology, SparseWorkspace,
    SparseWorkspaceMemoryBudget, SparseWorkspaceOptions, refine_ba_multi_view_sparse_with_factors,
};
use crate::kernel::multi_view::{
    BundleAdjustmentPriors, CameraPoseVariables, FixedVariableBlocks, MultiViewMeasurements,
};
use crate::numerics::refine::{ConvergenceCriteria, Options};
use crate::{
    BundleAdjuster, BundleProblem, LinearSolver, Observability, ResidualScale, ResidualSpace,
    Solution, SolveConfig, SolveError, SolveReport, SolveStatus, quarantine,
};
use calibrated::solve_angular;
use fixed_rotation::probe_lowered;
use gauge::common_pose_variables;
use lower::Lowered;
use openmvg_core::camera::Camera;
use raise::raise;
use reporting::map_native_error;
use self_calibration::solve_self_calibrating;

/// The native bundle adjuster: Levenberg-Marquardt on the sparse camera system of a checked
/// [`BundleProblem`].
///
/// This is the default implementation of the checked [`BundleProblem`] contract. With fixed
/// intrinsics it keeps the complete pinhole, Brown-Conrady, fisheye or spherical calibration, and
/// it honors each pose's rotation and center masks. Fixed world points that cameras observe
/// (control points) can set the reference frame without a fixed pose. What nothing fixes, it holds
/// at its starting value, as [`Gauge`](crate::Gauge) explains, so the camera system it reports on
/// is fully determined: a well-observed scene reports [`Observability::FullRank`] even with every
/// pose free. A fixed center or control point closer to the anchor's center than 2⁻²⁰ times the
/// scene depth (the typical camera-to-point distance) fixes no scale, and a free camera that close
/// cannot hold the baseline.
///
/// [`Gauge::FixedBaseline`](crate::Gauge::FixedBaseline) explains when a requested baseline
/// distance is unsupported or too imprecise to reach.
///
/// # Algorithm
///
/// ```text
/// Input: BundleProblem (poses, intrinsics, points, observations, loss, gauge),
///        SolveConfig (iteration limit, tolerances, linear solver, workspace budget)
///   │
///   ▼
/// ┌──────────────────────────────────────────────────────────────────────┐
/// │ Step 1: Fix the gauge and set weak points aside                      │
/// └──────────────────────────────────────────────────────────────────────┘
/// Hold an anchor pose, and a baseline when nothing else fixes the scale
/// (Gauge); quarantine the points that the input already cannot place.
///   │
///   ▼
/// ┌──────────────────────────────────────────────────────────────────────┐
/// │ Step 2: Iterate Levenberg-Marquardt                                  │
/// └──────────────────────────────────────────────────────────────────────┘
/// Linearize the residuals, eliminate each point's 3 × 3 block, solve the
/// reduced camera system (LinearSolver), back-substitute the points; keep
/// the step when the cost drops and adapt the damping. Stop at a tolerance
/// or at the iteration limit.
///   │
///   ▼
/// ┌──────────────────────────────────────────────────────────────────────┐
/// │ Step 3: Certify, hold what fails, and re-solve                       │
/// └──────────────────────────────────────────────────────────────────────┘
/// Check the rank, the weak points left, the stationarity and each refined
/// intrinsic block. Hold the blocks that fail certification at their input
/// values and solve again from the input. Otherwise, if the solve failed
/// its own checks or rejected a trial state it could not score, quarantine
/// the weak points and solve again from where it ended (eight iterations,
/// or the full limit after a rejected trial state; at most six times). A
/// hold stays for every later round; the report counts every round's work.
///   │
///   ▼
/// Output: Solution (refined state, quarantined points) and its SolveReport
/// Complexity: per iteration, linear in the observations plus the camera
/// system solve (sparse Cholesky, or conjugate-gradient products)
/// ```
///
/// The solver runs Levenberg-Marquardt with Nielsen's gain-ratio damping: each step solves the
/// damped normal equations, keeps the step when the objective drops, and adapts the damping
/// from how well the linear model predicted that drop. The points are eliminated first, so each
/// step solves the reduced camera system with the [`LinearSolver`] chosen: the deterministic
/// sparse Cholesky factorization, or preconditioned conjugate gradients. Each solve, re-solves
/// included, builds its workspace once; its iterations do not allocate. Step 3 checks the
/// solve's [certificate](crate#accepting-a-result).
///
/// A Cauchy loss is not convex, so a solve from the input first runs the least-squares warm-up
/// that [`RobustLoss`](crate::RobustLoss) describes; a re-solve after a quarantine continues in
/// the Cauchy loss where the solve before it ended. Descent bounds each loss on its own, not the
/// switch between them: from a start already near the Cauchy minimum, the least-squares
/// iterations can raise the Cauchy cost more than the Cauchy iterations win back. A solve that
/// ends above its input's cost, in its final loss, returns its input with
/// [`SolveStatus::MaxIterations`] ([`SolveStatus::Stalled`] when its final loss stage accepted
/// no step), which [`Solution::audit_for_commit`](crate::Solution::audit_for_commit) refuses.
///
/// # Weak and quarantined points
///
/// The crate documentation's [weak and quarantined points](crate#weak-and-quarantined-points)
/// section defines both terms;
/// [`Solution::quarantined_points`](crate::Solution::quarantined_points) lists the points the
/// solver quarantines. A point is quarantined:
///
/// - before the solve, when the input already cannot place it (Step 1);
/// - during a pixel solve with fixed intrinsics, when it blocks a step, because it vetoes the
///   step or the step must leave it behind. It leaves the objective; when the final cameras place
///   it, it comes back for one more round with the iterations the limit has left, at least eight,
///   and otherwise it is quarantined. Solves that rescale to a fixed baseline, and
///   translation-only solves of undistorted perspective cameras whose rank a track subset checks,
///   keep every point;
/// - after a solve that failed its own checks or rejected a trial state it could not form or
///   score ([`StepRejection::Candidate`](crate::StepRejection::Candidate)), as Step 3 describes.
///
/// Taking a point out changes the objective, so a solve that took points out keeps its end only
/// when the points still in the objective fit there no worse than at the input and than right
/// before the first point left in the final loss stage. Otherwise it returns that earlier state,
/// with every point back but those that left during the warm-up, or the input when that state
/// fits worse, and does not report [`SolveStatus::Converged`].
///
/// # Supported problems
///
/// A combination outside this table returns [`SolveError::Unsupported`](crate::SolveError),
/// and the problem can go to another [`BundleAdjuster`] unchanged.
///
/// | Problem | Native support |
/// |---|---|
/// | Bundle adjustment in pixels with fixed intrinsics | Pinhole and complete Brown-Conrady calibration, including unequal focal lengths, `k3` and tangential distortion; fisheye cameras beyond 90 degrees, to the end of their polynomial's increasing branch; spherical cameras in every direction but the poles, with the horizontal pixel offset taken the shorter way around the image |
/// | Shared physical poses | Views that share one pose may see through different supported lenses, fixed or refined |
/// | Intrinsic refinement | Pixel residuals; any pose masks; refined blocks of pinhole or Brown-Conrady cameras with one focal length (`f_x = f_y`), no tangential distortion and no `k3` term (a `K1K2K3` model with free radial coefficients is rejected even when `k3` is zero); the focal length free, alone or with `k1` and `k2`; the principal point fixed |
/// | Mixed lenses | Fixed pinhole, complete Brown-Conrady (unequal focal lengths, `k3`, tangential distortion), fisheye or spherical blocks next to refined radial blocks |
/// | Angular bundle adjustment | Fixed intrinsics; measured pixels must define unique bearings |
/// | Pose masks | Per-pose full, translation-only, rotation-only and fixed blocks, in any mixture, with fixed or refined intrinsics; a held translation holds the world camera center |
/// | Fixed world points with fixed intrinsics | Known control points constrain the poses without triangulation; every pose can stay free |
/// | Rigs with fixed sensors | Views seen through fixed sensors, with pixel residuals through fixed or refined lenses or angular residuals through fixed ones, and any pose masks; [`Gauge`](crate::Gauge#rigs-with-fixed-sensors) lists the gauge setups it refuses |
/// | Rigs with free sensors | Whole mountings refined, with pixel or angular residuals, fixed or refined intrinsics and either linear solver, next to fixed sensors and views seen directly; a sensor that frees only its rotation or only its lever arm is refused, and [`Gauge`](crate::Gauge#rigs-with-free-sensors) explains which sensor is held and which holds are refused |
///
/// # References
///
/// - B. Triggs, P. F. McLauchlan, R. I. Hartley, A. W. Fitzgibbon. "Bundle Adjustment — A Modern
///   Synthesis." Vision Algorithms: Theory and Practice, LNCS 1883, Springer, 2000, pp. 298-372.
///   DOI 10.1007/3-540-44480-7_21.
/// - H. B. Nielsen. "Damping parameter in Marquardt's method." Technical report IMM-REP-1999-05,
///   Technical University of Denmark, 1999.
#[derive(Clone, Copy, Debug, Default)]
pub struct NativeBundleAdjuster;

/// Outcome of [`NativeBundleAdjuster::preflight`], a quick check that `openmvg-sfm` runs before a
/// bundle adjustment of camera positions with fixed rotations; most callers never need it.
///
/// The check solves the camera system of a limited subset of the tracks. If that subset already
/// determines every camera, so does the whole problem, since more tracks only add information.
/// Every status other than [`NativePreflightStatus::Proceed`] means the check could not show
/// that; it is a reason not to run the problem, not an error.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum NativePreflightStatus {
    /// The track subset determines every camera, or the problem is not one the check covers and
    /// the solve's own assessment will decide.
    Proceed,
    /// The track subset did not see every free camera.
    InsufficientCameraCoverage,
    /// The check needed more memory or work than it allows itself.
    ResourceLimit,
    /// At least one selected point is too weakly observed to locate.
    WeakPointGeometry,
    /// The track subset does not determine every camera.
    ObservabilityNotCertified,
}

/// What [`NativeBundleAdjuster::preflight`] found, used by `openmvg-sfm` to decide whether to run a
/// bundle adjustment; most callers never need it.
///
/// Problems the check does not cover report [`NativePreflightStatus::Proceed`] with every count
/// unset, and rely on the assessment the solve makes at the end.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct NativePreflight {
    /// Outcome of the probe.
    pub status: NativePreflightStatus,
    /// Free camera coordinates the check tested, once the gauge is fixed; `None` when it did not
    /// run.
    pub pose_dimension: Option<usize>,
    /// Cameras with a free position that the selected tracks see; `None` when the check did not
    /// run.
    pub covered_free_pose_count: Option<usize>,
    /// Selected points too weakly observed to locate; `None` when the check did not run.
    pub weak_point_count: Option<usize>,
    /// The check let the problem proceed without showing that the subset determines every
    /// camera, so the cameras count as determined only if the solve's own assessment confirms
    /// it.
    pub dense_observability_escalation: bool,
}

impl NativeBundleAdjuster {
    /// Linear-solver workspace budget, 1 GiB, that the solver plans its strategy against when
    /// [`SolveConfig::workspace_budget_bytes`] is `None`.
    pub const AUTO_WORKSPACE_BYTES: usize = 1 << 30;

    /// Construct the stateless native adjuster.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Check, on a subset of the tracks, that the observations determine every camera of a
    /// problem with fixed intrinsics whose poses only move their centers, before solving it.
    ///
    /// `openmvg-sfm` runs it before such bundle adjustments; other problems, self-calibrating ones
    /// included, report [`NativePreflightStatus::Proceed`] without a check and rely on the solve's
    /// own rank assessment. Not part of the documented API.
    #[doc(hidden)]
    pub fn preflight(
        &self,
        problem: &BundleProblem,
        config: &SolveConfig,
    ) -> Result<NativePreflight, SolveError> {
        config.validate()?;
        if has_free_intrinsics(problem)
            || common_pose_variables(problem).ok() != Some(CameraPoseVariables::TranslationOnly)
            || matches!(problem.residual_space(), ResidualSpace::Angular)
            || problem.points().iter().any(|point| point.is_fixed())
        {
            return Ok(NativePreflight::UNCHECKED);
        }
        // The probe checks the problem the solve adjusts: the input without the points the solve
        // sets aside first. An input the solve refuses is not one the probe covers; the solve
        // reports why.
        match input_restriction(problem) {
            Ok((restricted, _)) => preflight_calibrated(restricted.as_ref().unwrap_or(problem)),
            Err(SolveError::Unsupported(_)) => Ok(NativePreflight::UNCHECKED),
            Err(error) => Err(error),
        }
    }
}

impl NativePreflight {
    /// The report of a problem the check does not cover: proceed, every count unset.
    const UNCHECKED: Self = Self {
        status: NativePreflightStatus::Proceed,
        pose_dimension: None,
        covered_free_pose_count: None,
        weak_point_count: None,
        dense_observability_escalation: false,
    };
}

// The documented automatic budget is the one the sparse workspace plans against.
const _: () =
    assert!(NativeBundleAdjuster::AUTO_WORKSPACE_BYTES == SparseWorkspaceMemoryBudget::AUTO_BYTES);

/// Probe the observability of a translation-only problem in its lowered frame. The probe needs a
/// scale coordinate, one camera model per pose and perspective cameras; without them it lets the
/// solve proceed on its own rank assessment.
fn preflight_calibrated(problem: &BundleProblem) -> Result<NativePreflight, SolveError> {
    let lowered = Lowered::try_calibrated(problem)?;
    if matches!(lowered.gauge, crate::kernel::multi_view::ScaleGauge::Free)
        || !lowered.view_poses.is_empty()
        || has_wide_angle_camera(&lowered.cameras)
        || !can_probe_scale_representative(problem)
    {
        return Ok(NativePreflight::UNCHECKED);
    }
    probe_lowered(problem, &lowered)
}

impl BundleAdjuster for NativeBundleAdjuster {
    fn name(&self) -> &'static str {
        "openmvg-ba-native"
    }

    fn solve(
        &mut self,
        problem: &BundleProblem,
        config: SolveConfig,
    ) -> Result<Solution, SolveError> {
        solve_with_quarantine(problem, config, &solve_round)
    }
}

/// Largest relative change of a fixed baseline that still counts as keeping the physical scale
/// while points are held out. A held-out point keeps its input position, so a real rescale would
/// leave it behind. The round-off a previous solve leaves in the baseline moves it far less than
/// any measurement; refusing it would also fail every later solve of the same scene, since a
/// refused solve never restores the baseline.
const HELD_OUT_SCALE_TOLERANCE: f64 = 1.0e-9;

/// What one round of [`solve_with_quarantine`] found.
enum Round {
    /// Every free intrinsic group the round did not hold kept its certificate. Holds the solution
    /// of the round's problem, or of the problem without the points the solve took out of its
    /// objective ([`Deactivated`]), and whether the round rejected a trial state it could not form
    /// or score ([`crate::StepRejections::candidate`]).
    Certified(Solution, Option<Deactivated>, bool),
    /// Free groups the round left uncertain or invalid, to hold in every later round. The repair
    /// discards the round's state; its kernel report carries the work into the next round's.
    HoldGroups(Vec<usize>, SparseBundleAdjustmentReport),
}

/// The problem a round solved without the points its solve took out of the objective
/// ([`SparseWorkspace::with_point_deactivation`]), and the index in the round's problem of each of
/// its points.
struct Deactivated {
    problem: BundleProblem,
    kept: Vec<usize>,
}

/// Restrict the `solution` of `problem` to the points its solve kept in its objective, with the
/// restricted problem; unchanged when nothing was `deactivated`. The restricted problem keeps the
/// input positions, and the objectives and RMSE cover its observations only.
fn without_deactivated(
    problem: &BundleProblem,
    solution: Solution,
    deactivated: &[usize],
) -> Result<(Solution, Option<Deactivated>), SolveError> {
    if deactivated.is_empty() {
        return Ok((solution, None));
    }
    let dropped: BTreeSet<usize> = deactivated.iter().copied().collect();
    let (restricted, kept) = problem
        .without_points(None, &dropped)
        .map_err(|error| SolveError::Internal(error.to_string()))?;
    let solution = solution
        .restricted(&restricted, &kept)
        .map_err(reporting::map_solution_error)?;
    Ok((
        solution,
        Some(Deactivated {
            problem: restricted,
            kept,
        }),
    ))
}

/// Whether solving `problem` changes its physical scale to reach a fixed baseline: a point held
/// out would then keep its input position while the scene around it rescales.
fn changes_physical_scale(problem: &BundleProblem) -> Result<bool, SolveError> {
    Ok(
        matches!(problem.gauge(), crate::Gauge::FixedBaseline { .. })
            && (gauge::calibrated_gauge_plan(problem)?.scale - 1.0).abs()
                > HELD_OUT_SCALE_TOLERANCE,
    )
}

/// The input the first round of [`solve_with_quarantine`] adjusts: `problem` without its free
/// points seen fewer than twice, on a camera center, or without parallax, `None` when it keeps
/// every point, and the index in `problem` of each point kept. The preflight probes the same
/// input.
///
/// [`SolveError::Unsupported`] when no point is left, or when the solve would change the physical
/// scale while holding points out.
fn input_restriction(
    problem: &BundleProblem,
) -> Result<(Option<BundleProblem>, Vec<usize>), SolveError> {
    let input_view_poses = problem.input_view_poses().map_err(|view| {
        SolveError::Unsupported(format!(
            "view {view}'s composed camera center is not finite"
        ))
    })?;
    let degenerate: BTreeSet<usize> =
        quarantine::degenerate_input_points(problem, &input_view_poses)
            .into_iter()
            .collect();
    if degenerate.len() == problem.points().len() {
        return Err(SolveError::Unsupported(
            "no point can be adjusted: every point is seen fewer than twice or without parallax"
                .to_owned(),
        ));
    }
    if degenerate.is_empty() {
        return Ok((None, (0..problem.points().len()).collect()));
    }
    let (restricted, kept) = problem
        .without_points(None, &degenerate)
        .map_err(|error| SolveError::Internal(error.to_string()))?;
    if changes_physical_scale(problem)? {
        return Err(SolveError::Unsupported(
            "native BA cannot change its physical baseline while holding out points".to_owned(),
        ));
    }
    Ok((Some(restricted), kept))
}

/// One round of [`solve_with_quarantine`]: the solve of a problem with the held intrinsic groups
/// fixed at their values in it, its report counting the earlier work of discarded rounds.
type SolveRound<'a> = dyn Fn(
        &BundleProblem,
        SolveConfig,
        &[usize],
        Option<&SparseBundleAdjustmentReport>,
    ) -> Result<Round, SolveError>
    + 'a;

/// Solve `problem`, holding out the points and intrinsic groups it cannot adjust.
///
/// Free points seen fewer than twice, on a camera center, or without parallax are removed before
/// the first round; when that leaves no point, return [`SolveError::Unsupported`]. Each round then
/// solves and certifies, and adds what its certificate rejects to the holds, which last to the
/// end. The points a certified round's solve took out of its objective are held out from that
/// round on. Then:
///
/// - free intrinsic groups left uncertain or invalid are held, and the next round solves the same
///   points from the input with the full budget, so that every held group keeps its input values
///   and the other blocks do not keep what its drift along its weak direction absorbed;
/// - otherwise, when the solution fails its own certificate ([`needs_resolve`]) or the round
///   rejected a trial state it could not form or score (a vetoing point its solve took out
///   counts), its weak points ([`Solution::weak_points`]) are held out and the next round starts
///   from that solution without them, with [`quarantine::RESOLVE_ITERATIONS`] iterations, or the
///   full budget after a rejected trial state, on which the solve may have stalled. At most
///   [`quarantine::MAX_RESOLVES`] such rounds run.
///
/// The first round that adds no hold ends the loop, so for G free groups at most
/// G + [`quarantine::MAX_RESOLVES`] + 1 rounds run. A round that fails returns the last certified
/// solution, or its error when no round was certified. Held-out points keep their input positions
/// and are listed in [`Solution::quarantined_points`]. The initial and final metrics both cover the
/// observations retained at the end, the system that rank and stationarity certify.
fn solve_with_quarantine(
    problem: &BundleProblem,
    config: SolveConfig,
    solve_round: &SolveRound<'_>,
) -> Result<Solution, SolveError> {
    config.validate()?;
    validate_sensors(problem)?;
    // The input without its degenerate points, until a round's problem replaces it: at most one
    // restricted copy of `problem` stays alive across rounds.
    let (mut input_restriction, mut kept) = input_restriction(problem)?;
    let mut quarantined = problem.points().len() - kept.len();
    let changes_physical_scale = changes_physical_scale(problem)?;
    // A re-solve after a quarantine warm-starts from the round before it, so a short budget
    // suffices unless that round rejected a trial state.
    let short =
        config.with_max_iterations(config.max_iterations().min(quarantine::RESOLVE_ITERATIONS));
    // The next round: its problem when not the input or its restriction, `kept` and `quarantined`
    // (the index in `problem` of each of its points, and how many points it holds out), its
    // budget, the groups it holds and the work of the discarded rounds since the last certified
    // one.
    let mut restricted: Option<BundleProblem> = None;
    let mut round_config = config;
    let mut held = Vec::new();
    let mut earlier = None;
    let mut point_rounds = 0;
    // The last certified round: its solution, `kept` and `quarantined`; and the report of the
    // certified rounds before it.
    let mut certified: Option<(Solution, Vec<usize>, usize)> = None;
    let mut origin: Option<SolveReport> = None;
    loop {
        let current = restricted
            .as_ref()
            .or(input_restriction.as_ref())
            .unwrap_or(problem);
        let round = match solve_round(current, round_config, &held, earlier.as_ref()) {
            Ok(round) => round,
            Err(error) => return last_certified_or(error, problem, certified, origin.as_ref()),
        };
        let (solution, rejected_candidate) = match round {
            Round::Certified(solution, None, rejected_candidate) => (solution, rejected_candidate),
            Round::Certified(solution, Some(deactivated), rejected_candidate) => {
                // The solve took weak blocking points out of its objective: hold them out from
                // now on, at the positions they had in this round's problem.
                quarantined += current.points().len() - deactivated.kept.len();
                kept = deactivated.kept.iter().map(|&point| kept[point]).collect();
                restricted = Some(deactivated.problem);
                input_restriction = None;
                (solution, rejected_candidate)
            }
            Round::HoldGroups(groups, work) => {
                held.extend(groups);
                held.sort_unstable();
                earlier = Some(work);
                round_config = config;
                if restricted.is_some() {
                    // Earlier rounds held points out and warm-started: go back to the input.
                    let dropped = (0..problem.points().len())
                        .filter(|point| kept.binary_search(point).is_err())
                        .collect();
                    match problem.without_points(None, &dropped) {
                        Ok((input, _)) => restricted = Some(input),
                        Err(error) => {
                            let error = SolveError::Internal(error.to_string());
                            return last_certified_or(error, problem, certified, origin.as_ref());
                        }
                    }
                }
                continue;
            }
        };
        earlier = None;
        let current = restricted
            .as_ref()
            .or(input_restriction.as_ref())
            .unwrap_or(problem);
        if let Some((previous, ..)) = certified.take() {
            origin = Some(match origin {
                Some(origin) => previous.report().clone().continued_from(&origin),
                None => previous.report().clone(),
            });
        }
        let weak: BTreeSet<usize> = solution
            .weak_points(current)
            .map_err(reporting::map_solution_error)?
            .into_iter()
            .filter(|&point| !current.points()[point].is_fixed())
            .collect();
        // The repair holds out the weak points only when the solve failed its own certificate or
        // could not form or score a trial state (a point veto, or a non-finite point, pose or
        // cost); a solve that passes keeps the points it could still eliminate. A rescaling solve
        // cannot hold points out, so a rejected trial state alone does not ask for a repair.
        let candidate_failed = !changes_physical_scale && rejected_candidate;
        if weak.is_empty()
            || point_rounds == quarantine::MAX_RESOLVES
            || (!candidate_failed && !needs_resolve(&solution))
        {
            return lift(problem, solution, &kept, quarantined, origin.as_ref());
        }
        // A held-out point would keep its input position while the scene rescales, so a
        // rescaling solve that fails its own certificate is refused.
        if changes_physical_scale {
            return Err(SolveError::Unsupported(
                "native BA cannot change its physical baseline while holding out points".to_owned(),
            ));
        }
        let Ok((next, next_kept)) = current.without_points(Some(&solution), &weak) else {
            return lift(problem, solution, &kept, quarantined, origin.as_ref());
        };
        // The next round starts where this one ended, in the same loss.
        round_config = if rejected_candidate { config } else { short }.resuming();
        let next_kept = next_kept.iter().map(|&point| kept[point]).collect();
        certified = Some((
            solution,
            std::mem::replace(&mut kept, next_kept),
            quarantined,
        ));
        quarantined += weak.len();
        restricted = Some(next);
        input_restriction = None;
        point_rounds += 1;
    }
}

/// The last certified round's solution, lifted back to `problem`, or `error` when no round was
/// certified.
fn last_certified_or(
    error: SolveError,
    problem: &BundleProblem,
    certified: Option<(Solution, Vec<usize>, usize)>,
    origin: Option<&SolveReport>,
) -> Result<Solution, SolveError> {
    match certified {
        Some((solution, kept, quarantined)) => lift(problem, solution, &kept, quarantined, origin),
        None => Err(error),
    }
}

/// `solution` of a problem restricted to the points `kept` of `problem`, lifted back to `problem`
/// with the `quarantined` others at their input positions, its report continuing `origin`.
fn lift(
    problem: &BundleProblem,
    solution: Solution,
    kept: &[usize],
    quarantined: usize,
    origin: Option<&SolveReport>,
) -> Result<Solution, SolveError> {
    if quarantined == 0 {
        // Nothing was held out, so no round before this one was certified: the solution already
        // belongs to `problem`.
        return Ok(solution);
    }
    solution
        .lifted(problem, kept, origin, quarantined)
        .map_err(reporting::map_solution_error)
}

/// Whether a solve failed its own certificate in a way held-out points can repair.
fn needs_resolve(solution: &Solution) -> bool {
    let diagnostics = solution.report().diagnostics();
    diagnostics
        .weak_point_count()
        .is_some_and(|count| count > 0)
        || matches!(diagnostics.observability(), Observability::RankDeficient)
        || matches!(solution.report().status(), SolveStatus::Degenerate)
}

/// Refuse an observed sensor that refines only its rotation or only its lever arm: the native
/// adjuster refines a sensor's whole mounting or none of it. Each round's gauge plan then refuses
/// the rigs whose body frame it cannot hold exactly ([`gauge::calibrated_gauge_plan`]). A sensor
/// no observed view sees through enters no residual and is returned unchanged.
fn validate_sensors(problem: &BundleProblem) -> Result<(), SolveError> {
    let unsupported = |message: &str| Err(SolveError::Unsupported(message.to_owned()));
    let observed_sensors = || problem.observed_views().filter_map(|view| view.sensor());
    if observed_sensors().any(|sensor| {
        let variables = problem.sensors()[sensor].variables();
        variables.rotation() != variables.translation()
    }) {
        return unsupported(
            "native BA refines a sensor's whole mounting or none of it: free both its rotation \
             and its lever arm, or fix both",
        );
    }
    Ok(())
}

/// One round of [`solve_with_quarantine`]: the solve of `problem`, with the `held` intrinsic groups
/// fixed at their values in it under self-calibration, its report counting the `earlier` work.
fn solve_round(
    problem: &BundleProblem,
    config: SolveConfig,
    held: &[usize],
    earlier: Option<&SparseBundleAdjustmentReport>,
) -> Result<Round, SolveError> {
    config.validate()?;
    let (solution, deactivated, vetoed) =
        if matches!(problem.residual_space(), ResidualSpace::Angular) {
            let solution =
                solve_angular(problem, &config)?.canonicalize_roundoff_non_descent(problem);
            (solution, None, false)
        } else if has_free_intrinsics(problem) {
            return solve_self_calibrating(problem, &config, held, earlier);
        } else {
            solve_calibrated(problem, &config)?
        };
    Ok(certified_round(solution, deactivated, vetoed))
}

/// The certified round of a solve that reached `solution`, without the `deactivated` points it
/// took out of its objective: a veto the solve absorbed by taking the vetoing point out
/// (`vetoed`) counts as a rejected candidate, as a rejected veto does.
fn certified_round(solution: Solution, deactivated: Option<Deactivated>, vetoed: bool) -> Round {
    let rejected_candidate =
        vetoed || solution.report().diagnostics().step_rejections().candidate > 0;
    Round::Certified(solution, deactivated, rejected_candidate)
}

/// The sparse multi-view solve of a problem with fixed intrinsics, restricted to the points it
/// kept in its objective, and whether it took out a point that vetoed a candidate.
fn solve_calibrated(
    problem: &BundleProblem,
    config: &SolveConfig,
) -> Result<(Solution, Option<Deactivated>, bool), SolveError> {
    let mut lowered = Lowered::try_calibrated(problem)?;
    let measurements = if lowered.view_poses.is_empty() {
        MultiViewMeasurements::FixedPerspective {
            observations: &lowered.observations,
            point_offsets: &lowered.point_offsets,
            cameras: &lowered.cameras,
        }
    } else {
        MultiViewMeasurements::FixedPerspectiveViews {
            observations: &lowered.observations,
            point_offsets: &lowered.point_offsets,
            cameras: &lowered.cameras,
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
    // The observability probe of a translation-only solve reads every track of `lowered`, so such
    // a solve keeps every point in its objective, as does a solve that changes the physical scale.
    let probes_observability = lowered.pose_variables() == CameraPoseVariables::TranslationOnly
        && !lowered.fixed_points.iter().any(|fixed| *fixed)
        && lowered.view_poses.is_empty()
        && !lowered.cameras.iter().any(
            |camera| matches!(camera, Camera::BrownConrady(camera) if camera.has_distortion()),
        )
        && !has_wide_angle_camera(&lowered.cameras)
        && can_probe_scale_representative(problem)
        && !matches!(lowered.gauge, crate::kernel::multi_view::ScaleGauge::Free);
    if !probes_observability && !changes_physical_scale(problem)? {
        workspace = workspace.with_point_reactivation();
    }
    let options = solver_options(problem, config)?;
    workspace = workspace.with_input_copy_for(options);
    // The budget counts the deactivation storage and the copy of the input too.
    check_workspace_budget(
        "native BA",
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
    // The workspace is the largest storage of the solve: release it before the solution and the
    // restricted problem are built, keeping only what they read from it.
    let rank_deficient_poses = raise::rank_deficient_poses(&lowered, &workspace);
    let deactivated_points = workspace.deactivated_points().to_vec();
    let vetoed = workspace.deactivated_a_vetoing_point();
    let sensor_certificate = raise::sensor_certificate(problem, &lowered, &workspace);
    drop(workspace);
    let observability = if probes_observability {
        Some(probe_lowered(problem, &lowered)?)
    } else {
        None
    };
    let solution = raise(
        problem,
        &lowered,
        &report,
        observability,
        unobserved_free_intrinsics(problem),
    )?
    .with_rank_deficient_poses(rank_deficient_poses);
    let solution = raise::with_sensor_certificate(solution, sensor_certificate);
    let (solution, deactivated) = without_deactivated(problem, solution, &deactivated_points)?;
    let solved = deactivated
        .as_ref()
        .map_or(problem, |restricted| &restricted.problem);
    Ok((
        solution.canonicalize_roundoff_non_descent(solved),
        deactivated,
        vetoed,
    ))
}

/// Whether a fixed camera of `cameras` is fisheye or spherical, which the fixed-rotation
/// observability probe does not model: such a solve relies on its own rank assessment.
fn has_wide_angle_camera(cameras: &[Camera]) -> bool {
    cameras
        .iter()
        .any(|camera| matches!(camera, Camera::Fisheye(_) | Camera::Spherical(_)))
}

/// Whether an observed view sees through a free intrinsic block, which makes the solve
/// self-calibrating.
pub(super) fn has_free_intrinsics(problem: &BundleProblem) -> bool {
    problem.observed_views().any(|view| {
        !problem.intrinsics()[view.intrinsic()]
            .variables()
            .is_fixed()
    })
}

/// The free intrinsic blocks no observation uses, which keep their input values and are reported
/// as unconstrained.
pub(super) fn unobserved_free_intrinsics(problem: &BundleProblem) -> Vec<usize> {
    let observed = problem.observed_intrinsics();
    problem
        .intrinsics()
        .iter()
        .enumerate()
        .filter_map(|(intrinsic, block)| {
            (!observed[intrinsic] && !block.variables().is_fixed()).then_some(intrinsic)
        })
        .collect()
}

/// Whether the fixed-rotation probe can represent the solve's scale gauge. The probe holds the
/// baseline in Cartesian coordinates, which matches the solve's distance chart only when scale is
/// a symmetry before that gauge: under a fixed baseline, no observed held center other than the
/// anchor's may set it.
fn can_probe_scale_representative(problem: &BundleProblem) -> bool {
    let crate::Gauge::FixedBaseline { first, .. } = problem.gauge() else {
        return true;
    };
    let observed = gauge::observed_cameras(problem);
    !problem.poses().iter().enumerate().any(|(camera, pose)| {
        camera != first
            && observed[camera]
            && !pose.variables().translation()
            && pose.pose().center() != problem.poses()[first].pose().center()
    })
}

/// Sparse planning budget of `config`: automatic when unset, otherwise its byte count
/// saturated to the address space. [`SolveConfig::validate`] has already rejected zero.
fn sparse_memory_budget(config: &SolveConfig) -> SparseWorkspaceMemoryBudget {
    config
        .workspace_budget_bytes()
        .map_or(SparseWorkspaceMemoryBudget::Auto, |bytes| {
            SparseWorkspaceMemoryBudget::Bytes(usize::try_from(bytes).unwrap_or(usize::MAX))
        })
}

/// Refuse, before the first iteration, a constructed workspace that exceeds an explicit
/// [`SolveConfig::workspace_budget_bytes`]. An automatic budget only guides strategy selection.
/// `workspace_bytes` counts every worker the problem admits, not only those the pool runs, so
/// the refusal is the same on every host.
fn check_workspace_budget(
    label: &str,
    workspace_bytes: usize,
    config: &SolveConfig,
) -> Result<(), SolveError> {
    match config.workspace_budget_bytes() {
        Some(budget) if workspace_bytes as u128 > budget => {
            Err(SolveError::ResourceExhausted(format!(
                "{label} workspace {workspace_bytes} bytes exceeds the workspace budget {budget}"
            )))
        }
        _ => Ok(()),
    }
}

fn workspace_options(config: &SolveConfig) -> SparseWorkspaceOptions {
    match config.linear_solver() {
        LinearSolver::Auto => SparseWorkspaceOptions::auto_with_iterative_relative_tolerance(
            sparse_memory_budget(config),
            CALIBRATED_PCG_RELATIVE_TOLERANCE,
        ),
        LinearSolver::Direct => direct_workspace_options(),
        LinearSolver::Iterative => SparseWorkspaceOptions::iterative_schur(
            iterative_schur_options(CALIBRATED_PCG_RELATIVE_TOLERANCE),
        ),
    }
}

fn direct_workspace_options() -> SparseWorkspaceOptions {
    #[cfg(feature = "parallel")]
    {
        SparseWorkspaceOptions::direct_auto()
    }
    #[cfg(not(feature = "parallel"))]
    {
        SparseWorkspaceOptions::direct()
    }
}

/// Calibrated PCG tolerance, on the relative preconditioned residual.
const CALIBRATED_PCG_RELATIVE_TOLERANCE: f64 = 1e-2;
/// Self-calibrating PCG tolerance under [`LinearSolver::Iterative`], on `‖r‖/‖b‖`.
const SELF_CALIBRATING_PCG_RELATIVE_TOLERANCE: f64 = 1e-1;

fn iterative_schur_options(relative_tolerance: f64) -> IterativeSchurOptions {
    let options = IterativeSchurOptions::new()
        .with_relative_tolerance(relative_tolerance)
        .with_direct_fallback(false);
    #[cfg(feature = "parallel")]
    let options = options.with_matvec(RetainedSchurMatvec::Auto);
    options
}

fn solver_options(problem: &BundleProblem, config: &SolveConfig) -> Result<Options, SolveError> {
    Ok(Options {
        max_iterations: config.max_iterations(),
        loss: problem.robust_loss().kernel_loss(),
        convergence: ConvergenceCriteria::new(
            config.gradient_tolerance(),
            config.parameter_tolerance(),
            config.function_tolerance(),
        ),
    })
}

/// The kernel loss of the fixed-rotation probe, which supports pixel losses only.
fn native_loss(problem: &BundleProblem) -> Result<crate::numerics::refine::Loss, SolveError> {
    let loss = problem.robust_loss();
    if matches!(loss.scale(), Some(ResidualScale::Angular(_))) {
        return Err(SolveError::Unsupported(
            "fixed-rotation observability supports squared, pixel Huber, and pixel Cauchy losses"
                .to_owned(),
        ));
    }
    Ok(loss.kernel_loss())
}
