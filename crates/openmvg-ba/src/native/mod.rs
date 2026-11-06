// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Lowering of the checked [`BundleProblem`] contract to this crate's native BA kernels.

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
/// is fully determined: a well-observed scene reports
/// [`Observability::FullRank`](crate::Observability::FullRank) even with every pose free. A
/// fixed center or control point closer to the anchor's center than 2⁻²⁰ times the scene depth
/// (the typical camera-to-point distance) fixes no scale, and a free camera that close cannot
/// hold the baseline.
///
/// The solver *quarantines* the points it cannot place and leaves them at their input
/// position; the crate documentation's [weak and quarantined points](crate#weak-and-quarantined-points)
/// section explains which, and [`Solution::quarantined_points`](crate::Solution::quarantined_points)
/// lists them.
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
/// Assess the rank of the camera system, the weak points left, the
/// stationarity and the self-calibrated intrinsic groups. Hold the groups
/// certification leaves uncertain or invalid, and solve again from the
/// input. Otherwise, when weak points remain that the solver cannot eliminate,
/// the rank falls short or a point vetoed a step, quarantine the weak points
/// (Solution::weak_points) and warm-start a re-solve without them, for a few
/// rounds at most; it runs at most eight iterations, or the full budget when
/// the solve before it could not form or score a trial state, a point veto
/// for example. Holds last to the end; the report counts every round's work.
///   │
///   ▼
/// Output: Solution (refined state, quarantined points) and its SolveReport
/// Complexity: per iteration, linear in the observations plus the camera
/// system solve (sparse Cholesky, or conjugate-gradient products)
/// ```
///
/// The solver runs Levenberg-Marquardt with Nielsen's gain-ratio damping: each step solves the
/// damped normal equations, keeps the step when the objective drops, and adapts the damping from
/// how well the linear model predicted that drop. A Cauchy loss is not convex, so the solve first
/// runs a few iterations of plain least squares to bring a far start near its basin. Descent bounds
/// each loss on its own, and nothing across the switch: from a start already near the Cauchy
/// minimum, those iterations can raise the Cauchy cost more than the Cauchy iterations win back. A
/// solve whose end costs more than its input in its loss returns its input, with a status that says
/// it did not converge. With fixed intrinsics, a weak point that blocks a step, because it vetoes
/// the step or the step must leave it behind, leaves the objective during the solve; it comes back
/// for the iterations the limit has left, at least eight, when the final cameras place it, and is
/// quarantined with the others otherwise. Such a solve keeps its end only when the points still in
/// its objective fit there no worse than at its input and than just before the first point left in
/// its final loss stage; otherwise it returns that earlier state, with every point but those that
/// left during the warm-up, or its input when that state fits worse. The points are eliminated
/// first, so each step solves the reduced camera system chosen by [`LinearSolver`], with the
/// deterministic sparse Cholesky factorization or with block-Jacobi preconditioned conjugate
/// gradients. Each solve, re-solves included, builds its workspace once; the iterations after it do
/// not allocate.
///
/// # Supported problems
///
/// A combination outside this table returns [`SolveError::Unsupported`](crate::SolveError),
/// and the problem can go to another [`BundleAdjuster`](crate::BundleAdjuster) unchanged.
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
/// | Rigs with fixed sensors | Views seen through fixed sensors, with pixel residuals through fixed or refined lenses or angular residuals through fixed ones, and any pose masks; a pose seen by two cameras with different lever arms is taken to set the scale, which the observations fix only through points both cameras see or a turning body (else the certificate reports the free scale), and [`Gauge::FixedBaseline`](crate::Gauge::FixedBaseline) is then refused, as is a baseline rescale with a lever arm; a rig whose free poses all start at the anchor's body origin is refused, as are sensors that refine the mounting of an observed view |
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
            return Ok(NativePreflight {
                status: NativePreflightStatus::Proceed,
                pose_dimension: None,
                covered_free_pose_count: None,
                weak_point_count: None,
                dense_observability_escalation: false,
            });
        }
        preflight_calibrated(problem)
    }
}

// The documented automatic budget is the one the sparse workspace plans against.
const _: () =
    assert!(NativeBundleAdjuster::AUTO_WORKSPACE_BYTES == SparseWorkspaceMemoryBudget::AUTO_BYTES);

/// The observability probe of a translation-only problem on the sparse path's lowered frame.
/// It needs a scale coordinate, one camera model per pose and perspective cameras; without them
/// it lets the solve proceed uncertified.
fn preflight_calibrated(problem: &BundleProblem) -> Result<NativePreflight, SolveError> {
    let lowered = Lowered::try_calibrated(problem)?;
    if matches!(lowered.gauge, crate::kernel::multi_view::ScaleGauge::Free)
        || !lowered.view_poses.is_empty()
        || has_wide_angle_camera(&lowered.cameras)
        || !can_probe_scale_representative(problem)
    {
        return Ok(NativePreflight {
            status: NativePreflightStatus::Proceed,
            pose_dimension: None,
            covered_free_pose_count: None,
            weak_point_count: None,
            dense_observability_escalation: false,
        });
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

/// One round of [`solve_with_quarantine`]: the solve of a problem with the held intrinsic groups
/// fixed at their values in it, its report counting the earlier work of discarded rounds.
type SolveRound<'a> = dyn Fn(
        &BundleProblem,
        SolveConfig,
        &[usize],
        Option<&SparseBundleAdjustmentReport>,
    ) -> Result<Round, SolveError>
    + 'a;

/// Solve `problem`, holding out the landmarks and intrinsic groups it cannot adjust.
///
/// Free points seen fewer than twice, on a camera center, or without parallax are removed before
/// the solve; when that leaves no point, the solve returns [`SolveError::Unsupported`]. Then rounds
/// of solve and certificate run, each adding to the holds what its certificate rejects; a hold
/// lasts to the end. The weak points a certified round's solve took out of its objective are held
/// out first, from that round on:
///
/// - free intrinsic groups left uncertain or invalid are held, and the next round solves the same
///   points with the full iteration budget from the input, so that every held group keeps its
///   input values and the other blocks do not keep what its drift along its weak direction
///   absorbed;
/// - otherwise, when the solution fails its own certificate (points the solver cannot
///   eliminate, a rank shortfall or a degenerate status) or the round could not form or score a
///   trial state (a vetoing point its solve took out counts), the weak points it keeps
///   ([`Solution::weak_points`]) are held out, and
///   the next round starts from that solution without them, with
///   [`quarantine::RESOLVE_ITERATIONS`] iterations, or the full budget when the round could not
///   form or score a trial state and may have stalled on it. At most [`quarantine::MAX_RESOLVES`]
///   such rounds run.
///
/// The first round that adds no hold ends the loop, so for G free groups at most G +
/// [`quarantine::MAX_RESOLVES`] + 1 rounds run. A failed round returns the last certified
/// solution, or its error when no round was certified. Held-out points retain their input
/// positions and explicit identities in [`Solution::quarantined_points`]. Initial and final
/// metrics both use the final retained observations; rank and stationarity certify that same
/// system.
fn solve_with_quarantine(
    problem: &BundleProblem,
    config: SolveConfig,
    solve_round: &SolveRound<'_>,
) -> Result<Solution, SolveError> {
    config.validate()?;
    validate_sensors(problem)?;
    let input_view_poses = problem.input_view_poses().map_err(|view| {
        SolveError::Unsupported(format!(
            "view {view}'s composed camera center is not finite"
        ))
    })?;
    let input_degenerate: BTreeSet<usize> =
        quarantine::degenerate_input_points(problem, &input_view_poses)
            .into_iter()
            .collect();
    if input_degenerate.len() == problem.points().len() {
        return Err(SolveError::Unsupported(
            "no point can be adjusted: every point is seen fewer than twice or without parallax"
                .to_owned(),
        ));
    }
    // The input without its degenerate points, until a round's problem replaces it: at most one
    // restricted copy of `problem` stays alive across rounds.
    let (mut input_restriction, mut kept) = if input_degenerate.is_empty() {
        (None, (0..problem.points().len()).collect())
    } else {
        let (restricted, kept) = problem
            .without_points(None, &input_degenerate)
            .map_err(|error| SolveError::Internal(error.to_string()))?;
        (Some(restricted), kept)
    };
    let mut quarantined = input_degenerate.len();
    let changes_physical_scale = changes_physical_scale(problem)?;
    if changes_physical_scale && quarantined > 0 {
        return Err(SolveError::Unsupported(
            "native BA cannot change its physical baseline while holding out points".to_owned(),
        ));
    }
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

/// Refuse an observed view seen through a sensor that refines its mounting: the native adjuster
/// holds every mounting fixed. A sensor no observation sees through enters no residual and is
/// returned unchanged.
fn validate_sensors(problem: &BundleProblem) -> Result<(), SolveError> {
    if problem
        .observed_views()
        .filter_map(|view| view.sensor())
        .any(|sensor| !problem.sensors()[sensor].variables().is_fixed())
    {
        return Err(SolveError::Unsupported(
            "native BA holds every sensor fixed: an observed view's sensor refines its mounting"
                .to_owned(),
        ));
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
        .with_fixed_blocks(fixed),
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
    let mut rank_deficient_poses: Vec<usize> = workspace
        .rank_deficient_cameras()
        .iter()
        .filter_map(|&camera| lowered.camera_source_order.get(camera).copied())
        .collect();
    rank_deficient_poses.sort_unstable();
    let deactivated_points = workspace.deactivated_points().to_vec();
    let vetoed = workspace.deactivated_a_vetoing_point();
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
