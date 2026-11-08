// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::gauge::calibrated_gauge_plan;
use super::lower::Lowered;
use super::reporting::{certified_observability, observability_details};
use super::*;
use crate::kernel::multi_view::ScaleGauge;
use crate::kernel::multi_view::sparse::SparseCameraRankAssessment;
use crate::{
    AuditError, BundleAdjuster, BundleIntrinsic, BundleObservation, BundlePoint, BundlePose,
    BundleProblem, BundleView, Gauge, IntrinsicVariables, Observability, PoseVariables, Solution,
    SolveConfig, SolveError,
};
use nalgebra::{Point2, Point3, Rotation3, Vector2, Vector3};
use openmvg_core::{
    camera::{BrownConradyCamera, Camera, CameraModel, RadialDistortion},
    model::{CameraIntrinsics, WorldToCameraPose},
};

mod invariance;
mod rank_certificate;

/// One view per pose: view `pose` is taken from pose `pose` through intrinsic `intrinsic_of(pose)`.
fn views(count: usize, intrinsic_of: impl Fn(usize) -> usize) -> Vec<BundleView> {
    (0..count)
        .map(|pose| BundleView::new(pose, intrinsic_of(pose)))
        .collect()
}

/// The index in `views` of the view taken from `pose` through `intrinsic`, appended when missing.
fn view_index(views: &mut Vec<BundleView>, pose: usize, intrinsic: usize) -> usize {
    let view = BundleView::new(pose, intrinsic);
    views
        .iter()
        .position(|candidate| *candidate == view)
        .unwrap_or_else(|| {
            views.push(view);
            views.len() - 1
        })
}

fn certified_post_solve_probe(dense_observability_escalation: bool) -> NativePreflight {
    NativePreflight {
        status: NativePreflightStatus::Proceed,
        pose_dimension: Some(12),
        covered_free_pose_count: Some(4),
        weak_point_count: Some(0),
        dense_observability_escalation,
    }
}

#[test]
fn certified_fixed_rotation_subset_closes_unassessed_sparse_rank() {
    // The probe certifies the system the solve held: a held baseline leaves no scale free, even
    // under `Gauge::Free`, as the exact assessment of that system finds.
    let held_baseline = ScaleGauge::FixedBaseline { camera: 1 };
    assert_eq!(
        certified_observability(
            SparseCameraRankAssessment::NotAssessed,
            Some(certified_post_solve_probe(false)),
            held_baseline,
        ),
        Observability::FullRank
    );
    assert_eq!(
        certified_observability(
            SparseCameraRankAssessment::NotAssessed,
            Some(certified_post_solve_probe(false)),
            ScaleGauge::Free,
        ),
        Observability::OnlyExpectedGauge
    );
}

#[test]
fn escalation_cannot_promote_unassessed_sparse_rank() {
    assert_eq!(
        certified_observability(
            SparseCameraRankAssessment::NotAssessed,
            Some(certified_post_solve_probe(true)),
            ScaleGauge::FixedBaseline { camera: 1 },
        ),
        Observability::NotAssessed
    );
}

#[test]
fn subset_certificate_never_overrides_negative_primary_evidence() {
    assert_eq!(
        certified_observability(
            SparseCameraRankAssessment::RankDeficientOrIndefinite,
            Some(certified_post_solve_probe(false)),
            ScaleGauge::FixedBaseline { camera: 1 },
        ),
        Observability::RankDeficient
    );
}

/// A probe that did not certify its subset measured no rank: the details come from the exact
/// assessment when it ran and are unavailable without it, never a rank of zero next to a
/// full-rank verdict. A certified probe keeps its own details.
#[test]
fn an_uncertified_probe_reports_no_zero_rank_next_to_full_rank() {
    let uncertified = NativePreflight {
        status: NativePreflightStatus::ObservabilityNotCertified,
        ..certified_post_solve_probe(false)
    };
    let rank = |probe, observability, reduced| {
        observability_details(Some(probe), observability, reduced, 0)
            .expect("the probe reports its counts")
            .map(|details| (details.pose_rank(), details.pose_dimension()))
    };
    assert_eq!(
        rank(uncertified, Observability::FullRank, 18),
        Some((18, 18))
    );
    assert_eq!(
        rank(uncertified, Observability::OnlyExpectedGauge, 19),
        Some((18, 18))
    );
    assert_eq!(rank(uncertified, Observability::NotAssessed, 18), None);
    assert_eq!(
        rank(
            certified_post_solve_probe(false),
            Observability::FullRank,
            18
        ),
        Some((12, 12))
    );
}

fn fixture(observation_order: [usize; 6]) -> BundleProblem {
    let camera = Camera::try_pinhole(500.0, 500.0, 320.0, 240.0).unwrap();
    let poses = [
        WorldToCameraPose::identity(),
        WorldToCameraPose::from_rotation_center(Rotation3::identity(), Point3::new(0.5, 0.0, 0.0))
            .unwrap(),
    ];
    let points = [
        Point3::new(-0.5, 0.0, 4.0),
        Point3::new(0.5, 0.0, 4.5),
        Point3::new(0.0, 0.5, 5.0),
    ];
    let canonical = poses
        .iter()
        .enumerate()
        .flat_map(|(camera_index, pose)| {
            let camera = camera.clone();
            points
                .into_iter()
                .enumerate()
                .map(move |(point_index, point)| {
                    let projected = pose.project_to_camera(&point);
                    BundleObservation::try_new(
                        camera_index,
                        point_index,
                        openmvg_core::camera::CameraModel::project(&camera, &projected.coords)
                            .unwrap(),
                    )
                    .unwrap()
                })
        })
        .collect::<Vec<_>>();
    BundleProblem::builder(
        poses
            .into_iter()
            .enumerate()
            .map(|(index, pose)| {
                BundlePose::new(
                    pose,
                    if index == 0 {
                        PoseVariables::FIXED
                    } else {
                        PoseVariables::FREE
                    },
                )
            })
            .collect(),
        vec![
            BundleIntrinsic::try_new(
                CameraIntrinsics::try_new(camera, 640, 480)
                    .unwrap()
                    .with_fixed(true),
                IntrinsicVariables::FIXED,
            )
            .unwrap(),
        ],
        views(2, |_| 0),
        points
            .into_iter()
            .map(|point| BundlePoint::try_new(point).unwrap())
            .collect(),
        observation_order
            .into_iter()
            .map(|index| canonical[index])
            .collect(),
    )
    .with_gauge(Gauge::FixedBaseline {
        first: 0,
        second: 1,
        distance: 0.5,
    })
    .build()
    .unwrap()
}

fn translated_non_identity_fixture(
    offset: Vector3<f64>,
    observation_order: [usize; 12],
    anchor: usize,
    translation_only: bool,
) -> BundleProblem {
    let camera = Camera::try_pinhole(700.0, 700.0, 320.0, 240.0).unwrap();
    let truth_poses = [
        WorldToCameraPose::from_rotation_center(
            Rotation3::from_euler_angles(0.11, -0.07, 0.04),
            Point3::from(offset),
        )
        .unwrap(),
        WorldToCameraPose::from_rotation_center(
            Rotation3::from_euler_angles(0.08, 0.05, -0.03),
            Point3::from(offset + Vector3::new(0.8, 0.1, -0.05)),
        )
        .unwrap(),
        WorldToCameraPose::from_rotation_center(
            Rotation3::from_euler_angles(-0.06, 0.09, 0.07),
            Point3::from(offset + Vector3::new(0.15, 0.7, 0.1)),
        )
        .unwrap(),
    ];
    let truth_points = [
        Point3::from(offset + Vector3::new(-0.7, -0.4, 4.2)),
        Point3::from(offset + Vector3::new(0.6, -0.3, 4.8)),
        Point3::from(offset + Vector3::new(-0.2, 0.7, 5.4)),
        Point3::from(offset + Vector3::new(0.8, 0.5, 6.1)),
    ];
    let observations = truth_poses
        .iter()
        .enumerate()
        .flat_map(|(camera_index, pose)| {
            let camera = camera.clone();
            truth_points
                .iter()
                .enumerate()
                .map(move |(point_index, point)| {
                    let camera_point = pose.project_to_camera(point);
                    BundleObservation::try_new(
                        camera_index,
                        point_index,
                        openmvg_core::camera::CameraModel::project(&camera, &camera_point.coords)
                            .unwrap(),
                    )
                    .unwrap()
                })
        })
        .collect::<Vec<_>>();
    let initial_poses = [
        truth_poses[0].clone(),
        WorldToCameraPose::from_rotation_center(
            Rotation3::from_euler_angles(0.085, 0.045, -0.025),
            truth_poses[1].center() + Vector3::new(0.02, -0.015, 0.01),
        )
        .unwrap(),
        WorldToCameraPose::from_rotation_center(
            Rotation3::from_euler_angles(-0.055, 0.085, 0.065),
            truth_poses[2].center() + Vector3::new(-0.015, 0.01, -0.012),
        )
        .unwrap(),
    ];
    let initial_points = truth_points.map(|point| point + Vector3::new(0.01, -0.008, 0.015));
    let scale_camera = if anchor == 0 { 1 } else { 0 };
    let baseline = (truth_poses[scale_camera].center() - truth_poses[anchor].center()).norm();

    BundleProblem::builder(
        initial_poses
            .into_iter()
            .enumerate()
            .map(|(index, pose)| {
                BundlePose::new(
                    pose,
                    if index == anchor {
                        PoseVariables::FIXED
                    } else if translation_only {
                        PoseVariables::FIXED.with_translation(true)
                    } else {
                        PoseVariables::FREE
                    },
                )
            })
            .collect(),
        vec![
            BundleIntrinsic::try_new(
                CameraIntrinsics::try_new(camera, 640, 480)
                    .unwrap()
                    .with_fixed(true),
                IntrinsicVariables::FIXED,
            )
            .unwrap(),
        ],
        views(3, |_| 0),
        initial_points
            .into_iter()
            .map(|point| BundlePoint::try_new(point).unwrap())
            .collect(),
        observation_order
            .into_iter()
            .map(|index| observations[index])
            .collect(),
    )
    .with_gauge(Gauge::FixedBaseline {
        first: anchor,
        second: scale_camera,
        distance: baseline,
    })
    .build()
    .unwrap()
}

/// The angle between two poses' rotations, to first order: the chordal distance
/// `‖R − R'‖_F / √2`, which, unlike the arccosine of the trace, resolves angles below 1.5e-8 rad.
fn rotation_difference(left: &WorldToCameraPose, right: &WorldToCameraPose) -> f64 {
    (left.rotation().matrix() - right.rotation().matrix()).norm() / std::f64::consts::SQRT_2
}

/// The state one round of `problem` that holds no group reaches, as a solution of `problem`: a
/// point the solve took out of its objective keeps its input position.
fn solve_once(problem: &BundleProblem, config: SolveConfig) -> Result<Solution, SolveError> {
    match solve_round(problem, config, &[], None)? {
        Round::Certified(solution, None, _) => Ok(solution),
        Round::Certified(solution, Some(deactivated), _) => {
            let mut state = problem.initial_state();
            state.poses = solution.poses().to_vec();
            state.intrinsics = solution.intrinsics().to_vec();
            for (restricted, &point) in deactivated.kept.iter().enumerate() {
                state.points[point] = solution.points()[restricted];
            }
            Solution::try_new(problem, state, solution.report().clone())
                .map_err(|error| SolveError::Internal(error.to_string()))
        }
        Round::HoldGroups(groups, _) => {
            Err(SolveError::Internal(format!("holds groups {groups:?}")))
        }
    }
}

fn solve_stress_fixture(problem: &BundleProblem) -> Solution {
    let config = SolveConfig::default();
    let solution = NativeBundleAdjuster::new()
        .solve(problem, config)
        .expect("well-conditioned stress fixture must solve");
    solution
        .audit_for_commit(problem, &config)
        .expect("stress solution must pass the independent commit audit");
    solution
}

#[test]
fn unobserved_camera_never_sets_the_scale_gauge_and_does_not_move() {
    let base = translated_non_identity_fixture(
        Vector3::zeros(),
        std::array::from_fn(|index| index),
        0,
        false,
    );
    // A far camera whose observations were all removed, as after outlier
    // pruning; it must not become the scale gauge.
    let unobserved = WorldToCameraPose::from_rotation_center(
        Rotation3::identity(),
        Point3::new(0.0, 0.0, 1.0e7),
    )
    .unwrap();
    let mut cameras = base.poses().to_vec();
    cameras.push(BundlePose::new(unobserved.clone(), PoseVariables::FREE));
    let problem = BundleProblem::builder(
        cameras,
        base.intrinsics().to_vec(),
        base.views().to_vec(),
        base.points().to_vec(),
        base.observations().to_vec(),
    )
    .build()
    .unwrap();

    let plan = calibrated_gauge_plan(&problem).unwrap();
    assert_eq!(plan.anchor, 0);
    assert!(matches!(plan.native, ScaleGauge::FixedBaseline { camera } if camera != 3));
    let lowered = Lowered::try_calibrated(&problem).unwrap();
    assert_eq!(lowered.fixed_poses, [true, false, false, false]);

    let config = SolveConfig::default();
    let solution = NativeBundleAdjuster::new()
        .solve(&problem, config)
        .expect("an unobserved camera must not break the solve");
    // Its pose is unconstrained, which the commit audit reports.
    assert!(matches!(
        solution.audit_for_commit(&problem, &config),
        Err(AuditError::RankDeficient)
    ));
    // Without curvature or gradient the pose takes no step; only the
    // native world-frame round trip may touch it.
    let held = &solution.poses()[3];
    assert!((held.center() - unobserved.center()).norm() <= 1.0e-15 * 1.0e7);
    assert!(held.rotation().angle_to(unobserved.rotation()) <= 1.0e-15);
}

#[test]
fn a_point_without_depth_information_is_quarantined_instead_of_vetoing_the_cameras() {
    let base = translated_non_identity_fixture(
        Vector3::zeros(),
        std::array::from_fn(|index| index),
        0,
        false,
    );
    // A point seen by two fixed cameras whose centers lie on its viewing
    // ray has no depth information: its undamped point block is singular.
    let camera = Camera::try_pinhole(700.0, 700.0, 320.0, 240.0).unwrap();
    let lone = Point3::new(0.1, -0.2, 5.0);
    let behind = WorldToCameraPose::from_rotation_center(
        *base.poses()[0].pose().rotation(),
        base.poses()[0].pose().center() - 0.2 * (lone - base.poses()[0].pose().center()),
    )
    .unwrap();
    let mut cameras = base.poses().to_vec();
    cameras.push(BundlePose::new(behind, PoseVariables::FIXED));
    let mut points = base.points().to_vec();
    points.push(BundlePoint::try_new(lone).unwrap());
    let mut views = base.views().to_vec();
    let mut observations = base.observations().to_vec();
    for camera_index in [0, 3] {
        let pixel = openmvg_core::camera::CameraModel::project(
            &camera,
            &cameras[camera_index].pose().project_to_camera(&lone).coords,
        )
        .unwrap();
        let view = view_index(&mut views, camera_index, 0);
        observations.push(BundleObservation::try_new(view, points.len() - 1, pixel).unwrap());
    }
    let problem = BundleProblem::builder(
        cameras,
        base.intrinsics().to_vec(),
        views,
        points,
        observations,
    )
    .build()
    .unwrap();

    let config = SolveConfig::default();
    let solution = NativeBundleAdjuster::new()
        .solve(&problem, config)
        .expect("a weak point must not discard the solve");
    let diagnostics = solution.report().diagnostics();
    let lone_index = problem.points().len() - 1;
    // The solver held the point out of the system it certified, so no weak block remains, and it
    // keeps its input position.
    assert_eq!(diagnostics.weak_point_count(), Some(0));
    assert_eq!(diagnostics.quarantined_point_count(), 1);
    assert_eq!(solution.points()[lone_index], lone);
    assert_eq!(solution.weak_points(&problem).unwrap(), [lone_index]);
    assert!(
        diagnostics
            .stationarity()
            .expect("the native solve measures final stationarity")
            .scaled_gradient_inf_norm()
            .is_finite()
    );
    assert_eq!(solution.audit_for_commit(&problem, &config), Ok(()));
}

#[test]
fn points_seen_once_or_never_are_quarantined_instead_of_failing_the_solve() {
    let base = translated_non_identity_fixture(
        Vector3::zeros(),
        std::array::from_fn(|index| index),
        0,
        false,
    );
    // One free point seen by a single camera has no depth, and another is seen by none.
    let camera = Camera::try_pinhole(700.0, 700.0, 320.0, 240.0).unwrap();
    let once = Point3::new(0.2, 0.1, 5.0);
    let never = Point3::new(-0.3, 0.2, 6.0);
    let mut points = base.points().to_vec();
    points.push(BundlePoint::try_new(once).unwrap());
    points.push(BundlePoint::try_new(never).unwrap());
    let mut observations = base.observations().to_vec();
    let pixel = CameraModel::project(
        &camera,
        &base.poses()[1].pose().project_to_camera(&once).coords,
    )
    .unwrap();
    observations.push(BundleObservation::try_new(1, points.len() - 2, pixel).unwrap());
    let problem = BundleProblem::builder(
        base.poses().to_vec(),
        base.intrinsics().to_vec(),
        base.views().to_vec(),
        points,
        observations,
    )
    .build()
    .unwrap();

    let config = SolveConfig::default();
    let solution = NativeBundleAdjuster::new()
        .solve(&problem, config)
        .expect("points the observations cannot place must not fail the solve");
    let (once_index, never_index) = (problem.points().len() - 2, problem.points().len() - 1);
    assert_eq!(solution.quarantined_points(), [once_index, never_index]);
    assert_eq!(solution.points()[once_index], once);
    assert_eq!(solution.points()[never_index], never);
    assert_eq!(solution.audit_for_commit(&problem, &config), Ok(()));

    // When no point is left to adjust, the solve says so instead of failing inside.
    let lone = BundleProblem::builder(
        problem.poses().to_vec(),
        problem.intrinsics().to_vec(),
        problem.views().to_vec(),
        vec![BundlePoint::try_new(once).unwrap()],
        vec![BundleObservation::try_new(1, 0, pixel).unwrap()],
    )
    .build()
    .unwrap();
    assert!(matches!(
        NativeBundleAdjuster::new().solve(&lone, config),
        Err(SolveError::Unsupported(_))
    ));
}

/// `base` under `gauge`, plus a point at `far` that poses 0 and 1 see through intrinsic 0.
fn with_a_far_point(base: &BundleProblem, far: Point3<f64>, gauge: Gauge) -> BundleProblem {
    let mut points = base.points().to_vec();
    points.push(BundlePoint::try_new(far).unwrap());
    let mut views = base.views().to_vec();
    let mut observations = base.observations().to_vec();
    for pose in [0, 1] {
        let seen = base.poses()[pose].pose().project_to_camera(&far);
        let camera = base.intrinsics()[0].intrinsics().camera();
        let pixel = CameraModel::project(camera, &seen.coords).unwrap();
        let view = view_index(&mut views, pose, 0);
        observations.push(BundleObservation::try_new(view, points.len() - 1, pixel).unwrap());
    }
    let poses = base.poses().to_vec();
    BundleProblem::builder(
        poses,
        base.intrinsics().to_vec(),
        views,
        points,
        observations,
    )
    .with_gauge(gauge)
    .build()
    .unwrap()
}

/// The translated fixture plus a point 16 000 baselines away, weak at the end of any solve, with
/// the fixture's metric baseline or a free gauge.
fn fixture_with_a_weak_far_point(free_gauge: bool) -> BundleProblem {
    let base = translated_non_identity_fixture(
        Vector3::zeros(),
        std::array::from_fn(|index| index),
        0,
        false,
    );
    let gauge = if free_gauge {
        Gauge::Free
    } else {
        base.gauge()
    };
    with_a_far_point(&base, Point3::new(0.3, -0.1, 1.6e4), gauge)
}

#[test]
fn a_failed_certificate_is_repaired_by_resolving_without_the_weak_points() {
    // A point 16 000 baselines away is seen at a parallax of about 5e-5 rad: above the geometric
    // floor, but its undamped block is far too ill conditioned to eliminate. The stub returns its
    // input state, so the gauge is free: the perturbed seed does not satisfy the truth's metric
    // baseline.
    let problem = fixture_with_a_weak_far_point(true);
    let far_index = problem.points().len() - 1;
    let config = SolveConfig::default();

    // The first solve claims a rank deficiency caused by weak points; the repair must then
    // resolve a problem that no longer contains the far point.
    let calls = std::cell::RefCell::new(Vec::new());
    let solve_stub = |candidate: &BundleProblem,
                      config: SolveConfig,
                      held: &[usize],
                      earlier: Option<&SparseBundleAdjustmentReport>| {
        calls.borrow_mut().push(candidate.points().len());
        if calls.borrow().len() > 1 {
            return solve_round(candidate, config, held, earlier);
        }
        let diagnostics = crate::SolveDiagnostics::new(
            2,
            1,
            crate::StationarityAudit::try_from_fresh_zero_damping(0.0).unwrap(),
            Observability::RankDeficient,
            1,
            0,
        );
        let report = crate::SolveReport::try_new(
            SolveStatus::Degenerate,
            3,
            10.0,
            5.0,
            1.0,
            0.5,
            diagnostics,
        )
        .unwrap();
        Solution::try_new(candidate, candidate.initial_state(), report)
            .map(|solution| Round::Certified(solution, None, false))
            .map_err(|error| SolveError::Internal(error.to_string()))
    };
    let solution = solve_with_quarantine(&problem, config, &solve_stub)
        .expect("the resolve repairs the failed certificate");

    assert_eq!(
        *calls.borrow(),
        [problem.points().len(), problem.points().len() - 1]
    );
    let diagnostics = solution.report().diagnostics();
    assert_eq!(diagnostics.quarantined_point_count(), 1);
    assert_eq!(diagnostics.weak_point_count(), Some(0));
    assert!(!matches!(
        solution.report().status(),
        SolveStatus::Degenerate
    ));
    assert_eq!(
        solution.points()[far_index],
        *problem.points()[far_index].position()
    );
    // Quarantine recomputes the input cost on the final retained observations;
    // the stub's arbitrary metric must not survive lifting.
    let initial_cost = problem
        .observations()
        .iter()
        .filter(|observation| observation.point() != far_index)
        .map(|observation| {
            let view = problem.view_of(observation);
            let camera = problem.intrinsics()[view.intrinsic()].intrinsics().camera();
            let camera_point = problem.poses()[view.pose()]
                .pose()
                .project_to_camera(problem.points()[observation.point()].position());
            let residual = camera.project(&camera_point.coords).unwrap() - observation.pixel();
            0.5 * residual.norm_squared()
        })
        .sum::<f64>();
    assert!((solution.report().initial_objective() - initial_cost).abs() < 1.0e-10);
    assert_eq!(solution.quarantined_points(), &[far_index]);
    assert!(solution.report().iteration_count() > 3);
    assert_eq!(solution.audit_for_commit(&problem, &config), Ok(()));
}

/// The native solution of `problem`, reported as converged and full rank but with
/// `weak_points` weak points left and `vetoes` candidate steps that a point rejected.
fn solution_reported_with(
    problem: &BundleProblem,
    weak_points: usize,
    vetoes: usize,
) -> Result<Solution, SolveError> {
    let solved = solve_once(problem, SolveConfig::default())?;
    let diagnostics = crate::SolveDiagnostics::new(
        2,
        1,
        crate::StationarityAudit::try_from_fresh_zero_damping(0.0).unwrap(),
        Observability::FullRank,
        weak_points,
        0,
    )
    .with_step_rejections(crate::StepRejections {
        candidate: vetoes,
        ..Default::default()
    });
    let report = crate::SolveReport::try_new(
        SolveStatus::Converged(crate::ConvergenceReason::Objective),
        3,
        10.0,
        5.0,
        1.0,
        0.5,
        diagnostics,
    )
    .unwrap();
    let mut state = problem.initial_state();
    state.poses = solved.poses().to_vec();
    state.intrinsics = solved.intrinsics().to_vec();
    state.points = solved.points().to_vec();
    Solution::try_new(problem, state, report)
        .map_err(|error| SolveError::Internal(error.to_string()))
}

/// The native solution of `problem`, reported as converged and full rank but held back by one
/// candidate step that a point rejected.
fn solution_held_back_by_a_veto(problem: &BundleProblem) -> Result<Round, SolveError> {
    solution_reported_with(problem, 0, 1).map(|solution| Round::Certified(solution, None, true))
}

#[test]
fn a_solve_held_back_by_a_veto_is_solved_again_with_the_full_budget() {
    let problem = fixture_with_a_weak_far_point(true);
    let config = SolveConfig::default();
    let calls = std::cell::RefCell::new(Vec::new());
    let solve_stub = |candidate: &BundleProblem,
                      config: SolveConfig,
                      held: &[usize],
                      earlier: Option<&SparseBundleAdjustmentReport>| {
        calls
            .borrow_mut()
            .push((candidate.points().len(), config.max_iterations()));
        if calls.borrow().len() > 1 {
            return solve_round(candidate, config, held, earlier);
        }
        solution_held_back_by_a_veto(candidate)
    };

    let solution = solve_with_quarantine(&problem, config, &solve_stub).unwrap();

    let points = problem.points().len();
    assert_eq!(
        *calls.borrow(),
        [
            (points, config.max_iterations()),
            (points - 1, config.max_iterations())
        ]
    );
    assert_eq!(solution.quarantined_points(), &[points - 1]);
}

#[test]
fn a_veto_of_an_earlier_pass_leaves_the_re_solve_short() {
    // The report counts a rejected candidate, from a pass before the one that produced the
    // state, which rejected none: the re-solve after the quarantine keeps the short budget.
    let problem = fixture_with_a_weak_far_point(true);
    let config = SolveConfig::default();
    let calls = std::cell::RefCell::new(Vec::new());
    let solve_stub = |candidate: &BundleProblem,
                      config: SolveConfig,
                      held: &[usize],
                      earlier: Option<&SparseBundleAdjustmentReport>| {
        calls
            .borrow_mut()
            .push((candidate.points().len(), config.max_iterations()));
        if calls.borrow().len() > 1 {
            return solve_round(candidate, config, held, earlier);
        }
        solution_reported_with(candidate, 1, 1)
            .map(|solution| Round::Certified(solution, None, false))
    };

    solve_with_quarantine(&problem, config, &solve_stub).unwrap();

    let points = problem.points().len();
    let short = config
        .max_iterations()
        .min(crate::quarantine::RESOLVE_ITERATIONS);
    assert!(short < config.max_iterations());
    assert_eq!(
        *calls.borrow(),
        [(points, config.max_iterations()), (points - 1, short)]
    );
}

#[test]
fn a_veto_the_solve_absorbed_gives_the_re_solve_the_full_budget() {
    // The solve took a vetoing point out of its objective instead of rejecting the step, so its
    // report counts no rejected candidate and passes its own certificate, but the far point stays
    // weak. The absorbed veto still triggers the re-solve without it, with the full budget; without
    // the veto the solve is kept, with the point it took out quarantined.
    let problem = fixture_with_a_weak_far_point(true);
    let far = problem.points().len() - 1;
    let config = SolveConfig::default();
    for vetoed in [true, false] {
        let calls = std::cell::RefCell::new(Vec::new());
        let solve_stub = |candidate: &BundleProblem,
                          config: SolveConfig,
                          held: &[usize],
                          earlier: Option<&SparseBundleAdjustmentReport>| {
            calls
                .borrow_mut()
                .push((candidate.points().len(), config.max_iterations()));
            if calls.borrow().len() > 1 {
                return solve_round(candidate, config, held, earlier);
            }
            let solution = solution_reported_with(candidate, 0, 0)?;
            let (solution, deactivated) = without_deactivated(candidate, solution, &[0])?;
            Ok(certified_round(solution, deactivated, vetoed))
        };

        let solution = solve_with_quarantine(&problem, config, &solve_stub).unwrap();

        let points = problem.points().len();
        let full = config.max_iterations();
        if vetoed {
            assert_eq!(*calls.borrow(), [(points, full), (points - 2, full)]);
            assert_eq!(solution.quarantined_points(), [0, far]);
        } else {
            assert_eq!(*calls.borrow(), [(points, full)]);
            assert_eq!(solution.quarantined_points(), [0]);
        }
    }
}

#[test]
fn a_veto_does_not_hold_out_points_when_the_physical_scale_changes() {
    // The fixture's metric baseline differs from its seed, which holding out points cannot
    // honor: a vetoed solve is then kept as it is.
    let problem = fixture_with_a_weak_far_point(false);
    let calls = std::cell::Cell::new(0);
    let solve_stub = |candidate: &BundleProblem,
                      _: SolveConfig,
                      _: &[usize],
                      _: Option<&SparseBundleAdjustmentReport>| {
        calls.set(calls.get() + 1);
        solution_held_back_by_a_veto(candidate)
    };

    let solution = solve_with_quarantine(&problem, SolveConfig::default(), &solve_stub);

    assert!(solution.is_ok());
    assert_eq!(calls.get(), 1);
}

/// The cost of `problem`'s observations of every point but `skipped`, at its input, or at
/// `solution` when given.
fn cost_without(problem: &BundleProblem, skipped: usize, solution: Option<&Solution>) -> f64 {
    problem
        .observations()
        .iter()
        .filter(|observation| observation.point() != skipped)
        .map(|observation| {
            let view = problem.view_of(observation);
            let (pose, intrinsics, point) = match solution {
                Some(solution) => (
                    solution.poses()[view.pose()].clone(),
                    solution.intrinsics()[view.intrinsic()].clone(),
                    solution.points()[observation.point()],
                ),
                None => (
                    problem.poses()[view.pose()].pose().clone(),
                    problem.intrinsics()[view.intrinsic()].intrinsics().clone(),
                    *problem.points()[observation.point()].position(),
                ),
            };
            let camera_point = pose.project_to_camera(&point);
            let residual =
                intrinsics.camera().project(&camera_point.coords).unwrap() - observation.pixel();
            0.5 * residual.norm_squared()
        })
        .sum()
}

#[test]
fn a_point_the_solve_took_out_of_its_objective_is_quarantined_at_its_input() {
    // A solve that deactivated the far point leaves it wherever it was when it left, and reports
    // costs without it. The round's solution must answer the problem without the point, with
    // both objectives on its observations, and the lifted solution must hold it at its input.
    let problem = fixture_with_a_weak_far_point(true);
    let far = problem.points().len() - 1;
    let config = SolveConfig::default();
    let solved = solve_once(&problem, config).unwrap();
    let mut points = solved.points().to_vec();
    points[far] += Vector3::new(0.5, -0.25, 3.0);
    let mut state = problem.initial_state();
    state.poses = solved.poses().to_vec();
    state.intrinsics = solved.intrinsics().to_vec();
    state.points = points;
    let stale = Solution::try_new(&problem, state, solved.report().clone()).unwrap();

    let (restricted, deactivated) = without_deactivated(&problem, stale, &[far]).unwrap();
    let deactivated = deactivated.unwrap();

    assert_eq!(deactivated.kept, (0..far).collect::<Vec<_>>());
    assert_eq!(deactivated.problem.points().len(), far);
    let report = restricted.report();
    assert!((report.initial_objective() - cost_without(&problem, far, None)).abs() < 1e-10);
    assert!((report.final_objective() - cost_without(&problem, far, Some(&solved))).abs() < 1e-10);
    assert_eq!(
        report.observation_count(),
        Some(deactivated.problem.observations().len())
    );

    let round =
        std::cell::RefCell::new(Some(Round::Certified(restricted, Some(deactivated), false)));
    let solve_stub = |candidate: &BundleProblem,
                      config: SolveConfig,
                      held: &[usize],
                      earlier: Option<&SparseBundleAdjustmentReport>| {
        match round.borrow_mut().take() {
            Some(first) => Ok(first),
            None => solve_round(candidate, config, held, earlier),
        }
    };
    let solution = solve_with_quarantine(&problem, config, &solve_stub).unwrap();

    assert_eq!(solution.quarantined_points(), [far]);
    assert_eq!(solution.points()[far], *problem.points()[far].position());
    assert!(
        (solution.report().initial_objective() - cost_without(&problem, far, None)).abs() < 1e-10
    );
    assert_eq!(solution.audit_for_commit(&problem, &config), Ok(()));
}

#[test]
fn a_point_weak_by_the_public_rule_is_kept_when_the_solve_counts_none() {
    // The far point's block can still be factored, so the solve counts no weak point and its
    // certificate passes; `Solution::weak_points` finds it too poorly conditioned to trust, but
    // the repair re-solves only when the solve's own certificate fails, so it keeps the point.
    let problem = fixture_with_a_weak_far_point(true);
    let calls = std::cell::Cell::new(0);
    let solve_stub = |candidate: &BundleProblem,
                      config: SolveConfig,
                      held: &[usize],
                      earlier: Option<&SparseBundleAdjustmentReport>| {
        calls.set(calls.get() + 1);
        if calls.get() > 1 {
            return solve_round(candidate, config, held, earlier);
        }
        solution_reported_with(candidate, 0, 0)
            .map(|solution| Round::Certified(solution, None, false))
    };

    let solution = solve_with_quarantine(&problem, SolveConfig::default(), &solve_stub).unwrap();

    assert_eq!(calls.get(), 1);
    assert!(solution.quarantined_points().is_empty());
}

#[test]
fn a_healthy_solve_is_not_resolved_or_quarantined() {
    let problem = translated_non_identity_fixture(
        Vector3::zeros(),
        std::array::from_fn(|index| index),
        0,
        false,
    );
    let calls = std::cell::Cell::new(0);
    let counting = |candidate: &BundleProblem,
                    config: SolveConfig,
                    held: &[usize],
                    earlier: Option<&SparseBundleAdjustmentReport>| {
        calls.set(calls.get() + 1);
        solve_round(candidate, config, held, earlier)
    };
    let solution = solve_with_quarantine(&problem, SolveConfig::default(), &counting).unwrap();
    assert_eq!(calls.get(), 1);
    assert_eq!(solution.report().diagnostics().quarantined_point_count(), 0);
}

#[test]
fn lowering_is_point_major_and_retains_source_order_within_tracks() {
    let problem = fixture([5, 1, 3, 0, 4, 2]);
    let lowered = Lowered::try_calibrated(&problem).unwrap();
    assert_eq!(lowered.point_offsets, [0, 2, 4, 6]);
    assert_eq!(lowered.observation_source_order, [2, 3, 1, 4, 0, 5]);
    assert_eq!(
        lowered
            .observations
            .iter()
            .map(|observation| observation.camera)
            .collect::<Vec<_>>(),
        [1, 0, 0, 1, 1, 0]
    );
}

#[test]
fn native_failure_cannot_mutate_the_owned_problem() {
    let mut problem = fixture([0, 1, 2, 3, 4, 5]);
    let before = problem.clone();
    let mut adjuster = NativeBundleAdjuster::new();
    assert_eq!(
        adjuster.solve(&problem, SolveConfig::default().with_max_iterations(0)),
        Err(SolveError::InvalidConfig("max_iterations must be positive"))
    );
    assert_eq!(problem, before);

    // Keep the binding mutable to demonstrate that failure did not rely on
    // Rust forbidding a caller-side mutation after the call.
    problem = before;
    assert_eq!(problem.observations().len(), 6);
}

/// Bundle adjustment world-origin invariance: a non-identity camera configuration solves in both
/// near-origin and far-origin world frames; a translation of one thousand scene scales preserves
/// poses and points after undoing the shift; the shifted and unshifted solves require the same
/// iteration count and pass the fresh audit.
#[test]
fn world_origin_shift_preserves_non_identity_solution() {
    let order = [0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11];
    let origin = translated_non_identity_fixture(Vector3::zeros(), order, 0, false);
    let scene_scale = 6.1;
    let offset = Vector3::new(1000.0, -700.0, 500.0) * scene_scale;
    let shifted = translated_non_identity_fixture(offset, order, 0, false);

    // At this origin, world coordinates round the requested sub-unit baseline to
    // about the public relative tolerance, so whether the solution certifies it
    // depends on its last bits. The solve either refuses or returns a solution
    // that passes the audit; this is separate from coordinate equivariance of the
    // unconstrained-scale objective.
    let config = SolveConfig::default();
    match NativeBundleAdjuster::new().solve(&shifted, config) {
        Ok(solution) => solution
            .audit_for_commit(&shifted, &config)
            .expect("a returned fixed-baseline solution certifies its baseline"),
        Err(SolveError::Numerical(message)) => assert!(message.contains("fixed-baseline")),
        Err(error) => panic!("unexpected refusal: {error}"),
    }
    let without_metric_baseline = |problem: &BundleProblem| {
        BundleProblem::builder(
            problem.poses().to_vec(),
            problem.intrinsics().to_vec(),
            problem.views().to_vec(),
            problem.points().to_vec(),
            problem.observations().to_vec(),
        )
        .with_residual_space(problem.residual_space())
        .with_robust_loss(problem.robust_loss())
        .with_gauge(Gauge::Free)
        .build()
        .unwrap()
    };
    let origin = without_metric_baseline(&origin);
    let shifted = without_metric_baseline(&shifted);

    let origin_solution = solve_stress_fixture(&origin);
    let shifted_solution = solve_stress_fixture(&shifted);

    let max_rotation_error = origin_solution
        .poses()
        .iter()
        .zip(shifted_solution.poses())
        .map(|(left, right)| rotation_difference(left, right))
        .fold(0.0_f64, f64::max);
    let max_center_error = origin_solution
        .poses()
        .iter()
        .zip(shifted_solution.poses())
        .map(|(left, right)| (left.center() - (right.center() - offset)).norm())
        .fold(0.0_f64, f64::max);
    let max_point_error = origin_solution
        .points()
        .iter()
        .zip(shifted_solution.points())
        .map(|(left, right)| (left - (right - offset)).norm())
        .fold(0.0_f64, f64::max);
    assert!(
        max_rotation_error < 1.0e-9,
        "rotation changed by {max_rotation_error:e} radians"
    );
    assert!(
        max_center_error < 1.0e-8,
        "camera center changed by {max_center_error:e} scene units"
    );
    assert!(
        max_point_error < 1.0e-8,
        "point changed by {max_point_error:e} scene units"
    );
    assert_eq!(
        origin_solution.report().iteration_count(),
        shifted_solution.report().iteration_count()
    );
}

/// Bundle adjustment observation-order invariance: permuting the same checked observations
/// preserves optimized poses and points; both solutions pass the independent commit audit.
#[test]
fn observation_permutation_preserves_native_solution() {
    let canonical = translated_non_identity_fixture(
        Vector3::zeros(),
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
        0,
        false,
    );
    let permuted = translated_non_identity_fixture(
        Vector3::zeros(),
        [11, 2, 9, 4, 7, 0, 10, 3, 6, 1, 8, 5],
        0,
        false,
    );
    let canonical_solution = solve_stress_fixture(&canonical);
    let permuted_solution = solve_stress_fixture(&permuted);

    let max_rotation_error = canonical_solution
        .poses()
        .iter()
        .zip(permuted_solution.poses())
        .map(|(left, right)| rotation_difference(left, right))
        .fold(0.0_f64, f64::max);
    let max_center_error = canonical_solution
        .poses()
        .iter()
        .zip(permuted_solution.poses())
        .map(|(left, right)| (left.center() - right.center()).norm())
        .fold(0.0_f64, f64::max);
    let max_point_error = canonical_solution
        .points()
        .iter()
        .zip(permuted_solution.points())
        .map(|(left, right)| (left - right).norm())
        .fold(0.0_f64, f64::max);
    assert!(
        max_rotation_error < 1.0e-9,
        "rotation changed by {max_rotation_error:e} radians"
    );
    assert!(
        max_center_error < 1.0e-9,
        "camera center changed by {max_center_error:e} scene units"
    );
    assert!(
        max_point_error < 1.0e-9,
        "point changed by {max_point_error:e} scene units"
    );
}

#[test]
fn nonzero_gauge_anchor_is_permuted_into_the_native_world_frame() {
    let problem = translated_non_identity_fixture(
        Vector3::new(10.0, -20.0, 30.0),
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
        2,
        false,
    );
    let solution = solve_stress_fixture(&problem);
    assert_eq!(solution.poses()[2], *problem.poses()[2].pose());
}

#[test]
fn translation_only_solve_preserves_rotations_bit_exactly() {
    let problem = translated_non_identity_fixture(
        Vector3::new(10.0, -20.0, 30.0),
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
        2,
        true,
    );
    let solution = solve_stress_fixture(&problem);
    for (candidate, input) in solution.poses().iter().zip(problem.poses()) {
        assert_eq!(candidate.rotation(), input.pose().rotation());
    }
    let observability = solution
        .report()
        .diagnostics()
        .observability_details()
        .expect("translation-only solve must carry fixed-rotation rank evidence");
    assert_eq!(observability.pose_rank(), observability.pose_dimension());
    assert_eq!(observability.weak_point_count(), 0);
}

fn brown_conrady(focal: f64, radial: RadialDistortion) -> Camera {
    Camera::BrownConrady(
        BrownConradyCamera::try_with_focal(
            focal,
            320.0,
            240.0,
            radial,
            openmvg_core::camera::TangentialDistortion::None,
        )
        .unwrap(),
    )
}

/// Nine cameras on an arc around a deep point cloud, three per intrinsic group. Observations
/// are noise-free projections through `truth`; the solve starts from `initial` intrinsics,
/// perturbed poses, and perturbed points.
fn mixed_model_fixture(
    truth: &[Camera; 3],
    initial: &[Camera; 3],
    variables: [IntrinsicVariables; 3],
) -> BundleProblem {
    mixed_model_fixture_observing(truth, initial, variables, |_, _| true)
}

/// Pose `camera` of [`mixed_model_fixture`]'s arc, its rotation and center moved by
/// `perturbation`: camera `c` sits at angle `-0.48 + 0.12 c` rad on the arc and looks at its
/// center, along `-angle` from the z axis.
fn mixed_fixture_pose(camera: usize, perturbation: f64) -> WorldToCameraPose {
    let angle = -0.48 + 0.12 * camera as f64;
    let rotation = Rotation3::from_euler_angles(
        0.03 * ((camera % 3) as f64 - 1.0) + perturbation,
        angle,
        0.05 * ((camera % 2) as f64 - 0.5) - perturbation,
    );
    let center = Point3::new(
        5.5 * angle.sin(),
        0.2 * ((camera % 3) as f64 - 1.0),
        5.5 - 5.5 * angle.cos(),
    ) + Vector3::repeat(perturbation);
    WorldToCameraPose::from_rotation_center(rotation, center).unwrap()
}

/// [`mixed_model_fixture`] keeping only the observations `observes(camera, pixel)` accepts.
fn mixed_model_fixture_observing(
    truth: &[Camera; 3],
    initial: &[Camera; 3],
    variables: [IntrinsicVariables; 3],
    observes: impl Fn(usize, &Point2<f64>) -> bool + Copy,
) -> BundleProblem {
    let pose = mixed_fixture_pose;
    let points = (0..270)
        .map(|index| {
            let jitter = index as f64;
            Point3::new(
                -2.4 + 0.6 * (index % 9) as f64 + 0.07 * jitter.sin(),
                -1.75 + 0.7 * ((index / 9) % 6) as f64 + 0.05 * jitter.cos(),
                4.5 + 0.5 * (index / 54) as f64 + 0.1 * (0.7 * jitter).sin(),
            )
        })
        .collect::<Vec<_>>();
    let observations = (0..9)
        .flat_map(|camera| {
            let truth_pose = pose(camera, 0.0);
            let model = truth[camera / 3].clone();
            points
                .iter()
                .enumerate()
                .filter_map(move |(point, position)| {
                    let projected = truth_pose.project_to_camera(position);
                    let pixel =
                        openmvg_core::camera::CameraModel::project(&model, &projected.coords)
                            .unwrap();
                    observes(camera, &pixel)
                        .then(|| BundleObservation::try_new(camera, point, pixel).unwrap())
                })
        })
        .collect();
    let distance = (pose(1, 0.0).center() - pose(0, 0.0).center()).norm();
    BundleProblem::builder(
        (0..9)
            .map(|camera| {
                if camera == 0 {
                    BundlePose::new(pose(0, 0.0), PoseVariables::FIXED)
                } else {
                    BundlePose::new(pose(camera, 0.004), PoseVariables::FREE)
                }
            })
            .collect(),
        initial
            .iter()
            .zip(variables)
            .map(|(camera, variables)| {
                BundleIntrinsic::try_new(
                    CameraIntrinsics::try_new(camera.clone(), 640, 480).unwrap(),
                    variables,
                )
                .unwrap()
            })
            .collect(),
        // Camera `c` is seen through group `c / 3`.
        views(9, |camera| camera / 3),
        points
            .iter()
            .map(|point| BundlePoint::try_new(point + Vector3::new(0.02, -0.015, 0.03)).unwrap())
            .collect(),
        observations,
    )
    .with_gauge(Gauge::FixedBaseline {
        first: 0,
        second: 1,
        distance,
    })
    .build()
    .unwrap()
}

const SELF_CALIBRATE: IntrinsicVariables =
    IntrinsicVariables::FIXED.with_focal(true).with_radial(true);

fn assert_relative(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        (actual - expected).abs() <= tolerance * expected.abs().max(1.0),
        "{actual} != {expected}"
    );
}

#[test]
fn self_calibration_frees_exactly_each_groups_declared_model() {
    let truth = [
        Camera::try_pinhole(600.0, 600.0, 320.0, 240.0).unwrap(),
        brown_conrady(720.0, RadialDistortion::K1(-0.12)),
        brown_conrady(650.0, RadialDistortion::K1K2(0.08, -0.03)),
    ];
    let initial = [
        Camera::try_pinhole(624.0, 624.0, 320.0, 240.0).unwrap(),
        brown_conrady(749.0, RadialDistortion::K1(0.0)),
        brown_conrady(676.0, RadialDistortion::K1K2(0.0, 0.0)),
    ];
    let problem = mixed_model_fixture(&truth, &initial, [SELF_CALIBRATE; 3]);
    let solution = solve_stress_fixture(&problem);
    assert!(solution.report().final_rmse() < 1e-5);

    let Camera::Pinhole(pinhole) = solution.intrinsics()[0].camera() else {
        panic!("a pinhole group must stay pinhole");
    };
    assert_relative(pinhole.focal_x(), 600.0, 1e-6);
    let Camera::BrownConrady(k1) = solution.intrinsics()[1].camera() else {
        panic!("a K1 group must stay Brown-Conrady");
    };
    let RadialDistortion::K1(k1_value) = *k1.radial_distortion() else {
        panic!("a K1 group must stay K1, got {:?}", k1.radial_distortion());
    };
    assert_relative(k1.focal_x(), 720.0, 1e-6);
    assert_relative(k1_value, -0.12, 1e-6);
    let Camera::BrownConrady(k1k2) = solution.intrinsics()[2].camera() else {
        panic!("a K1K2 group must stay Brown-Conrady");
    };
    let RadialDistortion::K1K2(k1_value, k2_value) = *k1k2.radial_distortion() else {
        panic!("a K1K2 group must stay K1K2");
    };
    assert_relative(k1k2.focal_x(), 650.0, 1e-6);
    assert_relative(k1_value, 0.08, 1e-6);
    assert_relative(k2_value, -0.03, 1e-6);
    for camera in solution.intrinsics() {
        assert_eq!(camera.camera().principal_point(), Point2::new(320.0, 240.0));
    }
}

#[test]
fn thin_group_keeps_its_input_intrinsics_while_others_self_calibrate() {
    let truth = [
        Camera::try_pinhole(600.0, 600.0, 320.0, 240.0).unwrap(),
        brown_conrady(720.0, RadialDistortion::K1(-0.12)),
        brown_conrady(650.0, RadialDistortion::K1K2(0.08, -0.03)),
    ];
    let initial = [
        Camera::try_pinhole(624.0, 624.0, 320.0, 240.0).unwrap(),
        brown_conrady(749.0, RadialDistortion::K1(0.0)),
        truth[2].clone(),
    ];
    // The K1K2 group only sees the image center, where k1 and k2 barely move a pixel: the
    // reduced system stays full rank, but its distortion is not constrained.
    let problem =
        mixed_model_fixture_observing(&truth, &initial, [SELF_CALIBRATE; 3], |camera, pixel| {
            camera < 6 || (pixel - Point2::new(320.0, 240.0)).norm() < 100.0
        });
    let solution = solve_stress_fixture(&problem);
    assert_eq!(solution.report().unconstrained_intrinsics(), [2]);
    assert_eq!(
        solution.intrinsics()[2],
        *problem.intrinsics()[2].intrinsics()
    );
    assert!(solution.report().final_rmse() < 1e-5);
    assert_relative(
        solution.intrinsics()[0].camera().focal_lengths().unwrap().0,
        600.0,
        1e-6,
    );
    let Camera::BrownConrady(k1) = solution.intrinsics()[1].camera() else {
        panic!("a K1 group must stay Brown-Conrady");
    };
    assert_relative(k1.focal_x(), 720.0, 1e-6);
    assert_relative(k1.radial_distortion().k1(), -0.12, 1e-6);
}

#[test]
fn fixed_distorted_group_is_honored_while_others_self_calibrate() {
    let truth = [
        Camera::try_pinhole(600.0, 600.0, 320.0, 240.0).unwrap(),
        brown_conrady(720.0, RadialDistortion::K1K2(-0.12, 0.02)),
        brown_conrady(650.0, RadialDistortion::K1(0.08)),
    ];
    let initial = [
        Camera::try_pinhole(624.0, 624.0, 320.0, 240.0).unwrap(),
        truth[1].clone(),
        brown_conrady(676.0, RadialDistortion::K1(0.0)),
    ];
    let problem = mixed_model_fixture(
        &truth,
        &initial,
        [SELF_CALIBRATE, IntrinsicVariables::FIXED, SELF_CALIBRATE],
    );
    let solution = solve_stress_fixture(&problem);
    assert!(solution.report().final_rmse() < 1e-5);
    assert_eq!(
        solution.intrinsics()[1],
        *problem.intrinsics()[1].intrinsics()
    );
    assert_relative(
        solution.intrinsics()[0].camera().focal_lengths().unwrap().0,
        600.0,
        1e-6,
    );
    let Camera::BrownConrady(k1) = solution.intrinsics()[2].camera() else {
        panic!("a K1 group must stay Brown-Conrady");
    };
    assert_eq!(k1.radial_distortion().k2(), 0.0);
    assert_relative(k1.radial_distortion().k1(), 0.08, 1e-6);
}

/// A Brown-Conrady camera with unequal focal lengths, `k3`, tangential distortion and its own
/// principal point: a calibration the radial model cannot represent.
fn complete_brown_conrady() -> Camera {
    Camera::BrownConrady(
        BrownConradyCamera::try_new(
            openmvg_core::camera::PinholeCamera::try_new(720.0, 700.0, 326.0, 236.0).unwrap(),
            RadialDistortion::K1K2K3(-0.12, 0.02, 0.004),
            openmvg_core::camera::TangentialDistortion::P1P2(0.0011, -0.0007),
        )
        .unwrap(),
    )
}

/// [`mixed_model_fixture`] with a free pinhole group, the [`complete_brown_conrady`] group held
/// at its truth, and a free K1 group.
fn mixed_lens_fixture() -> BundleProblem {
    let truth = [
        Camera::try_pinhole(600.0, 600.0, 320.0, 240.0).unwrap(),
        complete_brown_conrady(),
        brown_conrady(650.0, RadialDistortion::K1(0.08)),
    ];
    let initial = [
        Camera::try_pinhole(624.0, 624.0, 320.0, 240.0).unwrap(),
        truth[1].clone(),
        brown_conrady(676.0, RadialDistortion::K1(0.0)),
    ];
    mixed_model_fixture(
        &truth,
        &initial,
        [SELF_CALIBRATE, IntrinsicVariables::FIXED, SELF_CALIBRATE],
    )
}

#[test]
fn a_fixed_complete_brown_conrady_group_is_honored_while_others_self_calibrate() {
    let problem = mixed_lens_fixture();
    let solve = |linear_solver| {
        let config = SolveConfig::default()
            .with_function_tolerance(1e-14)
            .with_gradient_tolerance(1e-14)
            .with_parameter_tolerance(1e-14)
            .with_linear_solver(linear_solver);
        let solution = NativeBundleAdjuster::new().solve(&problem, config).unwrap();
        solution.audit_for_commit(&problem, &config).unwrap();
        solution
    };
    let solution = solve(LinearSolver::Direct);
    assert!(solution.report().final_rmse() < 1e-5);
    // Required certification holds no group, and never looks at the fixed one.
    assert!(solution.report().unconstrained_intrinsics().is_empty());
    assert_eq!(
        solution.intrinsics()[1],
        *problem.intrinsics()[1].intrinsics()
    );
    assert_relative(
        solution.intrinsics()[0].camera().focal_lengths().unwrap().0,
        600.0,
        1e-6,
    );
    let Camera::BrownConrady(k1) = solution.intrinsics()[2].camera() else {
        panic!("a K1 group must stay Brown-Conrady");
    };
    assert_relative(k1.focal_x(), 650.0, 1e-6);
    assert_relative(k1.radial_distortion().k1(), 0.08, 1e-6);

    // The iterative solver reaches the same minimum.
    let iterative = solve(LinearSolver::Iterative);
    assert_eq!(iterative.intrinsics()[1], solution.intrinsics()[1]);
    for (left, right) in iterative.poses().iter().zip(solution.poses()) {
        assert!((left.center() - right.center()).norm() < 1e-8);
        assert!((left.rotation().matrix() - right.rotation().matrix()).norm() < 1e-8);
    }
    for (left, right) in iterative.points().iter().zip(solution.points()) {
        assert!((left - right).norm() < 1e-8);
    }
    for group in [0, 2] {
        let focal = |solution: &Solution| {
            solution.intrinsics()[group]
                .camera()
                .focal_lengths()
                .unwrap()
                .0
        };
        assert_relative(focal(&iterative), focal(&solution), 1e-8);
    }
}

#[test]
fn a_thin_group_is_held_next_to_a_fixed_complete_brown_conrady_group() {
    // The K1K2 group only sees the image center, so certification holds it at its input values,
    // and the re-solve still sees the fixed complete group through its camera.
    let truth = [
        Camera::try_pinhole(600.0, 600.0, 320.0, 240.0).unwrap(),
        complete_brown_conrady(),
        brown_conrady(650.0, RadialDistortion::K1K2(0.08, -0.03)),
    ];
    let initial = [
        Camera::try_pinhole(624.0, 624.0, 320.0, 240.0).unwrap(),
        truth[1].clone(),
        truth[2].clone(),
    ];
    let problem = mixed_model_fixture_observing(
        &truth,
        &initial,
        [SELF_CALIBRATE, IntrinsicVariables::FIXED, SELF_CALIBRATE],
        |camera, pixel| camera < 6 || (pixel - Point2::new(320.0, 240.0)).norm() < 100.0,
    );
    let solution = solve_stress_fixture(&problem);
    assert_eq!(solution.report().unconstrained_intrinsics(), [2]);
    for group in [1, 2] {
        assert_eq!(
            solution.intrinsics()[group],
            *problem.intrinsics()[group].intrinsics()
        );
    }
    assert!(solution.report().final_rmse() < 1e-5);
    assert_relative(
        solution.intrinsics()[0].camera().focal_lengths().unwrap().0,
        600.0,
        1e-6,
    );
}

#[test]
fn only_a_fixed_group_the_radial_model_cannot_represent_keeps_its_camera() {
    // A fixed isotropic K1K2 group is a radial lens like the free ones: no fixed lens table.
    let truth = [
        Camera::try_pinhole(600.0, 600.0, 320.0, 240.0).unwrap(),
        brown_conrady(720.0, RadialDistortion::K1K2(-0.12, 0.02)),
        brown_conrady(650.0, RadialDistortion::K1(0.08)),
    ];
    let representable = mixed_model_fixture(
        &truth,
        &truth,
        [SELF_CALIBRATE, IntrinsicVariables::FIXED, SELF_CALIBRATE],
    );
    let lowered = Lowered::try_self_calibrating(&representable).unwrap();
    assert!(lowered.fixed_lenses.is_empty());

    // A complete Brown-Conrady group keeps its camera and raw pixels, with a placeholder radial
    // entry; the radial groups keep centered pixels.
    let problem = mixed_lens_fixture();
    let lowered = Lowered::try_self_calibrating(&problem).unwrap();
    assert_eq!(
        lowered.fixed_lenses,
        [None, Some(complete_brown_conrady()), None]
    );
    assert_eq!(
        lowered.intrinsics[1],
        crate::kernel::multi_view::self_calibration::RadialCamera::new(1.0, 0.0, 0.0)
    );
    for (observation, &source) in lowered
        .observations
        .iter()
        .zip(&lowered.observation_source_order)
    {
        let row = &problem.observations()[source];
        let principal = match problem.view_of(row).intrinsic() {
            1 => Point2::origin(),
            group => problem.intrinsics()[group]
                .intrinsics()
                .camera()
                .principal_point(),
        };
        assert_eq!(
            observation.point,
            [row.pixel().x - principal.x, row.pixel().y - principal.y]
        );
    }
}

#[test]
fn mixed_lenses_keep_the_refusals_of_self_calibration() {
    let refusal = |problem: &BundleProblem| match NativeBundleAdjuster::new()
        .solve(problem, SolveConfig::default())
    {
        Err(SolveError::Unsupported(message)) => message,
        other => panic!("expected a refusal, got {other:?}"),
    };
    // A refined group needs one focal length, even next to a fixed complete calibration.
    let truth = [
        Camera::try_pinhole(600.0, 610.0, 320.0, 240.0).unwrap(),
        complete_brown_conrady(),
        brown_conrady(650.0, RadialDistortion::K1(0.08)),
    ];
    let free_anisotropic = mixed_model_fixture(
        &truth,
        &truth,
        [SELF_CALIBRATE, IntrinsicVariables::FIXED, SELF_CALIBRATE],
    );
    assert!(refusal(&free_anisotropic).contains("isotropic focal length"));
    // A fisheye group can be fixed next to refined groups, but not refined itself.
    let truth = [
        Camera::try_pinhole(600.0, 600.0, 320.0, 240.0).unwrap(),
        fisheye_lens(),
        brown_conrady(650.0, RadialDistortion::K1(0.08)),
    ];
    let free_fisheye = mixed_model_fixture(
        &truth,
        &truth,
        [SELF_CALIBRATE, SELF_CALIBRATE, SELF_CALIBRATE],
    );
    assert!(refusal(&free_fisheye).contains("refines perspective cameras only"));
}

/// Views that share a pose see through their own groups: each of the nine poses of
/// [`mixed_model_fixture`]'s arc is seen through a refined pinhole group, a refined `k1` group
/// and, on every third pose, the fixed complete calibration as well. The solve refines both
/// groups on the shared poses to the truth, with the exact and the iterative camera solvers.
#[test]
fn self_calibration_refines_the_groups_of_views_that_share_a_pose() {
    let truth = [
        Camera::try_pinhole(600.0, 600.0, 320.0, 240.0).unwrap(),
        brown_conrady(760.0, RadialDistortion::K1(-0.08)),
        complete_brown_conrady(),
    ];
    let initial = [
        Camera::try_pinhole(624.0, 624.0, 320.0, 240.0).unwrap(),
        brown_conrady(790.0, RadialDistortion::K1(0.0)),
        complete_brown_conrady(),
    ];
    let points = (0..120)
        .map(|index| {
            let jitter = index as f64;
            Point3::new(
                -2.4 + 0.6 * (index % 9) as f64 + 0.07 * jitter.sin(),
                -1.5 + 0.75 * ((index / 9) % 5) as f64 + 0.05 * jitter.cos(),
                4.5 + 0.5 * (index / 45) as f64 + 0.1 * (0.7 * jitter).sin(),
            )
        })
        .collect::<Vec<_>>();
    // Pose `p` has view `2p` through group 0 and view `2p + 1` through group 1; poses 0, 3 and 6
    // also have a view through the fixed group 2.
    let mut views = (0..9)
        .flat_map(|pose| [BundleView::new(pose, 0), BundleView::new(pose, 1)])
        .collect::<Vec<_>>();
    views.extend((0..9).step_by(3).map(|pose| BundleView::new(pose, 2)));
    let observations = views
        .iter()
        .enumerate()
        .flat_map(|(view_index, view)| {
            let truth_pose = mixed_fixture_pose(view.pose(), 0.0);
            let lens = &truth[view.intrinsic()];
            points.iter().enumerate().map(move |(point, position)| {
                let projected = truth_pose.project_to_camera(position);
                let pixel =
                    openmvg_core::camera::CameraModel::project(lens, &projected.coords).unwrap();
                BundleObservation::try_new(view_index, point, pixel).unwrap()
            })
        })
        .collect::<Vec<_>>();
    let distance =
        (mixed_fixture_pose(1, 0.0).center() - mixed_fixture_pose(0, 0.0).center()).norm();
    let problem = BundleProblem::builder(
        (0..9)
            .map(|pose| {
                if pose == 0 {
                    BundlePose::new(mixed_fixture_pose(0, 0.0), PoseVariables::FIXED)
                } else {
                    BundlePose::new(mixed_fixture_pose(pose, 0.004), PoseVariables::FREE)
                }
            })
            .collect(),
        initial
            .iter()
            .zip([SELF_CALIBRATE, SELF_CALIBRATE, IntrinsicVariables::FIXED])
            .map(|(camera, variables)| {
                BundleIntrinsic::try_new(
                    CameraIntrinsics::try_new(camera.clone(), 640, 480).unwrap(),
                    variables,
                )
                .unwrap()
            })
            .collect(),
        views,
        points
            .iter()
            .map(|point| BundlePoint::try_new(point + Vector3::new(0.02, -0.015, 0.03)).unwrap())
            .collect(),
        observations,
    )
    .with_gauge(Gauge::FixedBaseline {
        first: 0,
        second: 1,
        distance,
    })
    .build()
    .unwrap();
    // The views of a pose see through different groups, so the kernel cameras are the views.
    let lowered = Lowered::try_self_calibrating(&problem).unwrap();
    assert_eq!(lowered.view_poses.len(), problem.views().len());
    let solve = |linear_solver| {
        let config = SolveConfig::default()
            .with_function_tolerance(1e-14)
            .with_gradient_tolerance(1e-14)
            .with_parameter_tolerance(1e-14)
            .with_linear_solver(linear_solver);
        let solution = NativeBundleAdjuster::new().solve(&problem, config).unwrap();
        solution.audit_for_commit(&problem, &config).unwrap();
        assert_eq!(
            solution.report().diagnostics().observability(),
            Observability::FullRank
        );
        assert!(solution.report().unconstrained_intrinsics().is_empty());
        assert!(solution.report().final_rmse() < 1e-6);
        solution
    };
    let direct = solve(LinearSolver::Direct);
    let iterative = solve(LinearSolver::Iterative);
    for solution in [&direct, &iterative] {
        assert_relative(
            solution.intrinsics()[0].camera().focal_lengths().unwrap().0,
            600.0,
            1e-7,
        );
        assert_relative(
            solution.intrinsics()[1].camera().focal_lengths().unwrap().0,
            760.0,
            1e-7,
        );
        assert_eq!(
            solution.intrinsics()[2],
            *problem.intrinsics()[2].intrinsics()
        );
    }
    let k1 = |solution: &Solution| match solution.intrinsics()[1].camera() {
        Camera::BrownConrady(camera) => camera.radial_distortion().k1(),
        other => panic!("unexpected camera {other:?}"),
    };
    assert_relative(k1(&direct), -0.08, 1e-6);
    assert_relative(k1(&iterative), k1(&direct), 1e-8);
}

/// A fixed fisheye lens with unequal focal lengths and four distortion coefficients, whose
/// polynomial increases to beyond 170 degrees off axis.
fn fisheye_lens() -> Camera {
    Camera::Fisheye(
        openmvg_core::camera::FisheyeCamera::try_new(
            openmvg_core::camera::PinholeCamera::try_new(300.0, 302.0, 512.0, 500.0).unwrap(),
            openmvg_core::camera::FisheyeDistortion::K1K2K3K4(0.02, -0.003, 0.0004, -0.00002),
        )
        .unwrap(),
    )
}

#[test]
fn a_fixed_fisheye_group_is_honored_while_others_self_calibrate() {
    let truth = [
        Camera::try_pinhole(600.0, 600.0, 320.0, 240.0).unwrap(),
        fisheye_lens(),
        brown_conrady(650.0, RadialDistortion::K1(0.08)),
    ];
    let initial = [
        Camera::try_pinhole(624.0, 624.0, 320.0, 240.0).unwrap(),
        truth[1].clone(),
        brown_conrady(676.0, RadialDistortion::K1(0.0)),
    ];
    let problem = mixed_model_fixture(
        &truth,
        &initial,
        [SELF_CALIBRATE, IntrinsicVariables::FIXED, SELF_CALIBRATE],
    );
    // The fisheye group keeps its camera and raw pixels, with a placeholder radial entry.
    let lowered = Lowered::try_self_calibrating(&problem).unwrap();
    assert_eq!(lowered.fixed_lenses, [None, Some(fisheye_lens()), None]);
    for (observation, &source) in lowered
        .observations
        .iter()
        .zip(&lowered.observation_source_order)
    {
        let row = &problem.observations()[source];
        if problem.view_of(row).intrinsic() == 1 {
            assert_eq!(observation.point, [row.pixel().x, row.pixel().y]);
        }
    }
    let solve = |linear_solver| {
        let config = SolveConfig::default()
            .with_function_tolerance(1e-14)
            .with_gradient_tolerance(1e-14)
            .with_parameter_tolerance(1e-14)
            .with_linear_solver(linear_solver);
        let solution = NativeBundleAdjuster::new().solve(&problem, config).unwrap();
        solution.audit_for_commit(&problem, &config).unwrap();
        solution
    };
    let solution = solve(LinearSolver::Direct);
    assert!(solution.report().final_rmse() < 1e-5);
    assert!(solution.report().unconstrained_intrinsics().is_empty());
    assert_eq!(
        solution.intrinsics()[1],
        *problem.intrinsics()[1].intrinsics()
    );
    assert_relative(
        solution.intrinsics()[0].camera().focal_lengths().unwrap().0,
        600.0,
        1e-6,
    );
    let Camera::BrownConrady(k1) = solution.intrinsics()[2].camera() else {
        panic!("a K1 group must stay Brown-Conrady");
    };
    assert_relative(k1.focal_x(), 650.0, 1e-6);
    assert_relative(k1.radial_distortion().k1(), 0.08, 1e-6);

    // The iterative solver reaches the same minimum.
    let iterative = solve(LinearSolver::Iterative);
    assert_eq!(iterative.intrinsics()[1], solution.intrinsics()[1]);
    for (left, right) in iterative.poses().iter().zip(solution.poses()) {
        assert!((left.center() - right.center()).norm() < 1e-8);
        assert!((left.rotation().matrix() - right.rotation().matrix()).norm() < 1e-8);
    }
    for (left, right) in iterative.points().iter().zip(solution.points()) {
        assert!((left - right).norm() < 1e-8);
    }
}

/// Six cameras inside a cloud of points on every side of them, all seen through the fixed
/// `camera` of a `width` × `height` image, which observes the points `visible` admits by their
/// camera-frame position. The observations are noise-free, with `alias(observation, pixel)`
/// applied to each; the solve starts from perturbed poses and points.
fn wide_angle_fixture(
    camera: &Camera,
    (width, height): (u32, u32),
    visible: impl Fn(&Vector3<f64>) -> bool,
    alias: impl Fn(usize, Point2<f64>) -> Point2<f64>,
) -> BundleProblem {
    let centers = [
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(0.6, 0.0, 0.0),
        Point3::new(0.0, 0.5, 0.2),
        Point3::new(-0.4, 0.3, -0.5),
        Point3::new(0.3, -0.5, 0.4),
        Point3::new(-0.5, -0.2, 0.3),
    ];
    let pose = |camera: usize, perturbation: f64| {
        let index = camera as f64;
        let rotation = Rotation3::from_euler_angles(
            0.2 * index + perturbation,
            1.1 * index - perturbation,
            -0.3 * index + perturbation,
        );
        WorldToCameraPose::from_rotation_center(
            rotation,
            centers[camera] + Vector3::repeat(perturbation),
        )
        .unwrap()
    };
    // A Fibonacci sphere: the points cover every direction around the cameras.
    let golden = std::f64::consts::PI * (3.0 - 5.0_f64.sqrt());
    let points: Vec<Point3<f64>> = (0..240)
        .map(|index| {
            let height = 1.0 - 2.0 * (index as f64 + 0.5) / 240.0;
            let radius = (1.0 - height * height).sqrt();
            let azimuth = golden * index as f64;
            let distance = 4.0 + 1.5 * (0.37 * index as f64).sin().abs();
            Point3::new(
                distance * radius * azimuth.cos(),
                distance * height,
                distance * radius * azimuth.sin(),
            )
        })
        .collect();
    let mut observations = Vec::new();
    for (point, position) in points.iter().enumerate() {
        for view in 0..centers.len() {
            let seen = pose(view, 0.0).project_to_camera(position).coords;
            if visible(&seen) {
                let pixel = CameraModel::project(camera, &seen).unwrap();
                let pixel = alias(observations.len(), pixel);
                observations.push(BundleObservation::try_new(view, point, pixel).unwrap());
            }
        }
    }
    let distance = (centers[1] - centers[0]).norm();
    BundleProblem::builder(
        (0..centers.len())
            .map(|view| match view {
                0 => BundlePose::new(pose(0, 0.0), PoseVariables::FIXED),
                _ => BundlePose::new(pose(view, 0.004), PoseVariables::FREE),
            })
            .collect(),
        vec![
            BundleIntrinsic::try_new(
                CameraIntrinsics::try_new(camera.clone(), width, height)
                    .unwrap()
                    .with_fixed(true),
                IntrinsicVariables::FIXED,
            )
            .unwrap(),
        ],
        views(centers.len(), |_| 0),
        points
            .iter()
            .map(|point| BundlePoint::try_new(point + Vector3::new(0.02, -0.015, 0.03)).unwrap())
            .collect(),
        observations,
    )
    .with_gauge(Gauge::FixedBaseline {
        first: 0,
        second: 1,
        distance,
    })
    .build()
    .unwrap()
}

/// The camera-frame position of every observation of `problem` at its input state.
fn camera_frame_observations(problem: &BundleProblem) -> Vec<Vector3<f64>> {
    problem
        .observations()
        .iter()
        .map(|row| {
            problem.poses()[problem.view_of(row).pose()]
                .pose()
                .project_to_camera(problem.points()[row.point()].position())
                .coords
        })
        .collect()
}

/// Solve `problem` to a noise-free minimum with `linear_solver` and check that it is certified.
fn solve_wide_angle(problem: &BundleProblem, linear_solver: LinearSolver) -> Solution {
    let config = SolveConfig::default()
        .with_function_tolerance(1e-14)
        .with_gradient_tolerance(1e-14)
        .with_parameter_tolerance(1e-14)
        .with_linear_solver(linear_solver);
    let solution = NativeBundleAdjuster::new().solve(problem, config).unwrap();
    solution.audit_for_commit(problem, &config).unwrap();
    assert_eq!(
        solution.report().diagnostics().observability(),
        Observability::FullRank
    );
    assert!(solution.quarantined_points().is_empty());
    assert!(
        solution.report().final_rmse() < 1e-5,
        "{}",
        solution.report().final_rmse()
    );
    solution
}

#[test]
fn a_fixed_fisheye_camera_adjusts_points_beyond_ninety_degrees_in_pixels() {
    // The cameras see every point up to 100 degrees off their axis, behind their image plane too.
    let camera = fisheye_lens();
    let max_angle = 100.0_f64.to_radians();
    let problem = wide_angle_fixture(
        &camera,
        (1024, 1024),
        |seen| seen.x.hypot(seen.y).atan2(seen.z) <= max_angle,
        |_, pixel| pixel,
    );
    let seen = camera_frame_observations(&problem);
    let behind = seen.iter().filter(|point| point.z < 0.0).count();
    assert!(behind > seen.len() / 20, "{behind} of {}", seen.len());
    let direct = solve_wide_angle(&problem, LinearSolver::Direct);
    assert_eq!(
        direct.intrinsics()[0],
        *problem.intrinsics()[0].intrinsics()
    );
    let iterative = solve_wide_angle(&problem, LinearSolver::Iterative);
    for (left, right) in iterative.points().iter().zip(direct.points()) {
        assert!((left - right).norm() < 1e-8);
    }

    // Translation only: the fixed-rotation preflight does not model a fisheye camera, so it lets
    // the solve proceed on its own rank assessment.
    let rotations_fixed = BundleProblem::builder(
        problem
            .poses()
            .iter()
            .enumerate()
            .map(|(view, pose)| {
                let variables = match view {
                    0 => PoseVariables::FIXED,
                    _ => PoseVariables::FIXED.with_translation(true),
                };
                // The rotation the full solve reached, the truth up to rounding.
                let rotation = *direct.poses()[view].rotation();
                BundlePose::new(
                    WorldToCameraPose::from_rotation_center(rotation, *pose.pose().center())
                        .unwrap(),
                    variables,
                )
            })
            .collect(),
        problem.intrinsics().to_vec(),
        problem.views().to_vec(),
        problem.points().to_vec(),
        problem.observations().to_vec(),
    )
    .with_gauge(problem.gauge())
    .build()
    .unwrap();
    let preflight = NativeBundleAdjuster::new()
        .preflight(&rotations_fixed, &SolveConfig::default())
        .unwrap();
    assert_eq!(preflight.status, NativePreflightStatus::Proceed);
    assert_eq!(preflight.pose_dimension, None);
    solve_wide_angle(&rotations_fixed, LinearSolver::Auto);
}

#[test]
fn a_fixed_spherical_camera_adjusts_points_all_around_in_pixels() {
    // Every point is seen, on every side of every camera; every seventh measurement is given one
    // turn to the right, the same pixel, which the residual brings back across the seam.
    let camera = Camera::Spherical(openmvg_core::camera::SphericalCamera::try_new(2048).unwrap());
    let problem = wide_angle_fixture(
        &camera,
        (2048, 1024),
        |_| true,
        |observation, pixel| {
            if observation % 7 == 3 {
                Point2::new(pixel.x + 2048.0, pixel.y)
            } else {
                pixel
            }
        },
    );
    let seen = camera_frame_observations(&problem);
    for (x_sign, z_sign) in [(1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)] {
        assert!(
            seen.iter()
                .any(|point| point.x * x_sign > 0.0 && point.z * z_sign > 0.0),
            "every longitude quadrant is observed"
        );
    }
    assert!(seen.iter().any(|point| point.y > 0.9 * point.norm()));
    assert!(seen.iter().any(|point| point.y < -0.9 * point.norm()));
    let direct = solve_wide_angle(&problem, LinearSolver::Direct);
    let iterative = solve_wide_angle(&problem, LinearSolver::Iterative);
    for (left, right) in iterative.points().iter().zip(direct.points()) {
        assert!((left - right).norm() < 1e-8);
    }
    // The initial objective measures the aliased pixels across the seam too: about one start
    // perturbation, far from a turn of the image.
    assert!(direct.report().initial_rmse() < 100.0);
}

/// The first two views of [`mixed_model_fixture`] with one radially distorted camera: an
/// incremental initial pair whose solve starts from `initial` intrinsics.
fn distorted_seed_pair(initial: Camera, variables: IntrinsicVariables) -> BundleProblem {
    let truth = brown_conrady(720.0, RadialDistortion::K1(-0.12));
    let nine_views = mixed_model_fixture(
        &[truth.clone(), truth.clone(), truth],
        &[initial.clone(), initial.clone(), initial],
        [variables; 3],
    );
    BundleProblem::builder(
        nine_views.poses()[..2].to_vec(),
        nine_views.intrinsics()[..1].to_vec(),
        // Views 0 and 1 are taken from poses 0 and 1 through intrinsic 0.
        nine_views.views()[..2].to_vec(),
        nine_views.points().to_vec(),
        nine_views
            .observations()
            .iter()
            .filter(|observation| nine_views.view_of(observation).pose() < 2)
            .cloned()
            .collect(),
    )
    .with_gauge(nine_views.gauge())
    .build()
    .unwrap()
}

#[test]
fn distorted_two_view_seed_is_solved_with_its_declared_distortion() {
    let problem = distorted_seed_pair(
        brown_conrady(720.0, RadialDistortion::K1(-0.12)),
        IntrinsicVariables::FIXED,
    );
    let solution = solve_stress_fixture(&problem);
    assert!(solution.report().final_rmse() < 1e-5);
    assert_eq!(
        solution.intrinsics()[0],
        *problem.intrinsics()[0].intrinsics()
    );
}

#[test]
fn distorted_two_view_seed_self_calibration_holds_the_unconstrained_group() {
    // An initial pair does not certify its group's focal and distortion: starting 5% off the
    // true focal, the group is held at its input intrinsics and only the poses and points are
    // re-solved, so the residual stays small but nonzero.
    let problem = distorted_seed_pair(
        brown_conrady(756.0, RadialDistortion::K1(-0.12)),
        SELF_CALIBRATE,
    );
    let solution = solve_stress_fixture(&problem);
    assert_eq!(solution.report().unconstrained_intrinsics(), [0]);
    assert_eq!(
        solution.intrinsics()[0],
        *problem.intrinsics()[0].intrinsics()
    );
    assert!(solution.report().final_rmse() < solution.report().initial_rmse());
}

/// `problem` with the certification of each intrinsic block replaced by `certifications`.
fn with_certifications(
    problem: &BundleProblem,
    certifications: &[crate::IntrinsicCertification],
) -> BundleProblem {
    BundleProblem::builder(
        problem.poses().to_vec(),
        problem
            .intrinsics()
            .iter()
            .zip(certifications)
            .map(|(block, &certification)| block.clone().with_certification(certification))
            .collect(),
        problem.views().to_vec(),
        problem.points().to_vec(),
        problem.observations().to_vec(),
    )
    .with_residual_space(problem.residual_space())
    .with_robust_loss(problem.robust_loss())
    .with_gauge(problem.gauge())
    .build()
    .unwrap()
}

#[test]
fn a_waived_two_view_seed_group_moves_without_certification() {
    // The same pair as the held-group test above, starting 5% off the true focal: with its
    // certification waived the group follows the observations toward the truth instead of keeping
    // its input values, and the residual falls further than the held solve reaches.
    let held_problem = distorted_seed_pair(
        brown_conrady(756.0, RadialDistortion::K1(-0.12)),
        SELF_CALIBRATE,
    );
    let held = solve_stress_fixture(&held_problem);
    let waived_problem =
        with_certifications(&held_problem, &[crate::IntrinsicCertification::Waived]);

    let waived = solve_stress_fixture(&waived_problem);

    assert!(waived.report().unconstrained_intrinsics().is_empty());
    assert_ne!(
        waived.intrinsics()[0],
        *waived_problem.intrinsics()[0].intrinsics()
    );
    let Camera::BrownConrady(refined) = waived.intrinsics()[0].camera() else {
        panic!("the group must stay Brown-Conrady");
    };
    assert!(
        (refined.focal_x() - 720.0).abs() < (756.0_f64 - 720.0).abs(),
        "focal {} did not move toward 720",
        refined.focal_x()
    );
    assert!(waived.report().final_rmse() < held.report().final_rmse());
}

#[test]
fn a_waived_group_stays_waived_when_degenerate_points_are_set_aside() {
    // A point seen by one camera only is set aside before the solve, which rebuilds the problem
    // without it; the rebuilt intrinsic block must keep its waived certification and move. The
    // gauge is free because the fixture's fixed baseline cannot change while points are held out,
    // and the extra observation's pixel is arbitrary: the point is set aside before any residual.
    let seed = distorted_seed_pair(
        brown_conrady(756.0, RadialDistortion::K1(-0.12)),
        SELF_CALIBRATE,
    );
    let mut points = seed.points().to_vec();
    points.push(BundlePoint::try_new(Point3::new(0.1, 0.2, 5.0)).unwrap());
    let mut observations = seed.observations().to_vec();
    observations
        .push(BundleObservation::try_new(0, points.len() - 1, Point2::new(330.0, 250.0)).unwrap());
    let problem = BundleProblem::builder(
        seed.poses().to_vec(),
        seed.intrinsics().to_vec(),
        seed.views().to_vec(),
        points,
        observations,
    )
    .with_gauge(crate::Gauge::Free)
    .build()
    .unwrap();
    let problem = with_certifications(&problem, &[crate::IntrinsicCertification::Waived]);

    let solution = solve_stress_fixture(&problem);

    assert_eq!(solution.quarantined_points(), [problem.points().len() - 1]);
    assert!(solution.report().unconstrained_intrinsics().is_empty());
    assert_ne!(
        solution.intrinsics()[0],
        *problem.intrinsics()[0].intrinsics()
    );
}

#[test]
fn removing_points_keeps_every_other_setting_of_the_problem() {
    let seed = distorted_seed_pair(
        brown_conrady(756.0, RadialDistortion::K1(-0.12)),
        SELF_CALIBRATE,
    );
    let mut points = seed.points().to_vec();
    points[0] = points[0].with_fixed(true);
    let problem = BundleProblem::builder(
        seed.poses().to_vec(),
        seed.intrinsics().to_vec(),
        seed.views().to_vec(),
        points,
        seed.observations().to_vec(),
    )
    .with_robust_loss(crate::RobustLoss::Cauchy(crate::ResidualScale::Pixels(
        openmvg_core::PixelThreshold::try_new(2.0).unwrap(),
    )))
    .with_gauge(crate::Gauge::Free)
    .build()
    .unwrap();
    let problem = with_certifications(&problem, &[crate::IntrinsicCertification::Waived]);
    let last = problem.points().len() - 1;

    let (restricted, kept) = problem.without_points(None, &[last].into()).unwrap();

    assert_eq!(restricted.poses(), problem.poses());
    assert_eq!(restricted.intrinsics(), problem.intrinsics());
    assert_eq!(restricted.points(), &problem.points()[..last]);
    assert_eq!(kept, (0..last).collect::<Vec<_>>());
    assert_eq!(restricted.residual_space(), problem.residual_space());
    assert_eq!(restricted.robust_loss(), problem.robust_loss());
    assert_eq!(restricted.gauge(), problem.gauge());
}

/// The true cameras of [`mixed_model_fixture`]'s groups, a pinhole, a K1 and a K1K2 lens, and
/// starts 4% off in focal length, the K1 lens without distortion.
fn mixed_cameras() -> ([Camera; 3], [Camera; 3]) {
    let truth = [
        Camera::try_pinhole(600.0, 600.0, 320.0, 240.0).unwrap(),
        brown_conrady(720.0, RadialDistortion::K1(-0.12)),
        brown_conrady(650.0, RadialDistortion::K1K2(0.08, -0.03)),
    ];
    let initial = [
        Camera::try_pinhole(624.0, 624.0, 320.0, 240.0).unwrap(),
        brown_conrady(749.0, RadialDistortion::K1(0.0)),
        brown_conrady(676.0, RadialDistortion::K1K2(0.08, -0.03)),
    ];
    (truth, initial)
}

/// `problem` under `gauge` with one more pose, free where `mask` says, that no observation sees.
fn with_an_unobserved_pose(
    problem: &BundleProblem,
    mask: PoseVariables,
    gauge: Gauge,
) -> BundleProblem {
    let unobserved = WorldToCameraPose::from_rotation_center(
        Rotation3::from_euler_angles(0.1, -0.2, 0.05),
        Point3::new(0.7, -0.3, -1.1),
    )
    .unwrap();
    let mut poses = problem.poses().to_vec();
    poses.push(BundlePose::new(unobserved, mask));
    BundleProblem::builder(
        poses,
        problem.intrinsics().to_vec(),
        problem.views().to_vec(),
        problem.points().to_vec(),
        problem.observations().to_vec(),
    )
    .with_residual_space(problem.residual_space())
    .with_robust_loss(problem.robust_loss())
    .with_gauge(gauge)
    .build()
    .unwrap()
}

#[test]
fn an_unobserved_camera_keeps_its_input_through_self_calibration() {
    // A camera no observation sees is held at its input with every solver, whatever its mask
    // frees, and reported as a solve with fixed intrinsics reports it: the direct solver, which
    // `Auto` picks here, cannot factor a free block without information.
    let (truth, initial) = mixed_cameras();
    let base = mixed_model_fixture(&truth, &initial, [SELF_CALIBRATE; 3]);
    for solver in [
        LinearSolver::Auto,
        LinearSolver::Direct,
        LinearSolver::Iterative,
    ] {
        let config = SolveConfig::default().with_linear_solver(solver);
        for mask in [
            PoseVariables::FREE,
            PoseVariables::FIXED.with_rotation(true),
            PoseVariables::FIXED.with_translation(true),
        ] {
            // A fixed baseline would move a partly held pose when it rescales the scene.
            let problem = with_an_unobserved_pose(&base, mask, Gauge::Free);

            let solution = NativeBundleAdjuster::new()
                .solve(&problem, config)
                .unwrap_or_else(|error| panic!("{solver:?} {mask:?}: {error:?}"));

            assert_eq!(solution.poses()[9], *problem.poses()[9].pose());
            assert!(matches!(
                solution.report().diagnostics().observability(),
                Observability::RankDeficient
            ));
            assert_eq!(solution.report().rank_deficient_poses(), [9]);
        }
    }
}

#[test]
fn only_required_groups_are_held_when_certification_is_unavailable() {
    // When the final information cannot be factored nothing certifies the intrinsics: the
    // required groups keep their input values, while the waived one still moves.
    use crate::IntrinsicCertification::{Required, Waived};
    let (truth, initial) = mixed_cameras();
    let problem = with_certifications(
        &mixed_model_fixture(&truth, &initial, [SELF_CALIBRATE; 3]),
        &[Required, Waived, Required],
    );

    super::self_calibration::CERTIFICATE_UNAVAILABLE_FOR_TEST.set(true);
    let solution = solve_stress_fixture(&problem);
    super::self_calibration::CERTIFICATE_UNAVAILABLE_FOR_TEST.set(false);

    assert_eq!(solution.report().unconstrained_intrinsics(), [0, 2]);
    for group in [0, 2] {
        assert_eq!(
            solution.intrinsics()[group],
            *problem.intrinsics()[group].intrinsics()
        );
    }
    assert_ne!(
        solution.intrinsics()[1],
        *problem.intrinsics()[1].intrinsics()
    );
}

#[test]
fn the_report_counts_the_work_of_every_pass_that_holds_groups() {
    // Without a certificate the first pass holds both required groups, and a second pass solves
    // again from the input with them fixed: the report adds up the work of both passes. Outliers
    // under a Cauchy loss make both passes reject steps, so the rejections add up too.
    use crate::IntrinsicCertification::{Required, Waived};
    let (truth, initial) = mixed_cameras();
    let smooth = with_certifications(
        &mixed_model_fixture(&truth, &initial, [SELF_CALIBRATE; 3]),
        &[Required, Waived, Required],
    );
    let observations = smooth
        .observations()
        .iter()
        .enumerate()
        .map(|(index, observation)| {
            let outlier = if index % 7 == 0 {
                Vector2::new(150.0, -125.0)
            } else {
                Vector2::zeros()
            };
            BundleObservation::try_new(
                observation.view(),
                observation.point(),
                observation.pixel() + outlier,
            )
            .unwrap()
        })
        .collect();
    let problem = BundleProblem::builder(
        smooth.poses().to_vec(),
        smooth.intrinsics().to_vec(),
        smooth.views().to_vec(),
        smooth.points().to_vec(),
        observations,
    )
    .with_gauge(smooth.gauge())
    .with_robust_loss(crate::RobustLoss::Cauchy(crate::ResidualScale::Pixels(
        openmvg_core::PixelThreshold::FOUR_PIXELS,
    )))
    .build()
    .unwrap();
    let first = super::self_calibration::pass_report(&problem, &[]);
    let second = super::self_calibration::pass_report(&problem, &[0, 2]);
    assert!(first.rejected_step_count > 0 && second.rejected_step_count > 0);

    let config = SolveConfig::default();
    super::self_calibration::CERTIFICATE_UNAVAILABLE_FOR_TEST.set(true);
    let solved = solve_with_quarantine(&problem, config, &solve_round);
    let first_round = solve_round(&problem, config, &[], None);
    super::self_calibration::CERTIFICATE_UNAVAILABLE_FOR_TEST.set(false);
    let solution = solved.unwrap();
    let Ok(Round::HoldGroups(held, work)) = first_round else {
        panic!("the first round holds the required groups");
    };
    let Ok(Round::Certified(_, _, rejected_candidate)) =
        solve_round(&problem, config, &held, Some(&work))
    else {
        panic!("the second round certifies the waived group");
    };

    let report = solution.report();
    let diagnostics = report.diagnostics();
    assert_eq!(report.unconstrained_intrinsics(), [0, 2]);
    assert_eq!(
        report.iteration_count(),
        first.iteration_count + second.iteration_count
    );
    assert_eq!(
        diagnostics.accepted_step_count(),
        first.accepted_step_count + second.accepted_step_count
    );
    assert_eq!(
        diagnostics.rejected_step_count(),
        first.rejected_step_count + second.rejected_step_count
    );
    assert_eq!(
        diagnostics.step_rejections(),
        first.step_rejections.plus(second.step_rejections)
    );
    // The returned state, its objectives and whether it rejected a candidate, which decides the
    // budget of a round after it, are the second pass's.
    assert_eq!(report.initial_objective(), second.initial_cost);
    assert_eq!(report.final_objective(), second.final_cost);
    assert_eq!(rejected_candidate, second.step_rejections.candidate > 0);
}

#[test]
fn a_round_after_a_hold_certifies_the_state_it_reaches() {
    // A round that holds a group solves again from the input and reaches a new state: a required
    // group that this state leaves uncertain is held too, whatever the round before certified.
    use crate::IntrinsicCertification::{Required, Waived};
    let (truth, initial) = mixed_cameras();
    let problem = with_certifications(
        &mixed_model_fixture(&truth, &initial, [SELF_CALIBRATE; 3]),
        &[Required, Waived, Required],
    );
    let calls = std::cell::Cell::new(0);
    let solve_stub = |candidate: &BundleProblem,
                      config: SolveConfig,
                      held: &[usize],
                      earlier: Option<&SparseBundleAdjustmentReport>| {
        calls.set(calls.get() + 1);
        match calls.get() {
            // The first round holds group 0 alone, and the round after it cannot certify group 2.
            1 => Ok(Round::HoldGroups(
                vec![0],
                super::self_calibration::pass_report(candidate, &[]),
            )),
            2 => {
                super::self_calibration::CERTIFICATE_UNAVAILABLE_FOR_TEST.set(true);
                let round = solve_round(candidate, config, held, earlier);
                super::self_calibration::CERTIFICATE_UNAVAILABLE_FOR_TEST.set(false);
                round
            }
            _ => solve_round(candidate, config, held, earlier),
        }
    };

    let solution = solve_with_quarantine(&problem, SolveConfig::default(), &solve_stub).unwrap();

    assert_eq!(calls.get(), 3);
    assert_eq!(solution.report().unconstrained_intrinsics(), [0, 2]);
    for group in [0, 2] {
        assert_eq!(
            solution.intrinsics()[group],
            *problem.intrinsics()[group].intrinsics()
        );
    }
    assert_ne!(
        solution.intrinsics()[1],
        *problem.intrinsics()[1].intrinsics()
    );
}

#[test]
fn a_weak_point_does_not_enter_the_certificate() {
    // A point about 15 000 baselines away is weak by the public rule: the first round certifies
    // the groups without it, so every group certifies as it does in the scene without that point.
    // The solve passes its own certificate, so the repair keeps the point.
    let (truth, initial) = mixed_cameras();
    let base = mixed_model_fixture(&truth, &initial, [SELF_CALIBRATE; 3]);
    let center = Point3::new(0.0, 0.0, 5.5);
    let far = center + 1.0e4 * (center - base.poses()[0].pose().center()).normalize();
    let problem = with_a_far_point(&base, far, Gauge::Free);
    let config = SolveConfig::default();
    let Ok(Round::Certified(first, ..)) = solve_round(&problem, config, &[], None) else {
        panic!("the first round certifies every group");
    };
    assert_eq!(
        first.weak_points(&problem).unwrap(),
        [problem.points().len() - 1]
    );

    let solution = NativeBundleAdjuster::new().solve(&problem, config).unwrap();

    assert!(solution.quarantined_points().is_empty());
    assert!(solution.report().unconstrained_intrinsics().is_empty());
    assert_eq!(solution.audit_for_commit(&problem, &config), Ok(()));
}

#[test]
fn a_required_group_held_in_a_re_solve_comes_back_at_its_input() {
    // The first solve certifies and refines every group but reports a weak point it cannot
    // eliminate, so the quarantine solves again without the far point, which
    // `Solution::weak_points` finds weak, starting from the first solution.
    // That re-solve cannot certify the groups, so every required group must keep its input values
    // (`IntrinsicCertification::Required`), not those the first solve refined. A natural trigger
    // needs a group whose uncertainty sits at the certification bound, so the failed certificate
    // is injected.
    let (truth, initial) = mixed_cameras();
    let base = mixed_model_fixture(&truth, &initial, [SELF_CALIBRATE; 3]);
    // About 15 000 baselines down the first camera's axis. A free gauge, since holding out
    // points cannot keep the fixture's metric baseline.
    let center = Point3::new(0.0, 0.0, 5.5);
    let far = center + 1.0e4 * (center - base.poses()[0].pose().center()).normalize();
    let problem = with_a_far_point(&base, far, Gauge::Free);
    let calls = std::cell::Cell::new(0);
    let solve_stub = |candidate: &BundleProblem,
                      config: SolveConfig,
                      held: &[usize],
                      earlier: Option<&SparseBundleAdjustmentReport>| {
        calls.set(calls.get() + 1);
        if calls.get() == 1 {
            return solution_reported_with(candidate, 1, 0)
                .map(|solution| Round::Certified(solution, None, false));
        }
        super::self_calibration::CERTIFICATE_UNAVAILABLE_FOR_TEST.set(true);
        let round = solve_round(candidate, config, held, earlier);
        super::self_calibration::CERTIFICATE_UNAVAILABLE_FOR_TEST.set(false);
        round
    };

    let solution = solve_with_quarantine(&problem, SolveConfig::default(), &solve_stub).unwrap();

    // The first round, the re-solve that holds every group, and the round that solves again with
    // them held.
    assert_eq!(calls.get(), 3);
    assert_eq!(solution.quarantined_points(), [problem.points().len() - 1]);
    assert_eq!(solution.report().unconstrained_intrinsics(), [0, 1, 2]);
    for group in 0..3 {
        assert_eq!(
            solution.intrinsics()[group],
            *problem.intrinsics()[group].intrinsics()
        );
    }
}

#[cfg(feature = "parallel")]
#[test]
fn certification_gives_the_same_bits_at_any_thread_count() {
    // The groups' marginals are computed concurrently; the held group and every refined value
    // must not depend on how many threads computed them.
    let truth = [
        Camera::try_pinhole(600.0, 600.0, 320.0, 240.0).unwrap(),
        brown_conrady(720.0, RadialDistortion::K1(-0.12)),
        brown_conrady(650.0, RadialDistortion::K1K2(0.08, -0.03)),
    ];
    let initial = [
        Camera::try_pinhole(624.0, 624.0, 320.0, 240.0).unwrap(),
        brown_conrady(749.0, RadialDistortion::K1(0.0)),
        truth[2].clone(),
    ];
    let problem =
        mixed_model_fixture_observing(&truth, &initial, [SELF_CALIBRATE; 3], |camera, pixel| {
            camera < 6 || (pixel - Point2::new(320.0, 240.0)).norm() < 100.0
        });
    let solve = |threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("test pool is constructible")
            .install(|| solve_stress_fixture(&problem))
    };

    let reference = solve(1);
    assert_eq!(reference.report().unconstrained_intrinsics(), [2]);
    for threads in [3, 8] {
        let solution = solve(threads);
        assert_eq!(solution.report().unconstrained_intrinsics(), [2]);
        assert_eq!(solution.intrinsics(), reference.intrinsics());
        assert_eq!(solution.poses(), reference.poses());
        assert_eq!(solution.points(), reference.points());
    }
}

#[cfg(feature = "parallel")]
#[test]
fn tiled_factorization_holds_the_same_groups_with_the_same_bits_at_any_thread_count() {
    // The fixture of the test above with its camera systems factored as dense tiles, which large
    // dense systems take: the same group is held, the solution agrees with the sparse factor's
    // to rounding, and its bits do not depend on the thread count.
    let truth = [
        Camera::try_pinhole(600.0, 600.0, 320.0, 240.0).unwrap(),
        brown_conrady(720.0, RadialDistortion::K1(-0.12)),
        brown_conrady(650.0, RadialDistortion::K1K2(0.08, -0.03)),
    ];
    let initial = [
        Camera::try_pinhole(624.0, 624.0, 320.0, 240.0).unwrap(),
        brown_conrady(749.0, RadialDistortion::K1(0.0)),
        truth[2].clone(),
    ];
    let problem =
        mixed_model_fixture_observing(&truth, &initial, [SELF_CALIBRATE; 3], |camera, pixel| {
            camera < 6 || (pixel - Point2::new(320.0, 240.0)).norm() < 100.0
        });
    let solve = |threads, tiles| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("test pool is constructible")
            .install(|| {
                crate::numerics::sparse::TILES_FOR_TEST.set(tiles);
                let solution = solve_stress_fixture(&problem);
                crate::numerics::sparse::TILES_FOR_TEST.set(false);
                solution
            })
    };

    let sparse = solve(1, false);
    let reference = solve(1, true);
    assert_eq!(reference.report().unconstrained_intrinsics(), [2]);
    assert_eq!(sparse.report().unconstrained_intrinsics(), [2]);
    for (tiled, sparse) in reference.intrinsics().iter().zip(sparse.intrinsics()) {
        assert_relative(
            tiled.camera().focal_lengths().unwrap().0,
            sparse.camera().focal_lengths().unwrap().0,
            1e-9,
        );
    }
    for (tiled, sparse) in reference.points().iter().zip(sparse.points()) {
        assert!((tiled - sparse).norm() <= 1e-9 * sparse.coords.norm());
    }
    for threads in [2, 7] {
        let solution = solve(threads, true);
        assert_eq!(solution.report().unconstrained_intrinsics(), [2]);
        assert_eq!(solution.intrinsics(), reference.intrinsics());
        assert_eq!(solution.poses(), reference.poses());
        assert_eq!(solution.points(), reference.points());
    }
}

#[test]
fn a_group_without_information_is_held_alone() {
    // A tenth camera, fixed, with its own required group, sees one point near its principal point:
    // one observation cannot constrain that group's focal and distortion. Undamped, its singular
    // pair fails the whole certification, which holds every group; only it must be held.
    let truth = [
        Camera::try_pinhole(600.0, 600.0, 320.0, 240.0).unwrap(),
        brown_conrady(720.0, RadialDistortion::K1(-0.12)),
        brown_conrady(650.0, RadialDistortion::K1K2(0.08, -0.03)),
    ];
    let base = mixed_model_fixture(&truth, &truth, [SELF_CALIBRATE; 3]);
    let shared_point = 0;
    let point = base.points()[shared_point].position() - Vector3::new(0.02, -0.015, 0.03);
    let mut poses = base.poses().to_vec();
    poses.push(BundlePose::new(
        WorldToCameraPose::from_rotation_center(
            Rotation3::identity(),
            point - Vector3::new(0.0, 0.0, 3.0),
        )
        .unwrap(),
        PoseVariables::FIXED,
    ));
    let mut intrinsics = base.intrinsics().to_vec();
    intrinsics.push(
        BundleIntrinsic::try_new(
            CameraIntrinsics::try_new(truth[1].clone(), 640, 480).unwrap(),
            SELF_CALIBRATE,
        )
        .unwrap(),
    );
    let mut views = base.views().to_vec();
    let view = view_index(&mut views, 9, 3);
    let mut observations = base.observations().to_vec();
    observations
        .push(BundleObservation::try_new(view, shared_point, Point2::new(320.0, 240.0)).unwrap());
    let problem = BundleProblem::builder(
        poses,
        intrinsics,
        views,
        base.points().to_vec(),
        observations,
    )
    .with_gauge(Gauge::Free)
    .build()
    .unwrap();

    let solution = solve_stress_fixture(&problem);

    assert_eq!(solution.report().unconstrained_intrinsics(), [3]);
}

#[test]
fn a_shared_focal_with_an_altitude_ambiguity_is_held_however_much_data_it_has() {
    // Sixteen nadir cameras at one height see a plane: scaling the focal and every depth together
    // changes no projection, so nothing constrains the focal. With millions of pixels of lever arm
    // the damping alone would bound its variance below the certification limit.
    let focal = 1.0e7;
    let camera = Camera::try_pinhole(focal, focal, 2.0e6, 2.0e6).unwrap();
    let poses: Vec<WorldToCameraPose> = (0..16)
        .map(|index| {
            let center = Point3::new(
                30.0 * (index % 4) as f64,
                30.0 * (index / 4) as f64,
                -1000.0,
            );
            WorldToCameraPose::from_rotation_center(Rotation3::identity(), center).unwrap()
        })
        .collect();
    let points: Vec<Point3<f64>> = (0..900)
        .map(|index| {
            Point3::new(
                -100.0 + 10.0 * (index % 30) as f64,
                -100.0 + 10.0 * (index / 30) as f64,
                0.0,
            )
        })
        .collect();
    let observations = poses
        .iter()
        .enumerate()
        .flat_map(|(pose_index, pose)| {
            let camera = &camera;
            points.iter().enumerate().map(move |(point_index, point)| {
                let pixel =
                    CameraModel::project(camera, &pose.project_to_camera(point).coords).unwrap();
                BundleObservation::try_new(pose_index, point_index, pixel).unwrap()
            })
        })
        .collect();
    let views = views(poses.len(), |_| 0);
    let problem = BundleProblem::builder(
        poses
            .into_iter()
            .enumerate()
            .map(|(index, pose)| {
                let variables = if index == 0 {
                    PoseVariables::FIXED
                } else {
                    PoseVariables::FREE
                };
                BundlePose::new(pose, variables)
            })
            .collect(),
        vec![
            BundleIntrinsic::try_new(
                CameraIntrinsics::try_new(camera.clone(), 4_000_000, 4_000_000).unwrap(),
                IntrinsicVariables::FIXED.with_focal(true),
            )
            .unwrap(),
        ],
        views,
        points
            .iter()
            .map(|point| BundlePoint::try_new(point + Vector3::new(0.5, -0.3, 2.0)).unwrap())
            .collect(),
        observations,
    )
    .with_gauge(Gauge::Free)
    .build()
    .unwrap();

    let solution = solve_stress_fixture(&problem);

    assert_eq!(solution.report().unconstrained_intrinsics(), [0]);
}

#[test]
fn a_free_group_whose_refined_distortion_folds_inside_its_image_is_reported() {
    let truth = [
        Camera::try_pinhole(600.0, 600.0, 320.0, 240.0).unwrap(),
        brown_conrady(720.0, RadialDistortion::K1(-0.12)),
        brown_conrady(650.0, RadialDistortion::K1K2(0.08, -0.03)),
    ];
    let problem = mixed_model_fixture(&truth, &truth, [SELF_CALIBRATE; 3]);
    let radial =
        |focal, k1, k2| crate::kernel::multi_view::self_calibration::RadialCamera { focal, k1, k2 };
    // A k1 this negative turns the distortion back on itself well inside a 640 x 480 image.
    let refined = [
        radial(600.0, 0.0, 0.0),
        radial(720.0, -0.12, 0.0),
        radial(650.0, -3.0, 0.0),
    ];

    let invalid = |fixed| {
        super::self_calibration::invalid_refined_groups(&problem, &[0, 1, 2], &refined, fixed)
    };
    let free = invalid(&[false; 3]);
    let fixed = invalid(&[false, false, true]);

    assert_eq!(free, [2]);
    assert!(fixed.is_empty());
}

#[test]
fn an_unconstrained_waived_group_is_not_held() {
    // The thin group of the test above is held when required; waived, it is not certified.
    use crate::IntrinsicCertification::{Required, Waived};
    let truth = [
        Camera::try_pinhole(600.0, 600.0, 320.0, 240.0).unwrap(),
        brown_conrady(720.0, RadialDistortion::K1(-0.12)),
        brown_conrady(650.0, RadialDistortion::K1K2(0.08, -0.03)),
    ];
    let initial = [
        Camera::try_pinhole(624.0, 624.0, 320.0, 240.0).unwrap(),
        brown_conrady(749.0, RadialDistortion::K1(0.0)),
        truth[2].clone(),
    ];
    let problem = with_certifications(
        &mixed_model_fixture_observing(&truth, &initial, [SELF_CALIBRATE; 3], |camera, pixel| {
            camera < 6 || (pixel - Point2::new(320.0, 240.0)).norm() < 100.0
        }),
        &[Required, Required, Waived],
    );

    let solution = solve_stress_fixture(&problem);

    assert!(solution.report().unconstrained_intrinsics().is_empty());
}

/// `problem` with one more free intrinsic block, at index `at` and with `certification`, that no
/// observation uses.
fn with_an_unused_group(
    problem: &BundleProblem,
    at: usize,
    certification: crate::IntrinsicCertification,
) -> BundleProblem {
    let mut intrinsics = problem.intrinsics().to_vec();
    let camera = brown_conrady(810.0, RadialDistortion::K1(0.01));
    let unused = BundleIntrinsic::try_new(
        CameraIntrinsics::try_new(camera, 640, 480).unwrap(),
        SELF_CALIBRATE,
    )
    .unwrap()
    .with_certification(certification);
    intrinsics.insert(at, unused);
    let views = problem
        .views()
        .iter()
        .map(|view| {
            let intrinsic = view.intrinsic() + usize::from(view.intrinsic() >= at);
            BundleView::new(view.pose(), intrinsic)
        })
        .collect();
    BundleProblem::builder(
        problem.poses().to_vec(),
        intrinsics,
        views,
        problem.points().to_vec(),
        problem.observations().to_vec(),
    )
    .with_residual_space(problem.residual_space())
    .with_robust_loss(problem.robust_loss())
    .with_gauge(problem.gauge())
    .build()
    .unwrap()
}

#[test]
fn a_free_group_no_observation_uses_keeps_its_input_and_the_rest_solves_alike() {
    use crate::IntrinsicCertification::{Required, Waived};
    let truth = [
        Camera::try_pinhole(600.0, 600.0, 320.0, 240.0).unwrap(),
        brown_conrady(720.0, RadialDistortion::K1(-0.12)),
        brown_conrady(650.0, RadialDistortion::K1K2(0.08, -0.03)),
    ];
    let initial = [
        Camera::try_pinhole(624.0, 624.0, 320.0, 240.0).unwrap(),
        brown_conrady(749.0, RadialDistortion::K1(0.0)),
        brown_conrady(676.0, RadialDistortion::K1K2(0.0, 0.0)),
    ];
    let problem = mixed_model_fixture(&truth, &initial, [SELF_CALIBRATE; 3]);
    let reference = solve_stress_fixture(&problem);
    assert!(reference.report().unconstrained_intrinsics().is_empty());
    // First, so that every observed group moves to another index, and last.
    for at in [0, 3] {
        for certification in [Required, Waived] {
            let unused = with_an_unused_group(&problem, at, certification);

            let solution = solve_stress_fixture(&unused);

            // Held at its input and reported, like an unobserved pose.
            assert_eq!(solution.report().unconstrained_intrinsics(), [at]);
            assert_eq!(
                solution.intrinsics()[at],
                *unused.intrinsics()[at].intrinsics()
            );
            // The others solve as if the group did not exist, to the bit.
            let mut others = solution.intrinsics().to_vec();
            others.remove(at);
            assert_eq!(others, reference.intrinsics());
            assert_eq!(solution.poses(), reference.poses());
            assert_eq!(solution.points(), reference.points());
            assert_eq!(
                solution.report().final_objective().to_bits(),
                reference.report().final_objective().to_bits()
            );
        }
    }
}

#[test]
fn a_required_group_whose_observations_all_leave_the_certificate_is_held() {
    // Group 2's cameras see only the right of their images; without the points they see, which
    // the repair certifies when they are weak, group 2 has no observation left to certify it.
    use crate::IntrinsicCertification::{Required, Waived};
    let (truth, initial) = mixed_cameras();
    let problem =
        mixed_model_fixture_observing(&truth, &initial, [SELF_CALIBRATE; 3], |camera, pixel| {
            camera < 6 || pixel.x > 400.0
        });
    for (certifications, held) in [
        ([Required; 3], vec![2]),
        ([Required, Required, Waived], vec![]),
    ] {
        let problem = with_certifications(&problem, &certifications);
        let seen_by_group_2: std::collections::BTreeSet<usize> = problem
            .observations()
            .iter()
            .filter(|row| problem.view_of(row).intrinsic() == 2)
            .map(BundleObservation::point)
            .collect();
        let kept = problem.without_points(None, &seen_by_group_2).unwrap().0;
        let lowered = Lowered::try_self_calibrating(&problem).unwrap();
        let certified = Lowered::try_self_calibrating(&kept).unwrap();

        assert_eq!(certified.intrinsic_source_order, [0, 1]);
        assert_eq!(
            super::self_calibration::groups_left_without_observations(
                &problem, &lowered, &certified
            ),
            held
        );
    }
}

#[test]
fn a_group_whose_only_camera_sees_nothing_keeps_its_input_with_every_solver() {
    // A fourth camera and its group lost every observation: the camera is held at its input and
    // named rank deficient, the group is held at its input and listed, and the other blocks
    // solve to the bit as without them. The direct solver, which `Auto` picks here, cannot
    // factor the camera's free block without information.
    let (truth, initial) = mixed_cameras();
    let problem = mixed_model_fixture(&truth, &initial, [SELF_CALIBRATE; 3]);
    let lost = with_an_unobserved_pose(
        &with_an_unused_group(&problem, 3, crate::IntrinsicCertification::Required),
        PoseVariables::FREE,
        problem.gauge(),
    );
    for solver in [
        LinearSolver::Auto,
        LinearSolver::Direct,
        LinearSolver::Iterative,
    ] {
        let config = SolveConfig::default().with_linear_solver(solver);
        let reference = NativeBundleAdjuster::new().solve(&problem, config).unwrap();

        let solution = NativeBundleAdjuster::new()
            .solve(&lost, config)
            .unwrap_or_else(|error| panic!("{solver:?}: {error:?}"));

        assert_eq!(solution.report().unconstrained_intrinsics(), [3]);
        assert_eq!(solution.intrinsics()[3], *lost.intrinsics()[3].intrinsics());
        assert_eq!(solution.poses()[9], *lost.poses()[9].pose());
        assert!(matches!(
            solution.report().diagnostics().observability(),
            Observability::RankDeficient
        ));
        assert_eq!(solution.report().rank_deficient_poses(), [9]);
        assert_eq!(&solution.intrinsics()[..3], reference.intrinsics());
        assert_eq!(&solution.poses()[..9], reference.poses());
        assert_eq!(solution.points(), reference.points());
        assert_eq!(
            solution.report().final_objective().to_bits(),
            reference.report().final_objective().to_bits()
        );
    }
}

/// [`mixed_model_fixture`] under a free gauge where group 2's cameras see only 15 points 3000
/// units away, along their view, which group 1's cameras see too: about 1e-3 rad of parallax
/// across the arc, far below what [`Solution::weak_points`] accepts.
fn mixed_fixture_with_group_2_seeing_far_points(
    truth: &[Camera; 3],
    initial: &[Camera; 3],
) -> BundleProblem {
    let near =
        mixed_model_fixture_observing(truth, initial, [SELF_CALIBRATE; 3], |camera, _| camera < 6);
    let mut points = near.points().to_vec();
    let mut observations = near.observations().to_vec();
    for index in 0..30 {
        let yaw = -0.30 - 0.04 * (index % 6) as f64;
        let pitch = -0.2 + 0.08 * (index / 6) as f64;
        let far = Point3::new(
            3000.0 * yaw.sin() * pitch.cos(),
            3000.0 * pitch.sin(),
            3000.0 * yaw.cos() * pitch.cos(),
        );
        let point = points.len();
        let seen: Vec<BundleObservation> = (3..9)
            .filter_map(|camera| {
                let pixel = CameraModel::project(
                    &truth[camera / 3],
                    &mixed_fixture_pose(camera, 0.0)
                        .project_to_camera(&far)
                        .coords,
                )
                .ok()?;
                (pixel.x > 10.0 && pixel.x < 630.0 && pixel.y > 10.0 && pixel.y < 470.0)
                    .then(|| BundleObservation::try_new(camera, point, pixel).unwrap())
            })
            .collect();
        // Group 1 places each point; group 2 then sees nothing else.
        if seen
            .iter()
            .filter(|row| near.view_of(row).intrinsic() == 1)
            .count()
            >= 2
        {
            points.push(BundlePoint::try_new(far + Vector3::new(0.3, -0.2, 0.5)).unwrap());
            observations.extend(seen);
        }
    }
    BundleProblem::builder(
        near.poses().to_vec(),
        near.intrinsics().to_vec(),
        near.views().to_vec(),
        points,
        observations,
    )
    .with_gauge(Gauge::Free)
    .build()
    .unwrap()
}

#[test]
fn a_required_group_whose_observations_all_sit_on_weak_points_is_held_with_every_solver() {
    // Certification leaves the weak points out, so group 2 keeps no observation there and its
    // cameras see nothing: the certificate holds those cameras at their input, since the direct
    // solver, which `Auto` picks here, cannot factor their free blocks, and holds group 2.
    let (truth, initial) = mixed_cameras();
    let problem = mixed_fixture_with_group_2_seeing_far_points(&truth, &initial);
    let far_points: std::collections::BTreeSet<usize> = problem
        .observations()
        .iter()
        .filter(|row| problem.view_of(row).intrinsic() == 2)
        .map(BundleObservation::point)
        .collect();
    assert_eq!(far_points.len(), 15);
    for solver in [
        LinearSolver::Auto,
        LinearSolver::Direct,
        LinearSolver::Iterative,
    ] {
        let config = SolveConfig::default().with_linear_solver(solver);
        // The first round certifies without the far points and holds group 2 alone.
        assert!(
            matches!(
                solve_round(&problem, config, &[], None),
                Ok(Round::HoldGroups(ref held, _)) if held == &[2]
            ),
            "{solver:?}"
        );

        let solution = NativeBundleAdjuster::new()
            .solve(&problem, config)
            .unwrap_or_else(|error| panic!("{solver:?}: {error:?}"));

        assert_eq!(solution.report().unconstrained_intrinsics(), [2]);
        assert_eq!(
            solution.intrinsics()[2],
            *problem.intrinsics()[2].intrinsics()
        );
        for group in [0, 1] {
            assert_ne!(
                solution.intrinsics()[group],
                *problem.intrinsics()[group].intrinsics()
            );
        }
    }
}

#[test]
fn focal_only_refinement_keeps_declared_distortion_bit_exactly() {
    let truth = [
        Camera::try_pinhole(600.0, 600.0, 320.0, 240.0).unwrap(),
        brown_conrady(720.0, RadialDistortion::K1(-0.12)),
        brown_conrady(650.0, RadialDistortion::K1K2(0.08, -0.03)),
    ];
    let initial = [
        truth[0].clone(),
        truth[1].clone(),
        brown_conrady(676.0, RadialDistortion::K1K2(0.08, -0.03)),
    ];
    let focal_only = IntrinsicVariables::default().with_focal(true);
    let problem = mixed_model_fixture(
        &truth,
        &initial,
        [
            IntrinsicVariables::FIXED,
            IntrinsicVariables::FIXED,
            focal_only,
        ],
    );
    let solution = solve_stress_fixture(&problem);
    assert!(solution.report().final_rmse() < 1e-5);
    let Camera::BrownConrady(refined) = solution.intrinsics()[2].camera() else {
        panic!("a K1K2 group must stay Brown-Conrady");
    };
    assert_eq!(
        *refined.radial_distortion(),
        RadialDistortion::K1K2(0.08, -0.03)
    );
    assert_relative(refined.focal_x(), 650.0, 1e-6);
}

#[test]
fn an_angular_solve_reports_observability_details_from_its_own_rank_assessment() {
    let camera = Camera::Spherical(openmvg_core::camera::SphericalCamera::try_new(1024).unwrap());
    let centers = [
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(1.0, 0.1, 0.0),
        Point3::new(0.4, 0.9, 0.2),
    ];
    let truth_points = [
        Point3::new(-2.0, -0.5, 4.0),
        Point3::new(2.5, 0.3, -3.5),
        Point3::new(0.4, 2.2, 5.0),
        Point3::new(-1.1, -2.0, -4.2),
        Point3::new(3.0, 1.0, 1.5),
        Point3::new(-3.2, 0.8, -1.0),
    ];
    let poses: Vec<_> = centers
        .iter()
        .map(|center| {
            WorldToCameraPose::from_rotation_center(Rotation3::identity(), *center).unwrap()
        })
        .collect();
    let observations: Vec<_> = poses
        .iter()
        .enumerate()
        .flat_map(|(view, pose)| {
            let camera = camera.clone();
            truth_points.iter().enumerate().map(move |(point, world)| {
                let xy =
                    CameraModel::project(&camera, &pose.project_to_camera(world).coords).unwrap();
                BundleObservation::try_new(view, point, xy).unwrap()
            })
        })
        .collect();
    let views = views(poses.len(), |_| 0);
    let problem = BundleProblem::builder(
        poses
            .iter()
            .enumerate()
            .map(|(index, pose)| {
                BundlePose::new(
                    pose.clone(),
                    if index == 0 {
                        PoseVariables::FIXED
                    } else {
                        PoseVariables::FIXED.with_translation(true)
                    },
                )
            })
            .collect(),
        vec![
            BundleIntrinsic::try_new(
                CameraIntrinsics::try_new(camera, 1024, 512)
                    .unwrap()
                    .with_fixed(true),
                IntrinsicVariables::FIXED,
            )
            .unwrap(),
        ],
        views,
        truth_points
            .iter()
            .map(|point| BundlePoint::try_new(*point + Vector3::new(0.02, -0.01, 0.015)).unwrap())
            .collect(),
        observations,
    )
    .with_residual_space(crate::ResidualSpace::Angular)
    .with_gauge(Gauge::FixedBaseline {
        first: 0,
        second: 1,
        distance: 1.0,
    })
    .build()
    .unwrap();

    let solution = NativeBundleAdjuster::new()
        .solve(&problem, SolveConfig::default())
        .unwrap();

    let details = solution
        .report()
        .diagnostics()
        .observability_details()
        .expect("an angular solve has no probe, so its details come from the rank assessment");
    assert_eq!(details.pose_rank(), details.pose_dimension());
    assert_eq!(details.weak_point_count(), 0);
}

/// Eight cameras on an arc with fixed rotations, one fixed `camera` shared by all, and pixels
/// with seeded half-pixel noise, so the optimum has a nonzero cost; with `outliers`, every 23rd
/// observation is moved by about 40 px. `fixed_first` holds camera 0 entirely.
fn fixed_rotation_fixture(
    camera: &Camera,
    pixel_camera: &Camera,
    gauge: impl Fn(&[WorldToCameraPose]) -> Gauge,
    robust_loss: crate::RobustLoss,
    outliers: bool,
    fixed_first: bool,
) -> BundleProblem {
    fixed_rotation_fixture_observing(
        camera,
        pixel_camera,
        gauge,
        robust_loss,
        outliers,
        fixed_first,
        |_, _| true,
    )
}

/// [`fixed_rotation_fixture`] keeping only the observations `observes(pose, point)` accepts.
fn fixed_rotation_fixture_observing(
    camera: &Camera,
    pixel_camera: &Camera,
    gauge: impl Fn(&[WorldToCameraPose]) -> Gauge,
    robust_loss: crate::RobustLoss,
    outliers: bool,
    fixed_first: bool,
    observes: impl Fn(usize, usize) -> bool,
) -> BundleProblem {
    let truth = (0..8)
        .map(|index| {
            let angle = -0.42 + 0.12 * index as f64;
            let rotation = Rotation3::from_euler_angles(
                0.04 * ((index % 3) as f64 - 1.0),
                angle,
                0.03 * ((index % 2) as f64 - 0.5),
            );
            let center = Point3::new(
                5.0 * angle.sin(),
                0.15 * ((index % 3) as f64 - 1.0),
                5.0 - 5.0 * angle.cos(),
            );
            WorldToCameraPose::from_rotation_center(rotation, center).unwrap()
        })
        .collect::<Vec<_>>();
    let points = (0..64)
        .map(|index| {
            let jitter = index as f64;
            Point3::new(
                -2.1 + 0.6 * (index % 8) as f64 + 0.05 * jitter.sin(),
                -1.6 + 0.45 * (index / 8) as f64 + 0.04 * jitter.cos(),
                4.6 + 0.4 * ((index * 5) % 7) as f64,
            )
        })
        .collect::<Vec<_>>();
    let noise = |seed: usize| {
        let value = (seed as f64 * 12.9898 + 78.233).sin() * 43_758.545_3;
        value - value.floor() - 0.5
    };
    let mut observations = Vec::new();
    for (pose, truth_pose) in truth.iter().enumerate() {
        for (point, position) in points.iter().enumerate() {
            if !observes(pose, point) {
                continue;
            }
            let projected = truth_pose.project_to_camera(position);
            let mut pixel = CameraModel::project(pixel_camera, &projected.coords).unwrap();
            let key = pose * points.len() + point;
            pixel += Vector2::new(noise(2 * key), noise(2 * key + 1));
            if outliers && key % 23 == 0 {
                pixel += Vector2::new(30.0, -25.0);
            }
            observations.push(BundleObservation::try_new(pose, point, pixel).unwrap());
        }
    }
    let initial = truth
        .iter()
        .enumerate()
        .map(|(index, pose)| {
            let offset = Vector3::new(0.03, -0.02, 0.025) * (index as f64 / 8.0);
            WorldToCameraPose::from_rotation_center(*pose.rotation(), pose.center() + offset)
                .unwrap()
        })
        .collect::<Vec<_>>();
    let translation_only = PoseVariables::FIXED.with_translation(true);
    BundleProblem::builder(
        initial
            .iter()
            .enumerate()
            .map(|(index, pose)| {
                let variables = if fixed_first && index == 0 {
                    PoseVariables::FIXED
                } else {
                    translation_only
                };
                BundlePose::new(pose.clone(), variables)
            })
            .collect(),
        vec![
            BundleIntrinsic::try_new(
                CameraIntrinsics::try_new(camera.clone(), 640, 480).unwrap(),
                IntrinsicVariables::FIXED,
            )
            .unwrap(),
        ],
        views(initial.len(), |_| 0),
        points
            .iter()
            .map(|point| BundlePoint::try_new(point + Vector3::new(0.02, -0.015, 0.03)).unwrap())
            .collect(),
        observations,
    )
    .with_gauge(gauge(&initial))
    .with_robust_loss(robust_loss)
    .build()
    .unwrap()
}

/// The preflight certificate of distorted translation-only problems, which the Global engine of
/// `openmvg-sfm` requires before its cleanup.
#[test]
fn sparse_preflight_certifies_distorted_translation_only_problems() {
    let brown = Camera::BrownConrady(
        BrownConradyCamera::try_with_focal(
            700.0,
            320.0,
            240.0,
            RadialDistortion::K1K2K3(-0.055, 0.008, 0.018),
            openmvg_core::camera::TangentialDistortion::P1P2(0.0012, -0.0008),
        )
        .unwrap(),
    );
    // An EXIF camera group starts with a zero K1 coefficient, which still counts as distorted.
    let exif_start = brown_conrady(700.0, RadialDistortion::K1(0.0));
    let huber = crate::RobustLoss::Huber(crate::ResidualScale::Pixels(
        openmvg_core::PixelThreshold::FOUR_PIXELS,
    ));
    let free = |_: &[WorldToCameraPose]| Gauge::Free;
    let longer = |poses: &[WorldToCameraPose]| Gauge::FixedBaseline {
        first: 0,
        second: 1,
        distance: 1.2 * (poses[1].center() - poses[0].center()).norm(),
    };
    let squared = crate::RobustLoss::Squared;
    let mut problems = Vec::new();
    for camera in [&brown, &exif_start] {
        problems.push(fixed_rotation_fixture(
            camera, &brown, free, huber, true, false,
        ));
        problems.push(fixed_rotation_fixture(
            camera, &brown, free, squared, false, false,
        ));
        problems.push(fixed_rotation_fixture(
            camera, &brown, longer, squared, false, false,
        ));
        problems.push(fixed_rotation_fixture(
            camera, &brown, free, huber, false, true,
        ));
    }
    let observing = |observes: fn(usize, usize) -> bool,
                     gauge: &dyn Fn(&[WorldToCameraPose]) -> Gauge| {
        fixed_rotation_fixture_observing(&brown, &brown, gauge, huber, false, false, observes)
    };
    // Camera 7 sees five points, shares its points with camera 6 alone, sees one point, or
    // sees two; points 0..8 are seen by cameras 0 and 1 only.
    problems.push(observing(|pose, point| pose != 7 || point < 5, &free));
    problems.push(observing(two_view_link, &free));
    problems.push(observing(two_view_link, &longer));
    problems.push(observing(|pose, point| point >= 8 || pose <= 1, &free));
    problems.push(observing(|pose, point| pose != 7 || point == 20, &free));
    problems.push(observing(
        |pose, point| pose != 7 || point == 20 || point == 41,
        &free,
    ));
    problems.push(observing(
        |pose, point| pose != 7 || point == 20 || point == 41,
        &longer,
    ));
    let mut escalated = 0;
    for problem in &problems {
        let preflight = NativeBundleAdjuster::new()
            .preflight(problem, &SolveConfig::default())
            .unwrap();
        assert_eq!(preflight.status, NativePreflightStatus::Proceed);
        assert_eq!(preflight.pose_dimension, Some(20));
        assert_eq!(preflight.covered_free_pose_count, Some(7));
        assert_eq!(preflight.weak_point_count, Some(0));
        escalated += usize::from(preflight.dense_observability_escalation);
    }
    assert_eq!(escalated, 3, "the two-view and one-point links escalate");
}

/// The preflight probes the problem the solve adjusts. A free point seen once, which the solve
/// sets aside before its first round, leaves the probe of the other tracks unchanged, and the
/// solve succeeds with that point held out. When no point is left to adjust, the probe defers to
/// the solve, which refuses the problem.
#[test]
fn preflight_probes_the_problem_without_the_points_the_solve_sets_aside() {
    let camera = Camera::try_pinhole(700.0, 700.0, 320.0, 240.0).unwrap();
    let free = |_: &[WorldToCameraPose]| Gauge::Free;
    let squared = crate::RobustLoss::Squared;
    let single = 63;
    let problem = fixed_rotation_fixture_observing(
        &camera,
        &camera,
        free,
        squared,
        false,
        false,
        |pose, point| point != single || pose == 3,
    );
    let config = SolveConfig::default();
    let preflight = NativeBundleAdjuster::new()
        .preflight(&problem, &config)
        .expect("the single-observation point is set aside, not malformed");
    assert_eq!(preflight.status, NativePreflightStatus::Proceed);
    assert_eq!(preflight.pose_dimension, Some(20));
    assert_eq!(preflight.covered_free_pose_count, Some(7));
    assert_eq!(preflight.weak_point_count, Some(0));
    let solution = NativeBundleAdjuster::new().solve(&problem, config).unwrap();
    assert_eq!(solution.quarantined_points(), [single]);
    solution.audit_for_commit(&problem, &config).unwrap();

    let seen_once = fixed_rotation_fixture_observing(
        &camera,
        &camera,
        free,
        squared,
        false,
        false,
        |pose, point| pose == point % 8,
    );
    let preflight = NativeBundleAdjuster::new()
        .preflight(&seen_once, &config)
        .unwrap();
    assert_eq!(preflight, NativePreflight::UNCHECKED);
    assert!(matches!(
        NativeBundleAdjuster::new().solve(&seen_once, config),
        Err(SolveError::Unsupported(_))
    ));
}

fn two_view_link(pose: usize, point: usize) -> bool {
    if point < 16 {
        pose == 6 || pose == 7
    } else {
        pose != 7
    }
}

/// A far start on the translation-only route: cameras 2 to 7 start 5 units off, alternately
/// along and against one direction, about their depth. The camera step bound binds there, and
/// both the squared-loss solve and the Cauchy solve with outliers converge to their minimum
/// within 15 iterations.
#[test]
fn the_camera_step_bound_brings_a_far_translation_only_start_to_its_minimum() {
    let camera = Camera::try_pinhole(700.0, 700.0, 320.0, 240.0).unwrap();
    let baseline = |poses: &[WorldToCameraPose]| Gauge::FixedBaseline {
        first: 0,
        second: 1,
        distance: (poses[1].center() - poses[0].center()).norm(),
    };
    let direction = Vector3::new(0.6, -0.3, 0.74).normalize();
    let far_start = |problem: BundleProblem| {
        let poses = problem
            .poses()
            .iter()
            .enumerate()
            .map(|(index, pose)| {
                if index < 2 {
                    return pose.clone();
                }
                let offset = if index % 2 == 0 { 5.0 } else { -5.0 } * direction;
                let moved = WorldToCameraPose::from_rotation_center(
                    *pose.pose().rotation(),
                    pose.pose().center() + offset,
                )
                .unwrap();
                BundlePose::new(moved, pose.variables())
            })
            .collect();
        BundleProblem::builder(
            poses,
            problem.intrinsics().to_vec(),
            problem.views().to_vec(),
            problem.points().to_vec(),
            problem.observations().to_vec(),
        )
        .with_gauge(problem.gauge())
        .with_robust_loss(problem.robust_loss())
        .build()
        .unwrap()
    };
    let cauchy = crate::RobustLoss::Cauchy(crate::ResidualScale::Pixels(
        openmvg_core::PixelThreshold::FOUR_PIXELS,
    ));
    for (loss, outliers, minimum, iterations) in [
        (crate::RobustLoss::Squared, false, 33.034_614_572_6, 15),
        (cauchy, true, 108.924_356_335, 15),
    ] {
        let problem = far_start(fixed_rotation_fixture(
            &camera, &camera, baseline, loss, outliers, false,
        ));
        let solution = NativeBundleAdjuster::new()
            .solve(&problem, SolveConfig::default())
            .unwrap();
        let report = solution.report();
        assert!(
            matches!(report.status(), SolveStatus::Converged(_)),
            "{loss:?}: {:?}",
            report.status()
        );
        assert!(
            (report.final_objective() - minimum).abs() < 1.0e-8 * minimum,
            "{loss:?}: {}",
            report.final_objective()
        );
        assert!(report.iteration_count() <= iterations, "{loss:?}");
    }
}

/// A camera whose tracks it shares with one neighbor only has a free distance to it: the
/// translation-only rank check must refuse it, and certify the same scene with full tracks.
#[test]
fn translation_only_rank_check_refuses_a_two_view_link() {
    let camera = brown_conrady(700.0, RadialDistortion::K1(-0.05));
    let free = |_: &[WorldToCameraPose]| Gauge::Free;
    let squared = crate::RobustLoss::Squared;
    let config = SolveConfig::default();
    let full = fixed_rotation_fixture(&camera, &camera, free, squared, false, false);
    let solution = NativeBundleAdjuster::new().solve(&full, config).unwrap();
    assert_eq!(
        solution.report().diagnostics().observability(),
        Observability::FullRank
    );
    solution.audit_for_commit(&full, &config).unwrap();

    let linked = fixed_rotation_fixture_observing(
        &camera,
        &camera,
        free,
        squared,
        false,
        false,
        two_view_link,
    );
    let solution = NativeBundleAdjuster::new().solve(&linked, config).unwrap();
    assert_eq!(
        solution.report().diagnostics().observability(),
        Observability::RankDeficient
    );
    assert_eq!(
        solution.audit_for_commit(&linked, &config),
        Err(AuditError::RankDeficient)
    );
}

#[test]
fn a_round_off_baseline_change_does_not_refuse_a_solve_that_holds_out_points() {
    let base = translated_non_identity_fixture(
        Vector3::zeros(),
        std::array::from_fn(|index| index),
        0,
        false,
    );
    // A far point without parallax is held out before the solve.
    let camera = Camera::try_pinhole(700.0, 700.0, 320.0, 240.0).unwrap();
    let far = Point3::new(0.0, 0.0, 1.0e9);
    let mut points = base.points().to_vec();
    points.push(BundlePoint::try_new(far).unwrap());
    let mut observations = base.observations().to_vec();
    for camera_index in [0, 1] {
        let pixel = CameraModel::project(
            &camera,
            &base.poses()[camera_index]
                .pose()
                .project_to_camera(&far)
                .coords,
        )
        .unwrap();
        observations
            .push(BundleObservation::try_new(camera_index, points.len() - 1, pixel).unwrap());
    }
    let current = (base.poses()[1].pose().center() - base.poses()[0].pose().center()).norm();
    let with_baseline = |distance: f64| {
        BundleProblem::builder(
            base.poses().to_vec(),
            base.intrinsics().to_vec(),
            base.views().to_vec(),
            points.clone(),
            observations.clone(),
        )
        .with_gauge(Gauge::FixedBaseline {
            first: 0,
            second: 1,
            distance,
        })
        .build()
        .unwrap()
    };

    // The round-off a previous solve leaves in the baseline is not a physical scale change.
    let rounded = with_baseline(current * (1.0 + 1.0e-13));
    assert_ne!(calibrated_gauge_plan(&rounded).unwrap().scale, 1.0);
    let solution = NativeBundleAdjuster::new()
        .solve(&rounded, SolveConfig::default())
        .expect("a round-off baseline change must not refuse the solve");
    assert_eq!(solution.quarantined_points(), [points.len() - 1]);

    // A real change of the physical scale would leave the held-out point behind, so it still is.
    assert!(matches!(
        NativeBundleAdjuster::new().solve(&with_baseline(current * 1.01), SolveConfig::default()),
        Err(SolveError::Unsupported(_))
    ));
}

/// A free-gauge problem in which each pose sees four points about five units ahead, and the
/// poses other than the first also see `control`, a fixed point, when given.
fn gauge_fixture(
    poses: &[(Point3<f64>, PoseVariables)],
    control: Option<Point3<f64>>,
) -> BundleProblem {
    let camera = Camera::try_pinhole(500.0, 500.0, 320.0, 240.0).unwrap();
    let mut points = [
        (-0.5, 0.0, 5.0),
        (0.5, 0.0, 5.5),
        (0.0, 0.5, 6.0),
        (0.3, -0.4, 4.5),
    ]
    .map(|(x, y, z)| BundlePoint::try_new(Point3::new(x, y, z)).unwrap())
    .to_vec();
    points.extend(control.map(|position| BundlePoint::try_new(position).unwrap().with_fixed(true)));
    let observations = (0..poses.len())
        .flat_map(|pose| {
            (0..points.len())
                .filter(move |&point| point < 4 || pose > 0)
                .map(move |point| {
                    BundleObservation::try_new(pose, point, Point2::new(320.0, 240.0)).unwrap()
                })
        })
        .collect();
    BundleProblem::builder(
        poses
            .iter()
            .map(|&(center, variables)| {
                BundlePose::new(
                    WorldToCameraPose::from_rotation_center(Rotation3::identity(), center).unwrap(),
                    variables,
                )
            })
            .collect(),
        vec![
            BundleIntrinsic::try_new(
                CameraIntrinsics::try_new(camera, 640, 480).unwrap(),
                IntrinsicVariables::FIXED,
            )
            .unwrap(),
        ],
        views(poses.len(), |_| 0),
        points,
        observations,
    )
    .build()
    .unwrap()
}

#[test]
fn a_center_within_the_scale_margin_of_the_anchor_sets_no_scale() {
    // The scene is about five units deep, so the margin 2^-20 L is about 5e-6: a center or a
    // control 1e-8 or 0.9 margins from the anchor's coincides with it, one 1.1 margins or 1e-4
    // away does not.
    let (origin, far, side) = (
        Point3::origin(),
        Point3::new(1.0, 0.0, 0.0),
        Point3::new(0.0, 1.0, 0.0),
    );
    let (free, fixed) = (PoseVariables::FREE, PoseVariables::FIXED);
    let rotation_only = PoseVariables::FIXED.with_rotation(true);
    let native = |problem: &BundleProblem| calibrated_gauge_plan(problem).unwrap().native;
    // Place the near center or control of `build` at each distance from the anchor, the margin
    // measured on the problem itself, and check the coincident or the distinct outcome.
    let at_each_distance = |build: &dyn Fn(Point3<f64>) -> BundleProblem,
                            coincident: &dyn Fn(&BundleProblem),
                            distinct: &dyn Fn(&BundleProblem)| {
        let margin = super::gauge::scale_margin(&build(origin)).sqrt();
        for (offset, coincides) in [
            (1.0e-8, true),
            (0.9 * margin, true),
            (1.1 * margin, false),
            (1.0e-4, false),
        ] {
            let problem = build(Point3::new(offset, 0.0, 0.0));
            if coincides {
                coincident(&problem);
            } else {
                distinct(&problem);
            }
        }
    };

    // The only other free camera is too close to hold the baseline.
    at_each_distance(
        &|near| gauge_fixture(&[(origin, free), (near, free)], None),
        &|short| {
            assert!(matches!(
                calibrated_gauge_plan(short),
                Err(SolveError::Unsupported(_))
            ));
        },
        &|short| {
            assert!(matches!(
                native(short),
                ScaleGauge::FixedBaseline { camera: 1 }
            ));
        },
    );
    // A fixed center or a control that close leaves the scale to the farthest free camera;
    // beyond the margin they set it.
    at_each_distance(
        &|near| gauge_fixture(&[(origin, fixed), (near, fixed), (far, free)], None),
        &|held| {
            assert!(matches!(
                native(held),
                ScaleGauge::FixedBaseline { camera: 2 }
            ));
        },
        &|held| {
            assert!(matches!(native(held), ScaleGauge::Free));
        },
    );
    at_each_distance(
        &|near| gauge_fixture(&[(origin, fixed), (far, free), (side, free)], Some(near)),
        &|control| {
            assert!(matches!(
                native(control),
                ScaleGauge::FixedBaseline { camera: 1 }
            ));
        },
        &|control| {
            assert!(matches!(native(control), ScaleGauge::Free));
        },
    );
    // Held centers that coincide leave the rotation about them free, so the anchor is held whole
    // and the farthest free camera sets the scale. Two distinct ones leave the rotation about
    // their line free, which no mask can hold without holding a whole rotation: refused.
    at_each_distance(
        &|near| {
            gauge_fixture(
                &[(origin, rotation_only), (near, rotation_only), (far, free)],
                None,
            )
        },
        &|centers| {
            let plan = calibrated_gauge_plan(centers).unwrap();
            assert_eq!(plan.pose_masks[0], PoseVariables::FIXED);
            assert!(matches!(
                plan.native,
                ScaleGauge::FixedBaseline { camera: 2 }
            ));
        },
        &|centers| {
            assert!(matches!(
                calibrated_gauge_plan(centers),
                Err(SolveError::Unsupported(_))
            ));
        },
    );
    // A third held center within the margin of their line still leaves that rotation free; one
    // beyond it fixes the rotation, and the distinct centers the scale, with the anchor's rotation
    // free.
    at_each_distance(
        &|near| {
            gauge_fixture(
                &[
                    (origin, rotation_only),
                    (far, rotation_only),
                    (Point3::new(0.5, near.x, 0.0), rotation_only),
                ],
                None,
            )
        },
        &|centers| {
            assert!(matches!(
                calibrated_gauge_plan(centers),
                Err(SolveError::Unsupported(_))
            ));
        },
        &|centers| {
            let plan = calibrated_gauge_plan(centers).unwrap();
            assert_eq!(plan.pose_masks[0], rotation_only);
            assert!(matches!(plan.native, ScaleGauge::Free));
        },
    );
    // A known rotation fixes the frame whatever the held centers: a translation-only pose next to
    // two held centers.
    let translation_only = PoseVariables::FIXED.with_translation(true);
    let known = gauge_fixture(
        &[
            (origin, rotation_only),
            (far, rotation_only),
            (side, translation_only),
        ],
        None,
    );
    let plan = calibrated_gauge_plan(&known).unwrap();
    assert_eq!(plan.pose_masks[0], rotation_only);
    assert!(matches!(plan.native, ScaleGauge::Free));
}
