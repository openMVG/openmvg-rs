// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Small, independently projected scenes for the supported native BA contract.
//!
//! Expected measurements use the Brown/pinhole equations below, rather than the
//! camera implementation used by the solver. Recovery checks use known world
//! geometry; a decreasing reported objective alone does not satisfy these tests.

use nalgebra::{Matrix2x3, Matrix3, Point2, Point3, Rotation3, Vector2, Vector3};
use openmvg_ba::{
    BundleAdjuster, BundleIntrinsic, BundleObservation, BundlePoint, BundlePose, BundleProblem,
    BundleView, ConvergenceReason, Gauge, IntrinsicVariables, LinearSolver, NativeBundleAdjuster,
    Observability, PoseVariables, ResidualScale, ResidualSpace, RobustLoss, Solution,
    SolutionError, SolveConfig, SolveError, SolveStatus,
};
use openmvg_core::{
    camera::{
        BrownConradyCamera, Camera, FisheyeCamera, FisheyeDistortion, PinholeCamera,
        RadialDistortion, SphericalCamera, TangentialDistortion,
    },
    model::{CameraIntrinsics, WorldToCameraPose},
};

const WORLD_TOLERANCE: f64 = 2.0e-5;
const ROTATION_TOLERANCE: f64 = 5.0e-6;

#[derive(Clone, Copy)]
struct Calibration {
    fx: f64,
    fy: f64,
    cx: f64,
    cy: f64,
    k1: f64,
    k2: f64,
    k3: f64,
    p1: f64,
    p2: f64,
}

impl Calibration {
    const PINHOLE: Self = Self {
        fx: 620.0,
        fy: 710.0,
        cx: 320.0,
        cy: 240.0,
        k1: 0.0,
        k2: 0.0,
        k3: 0.0,
        p1: 0.0,
        p2: 0.0,
    };

    const BROWN: Self = Self {
        k1: -0.055,
        k2: 0.008,
        k3: 0.018,
        p1: 0.0012,
        p2: -0.0008,
        ..Self::PINHOLE
    };

    fn camera(self, brown: bool) -> Camera {
        let pinhole = PinholeCamera::try_new(self.fx, self.fy, self.cx, self.cy).unwrap();
        if brown {
            Camera::BrownConrady(
                BrownConradyCamera::try_new(
                    pinhole,
                    RadialDistortion::K1K2K3(self.k1, self.k2, self.k3),
                    TangentialDistortion::P1P2(self.p1, self.p2),
                )
                .unwrap(),
            )
        } else {
            Camera::Pinhole(pinhole)
        }
    }

    // Independent normalized-coordinate Brown projection in image pixels.
    fn project(self, pose: &WorldToCameraPose, point: &Point3<f64>) -> Point2<f64> {
        let camera_point = pose.rotation().matrix() * (point - pose.center());
        assert!(
            camera_point.z > 0.0,
            "fixture point must be in front of the camera"
        );
        let x = camera_point.x / camera_point.z;
        let y = camera_point.y / camera_point.z;
        let r2 = x * x + y * y;
        let radial = 1.0 + self.k1 * r2 + self.k2 * r2 * r2 + self.k3 * r2 * r2 * r2;
        let distorted_x = x * radial + 2.0 * self.p1 * x * y + self.p2 * (r2 + 2.0 * x * x);
        let distorted_y = y * radial + self.p1 * (r2 + 2.0 * y * y) + 2.0 * self.p2 * x * y;
        Point2::new(
            self.fx * distorted_x + self.cx,
            self.fy * distorted_y + self.cy,
        )
    }
}

fn truth_poses() -> Vec<WorldToCameraPose> {
    [
        (Point3::new(0.35, -0.20, 0.15), (0.03, -0.05, 0.02)),
        (Point3::new(1.45, 0.12, 0.32), (-0.02, 0.07, -0.03)),
        (Point3::new(-0.50, 0.90, -0.08), (0.04, 0.02, 0.05)),
    ]
    .into_iter()
    .map(|(center, (rx, ry, rz))| {
        WorldToCameraPose::from_rotation_center(Rotation3::from_euler_angles(rx, ry, rz), center)
            .unwrap()
    })
    .collect()
}

fn truth_points() -> Vec<Point3<f64>> {
    (0..12)
        .map(|index| {
            let i = index as f64;
            Point3::new(
                1.30 * (0.83 * i + 0.2).sin(),
                0.85 * (1.17 * i - 0.3).cos(),
                4.4 + 0.12 * i + 0.35 * (0.51 * i).sin(),
            )
        })
        .collect()
}

fn perturb_pose(
    truth: &WorldToCameraPose,
    variables: PoseVariables,
    index: usize,
) -> WorldToCameraPose {
    let i = index as f64 + 1.0;
    let rotation = if variables.rotation() {
        Rotation3::from_euler_angles(0.009 * i, -0.007 * i, 0.006 * i) * truth.rotation()
    } else {
        *truth.rotation()
    };
    let center = if variables.translation() {
        truth.center() + Vector3::new(0.035 * i, -0.022 * i, 0.018 * i)
    } else {
        *truth.center()
    };
    WorldToCameraPose::from_rotation_center(rotation, center).unwrap()
}

fn perturb_points(points: &[Point3<f64>]) -> Vec<Point3<f64>> {
    points
        .iter()
        .enumerate()
        .map(|(index, point)| {
            let i = index as f64;
            point + Vector3::new(0.028 * (i + 0.4).sin(), -0.022 * (i + 0.7).cos(), 0.035)
        })
        .collect()
}

fn observations(
    calibration: Calibration,
    poses: &[WorldToCameraPose],
    points: &[Point3<f64>],
) -> Vec<BundleObservation> {
    points
        .iter()
        .enumerate()
        .flat_map(|(point_id, point)| {
            poses.iter().enumerate().map(move |(pose_id, pose)| {
                BundleObservation::try_new(pose_id, point_id, calibration.project(pose, point))
                    .unwrap()
            })
        })
        .collect()
}

/// [`observations`] moved by a deterministic pixel noise of up to `amplitude` on each axis, so
/// that the minimum leaves the truth and keeps a positive objective.
fn noisy_observations(
    calibration: Calibration,
    poses: &[WorldToCameraPose],
    points: &[Point3<f64>],
    amplitude: f64,
) -> Vec<BundleObservation> {
    let exact = observations(calibration, poses, points);
    (exact.into_iter().enumerate())
        .map(|(index, row)| {
            let i = index as f64;
            let noise = amplitude * Vector2::new((1.7 * i).sin(), (2.3 * i).cos());
            BundleObservation::try_new(row.view(), row.point(), row.pixel() + noise).unwrap()
        })
        .collect()
}

/// One view per pose, each through intrinsic `intrinsic(pose)`: view `pose` is taken from pose
/// `pose`.
fn views_per_pose(count: usize, intrinsic: impl Fn(usize) -> usize) -> Vec<BundleView> {
    (0..count)
        .map(|pose| BundleView::new(pose, intrinsic(pose)))
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn problem(
    calibration: Calibration,
    brown: bool,
    poses: Vec<WorldToCameraPose>,
    masks: &[PoseVariables],
    points: Vec<Point3<f64>>,
    fixed_points: bool,
    observations: Vec<BundleObservation>,
    gauge: Gauge,
) -> BundleProblem {
    assert_eq!(poses.len(), masks.len());
    let views = views_per_pose(poses.len(), |_| 0);
    BundleProblem::builder(
        poses
            .into_iter()
            .zip(masks.iter().copied())
            .map(|(pose, mask)| BundlePose::new(pose, mask))
            .collect(),
        vec![
            BundleIntrinsic::try_new(
                CameraIntrinsics::try_new(calibration.camera(brown), 640, 480)
                    .unwrap()
                    .with_fixed(true),
                IntrinsicVariables::FIXED,
            )
            .unwrap(),
        ],
        views,
        points
            .into_iter()
            .map(|point| {
                BundlePoint::try_new(point)
                    .unwrap()
                    .with_fixed(fixed_points)
            })
            .collect(),
        observations,
    )
    .with_robust_loss(RobustLoss::Squared)
    .with_gauge(gauge)
    .build()
    .unwrap()
}

fn solve_config(linear_solver: LinearSolver) -> SolveConfig {
    SolveConfig::default()
        .with_max_iterations(100)
        .with_function_tolerance(1.0e-12)
        .with_gradient_tolerance(1.0e-11)
        .with_parameter_tolerance(1.0e-11)
        .with_linear_solver(linear_solver)
}

fn solve(problem: &BundleProblem, calibration: Calibration) -> Solution {
    solve_with_linear_solver(problem, calibration, LinearSolver::Direct)
}

fn solve_with_linear_solver(
    problem: &BundleProblem,
    calibration: Calibration,
    linear_solver: LinearSolver,
) -> Solution {
    let config = solve_config(linear_solver);
    let solution = NativeBundleAdjuster::new()
        .solve(problem, config)
        .unwrap_or_else(|error| panic!("valid native capability fixture was refused: {error}"));
    solution.audit_for_commit(problem, &config).unwrap();
    assert_eq!(
        solution.intrinsics()[0],
        *problem.intrinsics()[0].intrinsics()
    );
    assert!(solution.quarantined_points().is_empty());
    assert_eq!(
        solution.report().observation_count(),
        Some(problem.observations().len())
    );

    let squared: f64 = problem
        .observations()
        .iter()
        .map(|observation| {
            let pose = &solution.poses()[problem.views()[observation.view()].pose()];
            let point = &solution.points()[observation.point()];
            match problem.residual_space() {
                ResidualSpace::Pixels => {
                    (calibration.project(pose, point) - observation.pixel()).norm_squared()
                }
                ResidualSpace::Angular => {
                    // Independent pinhole bearing equation for the angular fixture.
                    assert_eq!(
                        [
                            calibration.k1,
                            calibration.k2,
                            calibration.k3,
                            calibration.p1,
                            calibration.p2
                        ],
                        [0.0; 5],
                    );
                    let measured = Vector3::new(
                        (observation.pixel().x - calibration.cx) / calibration.fx,
                        (observation.pixel().y - calibration.cy) / calibration.fy,
                        1.0,
                    )
                    .normalize();
                    let predicted =
                        (pose.rotation().matrix() * (point - pose.center())).normalize();
                    let angle = measured
                        .cross(&predicted)
                        .norm()
                        .atan2(measured.dot(&predicted));
                    angle * angle
                }
                _ => panic!("this fixture needs an independently defined residual domain"),
            }
        })
        .sum();
    let rmse = (squared / problem.observations().len() as f64).sqrt();
    let tolerance = match problem.residual_space() {
        ResidualSpace::Angular => 2.0e-7,
        _ => 2.0e-5,
    };
    assert!(rmse < tolerance, "independent residual RMSE is {rmse}");
    assert!(
        (solution.report().final_rmse() - rmse).abs() < 1.0e-10,
        "reported RMSE does not describe the independent residuals"
    );
    assert!(
        (solution.report().final_objective() - 0.5 * squared).abs() < 1.0e-9,
        "reported objective does not describe the independent squared loss"
    );
    solution
}

fn assert_pose_recovered(actual: &WorldToCameraPose, expected: &WorldToCameraPose) {
    let center_error = (actual.center() - expected.center()).norm();
    let rotation_error = (actual.rotation().matrix() - expected.rotation().matrix()).norm();
    assert!(
        center_error < WORLD_TOLERANCE,
        "center error is {center_error}"
    );
    assert!(
        rotation_error < ROTATION_TOLERANCE,
        "rotation matrix error is {rotation_error}"
    );
}

fn assert_points_recovered(actual: &[Point3<f64>], expected: &[Point3<f64>]) {
    assert_eq!(actual.len(), expected.len());
    for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        let error = (actual - expected).norm();
        assert!(error < WORLD_TOLERANCE, "point {index} error is {error}");
    }
}

fn assert_rotation_bits_equal(actual: &WorldToCameraPose, expected: &WorldToCameraPose) {
    for (actual, expected) in actual
        .rotation()
        .matrix()
        .iter()
        .zip(expected.rotation().matrix().iter())
    {
        assert_eq!(
            actual.to_bits(),
            expected.to_bits(),
            "a held rotation changed"
        );
    }
}

fn assert_center_bits_equal(actual: &WorldToCameraPose, expected: &WorldToCameraPose) {
    for (actual, expected) in actual
        .center()
        .coords
        .iter()
        .zip(expected.center().coords.iter())
    {
        assert_eq!(
            actual.to_bits(),
            expected.to_bits(),
            "a held center changed"
        );
    }
}

fn controls_problem(
    calibration: Calibration,
    brown: bool,
    masks: &[PoseVariables],
) -> BundleProblem {
    let mut poses = truth_poses();
    poses.truncate(masks.len());
    let points = truth_points()[..8].to_vec();
    let observations = observations(calibration, &poses, &points);
    let initial = poses
        .iter()
        .zip(masks)
        .enumerate()
        .map(|(index, (pose, &mask))| perturb_pose(pose, mask, index))
        .collect();
    problem(
        calibration,
        brown,
        initial,
        masks,
        points,
        true,
        observations,
        Gauge::Free,
    )
}

#[test]
fn fixed_brown_pixels_recover_metric_geometry_without_changing_calibration() {
    let truth = truth_poses();
    let points = truth_points();
    let masks = [
        PoseVariables::FIXED,
        PoseVariables::FREE,
        PoseVariables::FREE,
    ];
    let mut initial: Vec<_> = truth
        .iter()
        .enumerate()
        .map(|(index, pose)| perturb_pose(pose, masks[index], index))
        .collect();
    // Start pose 1 at its true center, so the start already has the requested baseline distance
    // and the adjuster does not rescale it.
    initial[1] =
        WorldToCameraPose::from_rotation_center(*initial[1].rotation(), *truth[1].center())
            .unwrap();
    let distance = (truth[1].center() - truth[0].center()).norm();
    let input = problem(
        Calibration::BROWN,
        true,
        initial,
        &masks,
        perturb_points(&points),
        false,
        observations(Calibration::BROWN, &truth, &points),
        Gauge::FixedBaseline {
            first: 0,
            second: 1,
            distance,
        },
    );
    let output = solve(&input, Calibration::BROWN);
    for (actual, expected) in output.poses().iter().zip(&truth) {
        assert_pose_recovered(actual, expected);
    }
    assert_points_recovered(output.points(), &points);
    assert_rotation_bits_equal(&output.poses()[0], input.poses()[0].pose());
    assert_center_bits_equal(&output.poses()[0], input.poses()[0].pose());
    let returned_distance = (output.poses()[1].center() - output.poses()[0].center()).norm();
    assert!((returned_distance - distance).abs() < 1.0e-10);
}

#[test]
fn fixed_world_controls_optimize_every_free_pose() {
    let masks = [PoseVariables::FREE; 3];
    let input = controls_problem(Calibration::PINHOLE, false, &masks);
    let output = solve(&input, Calibration::PINHOLE);
    for (actual, expected) in output.poses().iter().zip(truth_poses()) {
        assert_pose_recovered(actual, &expected);
    }
    assert_eq!(output.points(), &truth_points()[..8]);
    assert!((output.poses()[0].center() - input.poses()[0].pose().center()).norm() > 0.02);
    assert!(
        (output.poses()[0].rotation().matrix() - input.poses()[0].pose().rotation().matrix())
            .norm()
            > 0.005,
        "world controls must not make camera zero an implicit fixed rotation"
    );
}

#[test]
fn fixed_world_controls_allow_single_view_and_unused_inventory() {
    let mut truth = truth_poses();
    truth.truncate(2);
    let points = truth_points();
    let measured: Vec<_> = points
        .iter()
        .enumerate()
        .map(|(point, position)| {
            let view = point / 6;
            BundleObservation::try_new(
                view,
                point,
                Calibration::PINHOLE.project(&truth[view], position),
            )
            .unwrap()
        })
        .collect();
    let masks = [PoseVariables::FREE; 2];
    let initial = truth
        .iter()
        .enumerate()
        .map(|(index, pose)| perturb_pose(pose, masks[index], index))
        .collect::<Vec<_>>();
    let plain = problem(
        Calibration::PINHOLE,
        false,
        initial.clone(),
        &masks,
        points.clone(),
        true,
        measured.clone(),
        Gauge::Free,
    );
    let inventory = Point3::new(3.0, -2.0, 8.0);
    let mut with_inventory = points;
    with_inventory.push(inventory);
    let input = problem(
        Calibration::PINHOLE,
        false,
        initial,
        &masks,
        with_inventory,
        true,
        measured,
        Gauge::Free,
    );
    let plain_output = solve(&plain, Calibration::PINHOLE);
    let output = solve(&input, Calibration::PINHOLE);
    for ((actual, without_inventory), expected) in
        output.poses().iter().zip(plain_output.poses()).zip(&truth)
    {
        assert_pose_recovered(actual, expected);
        assert!((actual.center() - without_inventory.center()).norm() < 1.0e-8);
        assert!(
            (actual.rotation().matrix() - without_inventory.rotation().matrix()).norm() < 1.0e-8
        );
    }
    assert_eq!(output.points().last(), Some(&inventory));
    assert_eq!(
        output.report().observation_count(),
        plain_output.report().observation_count()
    );
    assert_eq!(
        output.report().diagnostics().observability(),
        plain_output.report().diagnostics().observability()
    );
}

#[test]
fn mixed_pose_masks_preserve_rotations_and_camera_centers() {
    let masks = [
        PoseVariables::FREE,
        PoseVariables::FIXED.with_translation(true),
        PoseVariables::FIXED.with_rotation(true),
    ];
    let input = controls_problem(Calibration::PINHOLE, false, &masks);
    let output = solve(&input, Calibration::PINHOLE);
    for (actual, expected) in output.poses().iter().zip(truth_poses()) {
        assert_pose_recovered(actual, &expected);
    }
    assert_eq!(output.points(), &truth_points()[..8]);
    assert_rotation_bits_equal(&output.poses()[1], input.poses()[1].pose());
    assert_center_bits_equal(&output.poses()[2], input.poses()[2].pose());
    assert!(
        (output.poses()[2].translation() - input.poses()[2].pose().translation()).norm() > 0.005,
        "rotation-only refinement holds C, so t = -R*C must be allowed to change"
    );
}

#[test]
fn two_camera_fixed_controls_use_general_native_formulation() {
    let masks = [PoseVariables::FREE; 2];
    let input = controls_problem(Calibration::PINHOLE, false, &masks);
    let output = solve(&input, Calibration::PINHOLE);
    for (actual, expected) in output.poses().iter().zip(truth_poses().into_iter().take(2)) {
        assert_pose_recovered(actual, &expected);
    }
    assert_eq!(output.points(), &truth_points()[..8]);
}

#[test]
fn two_camera_points_only_recover_known_world_geometry() {
    let mut truth = truth_poses();
    truth.truncate(2);
    let points = truth_points();
    let masks = [PoseVariables::FIXED; 2];
    let input = problem(
        Calibration::PINHOLE,
        false,
        truth.clone(),
        &masks,
        perturb_points(&points),
        false,
        observations(Calibration::PINHOLE, &truth, &points),
        Gauge::Free,
    );
    let output = solve(&input, Calibration::PINHOLE);
    assert_points_recovered(output.points(), &points);
    for (actual, expected) in output.poses().iter().zip(&truth) {
        assert_rotation_bits_equal(actual, expected);
        assert_center_bits_equal(actual, expected);
    }
}

#[test]
fn fixed_brown_controls_with_known_rotations_keep_world_frame() {
    let masks = [PoseVariables::FIXED.with_translation(true); 3];
    let input = controls_problem(Calibration::BROWN, true, &masks);
    let output = solve(&input, Calibration::BROWN);
    for (index, (actual, expected)) in output.poses().iter().zip(truth_poses()).enumerate() {
        assert_pose_recovered(actual, &expected);
        assert_rotation_bits_equal(actual, input.poses()[index].pose());
    }
    assert_eq!(output.points(), &truth_points()[..8]);
}

#[test]
fn known_rotation_does_not_lock_another_free_camera_rotation() {
    let truth = truth_poses();
    let points = truth_points();
    let masks = [
        PoseVariables::FREE,
        PoseVariables::FIXED.with_translation(true),
        PoseVariables::FREE,
    ];
    let initial = truth
        .iter()
        .enumerate()
        .map(|(index, pose)| perturb_pose(pose, masks[index], index))
        .collect();
    let input = problem(
        Calibration::PINHOLE,
        false,
        initial,
        &masks,
        perturb_points(&points),
        false,
        observations(Calibration::PINHOLE, &truth, &points),
        Gauge::Free,
    );
    let output = solve(&input, Calibration::PINHOLE);
    assert_rotation_bits_equal(&output.poses()[1], input.poses()[1].pose());
    for (actual, expected) in output.poses().iter().zip(&truth) {
        let error = (actual.rotation().matrix() - expected.rotation().matrix()).norm();
        assert!(
            error < ROTATION_TOLERANCE,
            "observable world rotation error is {error}"
        );
    }
    // The known rotation removes rotational gauge. Only positive scale and
    // translation are removed when comparing the reconstructed world geometry.
    let estimated_mean = output
        .poses()
        .iter()
        .map(|pose| pose.center().coords)
        .sum::<Vector3<f64>>()
        / 3.0;
    let truth_mean = truth
        .iter()
        .map(|pose| pose.center().coords)
        .sum::<Vector3<f64>>()
        / 3.0;
    let numerator: f64 = output
        .poses()
        .iter()
        .zip(&truth)
        .map(|(actual, expected)| {
            (actual.center().coords - estimated_mean).dot(&(expected.center().coords - truth_mean))
        })
        .sum();
    let denominator: f64 = output
        .poses()
        .iter()
        .map(|pose| (pose.center().coords - estimated_mean).norm_squared())
        .sum();
    let scale = numerator / denominator;
    assert!(scale.is_finite() && scale > 0.0);
    let translation = truth_mean - scale * estimated_mean;
    for (actual, expected) in output.poses().iter().zip(&truth) {
        let error =
            (scale * actual.center().coords + translation - expected.center().coords).norm();
        assert!(
            error < WORLD_TOLERANCE,
            "center error after scale/translation is {error}"
        );
    }
    for (actual, expected) in output.points().iter().zip(&points) {
        let error = (scale * actual.coords + translation - expected.coords).norm();
        assert!(
            error < WORLD_TOLERANCE,
            "point error after scale/translation is {error}"
        );
    }
}

fn assert_scale_translation_geometry(
    output: &Solution,
    truth: &[WorldToCameraPose],
    points: &[Point3<f64>],
) {
    assert_eq!(output.poses().len(), truth.len());
    let count = truth.len() as f64;
    let estimated_mean = output
        .poses()
        .iter()
        .map(|pose| pose.center().coords)
        .sum::<Vector3<f64>>()
        / count;
    let truth_mean = truth
        .iter()
        .map(|pose| pose.center().coords)
        .sum::<Vector3<f64>>()
        / count;
    let numerator: f64 = output
        .poses()
        .iter()
        .zip(truth)
        .map(|(actual, expected)| {
            (actual.center().coords - estimated_mean).dot(&(expected.center().coords - truth_mean))
        })
        .sum();
    let denominator: f64 = output
        .poses()
        .iter()
        .map(|pose| (pose.center().coords - estimated_mean).norm_squared())
        .sum();
    let scale = numerator / denominator;
    assert!(scale.is_finite() && scale > 0.0);
    let translation = truth_mean - scale * estimated_mean;
    for (actual, expected) in output.poses().iter().zip(truth) {
        assert!(
            (scale * actual.center().coords + translation - expected.center().coords).norm()
                < WORLD_TOLERANCE
        );
    }
    for (actual, expected) in output.points().iter().zip(points) {
        assert!((scale * actual.coords + translation - expected.coords).norm() < WORLD_TOLERANCE);
    }
}

#[test]
fn angular_controls_support_mixed_pose_masks() {
    let masks = [
        PoseVariables::FREE,
        PoseVariables::FIXED.with_translation(true),
        PoseVariables::FIXED.with_rotation(true),
    ];
    let pixels = controls_problem(Calibration::PINHOLE, false, &masks);
    let input = BundleProblem::builder(
        pixels.poses().to_vec(),
        pixels.intrinsics().to_vec(),
        pixels.views().to_vec(),
        pixels.points().to_vec(),
        pixels.observations().to_vec(),
    )
    .with_residual_space(ResidualSpace::Angular)
    .with_robust_loss(RobustLoss::Squared)
    .with_gauge(Gauge::Free)
    .build()
    .unwrap();
    let output = solve(&input, Calibration::PINHOLE);
    for (actual, expected) in output.poses().iter().zip(truth_poses()) {
        assert_pose_recovered(actual, &expected);
    }
    assert_eq!(output.points(), &truth_points()[..8]);
    assert_rotation_bits_equal(&output.poses()[1], input.poses()[1].pose());
    assert_center_bits_equal(&output.poses()[2], input.poses()[2].pose());
}

#[test]
fn insufficient_world_controls_do_not_certify_hidden_anchor() {
    let truth = truth_poses();
    let points = truth_points();
    let masks = [PoseVariables::FREE; 3];
    let initial = truth
        .iter()
        .enumerate()
        .map(|(index, pose)| perturb_pose(pose, masks[index], index))
        .collect();
    let mut initial_points = perturb_points(&points);
    initial_points[0] = points[0];
    let unconstrained = problem(
        Calibration::PINHOLE,
        false,
        initial,
        &masks,
        initial_points,
        false,
        observations(Calibration::PINHOLE, &truth, &points),
        Gauge::Free,
    );
    let fixed = unconstrained
        .points()
        .iter()
        .enumerate()
        .map(|(index, point)| {
            BundlePoint::try_new(*point.position())
                .unwrap()
                .with_fixed(index == 0)
        })
        .collect();
    let input = BundleProblem::builder(
        unconstrained.poses().to_vec(),
        unconstrained.intrinsics().to_vec(),
        unconstrained.views().to_vec(),
        fixed,
        unconstrained.observations().to_vec(),
    )
    .with_robust_loss(RobustLoss::Squared)
    .with_gauge(Gauge::Free)
    .build()
    .unwrap();
    let config = solve_config(LinearSolver::Direct);
    // One fixed point leaves four continuous similarity directions. A hidden
    // full-pose anchor could instead remove observable axes and fake a certificate.
    match NativeBundleAdjuster::new().solve(&input, config) {
        Ok(output) => {
            assert_eq!(
                output.report().diagnostics().observability(),
                Observability::RankDeficient
            );
            assert!(output.audit_for_commit(&input, &config).is_err());
            assert_eq!(output.points()[0], points[0]);
        }
        Err(SolveError::Numerical(_)) => {}
        Err(error) => panic!("insufficient controls need a numerical/rank refusal, got {error}"),
    }
}

#[test]
fn inactive_survey_inventory_preserves_extreme_values_and_active_solution() {
    let masks = [PoseVariables::FREE; 3];
    let plain = controls_problem(Calibration::PINHOLE, false, &masks);
    let inventory_pose = WorldToCameraPose::from_rotation_center(
        Rotation3::from_euler_angles(0.12, -0.18, 0.09),
        Point3::new(1.0e300, -1.0e300, 1.0e300),
    )
    .unwrap();
    let mut poses = plain.poses().to_vec();
    // The inventory pose is fixed: a free pose that no observation sees would leave the camera
    // system rank deficient.
    poses.push(BundlePose::new(
        inventory_pose.clone(),
        PoseVariables::FIXED,
    ));
    let inventory_points = [
        Point3::new(1.0e300, -1.0e300, 1.0e300),
        Point3::new(-1.0e300, 1.0e300, -1.0e300),
    ];
    let mut points = plain.points().to_vec();
    points.extend(
        inventory_points
            .into_iter()
            .map(|point| BundlePoint::try_new(point).unwrap().with_fixed(true)),
    );
    let input = BundleProblem::builder(
        poses,
        plain.intrinsics().to_vec(),
        plain.views().to_vec(),
        points,
        plain.observations().to_vec(),
    )
    .with_robust_loss(RobustLoss::Squared)
    .with_gauge(Gauge::Free)
    .build()
    .unwrap();
    let reference = solve(&plain, Calibration::PINHOLE);
    let output = solve(&input, Calibration::PINHOLE);
    for (actual, expected) in output.poses()[..3].iter().zip(reference.poses()) {
        assert!((actual.center() - expected.center()).norm() < 1.0e-8);
        assert!((actual.rotation().matrix() - expected.rotation().matrix()).norm() < 1.0e-8);
    }
    assert_rotation_bits_equal(&output.poses()[3], &inventory_pose);
    assert_center_bits_equal(&output.poses()[3], &inventory_pose);
    for (actual, expected) in output.points()[8..].iter().zip(inventory_points) {
        for (actual, expected) in actual.coords.iter().zip(expected.coords.iter()) {
            assert_eq!(actual.to_bits(), expected.to_bits());
        }
    }
    assert_eq!(
        output.report().observation_count(),
        reference.report().observation_count()
    );
    assert_eq!(
        output.report().diagnostics().observability(),
        reference.report().diagnostics().observability()
    );
}

#[test]
fn unused_variable_intrinsics_do_not_change_a_two_view_solve() {
    let mut truth = truth_poses();
    truth.truncate(2);
    let points = truth_points();
    let masks = [PoseVariables::FIXED, PoseVariables::FREE];
    let initial = truth
        .iter()
        .enumerate()
        .map(|(index, pose)| perturb_pose(pose, masks[index], index))
        .collect();
    let plain = problem(
        Calibration::PINHOLE,
        false,
        initial,
        &masks,
        perturb_points(&points),
        false,
        observations(Calibration::PINHOLE, &truth, &points),
        Gauge::Free,
    );
    let unused = CameraIntrinsics::try_new(
        Camera::try_pinhole(1120.0, 970.0, 111.0, 222.0).unwrap(),
        640,
        480,
    )
    .unwrap();
    let mut intrinsics = plain.intrinsics().to_vec();
    intrinsics.push(
        BundleIntrinsic::try_new(unused.clone(), IntrinsicVariables::FIXED.with_focal(true))
            .unwrap(),
    );
    let input = BundleProblem::builder(
        plain.poses().to_vec(),
        intrinsics,
        plain.views().to_vec(),
        plain.points().to_vec(),
        plain.observations().to_vec(),
    )
    .with_robust_loss(RobustLoss::Squared)
    .with_gauge(Gauge::Free)
    .build()
    .unwrap();
    let reference = solve(&plain, Calibration::PINHOLE);
    let output = solve(&input, Calibration::PINHOLE);
    assert_eq!(output.intrinsics()[1], unused);
    assert_eq!(output.report().unconstrained_intrinsics(), &[1]);
    assert_rotation_bits_equal(&output.poses()[0], plain.poses()[0].pose());
    assert_center_bits_equal(&output.poses()[0], plain.poses()[0].pose());
    for (actual, expected) in output.poses().iter().zip(&truth) {
        assert!(
            (actual.rotation().matrix() - expected.rotation().matrix()).norm() < ROTATION_TOLERANCE
        );
    }
    assert_scale_translation_geometry(&output, &truth, &points);
    for (actual, expected) in output.poses().iter().zip(reference.poses()) {
        assert!((actual.center() - expected.center()).norm() < 1.0e-8);
        assert!((actual.rotation().matrix() - expected.rotation().matrix()).norm() < 1.0e-8);
    }
}

#[test]
fn mixed_controls_direct_and_iterative_agree_on_geometry() {
    let masks = [
        PoseVariables::FREE,
        PoseVariables::FIXED.with_translation(true),
        PoseVariables::FIXED.with_rotation(true),
    ];
    let input = controls_problem(Calibration::PINHOLE, false, &masks);
    let direct = solve_with_linear_solver(&input, Calibration::PINHOLE, LinearSolver::Direct);
    let iterative = solve_with_linear_solver(&input, Calibration::PINHOLE, LinearSolver::Iterative);
    for ((actual, reference), expected) in iterative
        .poses()
        .iter()
        .zip(direct.poses())
        .zip(truth_poses())
    {
        assert_pose_recovered(actual, &expected);
        assert!((actual.center() - reference.center()).norm() < 1.0e-6);
        assert!((actual.rotation().matrix() - reference.rotation().matrix()).norm() < 1.0e-6);
    }
    assert_eq!(iterative.points(), direct.points());
    assert_rotation_bits_equal(&iterative.poses()[1], input.poses()[1].pose());
    assert_center_bits_equal(&iterative.poses()[2], input.poses()[2].pose());
}

#[test]
fn single_camera_world_controls_recover_the_free_pose() {
    let truth = vec![truth_poses()[0].clone()];
    let points = truth_points()[..6].to_vec();
    let masks = [PoseVariables::FREE];
    let initial = vec![perturb_pose(&truth[0], masks[0], 0)];
    let input = problem(
        Calibration::PINHOLE,
        false,
        initial,
        &masks,
        points.clone(),
        true,
        observations(Calibration::PINHOLE, &truth, &points),
        Gauge::Free,
    );
    let output = solve(&input, Calibration::PINHOLE);
    assert_eq!(output.poses().len(), 1);
    assert_pose_recovered(&output.poses()[0], &truth[0]);
    assert_eq!(output.points(), points.as_slice());
    assert_eq!(
        output.report().diagnostics().observability(),
        Observability::FullRank
    );
    assert!((output.poses()[0].center() - input.poses()[0].pose().center()).norm() > 0.02);
    assert!(
        (output.poses()[0].rotation().matrix() - input.poses()[0].pose().rotation().matrix())
            .norm()
            > 0.005,
        "the sole free pose must not become an implicit fixed camera zero"
    );
}

#[test]
fn two_fixed_poses_triangulate_one_free_point_with_rank_three() {
    let mut truth = truth_poses();
    truth.truncate(2);
    let points = vec![truth_points()[4]];
    let masks = [PoseVariables::FIXED; 2];

    // Independent point information: d(pixel)/d(X_world) = d(pixel)/d(X_cam) * R.
    // Two separated fixed cameras give this point three well-observed coordinates.
    let mut information = Matrix3::zeros();
    for pose in &truth {
        let q = pose.rotation().matrix() * (points[0] - pose.center());
        let inverse_z = 1.0 / q.z;
        let camera_jacobian = Matrix2x3::new(
            Calibration::PINHOLE.fx * inverse_z,
            0.0,
            -Calibration::PINHOLE.fx * q.x * inverse_z * inverse_z,
            0.0,
            Calibration::PINHOLE.fy * inverse_z,
            -Calibration::PINHOLE.fy * q.y * inverse_z * inverse_z,
        );
        let world_jacobian = camera_jacobian * pose.rotation().matrix();
        information += world_jacobian.transpose() * world_jacobian;
    }
    let eigenvalues = information.symmetric_eigenvalues();
    assert!(
        eigenvalues.min() > 1.0e-4 * eigenvalues.max(),
        "fixture point must have rank-three information"
    );

    let input = problem(
        Calibration::PINHOLE,
        false,
        truth.clone(),
        &masks,
        perturb_points(&points),
        false,
        observations(Calibration::PINHOLE, &truth, &points),
        Gauge::Free,
    );
    let output = solve(&input, Calibration::PINHOLE);
    assert_eq!(output.points().len(), 1);
    assert_points_recovered(output.points(), &points);
    assert!((output.points()[0] - input.points()[0].position()).norm() > 0.01);
    for (actual, expected) in output.poses().iter().zip(&truth) {
        assert_rotation_bits_equal(actual, expected);
        assert_center_bits_equal(actual, expected);
    }
}

#[test]
fn shared_physical_poses_use_each_observations_fixed_lens_and_keep_distinct_pose_identity() {
    let calibrations = [
        Calibration::PINHOLE,
        Calibration {
            fx: 740.0,
            fy: 680.0,
            cx: 300.0,
            cy: 250.0,
            ..Calibration::BROWN
        },
    ];
    let truth = [
        Point3::origin(),
        Point3::new(1.0, 0.1, 0.2),
        Point3::new(-0.4, 0.6, -0.1),
    ]
    .map(|center| WorldToCameraPose::from_rotation_center(Rotation3::identity(), center).unwrap());
    let same_initial =
        WorldToCameraPose::from_rotation_center(Rotation3::identity(), Point3::new(0.3, 0.05, 0.1))
            .unwrap();
    let initial = [truth[0].clone(), same_initial.clone(), same_initial];
    assert_eq!(
        initial[1], initial[2],
        "equal values still name two physical pose blocks"
    );
    let points = truth_points()[..8].to_vec();
    let observations = points
        .iter()
        .enumerate()
        .flat_map(|(point, position)| {
            truth.iter().enumerate().flat_map(move |(pose, physical)| {
                calibrations
                    .into_iter()
                    .enumerate()
                    .map(move |(intrinsic, calibration)| {
                        // View `2 * pose + intrinsic` is pose `pose` seen through `intrinsic`.
                        BundleObservation::try_new(
                            2 * pose + intrinsic,
                            point,
                            calibration.project(physical, position),
                        )
                        .unwrap()
                    })
            })
        })
        .collect::<Vec<_>>();

    // The first lens alone resolves all three center coordinates of each
    // pose: J_C=-d(pixel)/d(X_cam) for these identity rotations and fixed controls.
    for physical in &truth {
        let mut information = Matrix3::zeros();
        for point in &points {
            let q = point - physical.center();
            let z_inverse = q.z.recip();
            let j = Matrix2x3::new(
                calibrations[0].fx * z_inverse,
                0.0,
                -calibrations[0].fx * q.x * z_inverse * z_inverse,
                0.0,
                calibrations[0].fy * z_inverse,
                -calibrations[0].fy * q.y * z_inverse * z_inverse,
            );
            information += j.transpose() * j;
        }
        let spectrum = information.symmetric_eigenvalues();
        assert!(
            spectrum.min() > 1e-4 * spectrum.max(),
            "fixed controls must resolve each center"
        );
    }
    let translation = PoseVariables::FIXED.with_translation(true);
    let views: Vec<_> = (0..truth.len())
        .flat_map(|pose| (0..calibrations.len()).map(move |lens| BundleView::new(pose, lens)))
        .collect();
    let input = BundleProblem::builder(
        initial
            .iter()
            .enumerate()
            .map(|(pose, physical)| {
                BundlePose::new(
                    physical.clone(),
                    if pose == 0 {
                        PoseVariables::FIXED
                    } else {
                        translation
                    },
                )
            })
            .collect(),
        calibrations
            .into_iter()
            .enumerate()
            .map(|(group, calibration)| {
                BundleIntrinsic::try_new(
                    CameraIntrinsics::try_new(calibration.camera(group == 1), 640, 480)
                        .unwrap()
                        .with_fixed(true),
                    IntrinsicVariables::FIXED,
                )
                .unwrap()
            })
            .collect(),
        views.clone(),
        points
            .iter()
            .map(|position| BundlePoint::try_new(*position).unwrap().with_fixed(true))
            .collect(),
        observations.clone(),
    )
    .build()
    .unwrap();
    assert_eq!(input.observations(), observations.as_slice());
    let config = solve_config(LinearSolver::Direct);
    let output = NativeBundleAdjuster::new().solve(&input, config).unwrap();
    output.audit_for_commit(&input, &config).unwrap();
    assert_eq!(output.poses().len(), 3);
    assert_eq!(output.intrinsics().len(), 2);
    assert_eq!(output.points(), points.as_slice());
    assert!(output.quarantined_points().is_empty());
    assert_eq!(
        output.report().diagnostics().observability(),
        Observability::FullRank
    );
    assert_eq!(
        output.report().observation_count(),
        Some(observations.len())
    );
    for (pose, expected) in truth.iter().enumerate() {
        assert_pose_recovered(&output.poses()[pose], expected);
        assert_rotation_bits_equal(&output.poses()[pose], input.poses()[pose].pose());
    }
    assert!((output.poses()[1].center() - output.poses()[2].center()).norm() > 1.0);
    for group in 0..2 {
        assert_eq!(
            output.intrinsics()[group],
            *input.intrinsics()[group].intrinsics()
        );
    }
    let squared = |poses: &[WorldToCameraPose]| {
        observations
            .iter()
            .map(|row| {
                let view = views[row.view()];
                (calibrations[view.intrinsic()].project(&poses[view.pose()], &points[row.point()])
                    - row.pixel())
                .norm_squared()
            })
            .sum::<f64>()
    };
    let final_squared = squared(output.poses());
    assert!((final_squared / observations.len() as f64).sqrt() < 2e-5);
    assert!((output.report().initial_objective() - 0.5 * squared(&initial)).abs() < 1e-8);
    assert!((output.report().final_objective() - 0.5 * final_squared).abs() < 1e-9);
    assert!(
        (output.report().final_rmse() - (final_squared / observations.len() as f64).sqrt()).abs()
            < 1e-10
    );
}

#[test]
fn a_rig_mixing_a_fixed_complete_lens_with_a_refined_lens_passes_the_audit() {
    // Eight views on an arc around a deep cloud: the first four through a fixed calibration with
    // unequal focal lengths, k3 and tangential distortion, the last four through a lens whose
    // focal length, k1 and k2 the solve refines, from a start 2% and 0.08 off.
    let fixed = Calibration::BROWN;
    let refined = Calibration {
        fx: 650.0,
        fy: 650.0,
        k1: -0.08,
        k2: 0.01,
        ..Calibration::PINHOLE
    };
    let calibrations = [fixed, refined];
    let group = |pose: usize| usize::from(pose >= 4);
    let truth: Vec<_> = (0..8)
        .map(|pose| {
            let angle = -0.42 + 0.12 * pose as f64;
            let rotation = Rotation3::from_euler_angles(
                0.03 * ((pose % 3) as f64 - 1.0),
                angle,
                0.05 * ((pose % 2) as f64 - 0.5),
            );
            let center = Point3::new(
                5.5 * angle.sin(),
                0.2 * ((pose % 3) as f64 - 1.0),
                5.5 - 5.5 * angle.cos(),
            );
            WorldToCameraPose::from_rotation_center(rotation, center).unwrap()
        })
        .collect();
    let points: Vec<_> = (0..162)
        .map(|index| {
            let jitter = index as f64;
            Point3::new(
                -2.4 + 0.6 * (index % 9) as f64 + 0.07 * jitter.sin(),
                -1.75 + 0.7 * ((index / 9) % 6) as f64 + 0.05 * jitter.cos(),
                4.5 + 0.5 * (index / 54) as f64 + 0.1 * (0.7 * jitter).sin(),
            )
        })
        .collect();
    let observations: Vec<_> = (points.iter().enumerate())
        .flat_map(|(point, position)| {
            truth.iter().enumerate().map(move |(pose, camera)| {
                let pixel = calibrations[group(pose)].project(camera, position);
                BundleObservation::try_new(pose, point, pixel).unwrap()
            })
        })
        .collect();
    let start = Camera::BrownConrady(
        BrownConradyCamera::try_new(
            PinholeCamera::try_new(637.0, 637.0, refined.cx, refined.cy).unwrap(),
            RadialDistortion::K1K2(0.0, 0.0),
            TangentialDistortion::None,
        )
        .unwrap(),
    );
    let intrinsics = vec![
        BundleIntrinsic::try_new(
            CameraIntrinsics::try_new(fixed.camera(true), 640, 480)
                .unwrap()
                .with_fixed(true),
            IntrinsicVariables::FIXED,
        )
        .unwrap(),
        BundleIntrinsic::try_new(
            CameraIntrinsics::try_new(start, 640, 480).unwrap(),
            IntrinsicVariables::FIXED.with_focal(true).with_radial(true),
        )
        .unwrap(),
    ];
    let mut masks = vec![PoseVariables::FREE; truth.len()];
    masks[0] = PoseVariables::FIXED;
    let poses = (truth.iter().zip(&masks).enumerate())
        .map(|(index, (pose, &mask))| BundlePose::new(perturb_pose(pose, mask, index), mask))
        .collect();
    let distance = (truth[1].center() - truth[0].center()).norm();
    let views = views_per_pose(truth.len(), group);
    let input = BundleProblem::builder(
        poses,
        intrinsics,
        views.clone(),
        perturb_points(&points)
            .into_iter()
            .map(|point| BundlePoint::try_new(point).unwrap())
            .collect(),
        observations.clone(),
    )
    .with_gauge(Gauge::FixedBaseline {
        first: 0,
        second: 1,
        distance,
    })
    .build()
    .unwrap();
    let config = solve_config(LinearSolver::Direct);
    let output = NativeBundleAdjuster::new().solve(&input, config).unwrap();
    output.audit_for_commit(&input, &config).unwrap();
    assert_eq!(
        output.report().diagnostics().observability(),
        Observability::FullRank
    );
    assert!(output.report().unconstrained_intrinsics().is_empty());
    assert!(output.quarantined_points().is_empty());
    assert_eq!(output.intrinsics()[0], *input.intrinsics()[0].intrinsics());
    let Camera::BrownConrady(lens) = output.intrinsics()[1].camera() else {
        panic!("the refined group must stay Brown-Conrady");
    };
    let RadialDistortion::K1K2(k1, k2) = *lens.radial_distortion() else {
        panic!("the refined group must stay K1K2");
    };
    assert!((lens.focal_x() / refined.fx - 1.0).abs() < 1e-6);
    assert!((k1 - refined.k1).abs() < 1e-6 && (k2 - refined.k2).abs() < 1e-6);
    for (pose, expected) in truth.iter().enumerate() {
        assert_pose_recovered(&output.poses()[pose], expected);
    }
    assert_points_recovered(output.points(), &points);
    // Independent residuals through each group's equations, the refined group at its estimate.
    let estimated = [
        fixed,
        Calibration {
            fx: lens.focal_x(),
            fy: lens.focal_y(),
            k1,
            k2,
            ..refined
        },
    ];
    let squared: f64 = (observations.iter())
        .map(|row| {
            let view = views[row.view()];
            let pose = &output.poses()[view.pose()];
            let point = &output.points()[row.point()];
            (estimated[view.intrinsic()].project(pose, point) - row.pixel()).norm_squared()
        })
        .sum();
    let rmse = (squared / observations.len() as f64).sqrt();
    assert!(rmse < 2e-5, "independent residual RMSE is {rmse}");
    assert!((output.report().final_rmse() - rmse).abs() < 1e-10);
}

/// Eight views of a deep cloud through two lenses, the first four through one and the last four
/// through the other, projected without noise.
struct Rig {
    lenses: [Calibration; 2],
    truth: Vec<WorldToCameraPose>,
    points: Vec<Point3<f64>>,
    observations: Vec<BundleObservation>,
}

impl Rig {
    fn group(pose: usize) -> usize {
        usize::from(pose >= 4)
    }

    fn new() -> Self {
        let lenses = [
            Calibration {
                fx: 650.0,
                fy: 650.0,
                k1: -0.08,
                k2: 0.01,
                ..Calibration::PINHOLE
            },
            Calibration {
                fx: 610.0,
                fy: 610.0,
                k1: 0.05,
                k2: -0.006,
                ..Calibration::PINHOLE
            },
        ];
        let truth: Vec<_> = (0..8)
            .map(|pose| {
                let angle = -0.42 + 0.12 * pose as f64;
                let rotation = Rotation3::from_euler_angles(
                    0.03 * ((pose % 3) as f64 - 1.0),
                    angle,
                    0.05 * ((pose % 2) as f64 - 0.5),
                );
                let center = Point3::new(
                    5.5 * angle.sin(),
                    0.2 * ((pose % 3) as f64 - 1.0),
                    5.5 - 5.5 * angle.cos(),
                );
                WorldToCameraPose::from_rotation_center(rotation, center).unwrap()
            })
            .collect();
        let points: Vec<_> = (0..162)
            .map(|index| {
                let jitter = index as f64;
                Point3::new(
                    -2.4 + 0.6 * (index % 9) as f64 + 0.07 * jitter.sin(),
                    -1.75 + 0.7 * ((index / 9) % 6) as f64 + 0.05 * jitter.cos(),
                    4.5 + 0.5 * (index / 54) as f64 + 0.1 * (0.7 * jitter).sin(),
                )
            })
            .collect();
        let observations = (points.iter().enumerate())
            .flat_map(|(point, position)| {
                truth.iter().enumerate().map(move |(pose, camera)| {
                    let pixel = lenses[Self::group(pose)].project(camera, position);
                    BundleObservation::try_new(pose, point, pixel).unwrap()
                })
            })
            .collect();
        Self {
            lenses,
            truth,
            points,
            observations,
        }
    }

    /// The rig's problem from perturbed poses and points: its lenses start 2% and 0.08 off and
    /// are refined, or start exact and stay fixed.
    fn problem(
        &self,
        masks: &[PoseVariables; 8],
        gauge: Gauge,
        refine_lenses: bool,
    ) -> BundleProblem {
        let intrinsics = (self.lenses.iter())
            .map(|lens| {
                let (scale, k1, variables) = if refine_lenses {
                    (
                        0.98,
                        lens.k1 + 0.08,
                        IntrinsicVariables::FIXED.with_focal(true).with_radial(true),
                    )
                } else {
                    (1.0, lens.k1, IntrinsicVariables::FIXED)
                };
                let start = Camera::BrownConrady(
                    BrownConradyCamera::try_new(
                        PinholeCamera::try_new(scale * lens.fx, scale * lens.fx, lens.cx, lens.cy)
                            .unwrap(),
                        RadialDistortion::K1K2(k1, if refine_lenses { 0.0 } else { lens.k2 }),
                        TangentialDistortion::None,
                    )
                    .unwrap(),
                );
                BundleIntrinsic::try_new(
                    CameraIntrinsics::try_new(start, 640, 480).unwrap(),
                    variables,
                )
                .unwrap()
            })
            .collect();
        let poses = (self.truth.iter().zip(masks).enumerate())
            .map(|(index, (pose, &mask))| BundlePose::new(perturb_pose(pose, mask, index), mask))
            .collect();
        BundleProblem::builder(
            poses,
            intrinsics,
            views_per_pose(self.truth.len(), Self::group),
            perturb_points(&self.points)
                .into_iter()
                .map(|point| BundlePoint::try_new(point).unwrap())
                .collect(),
            self.observations.clone(),
        )
        .with_gauge(gauge)
        .build()
        .unwrap()
    }
}

/// Two refined lenses on the eight views of [`Rig`], with poses that hold part of their state as
/// a rig does: a view whose center is known refines only its rotation, one whose rotation is known
/// only its translation. Both lenses start 2% and 0.08 off.
#[test]
fn self_calibration_with_rotation_only_and_translation_only_poses_passes_the_audit() {
    let rig = Rig::new();
    let (lenses, truth, points) = (&rig.lenses, &rig.truth, &rig.points);
    let rotation_only = PoseVariables::FIXED.with_rotation(true);
    let translation_only = PoseVariables::FIXED.with_translation(true);
    let distance = (truth[1].center() - truth[0].center()).norm();
    let mixed = [
        PoseVariables::FIXED,
        PoseVariables::FREE,
        rotation_only,
        translation_only,
        PoseVariables::FREE,
        rotation_only,
        translation_only,
        PoseVariables::FREE,
    ];
    let mut known_rotations = [translation_only; 8];
    known_rotations[0] = PoseVariables::FIXED;
    // No pose is fixed: the anchor, the first view with a known center, still refines its
    // rotation, which the known rotations of the translation-only views set.
    let mut anchor_rotates = mixed;
    anchor_rotates[0] = rotation_only;
    // The held centers of the rotation-only views set the scale of the first two rigs; the last
    // knows every rotation, and its baseline sets the scale.
    let rigs = [
        (mixed, Gauge::Free),
        (anchor_rotates, Gauge::Free),
        (
            known_rotations,
            Gauge::FixedBaseline {
                first: 0,
                second: 1,
                distance,
            },
        ),
    ];
    for (masks, gauge) in rigs {
        let input = rig.problem(&masks, gauge, true);
        for linear_solver in [LinearSolver::Direct, LinearSolver::Iterative] {
            let config = solve_config(linear_solver);
            let output = NativeBundleAdjuster::new().solve(&input, config).unwrap();
            output.audit_for_commit(&input, &config).unwrap();
            assert_eq!(
                output.report().diagnostics().observability(),
                Observability::FullRank,
                "{masks:?}, {linear_solver:?}"
            );
            assert!(output.report().unconstrained_intrinsics().is_empty());
            assert!(output.quarantined_points().is_empty());
            for (lens, refined) in lenses.iter().zip(output.intrinsics()) {
                let Camera::BrownConrady(camera) = refined.camera() else {
                    panic!("a refined group stays Brown-Conrady");
                };
                let RadialDistortion::K1K2(k1, k2) = *camera.radial_distortion() else {
                    panic!("a refined group stays K1K2");
                };
                assert!((camera.focal_x() / lens.fx - 1.0).abs() < 1e-6);
                assert!((k1 - lens.k1).abs() < 1e-6 && (k2 - lens.k2).abs() < 1e-6);
            }
            for (pose, expected) in truth.iter().enumerate() {
                assert_pose_recovered(&output.poses()[pose], expected);
                let held = input.poses()[pose].pose();
                if !masks[pose].rotation() {
                    assert_rotation_bits_equal(&output.poses()[pose], held);
                }
                if !masks[pose].translation() {
                    assert_center_bits_equal(&output.poses()[pose], held);
                }
            }
            assert_points_recovered(output.points(), points);
            assert!(output.report().final_rmse() < 2e-5);
        }
    }
}

/// Under a free gauge, held centers fix the rotation of the frame only when they do not all lie on
/// one line: rotation about that line changes no residual. With the centers of views 0 and 7 held
/// and every other pose free, no mask can hold that one angle, so the solve is refused before it
/// runs, with fixed and with refined lenses; holding the center of view 3 too, off their line,
/// fixes the frame and the solve is full rank.
#[test]
fn held_centers_on_one_line_leave_a_rotation_free_and_are_refused() {
    let rig = Rig::new();
    let rotation_only = PoseVariables::FIXED.with_rotation(true);
    let mut two_centers = [PoseVariables::FREE; 8];
    (two_centers[0], two_centers[7]) = (rotation_only, rotation_only);
    let mut three_centers = two_centers;
    three_centers[3] = rotation_only;
    for refine_lenses in [false, true] {
        let config = solve_config(LinearSolver::Direct);
        let refused = rig.problem(&two_centers, Gauge::Free, refine_lenses);
        let Err(SolveError::Unsupported(reason)) =
            NativeBundleAdjuster::new().solve(&refused, config)
        else {
            panic!("two held centers leave a rotation free");
        };
        assert!(reason.contains("line through"), "{reason}");

        let input = rig.problem(&three_centers, Gauge::Free, refine_lenses);
        let output = NativeBundleAdjuster::new().solve(&input, config).unwrap();
        output.audit_for_commit(&input, &config).unwrap();
        assert_eq!(
            output.report().diagnostics().observability(),
            Observability::FullRank,
            "refine lenses: {refine_lenses}"
        );
        for (pose, expected) in rig.truth.iter().enumerate() {
            assert_pose_recovered(&output.poses()[pose], expected);
        }
        assert_points_recovered(output.points(), &rig.points);
    }
}

/// A wide lens that sees beyond 90 degrees, projected by its own equations rather than by the
/// camera the solver uses: an equidistant fisheye with one distortion term, or an equirectangular
/// sphere whose longitude starts at the image's left edge, half a pixel left of pixel 0.
#[derive(Clone, Copy)]
enum WideLens {
    Fisheye {
        focal: f64,
        cx: f64,
        cy: f64,
        k1: f64,
    },
    Sphere {
        width: u32,
    },
}

impl WideLens {
    fn camera(self) -> Camera {
        match self {
            Self::Fisheye { focal, cx, cy, k1 } => Camera::Fisheye(
                FisheyeCamera::try_with_focal(focal, cx, cy, FisheyeDistortion::K1(k1)).unwrap(),
            ),
            Self::Sphere { width } => Camera::Spherical(SphericalCamera::try_new(width).unwrap()),
        }
    }

    fn image(self) -> (u32, u32) {
        match self {
            Self::Fisheye { .. } => (1024, 1024),
            Self::Sphere { width } => (width, width / 2),
        }
    }

    fn project(self, pose: &WorldToCameraPose, point: &Point3<f64>) -> Point2<f64> {
        let seen = pose.rotation().matrix() * (point - pose.center());
        match self {
            Self::Fisheye { focal, cx, cy, k1 } => {
                let radius = seen.x.hypot(seen.y);
                let theta = radius.atan2(seen.z);
                let scale = focal * theta * (1.0 + k1 * theta * theta) / radius;
                Point2::new(cx + scale * seen.x, cy + scale * seen.y)
            }
            Self::Sphere { width } => {
                let width = f64::from(width);
                let longitude = seen.x.atan2(seen.z);
                let latitude = seen.y.atan2(seen.x.hypot(seen.z));
                let u = (longitude + std::f64::consts::PI) / std::f64::consts::TAU * width;
                let v = (latitude / std::f64::consts::PI + 0.5) * 0.5 * width;
                Point2::new(u.rem_euclid(width) - 0.5, v - 0.5)
            }
        }
    }

    /// The pixel offset of `predicted` from `measured`: the shorter way around a sphere's image.
    fn offset(self, predicted: Point2<f64>, measured: &Point2<f64>) -> Vector2<f64> {
        let mut offset = predicted - measured;
        if let Self::Sphere { width } = self {
            let width = f64::from(width);
            offset.x -= width * (offset.x / width).round();
        }
        offset
    }
}

#[test]
fn fixed_wide_angle_pixels_recover_world_geometry_behind_the_image_plane() {
    // Five cameras inside a cloud of points on every side of them. The fisheye cameras see every
    // point up to 100 degrees off their axis, the spherical ones every point; every fifth
    // spherical pixel is given one turn to the right, the same pixel.
    let truth: Vec<_> = (0..5)
        .map(|pose| {
            let index = pose as f64;
            let rotation = Rotation3::from_euler_angles(0.2 * index, 1.1 * index, -0.3 * index);
            let center = Point3::new(
                0.5 * (1.3 * index).sin(),
                0.4 * (0.7 * index).cos() - 0.4,
                0.3 * (2.1 * index).sin(),
            );
            WorldToCameraPose::from_rotation_center(rotation, center).unwrap()
        })
        .collect();
    let golden = std::f64::consts::PI * (3.0 - 5.0_f64.sqrt());
    let points: Vec<_> = (0..160)
        .map(|index| {
            let height = 1.0 - 2.0 * (index as f64 + 0.5) / 160.0;
            let ring = (1.0 - height * height).sqrt();
            let azimuth = golden * index as f64;
            let distance = 4.0 + (0.37 * index as f64).sin().abs();
            Point3::new(
                distance * ring * azimuth.cos(),
                distance * height,
                distance * ring * azimuth.sin(),
            )
        })
        .collect();
    let lenses = [
        WideLens::Fisheye {
            focal: 280.0,
            cx: 512.0,
            cy: 500.0,
            k1: 0.03,
        },
        WideLens::Sphere { width: 1600 },
    ];
    for lens in lenses {
        let seen_by = |position: &Point3<f64>| {
            (truth.iter().enumerate())
                .filter(|(_, camera)| {
                    let seen = camera.rotation().matrix() * (position - camera.center());
                    match lens {
                        WideLens::Fisheye { .. } => {
                            seen.x.hypot(seen.y).atan2(seen.z) <= 100.0_f64.to_radians()
                        }
                        WideLens::Sphere { .. } => true,
                    }
                })
                .map(|(pose, _)| pose)
                .collect::<Vec<_>>()
        };
        // The points at least two cameras see.
        let points: Vec<_> = (points.iter())
            .filter(|position| seen_by(position).len() >= 2)
            .copied()
            .collect();
        let mut observations = Vec::new();
        let mut behind = 0;
        for (point, position) in points.iter().enumerate() {
            for pose in seen_by(position) {
                let camera = &truth[pose];
                let seen = camera.rotation().matrix() * (position - camera.center());
                behind += usize::from(seen.z < 0.0);
                let mut pixel = lens.project(camera, position);
                if let WideLens::Sphere { width } = lens
                    && observations.len() % 5 == 2
                {
                    pixel.x += f64::from(width);
                }
                observations.push(BundleObservation::try_new(pose, point, pixel).unwrap());
            }
        }
        assert!(points.len() > 120 && behind > observations.len() / 20);
        let (width, height) = lens.image();
        let mut masks = vec![PoseVariables::FREE; truth.len()];
        masks[0] = PoseVariables::FIXED;
        let input = BundleProblem::builder(
            (truth.iter().zip(&masks).enumerate())
                .map(|(index, (pose, &mask))| {
                    BundlePose::new(perturb_pose(pose, mask, index), mask)
                })
                .collect(),
            vec![
                BundleIntrinsic::try_new(
                    CameraIntrinsics::try_new(lens.camera(), width, height)
                        .unwrap()
                        .with_fixed(true),
                    IntrinsicVariables::FIXED,
                )
                .unwrap(),
            ],
            views_per_pose(truth.len(), |_| 0),
            perturb_points(&points)
                .into_iter()
                .map(|point| BundlePoint::try_new(point).unwrap())
                .collect(),
            observations.clone(),
        )
        .with_gauge(Gauge::FixedBaseline {
            first: 0,
            second: 1,
            distance: (truth[1].center() - truth[0].center()).norm(),
        })
        .build()
        .unwrap();
        let config = solve_config(LinearSolver::Direct);
        let output = NativeBundleAdjuster::new().solve(&input, config).unwrap();
        output.audit_for_commit(&input, &config).unwrap();
        assert_eq!(
            output.report().diagnostics().observability(),
            Observability::FullRank
        );
        assert!(output.quarantined_points().is_empty());
        assert_eq!(output.intrinsics()[0], *input.intrinsics()[0].intrinsics());
        for (pose, expected) in truth.iter().enumerate() {
            assert_pose_recovered(&output.poses()[pose], expected);
        }
        assert_points_recovered(output.points(), &points);
        // Independent residuals, the shorter way around the sphere, are the reported ones.
        let squared: f64 = (observations.iter())
            .map(|row| {
                let pose = &output.poses()[input.views()[row.view()].pose()];
                let point = &output.points()[row.point()];
                lens.offset(lens.project(pose, point), row.pixel())
                    .norm_squared()
            })
            .sum();
        let rmse = (squared / observations.len() as f64).sqrt();
        assert!(rmse < 2e-5, "independent residual RMSE is {rmse}");
        assert!((output.report().final_rmse() - rmse).abs() < 1e-10);
        let residuals = output.observation_residuals(&input).unwrap();
        assert!(residuals.iter().all(|residual| residual.unwrap() < 1e-3));
    }
}

#[test]
fn repeated_measurements_contribute_to_the_native_least_squares_optimum() {
    let calibration = Calibration::PINHOLE;
    let points = [
        Point3::new(-1.0, -1.0, 4.0),
        Point3::new(1.0, -1.0, 4.0),
        Point3::new(-1.0, 1.0, 4.0),
        Point3::new(1.0, 1.0, 4.0),
    ];
    let mut rows = points
        .iter()
        .enumerate()
        .map(|(point, position)| {
            BundleObservation::try_new(
                0,
                point,
                calibration.project(&WorldToCameraPose::identity(), position),
            )
            .unwrap()
        })
        .collect::<Vec<_>>();
    let repeated =
        BundleObservation::try_new(0, 0, *rows[0].pixel() + nalgebra::Vector2::new(6.0, 0.0))
            .unwrap();
    rows.extend([repeated, repeated]);
    assert_eq!(rows[4], rows[5]);

    // For controls on Z=4 and fixed R=I, projection is linear in
    // alpha=fx/(4-Cz), beta=-alpha*Cx, gamma=-(fy/fx)*alpha*Cy.
    // The independently assembled 3x3 LS problem has a unique positive-alpha
    // optimum, and every repeated row must enter that sum independently.
    let oracle = |observations: &[BundleObservation]| {
        let mut normal = Matrix3::zeros();
        let mut right = Vector3::zeros();
        let aspect = calibration.fy / calibration.fx;
        for row in observations {
            let point = points[row.point()];
            let u = Vector3::new(point.x, 1.0, 0.0);
            let v = Vector3::new(aspect * point.y, 0.0, 1.0);
            normal += u * u.transpose() + v * v.transpose();
            right += u * (row.pixel().x - calibration.cx) + v * (row.pixel().y - calibration.cy);
        }
        let chart = normal.lu().solve(&right).unwrap();
        assert!(chart[0] > 0.0);
        Point3::new(
            -chart[1] / chart[0],
            -chart[2] / (aspect * chart[0]),
            4.0 - calibration.fx / chart[0],
        )
    };
    let expected = oracle(&rows);
    assert!(
        (expected - oracle(&rows[..5])).norm() > 1e-3,
        "one repeated factor must change the fitted center"
    );
    let initial = WorldToCameraPose::from_rotation_center(
        Rotation3::identity(),
        Point3::new(0.05, -0.03, 0.1),
    )
    .unwrap();
    let input = problem(
        calibration,
        false,
        vec![initial.clone()],
        &[PoseVariables::FIXED.with_translation(true)],
        points.to_vec(),
        true,
        rows.clone(),
        Gauge::Free,
    );
    assert_eq!(input.observations(), rows.as_slice());
    let config = solve_config(LinearSolver::Direct);
    let output = NativeBundleAdjuster::new().solve(&input, config).unwrap();
    output.audit_for_commit(&input, &config).unwrap();
    assert!((output.poses()[0].center() - expected).norm() < WORLD_TOLERANCE);
    assert_rotation_bits_equal(&output.poses()[0], &initial);
    assert_eq!(output.points(), points.as_slice());
    assert_eq!(output.report().observation_count(), Some(rows.len()));
    let squared = |pose: &WorldToCameraPose| {
        rows.iter()
            .map(|row| {
                (calibration.project(pose, &points[row.point()]) - row.pixel()).norm_squared()
            })
            .sum::<f64>()
    };
    assert!((output.report().initial_objective() - 0.5 * squared(&initial)).abs() < 1e-8);
    let final_squared = squared(&output.poses()[0]);
    assert!((output.report().final_objective() - 0.5 * final_squared).abs() < 1e-8);
    assert!(
        (output.report().final_rmse() - (final_squared / rows.len() as f64).sqrt()).abs() < 1e-10
    );
}

#[test]
fn inlier_error_leaves_out_observations_beyond_the_robust_scale() {
    let truth = truth_poses();
    let points = truth_points();
    let mut observed = observations(Calibration::PINHOLE, &truth, &points);
    // One wrong match, 40 px off its point; three views of that point cannot absorb it.
    let wrong = &observed[0];
    let shifted = wrong.pixel() + nalgebra::Vector2::new(0.0, 40.0);
    observed[0] = BundleObservation::try_new(wrong.view(), wrong.point(), shifted).unwrap();
    let total = observed.len();
    let cauchy = RobustLoss::Cauchy(ResidualScale::Pixels(
        openmvg_core::PixelThreshold::try_new(1.0).unwrap(),
    ));
    let input = BundleProblem::builder(
        truth
            .iter()
            .map(|pose| BundlePose::new(pose.clone(), PoseVariables::FIXED))
            .collect(),
        vec![
            BundleIntrinsic::try_new(
                CameraIntrinsics::try_new(Calibration::PINHOLE.camera(false), 640, 480)
                    .unwrap()
                    .with_fixed(true),
                IntrinsicVariables::FIXED,
            )
            .unwrap(),
        ],
        views_per_pose(truth.len(), |_| 0),
        perturb_points(&points)
            .into_iter()
            .map(|point| BundlePoint::try_new(point).unwrap())
            .collect(),
        observed,
    )
    .with_robust_loss(cauchy)
    .build()
    .unwrap();

    let output = NativeBundleAdjuster::new()
        .solve(&input, solve_config(LinearSolver::Direct))
        .unwrap();
    let report = output.report();
    assert_eq!(report.observation_count(), Some(total));
    assert_eq!(report.inlier_count(), Some(total - 1));
    let inlier_rmse = report.final_inlier_rmse().unwrap();
    assert!(
        inlier_rmse < 1.0e-2,
        "the good observations fit: {inlier_rmse} px"
    );
    assert!(
        report.final_rmse() > 1.0,
        "the plain RMSE still counts the wrong match"
    );

    // The per-observation residuals name the wrong match: it alone stays beyond the scale.
    let residuals = output.observation_residuals(&input).unwrap();
    assert_eq!(residuals.len(), total);
    let beyond: Vec<_> = residuals
        .iter()
        .enumerate()
        .filter(|(_, residual)| residual.unwrap() > 1.0)
        .map(|(index, _)| index)
        .collect();
    assert_eq!(beyond, [0]);
    assert!(residuals[0].unwrap() > 30.0, "{:?}", residuals[0]);
}

#[test]
fn the_report_names_the_linear_solver_that_ran() {
    let truth = truth_poses();
    let points = truth_points();
    let problem = BundleProblem::builder(
        truth
            .iter()
            .map(|pose| BundlePose::new(pose.clone(), PoseVariables::FIXED))
            .collect(),
        vec![
            BundleIntrinsic::try_new(
                CameraIntrinsics::try_new(Calibration::PINHOLE.camera(false), 640, 480)
                    .unwrap()
                    .with_fixed(true),
                IntrinsicVariables::FIXED,
            )
            .unwrap(),
        ],
        views_per_pose(truth.len(), |_| 0),
        perturb_points(&points)
            .into_iter()
            .map(|point| BundlePoint::try_new(point).unwrap())
            .collect(),
        observations(Calibration::PINHOLE, &truth, &points),
    )
    .build()
    .unwrap();
    // Auto resolves to the exact factorization while it fits the default budget.
    for (requested, ran) in [
        (LinearSolver::Direct, LinearSolver::Direct),
        (LinearSolver::Iterative, LinearSolver::Iterative),
        (LinearSolver::Auto, LinearSolver::Direct),
    ] {
        let output = NativeBundleAdjuster::new()
            .solve(&problem, solve_config(requested))
            .unwrap();
        assert_eq!(
            output.report().diagnostics().linear_solver(),
            Some(ran),
            "{requested:?}"
        );
    }
}

#[test]
fn an_exact_iterative_step_is_not_a_failed_solve() {
    // A translation-only camera over four fixed points: the iterative step can reach an exactly
    // zero Schur residual, which must be accepted like the direct step and not rejected.
    let calibration = Calibration {
        fy: 620.0,
        ..Calibration::PINHOLE
    };
    let truth =
        vec![
            WorldToCameraPose::from_rotation_center(Rotation3::identity(), Point3::origin())
                .unwrap();
            2
        ];
    let points = vec![
        Point3::new(-1.0, -1.0, 5.0),
        Point3::new(-1.0, 1.0, 5.0),
        Point3::new(1.0, -1.0, 5.0),
        Point3::new(1.0, 1.0, 5.0),
    ];
    let initial = vec![
        truth[0].clone(),
        WorldToCameraPose::from_rotation_center(Rotation3::identity(), Point3::new(0.0, 0.0, -0.5))
            .unwrap(),
    ];
    let problem = problem(
        calibration,
        false,
        initial,
        &[
            PoseVariables::FIXED,
            PoseVariables::FREE.with_rotation(false),
        ],
        points.clone(),
        true,
        observations(calibration, &truth, &points),
        Gauge::Free,
    );
    for solver in [LinearSolver::Direct, LinearSolver::Iterative] {
        let config = solve_config(solver);
        let output = NativeBundleAdjuster::new().solve(&problem, config).unwrap();
        let diagnostics = output.report().diagnostics();
        assert_eq!(diagnostics.step_rejections().step_solve, 0, "{solver:?}");
        assert!(output.report().final_objective() <= 1e-20, "{solver:?}");
        output.audit_for_commit(&problem, &config).unwrap();
    }
}

#[test]
fn observation_residuals_need_the_problem_the_solution_answers() {
    let truth = truth_poses();
    let points = truth_points();
    let problem = |space| {
        BundleProblem::builder(
            truth
                .iter()
                .map(|pose| BundlePose::new(pose.clone(), PoseVariables::FIXED))
                .collect(),
            vec![
                BundleIntrinsic::try_new(
                    CameraIntrinsics::try_new(Calibration::PINHOLE.camera(false), 640, 480)
                        .unwrap()
                        .with_fixed(true),
                    IntrinsicVariables::FIXED,
                )
                .unwrap(),
            ],
            views_per_pose(truth.len(), |_| 0),
            perturb_points(&points)
                .into_iter()
                .map(|point| BundlePoint::try_new(point).unwrap())
                .collect(),
            observations(Calibration::PINHOLE, &truth, &points),
        )
        .with_residual_space(space)
        .build()
        .unwrap()
    };
    let pixels = problem(ResidualSpace::Pixels);
    let output = NativeBundleAdjuster::new()
        .solve(&pixels, solve_config(LinearSolver::Direct))
        .unwrap();
    let residuals = output.observation_residuals(&pixels).unwrap();
    assert!(residuals.iter().all(|residual| residual.unwrap() < 1.0e-3));
    assert_eq!(
        output.observation_residuals(&problem(ResidualSpace::Angular)),
        Err(SolutionError::ResidualSpaceMismatch)
    );
}

#[test]
fn every_converged_stop_passes_the_audit() {
    // Each route, and two-view problems on it, stops for each reason when that tolerance is loose
    // and the other two are negligible. Whatever the reason and the tolerance, a converged status
    // must pass the audit. One pixel of noise keeps the final objective large enough for the
    // gradient audit's `1 + objective` factor to matter.
    let truth = truth_poses();
    let points = truth_points();
    let masks = [
        PoseVariables::FIXED,
        PoseVariables::FREE,
        PoseVariables::FREE,
    ];
    let scene = |calibration: Calibration, intrinsic, views: usize, space| {
        let poses = (truth[..views].iter().zip(masks).enumerate())
            .map(|(index, (pose, mask))| BundlePose::new(perturb_pose(pose, mask, index), mask))
            .collect();
        let start = perturb_points(&points).into_iter();
        BundleProblem::builder(
            poses,
            vec![intrinsic],
            views_per_pose(views, |_| 0),
            start
                .map(|point| BundlePoint::try_new(point).unwrap())
                .collect(),
            noisy_observations(calibration, &truth[..views], &points, 1.0),
        )
        .with_residual_space(space)
        .build()
        .unwrap()
    };
    let fixed = BundleIntrinsic::try_new(
        CameraIntrinsics::try_new(Calibration::PINHOLE.camera(false), 640, 480)
            .unwrap()
            .with_fixed(true),
        IntrinsicVariables::FIXED,
    )
    .unwrap();
    let pixels = |views| {
        scene(
            Calibration::PINHOLE,
            fixed.clone(),
            views,
            ResidualSpace::Pixels,
        )
    };
    let angular = |views| {
        scene(
            Calibration::PINHOLE,
            fixed.clone(),
            views,
            ResidualSpace::Angular,
        )
    };
    // Self-calibration refines one focal length, started 2% off, under the default required
    // certification, which three cameras cannot meet: the solve also runs its hold loop.
    let isotropic = Calibration {
        fy: Calibration::PINHOLE.fx,
        ..Calibration::PINHOLE
    };
    let focal = 0.98 * isotropic.fx;
    let camera = Camera::try_pinhole(focal, focal, isotropic.cx, isotropic.cy).unwrap();
    let free_focal = BundleIntrinsic::try_new(
        CameraIntrinsics::try_new(camera, 640, 480).unwrap(),
        IntrinsicVariables::FIXED.with_focal(true),
    )
    .unwrap();
    let self_calibrating = scene(isotropic, free_focal, 3, ResidualSpace::Pixels);
    let routes = [
        ("direct", pixels(3), LinearSolver::Direct),
        ("iterative", pixels(3), LinearSolver::Iterative),
        ("angular", angular(3), LinearSolver::Direct),
        ("angular iterative", angular(3), LinearSolver::Iterative),
        (
            "self-calibration",
            self_calibrating.clone(),
            LinearSolver::Direct,
        ),
        (
            "self-calibration iterative",
            self_calibrating,
            LinearSolver::Iterative,
        ),
        ("two-view", pixels(2), LinearSolver::Direct),
        ("two-view angular", angular(2), LinearSolver::Direct),
    ];
    let reasons = [
        ConvergenceReason::Objective,
        ConvergenceReason::Gradient,
        ConvergenceReason::Step,
    ];
    for (route, input, linear_solver) in &routes {
        for (loose, reason) in reasons.into_iter().enumerate() {
            let mut stopped_for_reason = false;
            for tolerance in [1e-3, 1e-6, 1e-9] {
                let mut tolerances = [1e-30; 3];
                tolerances[loose] = tolerance;
                let config = SolveConfig::default()
                    .with_max_iterations(100)
                    .with_function_tolerance(tolerances[0])
                    .with_gradient_tolerance(tolerances[1])
                    .with_parameter_tolerance(tolerances[2])
                    .with_linear_solver(*linear_solver);
                let output = NativeBundleAdjuster::new().solve(input, config).unwrap();
                let status = output.report().status();
                if let SolveStatus::Converged(_) = status {
                    assert_eq!(
                        output.audit_for_commit(input, &config),
                        Ok(()),
                        "{route}, {status:?} at {tolerance:e}"
                    );
                    // The audited result is the hold loop's re-solve.
                    assert!(
                        !route.starts_with("self-calibration")
                            || !output.report().unconstrained_intrinsics().is_empty(),
                        "{route} held no group at {tolerance:e}"
                    );
                }
                stopped_for_reason |= status == SolveStatus::Converged(reason);
            }
            assert!(stopped_for_reason, "{route} never stopped for {reason:?}");
        }
    }
}

/// A two-view problem whose least-squares minimum recedes: with 3 px of noise on these 12 points,
/// moving the points away from the cameras keeps lowering the objective. The solve returns a
/// state that passes the commit audit at every budget, and over the same kept points its
/// objective never rises with the budget.
///
/// Without a stop rule the pixel solve takes receding points out of its objective as they
/// recede. At the shorter budgets a point stays out and is quarantined; at the longer ones the
/// points come back at the end for a warm round on the iterations the budget left, at least 8,
/// and the solve returns the earlier state when the cameras there fit all 12 points worse than
/// just before the first point left. The angular objective takes no point out; its cost floor
/// stops it even with tolerances of 1e-30.
#[test]
fn a_receding_two_view_minimum_does_not_fail_the_solve() {
    let truth = truth_poses()[..2].to_vec();
    let points = truth_points();
    let masks = [PoseVariables::FIXED, PoseVariables::FREE];
    let start: Vec<_> = (truth.iter().enumerate())
        .map(|(index, pose)| perturb_pose(pose, masks[index], index))
        .collect();
    for space in [ResidualSpace::Pixels, ResidualSpace::Angular] {
        let two_view = problem(
            Calibration::PINHOLE,
            false,
            start.clone(),
            &masks,
            perturb_points(&points),
            false,
            noisy_observations(Calibration::PINHOLE, &truth, &points, 3.0),
            Gauge::Free,
        );
        let two_view = BundleProblem::builder(
            two_view.poses().to_vec(),
            two_view.intrinsics().to_vec(),
            two_view.views().to_vec(),
            two_view.points().to_vec(),
            two_view.observations().to_vec(),
        )
        .with_residual_space(space)
        .build()
        .unwrap();
        let mut results: Vec<(Vec<usize>, f64)> = Vec::new();
        for iterations in [50, 100, 150, 200, 300] {
            let config = SolveConfig::default()
                .with_max_iterations(iterations)
                .with_function_tolerance(1e-30)
                .with_gradient_tolerance(1e-30)
                .with_parameter_tolerance(1e-30)
                .with_linear_solver(LinearSolver::Direct);
            let output = NativeBundleAdjuster::new()
                .solve(&two_view, config)
                .unwrap_or_else(|error| panic!("{space:?}, {iterations} iterations: {error}"));
            let report = output.report();
            assert_eq!(output.audit_for_commit(&two_view, &config), Ok(()));
            assert!(report.final_objective() < report.initial_objective());
            // The points that come back get at least 8 iterations, past the limit if need be.
            assert!(
                report.iteration_count() <= iterations + 8,
                "{space:?}, {iterations}"
            );
            let kept = output.quarantined_points().to_vec();
            for (earlier, objective) in results.iter().filter(|(points, _)| *points == kept) {
                assert!(
                    report.final_objective() <= *objective,
                    "{space:?}, {iterations} iterations, quarantined {earlier:?}: {} > {objective}",
                    report.final_objective()
                );
            }
            results.push((kept, report.final_objective()));
        }
    }
}

/// Twelve points between two cameras 11 degrees apart, 1 px of noise and one wrong match, point
/// 9, under plain least squares and a fixed baseline, from a start like an initial pair's. With
/// tight tolerances the wrong match pulls the cameras away, and the solve takes points out of its
/// objective as they recede. At 200 iterations the end fits the points it keeps worse than the
/// input, so the solve returns its state before the first point left, with every point; at 150
/// iterations, four points out, the end fits the eight it keeps better than the input and than
/// that state, and stands. Both results pass the commit audit.
#[test]
fn an_end_that_fits_its_kept_points_worse_than_the_input_is_not_returned() {
    let camera = Camera::try_pinhole(800.0, 800.0, 320.0, 240.0).unwrap();
    let rotation = Rotation3::from_matrix_unchecked(Matrix3::new(
        0.9851057394551439,
        -0.0049064248473123,
        0.17187963546549612,
        0.002967981142772791,
        0.9999290870575531,
        0.01153308042910816,
        -0.171924033167182,
        -0.010851168207423984,
        0.9850504448849632,
    ));
    let center = Point3::new(
        0.9989105531317437,
        -0.12826934873114376,
        -0.03763227021226991,
    );
    let poses = vec![
        BundlePose::new(WorldToCameraPose::identity(), PoseVariables::FIXED),
        BundlePose::new(
            WorldToCameraPose::from_rotation_center(rotation, center).unwrap(),
            PoseVariables::FREE,
        ),
    ];
    let points = [
        [-0.652872615490312, 0.17184231838094538, 4.5459624941553365],
        [0.7816666773675374, 0.3649404989911256, 4.633038397354878],
        [1.8500631327434287, 0.5767869226484809, 4.729779578856263],
        [1.528559372448635, -0.8277935706978874, 4.934974949888334],
        [0.7687063974382559, -0.791965839079664, 4.5582835690817465],
        [0.4264771356315692, 0.4795462521262227, 4.097940987469908],
        [1.238516989238847, 0.53013991535091, 5.734842397382492],
        [-0.79223359922603, 0.931307583019632, 5.716781926270565],
        [0.5222600571152605, -0.8639809071508102, 4.855471889837998],
        [1.4231162465963916, -0.9209711284922568, 4.966747768909814],
        [1.9859444723554822, -0.8494482427219073, 6.592652028645078],
        [1.4291851245369669, -0.544951540434887, 5.852661742551666],
    ];
    let pixels = [
        [
            [205.02198595973513, 269.5977133644434],
            [179.81017554059554, 298.67095233017255],
        ],
        [
            [455.1550723317441, 304.4991296701983],
            [421.10670573896147, 332.8594868100101],
        ],
        [
            [633.2128414119784, 339.3636225862926],
            [611.1437912772205, 372.4030916752536],
        ],
        [
            [567.9149365576294, 107.58645529671968],
            [549.0971595894908, 131.75793343012066],
        ],
        [
            [455.0257490888698, 102.25127433719965],
            [418.9183192871406, 131.84669516758856],
        ],
        [
            [403.27158436478396, 333.7270016042288],
            [347.63154213148863, 365.44771958935667],
        ],
        [
            [492.86555610287553, 314.64022655552776],
            [493.7401599651848, 342.265159601182],
        ],
        [
            [209.16261268751433, 370.6056458594703],
            [215.28982530084295, 390.01793309266264],
        ],
        [
            [406.10078757740337, 98.12902628363265],
            [381.05008151087924, 128.627325668599],
        ],
        [
            [545.223705385054, 77.62867822918574],
            [535.2820558571184, 133.4773939999565],
        ],
        [
            [561.1049653034693, 138.4180829307595],
            [585.5637186716476, 157.8545217208773],
        ],
        [
            [515.4641358289558, 166.61921199627974],
            [520.5922292744465, 190.38643140430287],
        ],
    ];
    let observations = pixels
        .iter()
        .enumerate()
        .flat_map(|(point, pair)| {
            pair.iter().enumerate().map(move |(pose, &[x, y])| {
                BundleObservation::try_new(pose, point, Point2::new(x, y)).unwrap()
            })
        })
        .collect();
    let problem = BundleProblem::builder(
        poses,
        vec![
            BundleIntrinsic::try_new(
                CameraIntrinsics::try_new(camera, 640, 480)
                    .unwrap()
                    .with_fixed(true),
                IntrinsicVariables::FIXED,
            )
            .unwrap(),
        ],
        views_per_pose(2, |_| 0),
        points
            .iter()
            .map(|&[x, y, z]| BundlePoint::try_new(Point3::new(x, y, z)).unwrap())
            .collect(),
        observations,
    )
    .with_gauge(Gauge::FixedBaseline {
        first: 0,
        second: 1,
        distance: center.coords.norm(),
    })
    .build()
    .unwrap();
    for (iterations, quarantined) in [(150, 4), (200, 0)] {
        let config = SolveConfig::default()
            .with_max_iterations(iterations)
            .with_function_tolerance(1e-12)
            .with_gradient_tolerance(1e-11)
            .with_parameter_tolerance(1e-11);
        let output = NativeBundleAdjuster::new().solve(&problem, config).unwrap();
        assert_eq!(
            output.quarantined_points().len(),
            quarantined,
            "{iterations}"
        );
        assert_eq!(
            output.audit_for_commit(&problem, &config),
            Ok(()),
            "{iterations}"
        );
    }
}

/// Self-calibration takes fixed world points as a solve with fixed intrinsics does: a control point
/// that one view sees and survey inventory that no view sees stay at their values, and the lens is
/// refined from the other points.
#[test]
fn self_calibration_keeps_single_view_controls_and_unused_inventory() {
    let lens = Calibration {
        fx: 650.0,
        fy: 650.0,
        k1: -0.08,
        k2: 0.01,
        ..Calibration::PINHOLE
    };
    let truth: Vec<_> = (0..8)
        .map(|pose| {
            let angle = -0.42 + 0.12 * pose as f64;
            let rotation = Rotation3::from_euler_angles(
                0.03 * ((pose % 3) as f64 - 1.0),
                angle,
                0.05 * ((pose % 2) as f64 - 0.5),
            );
            let center = Point3::new(
                5.5 * angle.sin(),
                0.2 * ((pose % 3) as f64 - 1.0),
                5.5 - 5.5 * angle.cos(),
            );
            WorldToCameraPose::from_rotation_center(rotation, center).unwrap()
        })
        .collect();
    let mut points: Vec<_> = (0..162)
        .map(|index| {
            let jitter = index as f64;
            Point3::new(
                -2.4 + 0.6 * (index % 9) as f64 + 0.07 * jitter.sin(),
                -1.75 + 0.7 * ((index / 9) % 6) as f64 + 0.05 * jitter.cos(),
                4.5 + 0.5 * (index / 54) as f64 + 0.1 * (0.7 * jitter).sin(),
            )
        })
        .collect();
    let (control, inventory) = (points.len(), points.len() + 1);
    points.push(Point3::new(0.3, -0.2, 5.1));
    points.push(Point3::new(1.0e3, -2.0e3, 3.0e3));
    let mut observations: Vec<_> = (points[..control].iter().enumerate())
        .flat_map(|(point, position)| {
            truth.iter().enumerate().map(move |(pose, camera)| {
                BundleObservation::try_new(pose, point, lens.project(camera, position)).unwrap()
            })
        })
        .collect();
    observations.push(
        BundleObservation::try_new(2, control, lens.project(&truth[2], &points[control])).unwrap(),
    );
    let start = Camera::BrownConrady(
        BrownConradyCamera::try_new(
            PinholeCamera::try_new(637.0, 637.0, lens.cx, lens.cy).unwrap(),
            RadialDistortion::K1K2(0.0, 0.0),
            TangentialDistortion::None,
        )
        .unwrap(),
    );
    let mut masks = vec![PoseVariables::FREE; truth.len()];
    masks[0] = PoseVariables::FIXED;
    let poses = (truth.iter().zip(&masks).enumerate())
        .map(|(index, (pose, &mask))| BundlePose::new(perturb_pose(pose, mask, index), mask))
        .collect();
    let perturbed = perturb_points(&points[..control]);
    let bundle_points = (0..points.len())
        .map(|point| match perturbed.get(point) {
            Some(&position) => BundlePoint::try_new(position).unwrap(),
            None => BundlePoint::try_new(points[point])
                .unwrap()
                .with_fixed(true),
        })
        .collect();
    let input = BundleProblem::builder(
        poses,
        vec![
            BundleIntrinsic::try_new(
                CameraIntrinsics::try_new(start, 640, 480).unwrap(),
                IntrinsicVariables::FIXED.with_focal(true).with_radial(true),
            )
            .unwrap(),
        ],
        views_per_pose(truth.len(), |_| 0),
        bundle_points,
        observations,
    )
    .build()
    .unwrap();
    for linear_solver in [LinearSolver::Direct, LinearSolver::Iterative] {
        let config = solve_config(linear_solver);
        let output = NativeBundleAdjuster::new().solve(&input, config).unwrap();
        output.audit_for_commit(&input, &config).unwrap();
        assert!(output.report().unconstrained_intrinsics().is_empty());
        let Camera::BrownConrady(camera) = output.intrinsics()[0].camera() else {
            panic!("the refined group stays Brown-Conrady");
        };
        assert!((camera.focal_x() / lens.fx - 1.0).abs() < 1e-6);
        for point in [control, inventory] {
            assert_eq!(output.points()[point], points[point]);
        }
        for (pose, expected) in truth.iter().enumerate() {
            assert_pose_recovered(&output.poses()[pose], expected);
        }
    }
}

/// The three-camera scene of [`truth_poses`] with 0.1 px of noise, solved by each camera solver
/// in world units from 2⁻⁴⁵ to 2⁴⁵. The rank certificate and the PCG block preconditioner floor
/// each coordinate against the curvature of the same coordinate, so the route, the verdict, the
/// audit and the objective bits are those of unit scale: no block of the preconditioner fails to
/// factor and sends PCG back to a damped retry.
#[test]
fn the_rank_verdict_does_not_depend_on_world_units() {
    let truth = truth_poses();
    let points = truth_points();
    let rows = noisy_observations(Calibration::PINHOLE, &truth, &points, 0.1);
    let masks = [
        PoseVariables::FIXED,
        PoseVariables::FREE,
        PoseVariables::FREE,
    ];
    for solver in [LinearSolver::Direct, LinearSolver::Iterative] {
        let config = solve_config(solver);
        let solve = |exponent: i32| {
            let scale = 2f64.powi(exponent);
            let poses = (truth.iter().zip(masks).enumerate())
                .map(|(index, (pose, mask))| {
                    let start = perturb_pose(pose, mask, index);
                    let center = Point3::from(start.center().coords * scale);
                    WorldToCameraPose::from_rotation_center(*start.rotation(), center).unwrap()
                })
                .collect();
            let initial = (perturb_points(&points).iter())
                .map(|point| Point3::from(point.coords * scale))
                .collect();
            let problem = problem(
                Calibration::PINHOLE,
                false,
                poses,
                &masks,
                initial,
                false,
                rows.clone(),
                Gauge::Free,
            );
            let solution = NativeBundleAdjuster::new().solve(&problem, config).unwrap();
            let audit = solution.audit_for_commit(&problem, &config);
            (solution, audit)
        };
        let (reference, audit) = solve(0);
        let report = reference.report();
        assert_eq!(
            report.status(),
            SolveStatus::Converged(ConvergenceReason::Objective),
            "{solver:?}"
        );
        assert_eq!(report.diagnostics().linear_solver(), Some(solver));
        assert_eq!(report.diagnostics().step_rejections().step_solve, 0);
        assert_eq!(
            report.diagnostics().observability(),
            Observability::FullRank,
            "{solver:?}"
        );
        assert_eq!(audit, Ok(()), "{solver:?}");
        for exponent in [30, 40, 45, -30, -40, -45] {
            let (solution, scaled_audit) = solve(exponent);
            let scaled = solution.report();
            let case = format!("{solver:?} at 2^{exponent}");
            assert_eq!(scaled.status(), report.status(), "{case}");
            assert_eq!(scaled.diagnostics().linear_solver(), Some(solver), "{case}");
            assert_eq!(
                scaled.diagnostics().step_rejections(),
                report.diagnostics().step_rejections(),
                "{case}"
            );
            assert_eq!(
                scaled.diagnostics().observability(),
                Observability::FullRank,
                "{case}"
            );
            assert_eq!(scaled_audit, audit, "{case}");
            assert_eq!(scaled.iteration_count(), report.iteration_count(), "{case}");
            assert_eq!(
                scaled.final_objective().to_bits(),
                report.final_objective().to_bits(),
                "{case}"
            );
        }
    }
}

/// One translation-only camera 20 units behind its fixed points, where the translation step
/// bound is active, solved in world units from 2⁻¹⁰ to 2¹⁰: every scale reaches the same
/// decisions, but the bound reads a geometric-mean depth, formed from a sum of logarithms and an
/// exponential, whose rounding does not scale exactly with a power of two, so the objectives
/// agree to rounding only: to 2e-15 relative after the first iteration and to 3e-14 at the end.
#[test]
fn an_active_step_bound_reaches_the_same_decisions_in_any_world_units() {
    let truth = truth_poses();
    let points = truth_points();
    let rows = noisy_observations(Calibration::PINHOLE, &truth, &points, 0.1);
    let masks = [
        PoseVariables::FIXED,
        PoseVariables::FREE.with_rotation(false),
        PoseVariables::FIXED,
    ];
    let config = solve_config(LinearSolver::Direct);
    let solve = |exponent: i32| {
        let scale = 2f64.powi(exponent);
        let poses = (truth.iter().enumerate())
            .map(|(index, pose)| {
                let offset = if index == 1 { -20.0 } else { 0.0 };
                let center = pose.center() + Vector3::new(0.0, 0.0, offset);
                WorldToCameraPose::from_rotation_center(*pose.rotation(), center * scale).unwrap()
            })
            .collect();
        let fixed = points.iter().map(|point| point * scale).collect();
        let problem = problem(
            Calibration::PINHOLE,
            false,
            poses,
            &masks,
            fixed,
            true,
            rows.clone(),
            Gauge::Free,
        );
        let first = NativeBundleAdjuster::new()
            .solve(&problem, config.with_max_iterations(1))
            .unwrap();
        let solution = NativeBundleAdjuster::new().solve(&problem, config).unwrap();
        let audit = solution.audit_for_commit(&problem, &config);
        (first.report().final_objective(), solution, audit)
    };
    let (first, reference, audit) = solve(0);
    let report = reference.report();
    for exponent in [1, -1, 10, -10] {
        let (scaled_first, solution, scaled_audit) = solve(exponent);
        let scaled = solution.report();
        assert_eq!(scaled.status(), report.status(), "2^{exponent}");
        assert_eq!(scaled.iteration_count(), report.iteration_count());
        assert_eq!(
            scaled.diagnostics().observability(),
            report.diagnostics().observability()
        );
        assert_eq!(scaled_audit, audit, "2^{exponent}");
        assert!(
            ((scaled_first - first) / first).abs() < 1e-14,
            "2^{exponent}"
        );
        let objective = scaled.final_objective();
        assert!(
            ((objective - report.final_objective()) / report.final_objective()).abs() < 1e-13,
            "2^{exponent}"
        );
    }
}
