// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The gauge of rigs whose sensors are free: which sensor a solve holds for a rig's body frame,
//! when a held pose ties that frame instead, and what it refuses.
//!
//! A hold that removes only gauge directions changes no objective: with noisy pixels, so that the
//! optimum is not zero, the solve's own choice and another pure-gauge choice of the same problem
//! (another held sensor, at another mounting, or another anchor and baseline) reach the same final
//! objective to rounding. A hold that also fixed a direction the observations determine would
//! raise it.

use nalgebra::{Point2, Point3, Rotation3, Vector3};
use openmvg_ba::{
    BundleAdjuster, BundleIntrinsic, BundleObservation, BundlePoint, BundlePose, BundleProblem,
    BundleSensor, BundleView, Gauge, IntrinsicCertification, IntrinsicVariables, LinearSolver,
    NativeBundleAdjuster, Observability, PoseVariables, Solution, SolveConfig, SolveError,
};
use openmvg_core::camera::Camera;
use openmvg_core::model::{CameraIntrinsics, WorldToCameraPose};

const F: f64 = 600.0;

fn project(pose: &WorldToCameraPose, point: &Point3<f64>) -> Point2<f64> {
    let p = pose.rotation().matrix() * (point - pose.center());
    assert!(p.z > 0.0);
    Point2::new(F * p.x / p.z + 320.0, F * p.y / p.z + 240.0)
}

fn mounted(m: &WorldToCameraPose, b: &WorldToCameraPose) -> WorldToCameraPose {
    WorldToCameraPose::from_rotation_center(
        m.rotation() * b.rotation(),
        b.center() + b.rotation().inverse() * m.center().coords,
    )
    .unwrap()
}

fn bodies(offset: f64) -> Vec<WorldToCameraPose> {
    (0..6)
        .map(|index| {
            let i = index as f64;
            let angle = -0.3 + 0.12 * i;
            let center = Point3::new(
                4.5 * angle.sin(),
                0.15 * (1.3 * i).sin() + offset,
                4.5 - 4.5 * angle.cos(),
            );
            let rotation = Rotation3::from_euler_angles(
                0.03 * (0.7 * i).cos() + 0.5 * offset,
                angle,
                0.02 * i,
            );
            WorldToCameraPose::from_rotation_center(rotation, center).unwrap()
        })
        .collect()
}

fn points() -> Vec<Point3<f64>> {
    (0..40)
        .map(|index| {
            let i = index as f64;
            Point3::new(
                -1.6 + 0.4 * (index % 8) as f64 + 0.05 * i.sin(),
                -1.0 + 0.5 * (index / 8) as f64 + 0.04 * i.cos(),
                4.2 + 0.3 * (0.9 * i).sin(),
            )
        })
        .collect()
}

fn mount(rx: f64, ry: f64, rz: f64, c: [f64; 3]) -> WorldToCameraPose {
    WorldToCameraPose::from_rotation_center(
        Rotation3::from_euler_angles(rx, ry, rz),
        Point3::new(c[0], c[1], c[2]),
    )
    .unwrap()
}

fn perturb(m: &WorldToCameraPose, k: f64) -> WorldToCameraPose {
    WorldToCameraPose::from_rotation_center(
        Rotation3::from_euler_angles(0.004 * k, -0.003 * k, 0.002 * k) * m.rotation(),
        m.center() + Vector3::new(0.005 * k, -0.004 * k, 0.003 * k),
    )
    .unwrap()
}

fn noise(seed: usize) -> f64 {
    // Deterministic pseudo-noise in [-0.5, 0.5].
    let x = ((seed as f64) * 12.9898 + 78.233).sin() * 43758.5453;
    x - x.floor() - 0.5
}

struct Spec {
    /// True body poses.
    bodies: Vec<WorldToCameraPose>,
    pose_vars: Vec<PoseVariables>,
    /// The views of each body: the sensor each sees through, or `None` for the body's own camera.
    views_per_body: Vec<Vec<Option<usize>>>,
    true_mounts: Vec<WorldToCameraPose>,
    start_mounts: Vec<WorldToCameraPose>,
    sensor_vars: Vec<PoseVariables>,
    noise_px: f64,
    gauge: Gauge,
    free_focal: bool,
    controls: Vec<usize>,
}

fn build(spec: &Spec) -> BundleProblem {
    let pts = points();
    let mut views = Vec::new();
    let mut cams = Vec::new();
    for (b, list) in spec.views_per_body.iter().enumerate() {
        for s in list {
            let mut v = BundleView::new(b, 0);
            let cam = match s {
                Some(s) => {
                    v = v.with_sensor(*s);
                    mounted(&spec.true_mounts[*s], &spec.bodies[b])
                }
                None => spec.bodies[b].clone(),
            };
            views.push(v);
            cams.push(cam);
        }
    }
    let mut obs = Vec::new();
    let mut k = 0;
    for (p, x) in pts.iter().enumerate() {
        for (v, cam) in cams.iter().enumerate() {
            let mut px = project(cam, x);
            px.x += spec.noise_px * noise(k);
            px.y += spec.noise_px * noise(k + 7919);
            k += 1;
            obs.push(BundleObservation::try_new(v, p, px).unwrap());
        }
    }
    let poses = spec
        .bodies
        .iter()
        .zip(&spec.pose_vars)
        .enumerate()
        .map(|(i, (b, &vars))| {
            let i = i as f64;
            let pose = if vars == PoseVariables::FREE {
                WorldToCameraPose::from_rotation_center(
                    Rotation3::from_euler_angles(0.004 * i, -0.003 * i, 0.002) * b.rotation(),
                    b.center() + Vector3::new(0.01 * i, -0.008, 0.006 * i),
                )
                .unwrap()
            } else {
                b.clone()
            };
            BundlePose::new(pose, vars)
        })
        .collect();
    let mut ivars = IntrinsicVariables::FIXED;
    if spec.free_focal {
        ivars = ivars.with_focal(true);
    }
    let intr = BundleIntrinsic::try_new(
        CameraIntrinsics::try_new(Camera::try_pinhole(F, F, 320.0, 240.0).unwrap(), 640, 480)
            .unwrap()
            .with_fixed(!spec.free_focal),
        ivars,
    )
    .unwrap()
    .with_certification(IntrinsicCertification::Waived);
    let bpts = pts
        .iter()
        .enumerate()
        .map(|(i, p)| {
            if spec.controls.contains(&i) {
                return BundlePoint::try_new(*p).unwrap().with_fixed(true);
            }
            let i = i as f64;
            BundlePoint::try_new(p + Vector3::new(0.01 * i.sin(), -0.012, 0.015 * i.cos())).unwrap()
        })
        .collect();
    let sensors = spec
        .start_mounts
        .iter()
        .zip(&spec.sensor_vars)
        .map(|(m, &v)| BundleSensor::new(m.clone(), v))
        .collect();
    BundleProblem::builder(poses, vec![intr], views, bpts, obs)
        .with_sensors(sensors)
        .with_gauge(spec.gauge)
        .build()
        .unwrap()
}

fn cfg(ls: LinearSolver) -> SolveConfig {
    SolveConfig::default()
        .with_max_iterations(200)
        .with_function_tolerance(1e-15)
        .with_gradient_tolerance(1e-15)
        .with_parameter_tolerance(1e-15)
        .with_linear_solver(ls)
}

fn right() -> WorldToCameraPose {
    mount(0.0, -0.02, 0.0, [0.12, 0.0, 0.0])
}
fn ident() -> WorldToCameraPose {
    WorldToCameraPose::identity()
}

fn single_rig_spec(noise_px: f64) -> Spec {
    Spec {
        bodies: bodies(0.0),
        pose_vars: vec![PoseVariables::FREE; 6],
        views_per_body: (0..6).map(|_| vec![Some(0), Some(1)]).collect(),
        true_mounts: vec![right(), ident()],
        start_mounts: vec![perturb(&right(), 1.0), perturb(&ident(), -1.0)],
        sensor_vars: vec![PoseVariables::FREE; 2],
        noise_px,
        gauge: Gauge::Free,
        free_focal: false,
        controls: vec![],
    }
}

fn solve(problem: &BundleProblem, linear_solver: LinearSolver) -> Result<Solution, SolveError> {
    NativeBundleAdjuster::new().solve(problem, cfg(linear_solver))
}

/// The solution of `problem`, which must certify full rank.
fn certified(problem: &BundleProblem) -> Solution {
    let solution = solve(problem, LinearSolver::Direct).unwrap();
    solution
        .audit_for_commit(problem, &cfg(LinearSolver::Direct))
        .unwrap();
    assert_eq!(
        solution.report().diagnostics().observability(),
        Observability::FullRank
    );
    solution
}

fn assert_same_objective(objectives: &[f64]) {
    let reference = objectives[0];
    for &objective in objectives {
        assert!(
            (objective - reference).abs() <= 1e-12 * reference,
            "{objectives:?}"
        );
    }
}

const FREE: PoseVariables = PoseVariables::FREE;
const FIXED: PoseVariables = PoseVariables::FIXED;

/// A mounting far from the truth, at which a held sensor sets a different but equivalent body
/// frame.
fn elsewhere() -> WorldToCameraPose {
    mount(0.05, -0.04, 0.03, [0.03, -0.02, 0.04])
}

/// Two rigs of two free sensors each that share no frame, with one fixed pose each, 0 and 6. A
/// held pose of a free rig ties only its body frame, so the world is still free: the first rig
/// becomes the world's anchor rig, whose sensor 0 is held, the second rig's fixed pose ties its
/// own frame to that world, and the free gauge holds a baseline for the scale. Every other
/// pure-gauge choice, a sensor of either rig fixed elsewhere, or no pose held at all, reaches the
/// same objective.
#[test]
fn two_free_rigs_with_one_held_pose_each_hold_one_sensor_and_a_baseline() {
    let mut bodies = bodies(0.0);
    bodies.extend(self::bodies(0.25));
    let spec = |poses: [PoseVariables; 2], held: Option<usize>| {
        let mut spec = single_rig_spec(0.8);
        spec.bodies = bodies.clone();
        spec.pose_vars = vec![FREE; 12];
        (spec.pose_vars[0], spec.pose_vars[6]) = (poses[0], poses[1]);
        spec.views_per_body = (0..12)
            .map(|i| {
                if i < 6 {
                    vec![Some(0), Some(1)]
                } else {
                    vec![Some(2), Some(3)]
                }
            })
            .collect();
        spec.true_mounts = vec![right(), ident(), right(), ident()];
        spec.start_mounts = vec![
            perturb(&right(), 1.0),
            perturb(&ident(), -1.0),
            perturb(&right(), 0.5),
            perturb(&ident(), 0.7),
        ];
        spec.sensor_vars = vec![FREE; 4];
        if let Some(sensor) = held {
            spec.sensor_vars[sensor] = FIXED;
            if sensor != 0 {
                spec.start_mounts[sensor] = elsewhere();
            }
        }
        build(&spec)
    };
    let auto = certified(&spec([FIXED; 2], None));
    let report = auto.report();
    assert!(report.sensor_covariance(0).is_none());
    assert!((1..4).all(|sensor| report.sensor_covariance(sensor).is_some()));
    let objectives: Vec<f64> = [
        auto,
        certified(&spec([FIXED; 2], Some(0))),
        certified(&spec([FIXED; 2], Some(2))),
        certified(&spec([FIXED; 2], Some(1))),
        certified(&spec([FREE; 2], None)),
    ]
    .iter()
    .map(|solution| solution.report().final_objective())
    .collect();
    assert_same_objective(&objectives);
}

/// A free rig with fixed pose 0, next to a pose seen directly, 6, that holds only its center or
/// only its rotation. Pose 6 is a referenced camera, so it anchors the world: the plan holds it
/// whole and a baseline for the scale, and pose 0 ties the rig's frame to that world, with no
/// sensor held. The same problem anchored by a fixed baseline from pose 6 to pose 3 at its
/// starting length, another pure-gauge choice, reaches the same objective.
#[test]
fn a_held_pose_of_a_free_rig_ties_its_frame_to_a_world_a_referenced_pose_anchors() {
    for (center_held, rotation_held) in [(true, false), (false, true)] {
        let problem = |gauge: Option<Gauge>| {
            let mut spec = single_rig_spec(0.8);
            spec.bodies.push(bodies(0.3)[3].clone());
            spec.pose_vars = vec![FREE; 7];
            spec.pose_vars[0] = FIXED;
            spec.pose_vars[6] = FREE
                .with_translation(!center_held)
                .with_rotation(!rotation_held);
            spec.views_per_body.push(vec![None]);
            if let Some(gauge) = gauge {
                spec.gauge = gauge;
            }
            build(&spec)
        };
        let auto = certified(&problem(None));
        let start = problem(None);
        let distance = (start.poses()[3].pose().center() - start.poses()[6].pose().center()).norm();
        let baseline = certified(&problem(Some(Gauge::FixedBaseline {
            first: 6,
            second: 3,
            distance,
        })));
        assert!(auto.report().sensor_covariance(0).is_some());
        assert_same_objective(&[
            auto.report().final_objective(),
            baseline.report().final_objective(),
        ]);
    }
}

/// A free rig with fixed pose 0 next to control points: one or two of them fix part of the world,
/// and what is left, fewer directions than a held sensor removes, is refused, naming the pose.
/// Four control points off one line fix the world: the fixed pose then ties the rig's frame, no
/// sensor is held, both mountings are refined, and holding one would raise the objective.
#[test]
fn control_points_that_do_not_fix_the_world_are_refused_next_to_a_held_pose() {
    let problem = |controls: Vec<usize>, sensors: [PoseVariables; 2]| {
        let mut spec = single_rig_spec(0.8);
        spec.pose_vars[0] = FIXED;
        spec.controls = controls;
        spec.sensor_vars = sensors.to_vec();
        build(&spec)
    };
    for controls in [vec![5], vec![5, 30]] {
        match solve(&problem(controls, [FREE; 2]), LinearSolver::Direct) {
            Err(SolveError::Unsupported(message)) => {
                assert!(message.contains("pose 0 is held"), "{message}");
            }
            other => panic!("expected a refusal, got {other:?}"),
        }
    }
    let controls = vec![0, 7, 33, 20];
    let free = certified(&problem(controls.clone(), [FREE; 2]));
    assert!((0..2).all(|sensor| free.report().sensor_covariance(sensor).is_some()));
    let held = certified(&problem(controls, [FIXED, FREE]));
    assert!(free.report().final_objective() < held.report().final_objective());
}

/// A rescale to a fixed baseline accepts a rig whatever the order of its free sensors: the one the
/// solve holds is free in the problem, so its lever arm moves with the scene, scaled with the
/// start, as the other's does. Held at the identity, the left camera is the body origin, and the
/// right camera comes back 1.5 times as far from it as the truth puts it; held at the right
/// mounting, that lever arm comes back scaled with the start, and the fit is exact too. The two
/// differ only in the scale, which the baseline sets between body origins that the held mounting
/// places.
#[test]
fn a_rescale_moves_the_held_sensor_with_the_scene() {
    let truth = bodies(0.0);
    let distance = 1.5 * (truth[5].center() - truth[0].center()).norm();
    for swap in [false, true] {
        let mut spec = single_rig_spec(0.0);
        spec.gauge = Gauge::FixedBaseline {
            first: 0,
            second: 5,
            distance,
        };
        if swap {
            spec.true_mounts.swap(0, 1);
            spec.start_mounts.swap(0, 1);
            spec.views_per_body = (0..6).map(|_| vec![Some(1), Some(0)]).collect();
        }
        // The held sensor, 0, starts at its truth.
        spec.start_mounts[0] = spec.true_mounts[0].clone();
        let problem = build(&spec);
        let solution = certified(&problem);
        assert!(solution.report().final_rmse() < 1e-6);
        let start =
            (problem.poses()[5].pose().center() - problem.poses()[0].pose().center()).norm();
        let held = &solution.sensors()[0];
        let scaled = spec.true_mounts[0].center().coords * (distance / start);
        assert!((held.center().coords - scaled).norm() < 1e-12, "{swap}");
        if swap {
            let (right, left) = (&solution.sensors()[1], held);
            // The right camera's center in the left camera's axes.
            let lever = left.rotation().matrix() * (right.center() - left.center());
            assert!(
                (lever - Vector3::new(0.18, 0.0, 0.0)).norm() < 1e-8,
                "{lever:?}"
            );
        }
    }
}

/// Self-calibrating solves report the sensors as calibrated ones do: a covariance for the refined
/// mounting of a certified rig, and the sensor of a planar known trajectory as rank deficient.
#[test]
fn self_calibration_reports_the_sensors() {
    let mut spec = single_rig_spec(0.0);
    spec.free_focal = true;
    let solution = certified(&build(&spec));
    assert!(solution.report().sensor_covariance(0).is_none());
    assert!(solution.report().sensor_covariance(1).is_some());
    let planar: Vec<_> = (0..6)
        .map(|index| {
            let angle = -0.3 + 0.12 * index as f64;
            let center = Point3::new(4.5 * angle.sin(), 0.0, 4.5 - 4.5 * angle.cos());
            WorldToCameraPose::from_rotation_center(
                Rotation3::from_euler_angles(0.0, angle, 0.0),
                center,
            )
            .unwrap()
        })
        .collect();
    let spec = Spec {
        bodies: planar,
        pose_vars: vec![FIXED; 6],
        views_per_body: (0..6).map(|_| vec![Some(0)]).collect(),
        true_mounts: vec![right()],
        start_mounts: vec![perturb(&right(), 1.0)],
        sensor_vars: vec![FREE],
        noise_px: 0.0,
        gauge: Gauge::Free,
        free_focal: true,
        controls: vec![],
    };
    let solution = solve(&build(&spec), LinearSolver::Direct).unwrap();
    let report = solution.report();
    assert_eq!(
        report.diagnostics().observability(),
        Observability::RankDeficient
    );
    assert_eq!(report.rank_deficient_sensors(), [0]);
}
