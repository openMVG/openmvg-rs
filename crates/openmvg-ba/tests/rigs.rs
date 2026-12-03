// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Rigs with fixed sensors: cameras mounted on a moving body by a known transform.
//!
//! The expected pixels compose each view's pose here, from the body pose and the mounting, and
//! project it with the pinhole and radial equations below, rather than with the solver's code.

use nalgebra::{Point2, Point3, Rotation3, Vector3};
use openmvg_ba::{
    BundleAdjuster, BundleIntrinsic, BundleObservation, BundlePoint, BundlePose, BundleProblem,
    BundleSensor, BundleView, Gauge, IntrinsicCertification, IntrinsicVariables, LinearSolver,
    NativeBundleAdjuster, Observability, PoseVariables, ProblemError, ResidualSpace, Solution,
    SolutionError, SolveConfig, SolveError,
};
use openmvg_core::camera::{BrownConradyCamera, Camera, RadialDistortion, TangentialDistortion};
use openmvg_core::model::{CameraIntrinsics, WorldToCameraPose};

/// Focal length and `k1` of a lens centered on (320, 240): a pinhole camera, or a Brown-Conrady
/// camera with one radial coefficient.
#[derive(Clone, Copy)]
struct Lens {
    focal: f64,
    k1: f64,
    brown: bool,
}

impl Lens {
    const LEFT: Self = Self {
        focal: 600.0,
        k1: 0.0,
        brown: false,
    };
    const RIGHT: Self = Self {
        focal: 760.0,
        k1: -0.06,
        brown: true,
    };

    fn camera(self) -> Camera {
        if !self.brown {
            Camera::try_pinhole(self.focal, self.focal, 320.0, 240.0).unwrap()
        } else {
            Camera::BrownConrady(
                BrownConradyCamera::try_with_focal(
                    self.focal,
                    320.0,
                    240.0,
                    RadialDistortion::K1(self.k1),
                    TangentialDistortion::None,
                )
                .unwrap(),
            )
        }
    }

    fn project(self, pose: &WorldToCameraPose, point: &Point3<f64>) -> Point2<f64> {
        let camera_point = pose.rotation().matrix() * (point - pose.center());
        assert!(
            camera_point.z > 0.0,
            "fixture points are in front of every camera"
        );
        let (x, y) = (
            camera_point.x / camera_point.z,
            camera_point.y / camera_point.z,
        );
        let radial = 1.0 + self.k1 * (x * x + y * y);
        Point2::new(
            self.focal * radial * x + 320.0,
            self.focal * radial * y + 240.0,
        )
    }
}

/// The right camera of the stereo rig: 12 cm to the right of the left one, which is the body,
/// turned 0.02 rad towards it.
fn right_mounting() -> WorldToCameraPose {
    WorldToCameraPose::from_rotation_center(
        Rotation3::from_euler_angles(0.0, -0.02, 0.0),
        Point3::new(0.12, 0.0, 0.0),
    )
    .unwrap()
}

/// The world-to-camera pose of a camera mounted by `mounting` on a body at `body`, composed
/// here: rotation `R_s R_b`, center `c_b + R_bᵀ c_s`.
fn mounted(mounting: &WorldToCameraPose, body: &WorldToCameraPose) -> WorldToCameraPose {
    WorldToCameraPose::from_rotation_center(
        mounting.rotation() * body.rotation(),
        body.center() + body.rotation().inverse() * mounting.center().coords,
    )
    .unwrap()
}

/// Six body poses on an arc around the points, turning about every axis.
fn bodies() -> Vec<WorldToCameraPose> {
    (0..6)
        .map(|index| {
            let i = index as f64;
            let angle = -0.3 + 0.12 * i;
            let center = Point3::new(
                4.5 * angle.sin(),
                0.15 * (1.3 * i).sin(),
                4.5 - 4.5 * angle.cos(),
            );
            let rotation = Rotation3::from_euler_angles(0.03 * (0.7 * i).cos(), angle, 0.02 * i);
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

/// The stereo rig: body `b` has view `2b`, the left camera through intrinsic 0, and view `2b + 1`,
/// the right camera through intrinsic 1 and sensor 0. Each point is seen in every view. The
/// start scales the body centers and the points by `scale` about the world origin and perturbs
/// them; `left` and `right` are the start lenses with their variables.
fn stereo(
    scale: f64,
    left: (Lens, IntrinsicVariables),
    right: (Lens, IntrinsicVariables),
    sensor: BundleSensor,
) -> BundleProblem {
    let (bodies, points) = (bodies(), points());
    let views: Vec<_> = (0..bodies.len())
        .flat_map(|body| {
            [
                BundleView::new(body, 0),
                BundleView::new(body, 1).with_sensor(0),
            ]
        })
        .collect();
    let observations = points
        .iter()
        .enumerate()
        .flat_map(|(point, position)| {
            let bodies = &bodies;
            (0..2 * bodies.len()).map(move |view| {
                let body = &bodies[view / 2];
                let pixel = if view % 2 == 0 {
                    Lens::LEFT.project(body, position)
                } else {
                    Lens::RIGHT.project(&mounted(&right_mounting(), body), position)
                };
                BundleObservation::try_new(view, point, pixel).unwrap()
            })
        })
        .collect();
    let poses = bodies
        .iter()
        .enumerate()
        .map(|(index, body)| {
            let i = index as f64;
            let rotation =
                Rotation3::from_euler_angles(0.004 * i, -0.003 * i, 0.002) * body.rotation();
            let center = Point3::from(scale * body.center().coords)
                + Vector3::new(0.01 * i, -0.008, 0.006 * i);
            BundlePose::new(
                WorldToCameraPose::from_rotation_center(rotation, center).unwrap(),
                PoseVariables::FREE,
            )
        })
        .collect();
    let intrinsic = |(lens, variables): (Lens, IntrinsicVariables)| {
        BundleIntrinsic::try_new(
            CameraIntrinsics::try_new(lens.camera(), 640, 480)
                .unwrap()
                .with_fixed(variables.is_fixed()),
            variables,
        )
        .unwrap()
        // The arc is too short to certify a focal length; the lenses' starts are placeholders.
        .with_certification(IntrinsicCertification::Waived)
    };
    BundleProblem::builder(
        poses,
        vec![intrinsic(left), intrinsic(right)],
        views,
        points
            .iter()
            .enumerate()
            .map(|(index, point)| {
                let i = index as f64;
                let start = Point3::from(scale * point.coords)
                    + Vector3::new(0.01 * i.sin(), -0.012, 0.015 * i.cos());
                BundlePoint::try_new(start).unwrap()
            })
            .collect(),
        observations,
    )
    .with_sensors(vec![sensor])
    .build()
    .unwrap()
}

const FIXED_LENS: IntrinsicVariables = IntrinsicVariables::FIXED;
const SELF_CALIBRATE: IntrinsicVariables =
    IntrinsicVariables::FIXED.with_focal(true).with_radial(true);

fn fixed_sensor() -> BundleSensor {
    BundleSensor::new(right_mounting(), PoseVariables::FIXED)
}

fn config(linear_solver: LinearSolver) -> SolveConfig {
    SolveConfig::default()
        .with_function_tolerance(1e-14)
        .with_gradient_tolerance(1e-14)
        .with_parameter_tolerance(1e-14)
        .with_linear_solver(linear_solver)
}

/// Solve `problem`, check that the result passes the audit with full rank, and that the body
/// centers and the points have the truth's metric distances.
fn assert_metric(problem: &BundleProblem, linear_solver: LinearSolver) -> Solution {
    let config = config(linear_solver);
    let solution = NativeBundleAdjuster::new().solve(problem, config).unwrap();
    solution.audit_for_commit(problem, &config).unwrap();
    assert_eq!(
        solution.report().diagnostics().observability(),
        Observability::FullRank
    );
    assert!(
        solution.report().final_rmse() < 1e-6,
        "{:?}",
        solution.report()
    );
    let (bodies, points) = (bodies(), points());
    for (index, body) in bodies.iter().enumerate().skip(1) {
        let truth = (body.center() - bodies[0].center()).norm();
        let solved = (solution.poses()[index].center() - solution.poses()[0].center()).norm();
        assert!(
            (solved - truth).abs() < 1e-7 * truth,
            "body {index}: {solved} vs {truth}"
        );
    }
    let truth = (points[39] - points[0]).norm();
    let solved = (solution.points()[39] - solution.points()[0]).norm();
    assert!(
        (solved - truth).abs() < 1e-7 * truth,
        "points: {solved} vs {truth}"
    );
    solution
}

/// A start at 0.9 times the scale: the fixed 12 cm between the two cameras of every body sets the
/// metric scale under the free gauge, which holds no baseline then, and the solve recovers it.
///
/// With the Jacobian through the mounting right, the solve takes 6 or 7 iterations; one that leaves
/// out the mounting's rotation, or transposes it, still reaches the answer through the exact
/// residuals, but in 27 to 43, so the test allows 10.
#[test]
fn a_fixed_stereo_rig_recovers_the_metric_scale() {
    let problem = stereo(
        0.9,
        (Lens::LEFT, FIXED_LENS),
        (Lens::RIGHT, FIXED_LENS),
        fixed_sensor(),
    );
    for linear_solver in [LinearSolver::Direct, LinearSolver::Iterative] {
        let solution = assert_metric(&problem, linear_solver);
        assert!(solution.report().iteration_count() <= 10);
        assert_eq!(solution.sensors(), [right_mounting()]);
        // The right view's camera sits 12 cm to the right of its body, in the body's axes.
        let views = solution.view_poses(&problem).unwrap();
        for body in 0..6 {
            let lever = views[2 * body + 1].center() - views[2 * body].center();
            let body_axes = solution.poses()[body].rotation() * lever;
            assert!((body_axes - Vector3::new(0.12, 0.0, 0.0)).norm() < 1e-12);
        }
    }
}

/// A rig whose two cameras share one lens, so that every pose is seen through one intrinsic
/// block: the right camera is still seen through its mounting, with the lens fixed or refined.
#[test]
fn a_stereo_rig_whose_cameras_share_a_lens_keeps_its_mounting() {
    for left in [
        (Lens::LEFT, FIXED_LENS),
        (
            Lens {
                focal: 624.0,
                ..Lens::LEFT
            },
            SELF_CALIBRATE,
        ),
    ] {
        let rig = stereo(0.9, left, (Lens::RIGHT, FIXED_LENS), fixed_sensor());
        let (bodies, points) = (bodies(), points());
        let observations = (rig.observations().iter())
            .map(|row| {
                let pixel = if row.view() % 2 == 0 {
                    *row.pixel()
                } else {
                    let camera = mounted(&right_mounting(), &bodies[row.view() / 2]);
                    Lens::LEFT.project(&camera, &points[row.point()])
                };
                BundleObservation::try_new(row.view(), row.point(), pixel).unwrap()
            })
            .collect();
        let views = rig.views().iter().map(|view| {
            let shared = BundleView::new(view.pose(), 0);
            match view.sensor() {
                Some(sensor) => shared.with_sensor(sensor),
                None => shared,
            }
        });
        let shared = BundleProblem::builder(
            rig.poses().to_vec(),
            rig.intrinsics()[..1].to_vec(),
            views.collect(),
            rig.points().to_vec(),
            observations,
        )
        .with_sensors(rig.sensors().to_vec())
        .build()
        .unwrap();
        let solution = assert_metric(&shared, LinearSolver::Direct);
        let focal = solution.intrinsics()[0].camera().focal_lengths().unwrap().0;
        assert!((focal - 600.0).abs() < 1e-6);
    }
}

/// The same rig refining both lenses: a pinhole focal length on the left, a focal length and `k1`
/// on the right, from starts 4% off, with the scale still set by the mounting.
#[test]
fn a_fixed_stereo_rig_self_calibrates_both_lenses() {
    let problem = stereo(
        0.9,
        (
            Lens {
                focal: 624.0,
                ..Lens::LEFT
            },
            SELF_CALIBRATE,
        ),
        (
            Lens {
                focal: 790.0,
                k1: 0.0,
                ..Lens::RIGHT
            },
            SELF_CALIBRATE,
        ),
        fixed_sensor(),
    );
    for linear_solver in [LinearSolver::Direct, LinearSolver::Iterative] {
        let solution = assert_metric(&problem, linear_solver);
        assert!(solution.report().unconstrained_intrinsics().is_empty());
        let focal = |intrinsic: usize| solution.intrinsics()[intrinsic].camera().focal_lengths();
        assert!((focal(0).unwrap().0 - 600.0).abs() < 1e-6);
        assert!((focal(1).unwrap().0 - 760.0).abs() < 1e-6);
    }
}

/// A sensor that sees its body directly, the identity mounting, changes no bit of the solve: the
/// left cameras alone, seen directly, solve as cameras on their own poses, and seen through an
/// identity sensor, as views on rig bodies.
#[test]
fn an_identity_sensor_solves_to_the_bits_of_a_view_without_one() {
    let identity = BundleSensor::new(WorldToCameraPose::identity(), PoseVariables::FIXED);
    let starts = [
        (Lens::LEFT, FIXED_LENS),
        (
            Lens {
                focal: 624.0,
                ..Lens::LEFT
            },
            SELF_CALIBRATE,
        ),
    ];
    for left in starts {
        let rig = stereo(0.97, left, (Lens::RIGHT, FIXED_LENS), fixed_sensor());
        let observations: Vec<_> = (rig.observations().iter())
            .filter(|row| row.view() % 2 == 0)
            .map(|row| {
                BundleObservation::try_new(row.view() / 2, row.point(), *row.pixel()).unwrap()
            })
            .collect();
        let mono = |sensor: Option<&BundleSensor>| {
            let views = (0..rig.poses().len()).map(|body| {
                let view = BundleView::new(body, 0);
                if sensor.is_some() {
                    view.with_sensor(0)
                } else {
                    view
                }
            });
            BundleProblem::builder(
                rig.poses().to_vec(),
                rig.intrinsics()[..1].to_vec(),
                views.collect(),
                rig.points().to_vec(),
                observations.clone(),
            )
            .with_sensors(sensor.into_iter().cloned().collect())
            .build()
            .unwrap()
        };
        let config = config(LinearSolver::Direct);
        let solve =
            |problem: &BundleProblem| NativeBundleAdjuster::new().solve(problem, config).unwrap();
        let (direct, mounted) = (solve(&mono(None)), solve(&mono(Some(&identity))));
        assert!(direct.report().diagnostics().accepted_step_count() > 0);
        assert_eq!(direct.poses(), mounted.poses());
        assert_eq!(direct.points(), mounted.points());
        assert_eq!(direct.intrinsics(), mounted.intrinsics());
        assert_eq!(
            direct.report().final_objective().to_bits(),
            mounted.report().final_objective().to_bits()
        );
        assert_eq!(
            direct.report().iteration_count(),
            mounted.report().iteration_count()
        );
    }
}

/// The six bodies of [`front_and_back_rig`], which only translate.
fn translating_bodies() -> Vec<WorldToCameraPose> {
    (0..6)
        .map(|index| {
            let i = index as f64;
            WorldToCameraPose::from_rotation_center(
                Rotation3::identity(),
                Point3::new(0.4 * i, 0.05 * i.sin(), 0.0),
            )
            .unwrap()
        })
        .collect()
}

/// A rig of a front and a back camera, half a meter ahead and behind the body origin, that share
/// no point, on the six [`translating_bodies`]: each body's two views see through sensors 0 and
/// 1, with the `sensors` variables. With `held`, body 0 is fixed and body 5's center held.
fn front_and_back_rig(sensors: [PoseVariables; 2], held: bool) -> BundleProblem {
    let lens = Lens::LEFT;
    let bodies = translating_bodies();
    let mountings = [
        WorldToCameraPose::from_rotation_center(Rotation3::identity(), Point3::new(0.0, 0.0, 0.5))
            .unwrap(),
        WorldToCameraPose::from_rotation_center(
            Rotation3::from_euler_angles(0.0, std::f64::consts::PI, 0.0),
            Point3::new(0.0, 0.0, -0.5),
        )
        .unwrap(),
    ];
    // Sixty points ahead of the rig and sixty behind it.
    let points: Vec<_> = (0..120)
        .map(|index| {
            let i = (index % 60) as f64;
            let side = if index < 60 { 1.0 } else { -1.0 };
            Point3::new(
                1.0 - 2.5 + 5.0 * ((0.618 * i) % 1.0),
                -1.5 + 3.0 * ((0.414 * i) % 1.0),
                side * (5.0 + 3.0 * ((0.273 * i) % 1.0)),
            )
        })
        .collect();
    let views: Vec<_> = (0..bodies.len())
        .flat_map(|body| [0, 1].map(|sensor| BundleView::new(body, 0).with_sensor(sensor)))
        .collect();
    let mut observations = Vec::new();
    for (point, position) in points.iter().enumerate() {
        for (view, mounting) in (0..views.len()).map(|view| (view, &mountings[view % 2])) {
            let camera = mounted(mounting, &bodies[view / 2]);
            let camera_point = camera.rotation().matrix() * (position - camera.center());
            if camera_point.z <= 0.0 {
                continue;
            }
            let pixel = lens.project(&camera, position);
            if (0.0..640.0).contains(&pixel.x) && (0.0..480.0).contains(&pixel.y) {
                observations.push(BundleObservation::try_new(view, point, pixel).unwrap());
            }
        }
    }
    let mut sides = vec![[false; 2]; points.len()];
    for row in &observations {
        sides[row.point()][row.view() % 2] = true;
    }
    assert!(sides.iter().all(|&[front, back]| front != back));
    let variables = |body: usize| match (held, body) {
        (true, 0) => PoseVariables::FIXED,
        (true, 5) => PoseVariables::FREE.with_translation(false),
        _ => PoseVariables::FREE,
    };
    let poses = bodies
        .iter()
        .enumerate()
        .map(|(body, pose)| {
            let i = body as f64;
            let variables = variables(body);
            let rotation = if variables.rotation() {
                Rotation3::from_euler_angles(0.002 * i, -0.001 * i, 0.0015 * i) * pose.rotation()
            } else {
                *pose.rotation()
            };
            let center = if variables.translation() {
                pose.center() + Vector3::new(0.01 * i, -0.005 * i, 0.004 * i)
            } else {
                *pose.center()
            };
            BundlePose::new(
                WorldToCameraPose::from_rotation_center(rotation, center).unwrap(),
                variables,
            )
        })
        .collect();
    let intrinsic = BundleIntrinsic::try_new(
        CameraIntrinsics::try_new(lens.camera(), 640, 480)
            .unwrap()
            .with_fixed(true),
        FIXED_LENS,
    )
    .unwrap();
    BundleProblem::builder(
        poses,
        vec![intrinsic],
        views,
        (points.iter().enumerate())
            .map(|(index, point)| {
                let i = index as f64;
                let start = point + Vector3::new(0.01 * i.sin(), 0.01 * i.cos(), -0.01);
                BundlePoint::try_new(start).unwrap()
            })
            .collect(),
        observations,
    )
    .with_sensors(
        (mountings.iter().zip(sensors))
            .map(|(mounting, variables)| BundleSensor::new(mounting.clone(), variables))
            .collect(),
    )
    .build()
    .unwrap()
}

/// The front and back rig with fixed sensors: the known distance between the cameras never
/// reaches the scale, since scaling each camera's points about its own center changes no
/// residual. The free gauge holds no baseline for such a rig, so the report shows the free scale
/// and the audit rejects the result; holding one body and the center of another fixes it.
#[test]
fn a_rig_whose_cameras_share_no_point_and_only_translates_reports_the_free_scale() {
    let fixed = [PoseVariables::FIXED; 2];
    let config = config(LinearSolver::Direct);

    let free = front_and_back_rig(fixed, false);
    let solution = NativeBundleAdjuster::new().solve(&free, config).unwrap();
    assert_eq!(
        solution.report().diagnostics().observability(),
        Observability::RankDeficient
    );
    assert!(solution.audit_for_commit(&free, &config).is_err());

    let held = front_and_back_rig(fixed, true);
    let solution = NativeBundleAdjuster::new().solve(&held, config).unwrap();
    solution.audit_for_commit(&held, &config).unwrap();
    assert_eq!(
        solution.report().diagnostics().observability(),
        Observability::FullRank
    );
    for (body, truth) in translating_bodies().iter().enumerate() {
        assert!((solution.poses()[body].center() - truth.center()).norm() < 1e-7);
    }
}

/// The front and back rig with both mountings free and no view seen without a sensor: the solve
/// holds sensor 0, the lowest, for the body frame, to the bits of the same rig with sensor 0
/// fixed. The back camera shares no point with the front one, and the bodies never turn, so moving
/// its lever arm moves its points with it and changes no residual: the certificate fails, and the
/// weakest direction lies on sensor 1 alone.
#[test]
fn a_free_lever_arm_that_the_motion_cannot_reveal_is_named() {
    let config = config(LinearSolver::Direct);
    let solve = |sensors| {
        let problem = front_and_back_rig(sensors, false);
        NativeBundleAdjuster::new().solve(&problem, config).unwrap()
    };
    let held = solve([PoseVariables::FREE; 2]);
    let fixed = solve([PoseVariables::FIXED, PoseVariables::FREE]);
    assert_eq!(held, fixed);
    let report = held.report();
    assert_eq!(
        report.diagnostics().observability(),
        Observability::RankDeficient
    );
    assert_eq!(report.rank_deficient_sensors(), [1]);
    assert!(report.rank_deficient_poses().is_empty());
    assert_eq!(report.sensor_covariance(1), None);
}

/// `problem` with `poses`, `views`, `sensors`, `space` and `gauge` in place of its own.
fn rebuilt(
    problem: &BundleProblem,
    poses: Vec<BundlePose>,
    views: Vec<BundleView>,
    sensors: Vec<BundleSensor>,
    space: ResidualSpace,
    gauge: Gauge,
) -> BundleProblem {
    BundleProblem::builder(
        poses,
        problem.intrinsics().to_vec(),
        views,
        problem.points().to_vec(),
        problem.observations().to_vec(),
    )
    .with_sensors(sensors)
    .with_residual_space(space)
    .with_gauge(gauge)
    .build()
    .unwrap()
}

/// The stereo rig under angular residuals: the bearings of both cameras, the right one through
/// its mounting, recover the metric scale as the pixels do.
#[test]
fn a_fixed_stereo_rig_recovers_the_metric_scale_in_angular_residuals() {
    let rig = stereo(
        0.9,
        (Lens::LEFT, FIXED_LENS),
        (Lens::RIGHT, FIXED_LENS),
        fixed_sensor(),
    );
    let angular = rebuilt(
        &rig,
        rig.poses().to_vec(),
        rig.views().to_vec(),
        rig.sensors().to_vec(),
        ResidualSpace::Angular,
        Gauge::Free,
    );
    for linear_solver in [LinearSolver::Direct, LinearSolver::Iterative] {
        assert_metric(&angular, linear_solver);
    }
}

/// Rotations each within the 1e-8 orthonormality tolerance that `build` accepts compose to one
/// just outside it. The view's pose is brought back onto the rotations, so the solve and the
/// solution's residuals and weak points take the rig as it is.
#[test]
fn rotations_at_the_edge_of_the_tolerance_compose() {
    let scaled = |pose: &WorldToCameraPose| {
        let matrix = pose.rotation().matrix() * (1.0 + 2e-9);
        WorldToCameraPose::from_rotation_center(
            Rotation3::from_matrix_unchecked(matrix),
            *pose.center(),
        )
        .unwrap()
    };
    let rig = stereo(
        1.0,
        (Lens::LEFT, FIXED_LENS),
        (Lens::RIGHT, FIXED_LENS),
        fixed_sensor(),
    );
    // Body 0 held at the truth, through rotations scaled just inside the tolerance.
    let mut poses = rig.poses().to_vec();
    poses[0] = BundlePose::new(scaled(&bodies()[0]), PoseVariables::FIXED);
    let problem = rebuilt(
        &rig,
        poses,
        rig.views().to_vec(),
        vec![BundleSensor::new(
            scaled(&right_mounting()),
            PoseVariables::FIXED,
        )],
        ResidualSpace::Pixels,
        Gauge::Free,
    );
    let product = problem.sensors()[0].body_to_sensor().rotation().matrix()
        * problem.poses()[0].pose().rotation().matrix();
    assert!(
        WorldToCameraPose::from_matrix(product, Point3::origin()).is_err(),
        "the fixture's product must fall outside the tolerance"
    );
    let config = config(LinearSolver::Direct);
    let solution = NativeBundleAdjuster::new().solve(&problem, config).unwrap();
    solution.audit_for_commit(&problem, &config).unwrap();
    assert!(solution.report().final_rmse() < 1e-5);
    assert_eq!(solution.view_poses(&problem).unwrap().len(), 12);
    let residuals = solution.observation_residuals(&problem).unwrap();
    assert!(
        residuals
            .iter()
            .all(|residual| residual.is_some_and(|r| r < 1e-5))
    );
    assert!(solution.weak_points(&problem).unwrap().is_empty());
}

/// A sensor no observation sees through enters no residual: a free one does not stop the solve,
/// and one with a lever arm does not stop a fixed baseline from rescaling the start.
#[test]
fn a_sensor_no_view_sees_through_is_ignored() {
    let rig = stereo(
        1.0,
        (Lens::LEFT, FIXED_LENS),
        (Lens::RIGHT, FIXED_LENS),
        fixed_sensor(),
    );
    // The left cameras alone, seen directly, with the right mounting declared but unused.
    let left_views = rig
        .views()
        .iter()
        .map(|view| BundleView::new(view.pose(), 0));
    let unused = BundleSensor::new(right_mounting(), PoseVariables::FREE);
    let mono = rebuilt(
        &rig,
        rig.poses().to_vec(),
        left_views.collect(),
        vec![unused],
        ResidualSpace::Pixels,
        Gauge::Free,
    );
    let config = config(LinearSolver::Direct);
    let solution = NativeBundleAdjuster::new().solve(&mono, config).unwrap();
    solution.audit_for_commit(&mono, &config).unwrap();
    assert_eq!(solution.sensors(), [right_mounting()]);
    let current = (mono.poses()[1].pose().center() - mono.poses()[0].pose().center()).norm();
    let rescaled = rebuilt(
        &mono,
        mono.poses().to_vec(),
        mono.views().to_vec(),
        vec![fixed_sensor()],
        ResidualSpace::Pixels,
        Gauge::FixedBaseline {
            first: 0,
            second: 1,
            distance: 1.5 * current,
        },
    );
    let solution = NativeBundleAdjuster::new()
        .solve(&rescaled, config)
        .unwrap();
    solution.audit_for_commit(&rescaled, &config).unwrap();
    let solved = (solution.poses()[1].center() - solution.poses()[0].center()).norm();
    assert!((solved - 1.5 * current).abs() < 1e-9 * current);
}

/// A free sensor no observed view is seen through has no information: next to the stereo rig's
/// free right mounting it is returned unchanged, and the rig solves as without it.
#[test]
fn an_unused_free_sensor_is_returned_unchanged() {
    let start = WorldToCameraPose::from_rotation_center(
        Rotation3::from_euler_angles(0.006, -0.02 - 0.008, 0.004),
        Point3::new(0.13, 0.006, -0.004),
    )
    .unwrap();
    let rig = stereo(
        1.0,
        (Lens::LEFT, FIXED_LENS),
        (Lens::RIGHT, FIXED_LENS),
        BundleSensor::new(start.clone(), PoseVariables::FREE),
    );
    let unused = BundleSensor::new(right_mounting(), PoseVariables::FREE);
    let with_unused = rebuilt(
        &rig,
        rig.poses().to_vec(),
        rig.views().to_vec(),
        vec![rig.sensors()[0].clone(), unused],
        ResidualSpace::Pixels,
        Gauge::Free,
    );
    for linear_solver in [LinearSolver::Direct, LinearSolver::Iterative] {
        let config = config(linear_solver);
        let solution = NativeBundleAdjuster::new()
            .solve(&with_unused, config)
            .unwrap();
        solution.audit_for_commit(&with_unused, &config).unwrap();
        assert_eq!(
            solution.report().diagnostics().observability(),
            Observability::FullRank,
            "{linear_solver:?}"
        );
        assert_eq!(solution.sensors()[1], right_mounting(), "{linear_solver:?}");
        let alone = NativeBundleAdjuster::new().solve(&rig, config).unwrap();
        assert_eq!(
            solution.sensors()[0],
            alone.sensors()[0],
            "{linear_solver:?}"
        );
    }
}

/// One camera mounted with a lever arm on bodies that turn in place, all starting at one body
/// origin: the camera centers move on a circle, but the baseline the adjuster holds runs between
/// body origins, so there is none, and the solve says so.
#[test]
fn a_one_camera_rig_turning_in_place_has_no_baseline() {
    let rig = stereo(
        1.0,
        (Lens::LEFT, FIXED_LENS),
        (Lens::RIGHT, FIXED_LENS),
        fixed_sensor(),
    );
    let poses = (rig.poses().iter())
        .map(|pose| {
            let turned =
                WorldToCameraPose::from_rotation_center(*pose.pose().rotation(), Point3::origin())
                    .unwrap();
            BundlePose::new(turned, PoseVariables::FREE)
        })
        .collect();
    let right_views = (0..rig.poses().len()).map(|body| BundleView::new(body, 1).with_sensor(0));
    let observations: Vec<_> = (rig.observations().iter())
        .filter(|row| row.view() % 2 == 1)
        .map(|row| BundleObservation::try_new(row.view() / 2, row.point(), *row.pixel()).unwrap())
        .collect();
    let turning = BundleProblem::builder(
        poses,
        rig.intrinsics().to_vec(),
        right_views.collect(),
        rig.points().to_vec(),
        observations,
    )
    .with_sensors(vec![fixed_sensor()])
    .build()
    .unwrap();
    match NativeBundleAdjuster::new().solve(&turning, SolveConfig::default()) {
        Err(SolveError::Unsupported(message)) => assert!(message.contains("turning in place")),
        other => panic!("expected a refusal, got {other:?}"),
    }
}

/// The stereo rig with its right camera's mounting free, started a centimeter and 10 mrad off:
/// the left camera, seen without a sensor, fixes the body frame, and the direct and the
/// iterative solves recover the mounting. A free lever arm is no known distance, so the free
/// gauge holds the start's baseline between body origins: the lever arm comes back at the scale
/// of that baseline.
#[test]
fn a_free_sensor_recovers_its_mounting() {
    let start = WorldToCameraPose::from_rotation_center(
        Rotation3::from_euler_angles(0.006, -0.02 - 0.008, 0.004),
        Point3::new(0.13, 0.006, -0.004),
    )
    .unwrap();
    let problem = stereo(
        1.0,
        (Lens::LEFT, FIXED_LENS),
        (Lens::RIGHT, FIXED_LENS),
        BundleSensor::new(start, PoseVariables::FREE),
    );
    for linear_solver in [LinearSolver::Direct, LinearSolver::Iterative] {
        let config = config(linear_solver);
        let solution = NativeBundleAdjuster::new().solve(&problem, config).unwrap();
        solution.audit_for_commit(&problem, &config).unwrap();
        assert_eq!(
            solution.report().diagnostics().observability(),
            Observability::FullRank
        );
        assert!(
            solution.report().final_rmse() < 1e-6,
            "{linear_solver:?}: {:?}",
            solution.report()
        );
        let covariance = solution.report().sensor_covariance(0).unwrap();
        assert!(covariance.cholesky().is_some(), "{linear_solver:?}");
        let truth = right_mounting();
        let solved = &solution.sensors()[0];
        let turn = (solved.rotation() * truth.rotation().inverse()).angle();
        assert!(
            turn < 1e-8,
            "{linear_solver:?}: mounting rotation off by {turn} rad"
        );
        let bodies = bodies();
        let scale = (solution.poses()[5].center() - solution.poses()[0].center()).norm()
            / (bodies[5].center() - bodies[0].center()).norm();
        let lever = solved.center().coords - scale * truth.center().coords;
        assert!(
            lever.norm() < 1e-8,
            "{linear_solver:?}: lever arm off by {lever:?}"
        );
    }
}

/// The stereo rig self-calibrating both lenses, from starts 4% off, through its right camera's
/// free mounting, started a centimeter and 10 mrad off: the direct and the iterative solves
/// recover the focal lengths and the mounting, its lever arm at the scale of the body baseline
/// the free gauge holds.
#[test]
fn a_free_stereo_rig_self_calibrates_its_lenses_and_mounting() {
    let start = WorldToCameraPose::from_rotation_center(
        Rotation3::from_euler_angles(0.006, -0.02 - 0.008, 0.004),
        Point3::new(0.13, 0.006, -0.004),
    )
    .unwrap();
    let problem = stereo(
        1.0,
        (
            Lens {
                focal: 624.0,
                ..Lens::LEFT
            },
            SELF_CALIBRATE,
        ),
        (
            Lens {
                focal: 790.0,
                k1: 0.0,
                ..Lens::RIGHT
            },
            SELF_CALIBRATE,
        ),
        BundleSensor::new(start, PoseVariables::FREE),
    );
    for linear_solver in [LinearSolver::Direct, LinearSolver::Iterative] {
        let config = config(linear_solver);
        let solution = NativeBundleAdjuster::new().solve(&problem, config).unwrap();
        solution.audit_for_commit(&problem, &config).unwrap();
        assert!(
            solution.report().final_rmse() < 1e-6,
            "{linear_solver:?}: {:?}",
            solution.report()
        );
        assert!(solution.report().unconstrained_intrinsics().is_empty());
        let focal = |intrinsic: usize| solution.intrinsics()[intrinsic].camera().focal_lengths();
        assert!(
            (focal(0).unwrap().0 - 600.0).abs() < 1e-6,
            "{linear_solver:?}"
        );
        assert!(
            (focal(1).unwrap().0 - 760.0).abs() < 1e-6,
            "{linear_solver:?}"
        );
        let truth = right_mounting();
        let solved = &solution.sensors()[0];
        let turn = (solved.rotation() * truth.rotation().inverse()).angle();
        assert!(
            turn < 1e-8,
            "{linear_solver:?}: mounting rotation off by {turn} rad"
        );
        let bodies = bodies();
        let scale = (solution.poses()[5].center() - solution.poses()[0].center()).norm()
            / (bodies[5].center() - bodies[0].center()).norm();
        let lever = solved.center().coords - scale * truth.center().coords;
        assert!(
            lever.norm() < 1e-8,
            "{linear_solver:?}: lever arm off by {lever:?}"
        );
    }
}

/// What the native adjuster refuses for rigs: a fixed baseline when the fixed sensors already set
/// the scale, a sensor that refines only part of its mounting, and a pose that holds part of its
/// pose in a rig whose views all see through free sensors.
#[test]
fn rigs_the_native_adjuster_refuses() {
    let refusal = |problem: &BundleProblem| match NativeBundleAdjuster::new()
        .solve(problem, SolveConfig::default())
    {
        Err(SolveError::Unsupported(message)) => message,
        other => panic!("expected a refusal, got {other:?}"),
    };
    let rig = stereo(
        1.0,
        (Lens::LEFT, FIXED_LENS),
        (Lens::RIGHT, FIXED_LENS),
        fixed_sensor(),
    );
    let rebuild = |sensor: BundleSensor, space: ResidualSpace, gauge: Gauge| {
        rebuilt(
            &rig,
            rig.poses().to_vec(),
            rig.views().to_vec(),
            vec![sensor],
            space,
            gauge,
        )
    };
    let distance = (rig.poses()[1].pose().center() - rig.poses()[0].pose().center()).norm();
    let baseline = Gauge::FixedBaseline {
        first: 0,
        second: 1,
        distance,
    };
    let scaled = rebuild(fixed_sensor(), ResidualSpace::Pixels, baseline);
    assert!(refusal(&scaled).contains("different lever arms"));
    let rotation_only =
        BundleSensor::new(right_mounting(), PoseVariables::FIXED.with_rotation(true));
    let rotation_only = rebuild(rotation_only, ResidualSpace::Pixels, Gauge::Free);
    assert!(refusal(&rotation_only).contains("whole mounting"));
    // A fixed anchor and a pose that holds only its center, in a rig whose views all see through
    // free sensors and with nothing else holding the world: a held sensor would tie that rig's
    // body frame twice.
    let mut poses = rig.poses().to_vec();
    poses[0] = BundlePose::new(poses[0].pose().clone(), PoseVariables::FIXED);
    poses[3] = BundlePose::new(
        poses[3].pose().clone(),
        PoseVariables::FREE.with_translation(false),
    );
    let partly_held = through_sensors(&rig, poses, [PoseVariables::FREE; 2]);
    let message = refusal(&partly_held);
    assert!(
        message.contains("pose 0 anchors") && message.contains("pose 3"),
        "{message}"
    );
}

/// The stereo rig with every view seen through a sensor: the right cameras through sensor 0, the
/// right mounting, and the left ones through sensor 1, the identity, with the `variables` of
/// each, on `poses`. The free left mounting starts a few millimeters and milliradians off.
fn through_sensors(
    rig: &BundleProblem,
    poses: Vec<BundlePose>,
    variables: [PoseVariables; 2],
) -> BundleProblem {
    let views = (rig.views().iter())
        .map(|view| {
            BundleView::new(view.pose(), view.intrinsic())
                .with_sensor(view.sensor().map_or(1, |_| 0))
        })
        .collect();
    let left = if variables[1].is_fixed() {
        WorldToCameraPose::identity()
    } else {
        WorldToCameraPose::from_rotation_center(
            Rotation3::from_euler_angles(0.004, -0.003, 0.002),
            Point3::new(0.005, -0.004, 0.003),
        )
        .unwrap()
    };
    rebuilt(
        rig,
        poses,
        views,
        vec![
            BundleSensor::new(right_mounting(), variables[0]),
            BundleSensor::new(left, variables[1]),
        ],
        ResidualSpace::Pixels,
        Gauge::Free,
    )
}

/// A rig whose views all see through free sensors has no reference for its body frame: the solve
/// holds its lowest-index sensor, to the bits of the same rig with that sensor fixed, and refines
/// the other. With one free sensor left the direct solver runs; when the held sensor was the only
/// free one, the solve is the fixed rig's under any solver.
#[test]
fn a_rig_without_a_reference_holds_its_lowest_sensor() {
    let rig = stereo(
        1.0,
        (Lens::LEFT, FIXED_LENS),
        (Lens::RIGHT, FIXED_LENS),
        fixed_sensor(),
    );
    let (free, fixed) = (PoseVariables::FREE, PoseVariables::FIXED);
    let solve = |variables, linear_solver| {
        let problem = through_sensors(&rig, rig.poses().to_vec(), variables);
        let config = config(linear_solver);
        let solution = NativeBundleAdjuster::new().solve(&problem, config);
        (problem, config, solution)
    };
    let (problem, config, held) = solve([free, free], LinearSolver::Direct);
    let held = held.unwrap();
    assert_eq!(held, solve([fixed, free], LinearSolver::Direct).2.unwrap());
    held.audit_for_commit(&problem, &config).unwrap();
    let report = held.report();
    assert_eq!(
        report.diagnostics().observability(),
        Observability::FullRank
    );
    assert!(report.final_rmse() < 1e-6, "{report:?}");
    assert_eq!(held.sensors()[0], right_mounting());
    let turn = held.sensors()[1].rotation().angle();
    assert!(turn < 1e-8, "the left mounting is off by {turn} rad");
    assert!(report.sensor_covariance(0).is_none());
    assert!(report.sensor_covariance(1).is_some());
    // The iterative solve holds the same sensor, to the bits of its explicit hold.
    assert_eq!(
        solve([free, free], LinearSolver::Iterative).2.unwrap(),
        solve([fixed, free], LinearSolver::Iterative).2.unwrap()
    );
    // The left cameras alone, through the right mounting: a one-sensor rig.
    let left_views = (rig.views().iter())
        .map(|view| BundleView::new(view.pose(), view.intrinsic()).with_sensor(0));
    let mono = |variables| {
        rebuilt(
            &rig,
            rig.poses().to_vec(),
            left_views.clone().collect(),
            vec![BundleSensor::new(right_mounting(), variables)],
            ResidualSpace::Pixels,
            Gauge::Free,
        )
    };
    let (mono_free, mono_fixed) = (mono(free), mono(fixed));
    for linear_solver in [LinearSolver::Direct, LinearSolver::Iterative] {
        let solve =
            |problem| NativeBundleAdjuster::new().solve(problem, crate::config(linear_solver));
        assert_eq!(solve(&mono_free).unwrap(), solve(&mono_fixed).unwrap());
    }
}

/// A free sensor no observed view is seen through enters no residual: the solve holds it at its
/// input, lists it as unconstrained, and certifies the rest of the rig.
#[test]
fn a_free_sensor_no_view_sees_through_is_held_and_listed() {
    let rig = stereo(
        1.0,
        (Lens::LEFT, FIXED_LENS),
        (Lens::RIGHT, FIXED_LENS),
        BundleSensor::new(right_mounting(), PoseVariables::FREE),
    );
    let unused = BundleSensor::new(
        WorldToCameraPose::from_rotation_center(Rotation3::identity(), Point3::new(0.0, 0.3, 0.0))
            .unwrap(),
        PoseVariables::FREE,
    );
    let problem = rebuilt(
        &rig,
        rig.poses().to_vec(),
        rig.views().to_vec(),
        vec![rig.sensors()[0].clone(), unused.clone()],
        ResidualSpace::Pixels,
        Gauge::Free,
    );
    let config = config(LinearSolver::Direct);
    let solution = NativeBundleAdjuster::new().solve(&problem, config).unwrap();
    solution.audit_for_commit(&problem, &config).unwrap();
    let report = solution.report();
    assert_eq!(
        report.diagnostics().observability(),
        Observability::FullRank
    );
    assert_eq!(report.unconstrained_sensors(), [1]);
    assert_eq!(solution.sensors()[1], *unused.body_to_sensor());
    assert!(report.sensor_covariance(0).is_some());
    assert!(report.sensor_covariance(1).is_none());
}

/// Next to a free sensor whose rig a view seen directly references, a pose may hold part of its
/// pose, as without sensors: a body that holds its center and one that holds its rotation.
#[test]
fn a_referenced_rig_with_a_free_sensor_takes_pose_masks() {
    let start = WorldToCameraPose::from_rotation_center(
        Rotation3::from_euler_angles(0.006, -0.02 - 0.008, 0.004),
        Point3::new(0.13, 0.006, -0.004),
    )
    .unwrap();
    let rig = stereo(
        1.0,
        (Lens::LEFT, FIXED_LENS),
        (Lens::RIGHT, FIXED_LENS),
        BundleSensor::new(start, PoseVariables::FREE),
    );
    let bodies = bodies();
    let mut poses = rig.poses().to_vec();
    poses[0] = BundlePose::new(bodies[0].clone(), PoseVariables::FIXED);
    poses[2] = BundlePose::new(
        WorldToCameraPose::from_rotation_center(*poses[2].pose().rotation(), *bodies[2].center())
            .unwrap(),
        PoseVariables::FREE.with_translation(false),
    );
    poses[4] = BundlePose::new(
        WorldToCameraPose::from_rotation_center(*bodies[4].rotation(), *poses[4].pose().center())
            .unwrap(),
        PoseVariables::FREE.with_rotation(false),
    );
    let problem = rebuilt(
        &rig,
        poses,
        rig.views().to_vec(),
        rig.sensors().to_vec(),
        ResidualSpace::Pixels,
        Gauge::Free,
    );
    let config = config(LinearSolver::Direct);
    let solution = NativeBundleAdjuster::new().solve(&problem, config).unwrap();
    solution.audit_for_commit(&problem, &config).unwrap();
    assert_eq!(
        solution.report().diagnostics().observability(),
        Observability::FullRank
    );
    assert!(solution.report().final_rmse() < 1e-6);
    // Two held centers set the scale: the mounting comes back at its true size.
    let truth = right_mounting();
    let solved = &solution.sensors()[0];
    assert!((solved.rotation() * truth.rotation().inverse()).angle() < 1e-8);
    assert!((solved.center() - truth.center()).norm() < 1e-8);
}

/// The problem checks each view's sensor index and each sensor's transform, and a solution must
/// return every fixed sensor unchanged.
#[test]
fn sensors_are_checked_by_the_problem_and_the_solution() {
    let rig = stereo(
        1.0,
        (Lens::LEFT, FIXED_LENS),
        (Lens::RIGHT, FIXED_LENS),
        fixed_sensor(),
    );
    let build = |views: Vec<BundleView>, sensors: Vec<BundleSensor>| {
        BundleProblem::builder(
            rig.poses().to_vec(),
            rig.intrinsics().to_vec(),
            views,
            rig.points().to_vec(),
            rig.observations().to_vec(),
        )
        .with_sensors(sensors)
        .build()
    };
    assert_eq!(
        build(rig.views().to_vec(), Vec::new()),
        Err(ProblemError::ViewSensorOutOfBounds {
            view: 1,
            sensor: 0,
            sensor_count: 0
        })
    );
    assert_eq!(rig.sensors(), [fixed_sensor()]);
    let mut state = rig.initial_state();
    assert_eq!(state.sensors, [right_mounting()]);
    state.sensors[0] = WorldToCameraPose::identity();
    let report = NativeBundleAdjuster::new()
        .solve(&rig, SolveConfig::default())
        .unwrap()
        .report()
        .clone();
    assert_eq!(
        Solution::try_new(&rig, state, report).map(|_| ()),
        Err(SolutionError::FixedSensorChanged { sensor: 0 })
    );
}

/// One camera on fixed `bodies`, a known trajectory, seen through sensor 0, free, which starts a
/// few millimeters and milliradians off the right mounting; every point in every view.
fn known_trajectory(bodies: &[WorldToCameraPose]) -> BundleProblem {
    let points = points();
    let views = (0..bodies.len())
        .map(|body| BundleView::new(body, 0).with_sensor(0))
        .collect();
    let observations = (points.iter().enumerate())
        .flat_map(|(point, position)| {
            bodies.iter().enumerate().map(move |(view, body)| {
                let pixel = Lens::LEFT.project(&mounted(&right_mounting(), body), position);
                BundleObservation::try_new(view, point, pixel).unwrap()
            })
        })
        .collect();
    let start = WorldToCameraPose::from_rotation_center(
        Rotation3::from_euler_angles(0.004, -0.02 - 0.003, 0.002),
        Point3::new(0.125, 0.004, -0.003),
    )
    .unwrap();
    let intrinsic = BundleIntrinsic::try_new(
        CameraIntrinsics::try_new(Lens::LEFT.camera(), 640, 480)
            .unwrap()
            .with_fixed(true),
        FIXED_LENS,
    )
    .unwrap();
    BundleProblem::builder(
        (bodies.iter())
            .map(|body| BundlePose::new(body.clone(), PoseVariables::FIXED))
            .collect(),
        vec![intrinsic],
        views,
        (points.iter().enumerate())
            .map(|(index, point)| {
                let i = index as f64;
                BundlePoint::try_new(point + Vector3::new(0.01 * i.sin(), -0.01, 0.01 * i.cos()))
                    .unwrap()
            })
            .collect(),
        observations,
    )
    .with_sensors(vec![BundleSensor::new(start, PoseVariables::FREE)])
    .build()
    .unwrap()
}

/// Fixed bodies are a known trajectory: the solve holds no sensor, and the motion decides what
/// the observations reveal of the mounting. Bodies that turn about several axes determine it,
/// hand-eye calibration with the points; bodies that only turn about the vertical and move in the
/// horizontal plane leave the camera's height on the body free, which raises the camera and its
/// points together, and the certificate names the sensor.
#[test]
fn a_known_trajectory_holds_no_sensor() {
    let config = config(LinearSolver::Direct);
    let general = known_trajectory(&bodies());
    let solution = NativeBundleAdjuster::new().solve(&general, config).unwrap();
    solution.audit_for_commit(&general, &config).unwrap();
    let report = solution.report();
    assert_eq!(
        report.diagnostics().observability(),
        Observability::FullRank
    );
    let (truth, solved) = (right_mounting(), &solution.sensors()[0]);
    assert!((solved.rotation() * truth.rotation().inverse()).angle() < 1e-8);
    assert!((solved.center() - truth.center()).norm() < 1e-8);
    let covariance = report.sensor_covariance(0).unwrap();
    assert!(covariance.cholesky().is_some());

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
    let planar = known_trajectory(&planar);
    let solution = NativeBundleAdjuster::new().solve(&planar, config).unwrap();
    let report = solution.report();
    assert_eq!(
        report.diagnostics().observability(),
        Observability::RankDeficient
    );
    assert_eq!(report.rank_deficient_sensors(), [0]);
    assert!(report.sensor_covariance(0).is_none());

    // Two fixed bodies, the others free: the motion between two poses is one screw, which leaves
    // the turn about its axis and the slide along it, and the certificate names the sensor.
    let two = known_trajectory(&bodies());
    let poses = (two.poses().iter().enumerate())
        .map(|(body, pose)| {
            let variables = if body < 2 {
                PoseVariables::FIXED
            } else {
                PoseVariables::FREE
            };
            BundlePose::new(pose.pose().clone(), variables)
        })
        .collect();
    let two = rebuilt(
        &two,
        poses,
        two.views().to_vec(),
        two.sensors().to_vec(),
        ResidualSpace::Pixels,
        Gauge::Free,
    );
    let solution = NativeBundleAdjuster::new().solve(&two, config).unwrap();
    let report = solution.report();
    assert_eq!(
        report.diagnostics().observability(),
        Observability::RankDeficient
    );
    assert!(report.rank_deficient_sensors().contains(&0), "{report:?}");
}

/// A fixed baseline that rescales the start moves a refined lever arm with the scene: the right
/// mounting comes back at the requested scale, here 1.5 times the truth's.
#[test]
fn a_fixed_baseline_rescales_a_free_lever_arm() {
    let rig = stereo(
        1.0,
        (Lens::LEFT, FIXED_LENS),
        (Lens::RIGHT, FIXED_LENS),
        BundleSensor::new(right_mounting(), PoseVariables::FREE),
    );
    let bodies = bodies();
    let distance = 1.5 * (bodies[5].center() - bodies[0].center()).norm();
    let problem = rebuilt(
        &rig,
        rig.poses().to_vec(),
        rig.views().to_vec(),
        rig.sensors().to_vec(),
        ResidualSpace::Pixels,
        Gauge::FixedBaseline {
            first: 0,
            second: 5,
            distance,
        },
    );
    let config = config(LinearSolver::Direct);
    let solution = NativeBundleAdjuster::new().solve(&problem, config).unwrap();
    solution.audit_for_commit(&problem, &config).unwrap();
    assert!(solution.report().final_rmse() < 1e-6);
    let (truth, solved) = (right_mounting(), &solution.sensors()[0]);
    assert!((solved.rotation() * truth.rotation().inverse()).angle() < 1e-8);
    assert!((solved.center().coords - 1.5 * truth.center().coords).norm() < 1e-8);
}

/// The stereo rig with the right mounting free, whose left views, seen directly, see only one
/// private point each, seen once: the input has references, but the solve holds those points out
/// before its first round, so the rig it solves has none. The gauge plan runs on the problem each
/// round solves, and holds the right mounting for the body frame there.
#[test]
fn a_reference_lost_with_its_points_is_replaced_by_a_held_sensor() {
    let rig = stereo(
        1.0,
        (Lens::LEFT, FIXED_LENS),
        (Lens::RIGHT, FIXED_LENS),
        BundleSensor::new(right_mounting(), PoseVariables::FREE),
    );
    let mut points = rig.points().to_vec();
    let mut observations: Vec<_> = (rig.observations().iter())
        .filter(|row| row.view() % 2 == 1)
        .cloned()
        .collect();
    for (body, pose) in bodies().iter().enumerate() {
        let private = pose.center() + pose.rotation().inverse() * Vector3::new(0.1, 0.05, 4.0);
        let pixel = Lens::LEFT.project(pose, &private);
        observations.push(BundleObservation::try_new(2 * body, points.len(), pixel).unwrap());
        points.push(BundlePoint::try_new(private).unwrap());
    }
    let problem = BundleProblem::builder(
        rig.poses().to_vec(),
        rig.intrinsics().to_vec(),
        rig.views().to_vec(),
        points,
        observations,
    )
    .with_sensors(rig.sensors().to_vec())
    .build()
    .unwrap();
    let config = config(LinearSolver::Direct);
    let solution = NativeBundleAdjuster::new().solve(&problem, config).unwrap();
    solution.audit_for_commit(&problem, &config).unwrap();
    let report = solution.report();
    assert_eq!(
        report.diagnostics().observability(),
        Observability::FullRank
    );
    assert_eq!(solution.quarantined_points(), [40, 41, 42, 43, 44, 45]);
    assert_eq!(solution.sensors()[0], right_mounting());
    assert!(report.sensor_covariance(0).is_none());
}

/// A view seen directly is a reference in structure only: with two observations it fixes four
/// of the six directions of the body frame, and the rest stays free. The plan cannot see that;
/// the rank certificate does, and names the mounting the free directions move.
#[test]
fn a_weak_reference_is_reported_by_the_certificate() {
    let rig = stereo(
        1.0,
        (Lens::LEFT, FIXED_LENS),
        (Lens::RIGHT, FIXED_LENS),
        BundleSensor::new(right_mounting(), PoseVariables::FREE),
    );
    // The right views, through the free sensor, and body 3's left view, seen directly, with two
    // observations.
    let observations: Vec<_> = (rig.observations().iter())
        .filter(|row| row.view() % 2 == 1 || (row.view() == 6 && row.point() < 2))
        .cloned()
        .collect();
    let problem = BundleProblem::builder(
        rig.poses().to_vec(),
        rig.intrinsics().to_vec(),
        rig.views().to_vec(),
        rig.points().to_vec(),
        observations,
    )
    .with_sensors(rig.sensors().to_vec())
    .build()
    .unwrap();
    let config = config(LinearSolver::Direct);
    let solution = NativeBundleAdjuster::new().solve(&problem, config).unwrap();
    let report = solution.report();
    assert_eq!(
        report.diagnostics().observability(),
        Observability::RankDeficient
    );
    assert_eq!(report.rank_deficient_sensors(), [0]);
    assert!(solution.audit_for_commit(&problem, &config).is_err());
}
