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

/// A rig of a front and a back camera, half a meter ahead and behind the body origin, that share
/// no point, on six bodies that only translate: the known distance between the cameras never
/// reaches the scale, since scaling each camera's points about its own center changes no
/// residual. The free gauge holds no baseline for such a rig, so the report shows the free scale
/// and the audit rejects the result; holding one body and the center of another fixes it.
#[test]
fn a_rig_whose_cameras_share_no_point_and_only_translates_reports_the_free_scale() {
    let lens = Lens::LEFT;
    let bodies: Vec<_> = (0..6)
        .map(|index| {
            let i = index as f64;
            WorldToCameraPose::from_rotation_center(
                Rotation3::identity(),
                Point3::new(0.4 * i, 0.05 * i.sin(), 0.0),
            )
            .unwrap()
        })
        .collect();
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
    let problem = |held: bool| {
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
                    Rotation3::from_euler_angles(0.002 * i, -0.001 * i, 0.0015 * i)
                        * pose.rotation()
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
            views.clone(),
            (points.iter().enumerate())
                .map(|(index, point)| {
                    let i = index as f64;
                    let start = point + Vector3::new(0.01 * i.sin(), 0.01 * i.cos(), -0.01);
                    BundlePoint::try_new(start).unwrap()
                })
                .collect(),
            observations.clone(),
        )
        .with_sensors(
            (mountings.iter())
                .map(|mounting| BundleSensor::new(mounting.clone(), PoseVariables::FIXED))
                .collect(),
        )
        .build()
        .unwrap()
    };
    let config = config(LinearSolver::Direct);

    let free = problem(false);
    let solution = NativeBundleAdjuster::new().solve(&free, config).unwrap();
    assert_eq!(
        solution.report().diagnostics().observability(),
        Observability::RankDeficient
    );
    assert!(solution.audit_for_commit(&free, &config).is_err());

    let held = problem(true);
    let solution = NativeBundleAdjuster::new().solve(&held, config).unwrap();
    solution.audit_for_commit(&held, &config).unwrap();
    assert_eq!(
        solution.report().diagnostics().observability(),
        Observability::FullRank
    );
    for (body, truth) in bodies.iter().enumerate() {
        assert!((solution.poses()[body].center() - truth.center()).norm() < 1e-7);
    }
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

/// What the native adjuster refuses for rigs: a fixed baseline when the fixed sensors already set
/// the scale, and a sensor that refines the mounting of an observed view.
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
    let free = BundleSensor::new(right_mounting(), PoseVariables::FREE);
    let free = rebuild(free, ResidualSpace::Pixels, Gauge::Free);
    assert!(refusal(&free).contains("holds every sensor fixed"));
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
