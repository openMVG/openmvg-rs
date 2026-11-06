// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The rank certificate on systems with an exact null direction, and on critical motions.
//!
//! A camera that sees too few points for its free parameters, a fixed point that only the fixed
//! anchor observes, or a fixed camera taken to set the scale of a component it does not observe
//! leaves the final reduced system an exact null direction. The certificate must report it on
//! both kinds of solve, whatever the rounding of the last pivot. Critical motions for
//! self-calibration keep their verdicts: flagged without noise, full rank once noise breaks the
//! symmetry.

use super::*;
use crate::{IntrinsicCertification, SolveStatus};
use openmvg_core::camera::TangentialDistortion;
use rand::{Rng, SeedableRng, rngs::StdRng};
use rand_distr::{Distribution, Normal};

const WIDTH: f64 = 640.0;
const HEIGHT: f64 = 480.0;

struct Scene {
    poses: Vec<WorldToCameraPose>,
    points: Vec<Point3<f64>>,
    focals: Vec<f64>,
    camera_group: Vec<usize>,
    /// The points each camera observes, when it does not observe every point it sees.
    visible: Option<Vec<Vec<usize>>>,
    fixed_poses: Vec<bool>,
    fixed_points: Vec<bool>,
}

impl Scene {
    fn new(
        poses: Vec<WorldToCameraPose>,
        points: Vec<Point3<f64>>,
        focal: f64,
        shared: bool,
    ) -> Self {
        let n = poses.len();
        Self {
            focals: if shared { vec![focal] } else { vec![focal; n] },
            camera_group: if shared { vec![0; n] } else { (0..n).collect() },
            fixed_poses: vec![false; n],
            fixed_points: vec![false; points.len()],
            poses,
            points,
            visible: None,
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum Lens {
    Calibrated,
    Focal(IntrinsicCertification),
    FocalRadial(IntrinsicCertification),
}

const WAIVED: IntrinsicCertification = IntrinsicCertification::Waived;
const REQUIRED: IntrinsicCertification = IntrinsicCertification::Required;

fn look_at(center: Point3<f64>) -> WorldToCameraPose {
    let z = (Point3::origin() - center).normalize();
    let up = if z.y.abs() > 0.9 {
        Vector3::x()
    } else {
        Vector3::y()
    };
    let x = up.cross(&z).normalize();
    let y = z.cross(&x);
    let rotation = nalgebra::Matrix3::from_rows(&[x.transpose(), y.transpose(), z.transpose()]);
    WorldToCameraPose::from_rotation_center(Rotation3::from_matrix_unchecked(rotation), center)
        .unwrap()
}

fn box_points(rng: &mut StdRng, count: usize, half: [f64; 3]) -> Vec<Point3<f64>> {
    (0..count)
        .map(|_| {
            Point3::new(
                rng.gen_range(-half[0]..half[0]),
                rng.gen_range(-half[1]..half[1]),
                rng.gen_range(-half[2]..half[2]),
            )
        })
        .collect()
}

/// Eight cameras on an arc around a box of 150 points.
fn arc() -> (Vec<WorldToCameraPose>, Vec<Point3<f64>>) {
    let poses = (0..8)
        .map(|i| {
            let angle = (-40.0 + 80.0 * i as f64 / 7.0_f64).to_radians();
            look_at(Point3::new(
                6.0 * angle.sin(),
                0.08 * (i as f64 - 3.5),
                -6.0 * angle.cos(),
            ))
        })
        .collect();
    let mut rng = StdRng::seed_from_u64(42);
    (poses, box_points(&mut rng, 150, [1.5, 1.2, 1.5]))
}

fn problem(scene: &Scene, lens: Lens, sigma: f64) -> BundleProblem {
    let mut rng = StdRng::seed_from_u64(7);
    let noise = Normal::new(0.0, sigma.max(f64::MIN_POSITIVE)).unwrap();
    let cameras: Vec<Camera> = (scene.focals.iter())
        .map(|&focal| match lens {
            Lens::FocalRadial(_) => Camera::try_brown_conrady(
                focal,
                focal,
                WIDTH / 2.0,
                HEIGHT / 2.0,
                RadialDistortion::K1K2(0.0, 0.0),
                TangentialDistortion::None,
            )
            .unwrap(),
            _ => Camera::try_pinhole(focal, focal, WIDTH / 2.0, HEIGHT / 2.0).unwrap(),
        })
        .collect();
    let mut observations = Vec::new();
    for (camera, pose) in scene.poses.iter().enumerate() {
        let group = scene.camera_group[camera];
        let candidates: Vec<usize> = match &scene.visible {
            Some(visible) => visible[camera].clone(),
            None => (0..scene.points.len()).collect(),
        };
        for point in candidates {
            let local = pose.project_to_camera(&scene.points[point]);
            if local.z <= 0.2 {
                continue;
            }
            let Ok(pixel) = CameraModel::project(&cameras[group], &local.coords) else {
                continue;
            };
            if !(pixel.x > 1.0 && pixel.x < WIDTH - 1.0 && pixel.y > 1.0 && pixel.y < HEIGHT - 1.0)
            {
                continue;
            }
            let offset = if sigma > 0.0 {
                Vector2::new(noise.sample(&mut rng), noise.sample(&mut rng))
            } else {
                Vector2::zeros()
            };
            let pixel = Point2::new(pixel.x, pixel.y) + offset;
            observations.push(BundleObservation::try_new(camera, point, pixel).unwrap());
        }
    }
    let (variables, certification) = match lens {
        Lens::Calibrated => (IntrinsicVariables::FIXED, REQUIRED),
        Lens::Focal(certification) => (IntrinsicVariables::FIXED.with_focal(true), certification),
        Lens::FocalRadial(certification) => (
            IntrinsicVariables::FIXED.with_focal(true).with_radial(true),
            certification,
        ),
    };
    let intrinsics = (cameras.iter())
        .map(|camera| {
            let intrinsics =
                CameraIntrinsics::try_new(camera.clone(), WIDTH as u32, HEIGHT as u32).unwrap();
            BundleIntrinsic::try_new(intrinsics, variables)
                .unwrap()
                .with_certification(certification)
        })
        .collect();
    let poses = (scene.poses.iter().zip(&scene.fixed_poses))
        .map(|(pose, &fixed)| {
            let variables = if fixed {
                PoseVariables::FIXED
            } else {
                PoseVariables::FREE
            };
            BundlePose::new(pose.clone(), variables)
        })
        .collect();
    let points = (scene.points.iter().zip(&scene.fixed_points))
        .map(|(point, &fixed)| BundlePoint::try_new(*point).unwrap().with_fixed(fixed))
        .collect();
    // One view per camera, through the camera's group.
    let views = views(scene.poses.len(), |camera| scene.camera_group[camera]);
    BundleProblem::builder(poses, intrinsics, views, points, observations)
        .with_gauge(Gauge::Free)
        .build()
        .unwrap()
}

fn outcome(scene: &Scene, lens: Lens, sigma: f64) -> (SolveStatus, Observability) {
    let config = SolveConfig::default().with_max_iterations(100);
    let solution = NativeBundleAdjuster::new()
        .solve(&problem(scene, lens, sigma), config)
        .unwrap();
    let report = solution.report();
    (report.status(), report.diagnostics().observability())
}

/// The arc and a ninth camera that sees only `count` points.
fn few_observations(count: usize) -> Scene {
    let (mut poses, points) = arc();
    poses.push(look_at(Point3::new(1.0, 2.0, -5.0)));
    let mut scene = Scene::new(poses, points, 600.0, false);
    let all: Vec<usize> = (0..scene.points.len()).collect();
    let mut visible = vec![all; 8];
    visible.push((0..count).map(|k| k * 37 % scene.points.len()).collect());
    scene.visible = Some(visible);
    scene
}

/// The arc and two more cameras, nine and ten, that see two points each.
fn two_weak_cameras() -> Scene {
    let (mut poses, points) = arc();
    poses.push(look_at(Point3::new(1.0, 2.0, -5.0)));
    poses.push(look_at(Point3::new(-1.5, -1.8, -5.2)));
    let mut scene = Scene::new(poses, points, 600.0, false);
    let all: Vec<usize> = (0..scene.points.len()).collect();
    let mut visible = vec![all; 8];
    visible.extend([vec![0, 37], vec![74, 111]]);
    scene.visible = Some(visible);
    scene
}

/// The arc with its anchor camera fixed, and a fixed point that only the anchor observes: the
/// gauge plan counts the point as setting the scale, but it constrains nothing.
fn anchor_only_fixed_point() -> Scene {
    let (poses, mut points) = arc();
    let count = points.len();
    points.push(Point3::new(0.3, -0.2, 0.5));
    let mut scene = Scene::new(poses, points, 600.0, false);
    scene.fixed_poses[0] = true;
    scene.fixed_points[count] = true;
    let all: Vec<usize> = (0..count).collect();
    let mut visible = vec![all; 8];
    visible[0].push(count);
    scene.visible = Some(visible);
    scene
}

/// Two components: cameras 0-5 see the box, cameras 6 and 7 a second cloud. Cameras 0 and 7 are
/// fixed, so the gauge plan takes camera 7 as setting the scale of the first component too.
fn disconnected_fixed_camera() -> Scene {
    let (poses, mut points) = arc();
    let count = points.len();
    let mut rng = StdRng::seed_from_u64(43);
    points.extend(box_points(&mut rng, 80, [1.0, 1.0, 1.0]));
    let mut scene = Scene::new(poses, points, 600.0, false);
    scene.fixed_poses[0] = true;
    scene.fixed_poses[7] = true;
    let first: Vec<usize> = (0..count).collect();
    let second: Vec<usize> = (count..scene.points.len()).collect();
    let mut visible = vec![first; 6];
    visible.extend([second.clone(), second]);
    scene.visible = Some(visible);
    scene
}

/// Six fronto-parallel cameras over a planar scene: with a free focal length, focal length and
/// depth trade off.
fn fronto_parallel_plane() -> Scene {
    let mut rng = StdRng::seed_from_u64(44);
    let plane = (0..150)
        .map(|_| Point3::new(rng.gen_range(-2.0..2.0), rng.gen_range(-1.5..1.5), 0.0))
        .collect();
    let poses = (0..6)
        .map(|i| {
            let center = Point3::new(
                -0.8 + 0.8 * (i % 3) as f64,
                -0.4 + 0.8 * (i / 3) as f64,
                -5.0,
            );
            WorldToCameraPose::from_rotation_center(Rotation3::identity(), center).unwrap()
        })
        .collect();
    Scene::new(poses, plane, 600.0, true)
}

/// Six cameras moving along their common optical axis with one focal length.
fn forward_motion() -> Scene {
    let mut rng = StdRng::seed_from_u64(45);
    let points = box_points(&mut rng, 150, [1.0, 0.8, 1.0]);
    let poses = (0..6)
        .map(|i| {
            let center = Point3::new(0.0, 0.0, -9.0 + 0.8 * i as f64);
            WorldToCameraPose::from_rotation_center(Rotation3::identity(), center).unwrap()
        })
        .collect();
    Scene::new(poses, points, 500.0, true)
}

const DEFICIENT: (SolveStatus, Observability) =
    (SolveStatus::Degenerate, Observability::RankDeficient);

fn full_rank(outcome: (SolveStatus, Observability)) -> bool {
    matches!(
        outcome,
        (SolveStatus::Converged(_), Observability::FullRank)
    )
}

/// An exact null direction reads as rank deficient with a free lens and with a calibrated one,
/// whatever the rounding of the last pivot of a bare factorization would decide.
#[test]
fn an_exact_null_direction_is_rank_deficient_for_both_kinds() {
    let three = few_observations(3);
    for (scene, lens, sigma, name) in [
        (&three, Lens::Focal(WAIVED), 0.0, "three points, free focal"),
        (&three, Lens::Focal(WAIVED), 0.5, "three points, free focal"),
        (
            &three,
            Lens::FocalRadial(WAIVED),
            0.5,
            "three points, free lens",
        ),
        (
            &few_observations(4),
            Lens::FocalRadial(WAIVED),
            0.0,
            "four points, free lens",
        ),
        (&few_observations(2), Lens::Calibrated, 0.5, "two points"),
        (
            &anchor_only_fixed_point(),
            Lens::Calibrated,
            0.5,
            "anchor-only fixed point",
        ),
        (
            &disconnected_fixed_camera(),
            Lens::Focal(REQUIRED),
            0.5,
            "disconnected",
        ),
    ] {
        assert_eq!(
            outcome(scene, lens, sigma),
            DEFICIENT,
            "{name}, {lens:?}, sigma {sigma}"
        );
    }
}

/// Required certification holds every group of the ninth camera's scene, which leaves the
/// calibrated system: the self-calibrating solve gives the calibrated solve's verdict.
#[test]
fn holding_every_intrinsic_group_gives_the_calibrated_verdict() {
    let scene = few_observations(2);
    let solution = NativeBundleAdjuster::new()
        .solve(
            &problem(&scene, Lens::FocalRadial(REQUIRED), 0.5),
            SolveConfig::default().with_max_iterations(100),
        )
        .unwrap();
    let report = solution.report();
    assert_eq!(report.unconstrained_intrinsics().len(), scene.focals.len());
    let calibrated = outcome(&scene, Lens::Calibrated, 0.5);
    assert_eq!(calibrated, DEFICIENT);
    assert_eq!(
        (report.status(), report.diagnostics().observability()),
        calibrated
    );
}

/// A ninth camera that sees two points has four measurements for its six pose parameters, so
/// its center and orientation are not determined: both linear solvers report the deficiency and
/// locate it on that pose alone. With three points the same camera is determined, and no pose is
/// listed.
#[test]
fn a_rank_deficiency_is_located_on_the_pose_it_lies_on() {
    let (undetermined, determined) = (
        problem(&few_observations(2), Lens::Calibrated, 0.5),
        problem(&few_observations(3), Lens::Calibrated, 0.5),
    );
    for solver in [LinearSolver::Direct, LinearSolver::Iterative] {
        let config = SolveConfig::default()
            .with_max_iterations(100)
            .with_linear_solver(solver);
        let solution = NativeBundleAdjuster::new()
            .solve(&undetermined, config)
            .unwrap();
        let report = solution.report();
        assert_eq!(
            (report.status(), report.diagnostics().observability()),
            DEFICIENT,
            "{solver:?}"
        );
        assert_eq!(report.rank_deficient_poses(), [8], "{solver:?}");

        let solution = NativeBundleAdjuster::new()
            .solve(&determined, config)
            .unwrap();
        let report = solution.report();
        assert!(
            full_rank((report.status(), report.diagnostics().observability())),
            "{solver:?}"
        );
        assert!(report.rank_deficient_poses().is_empty(), "{solver:?}");
    }
}

/// Two cameras that see two points each leave near-null directions on both, which mix in the
/// direction the search finds: both linear solvers list the two poses, whatever their shares.
#[test]
fn two_separate_weak_cameras_are_both_located() {
    let problem = problem(&two_weak_cameras(), Lens::Calibrated, 0.5);
    for solver in [LinearSolver::Direct, LinearSolver::Iterative] {
        let config = SolveConfig::default()
            .with_max_iterations(100)
            .with_linear_solver(solver);
        let solution = NativeBundleAdjuster::new().solve(&problem, config).unwrap();
        let report = solution.report();
        assert_eq!(
            (report.status(), report.diagnostics().observability()),
            DEFICIENT,
            "{solver:?}"
        );
        assert_eq!(report.rank_deficient_poses(), [8, 9], "{solver:?}");
    }
}

/// Self-calibration does not search for the direction: the free focal lengths of the ninth
/// camera's scene leave it rank deficient, and the list stays empty.
#[test]
fn a_self_calibrating_solve_locates_no_pose() {
    let solution = NativeBundleAdjuster::new()
        .solve(
            &problem(&few_observations(3), Lens::Focal(WAIVED), 0.5),
            SolveConfig::default().with_max_iterations(100),
        )
        .unwrap();
    let report = solution.report();
    assert_eq!(
        (report.status(), report.diagnostics().observability()),
        DEFICIENT
    );
    assert!(report.rank_deficient_poses().is_empty());
}

/// Without noise, forward motion at one focal length and a fronto-parallel planar scene with a
/// free lens trade the focal length against depth exactly; noise breaks the tie. A ninth camera
/// that sees three points is determined once its lens is known.
#[test]
fn critical_motions_and_determined_cameras_keep_their_verdicts() {
    let (forward, fronto) = (forward_motion(), fronto_parallel_plane());
    assert_eq!(outcome(&forward, Lens::Focal(WAIVED), 0.0), DEFICIENT);
    assert!(full_rank(outcome(&forward, Lens::Focal(WAIVED), 0.5)));
    assert_eq!(outcome(&fronto, Lens::FocalRadial(WAIVED), 0.0), DEFICIENT);
    assert!(full_rank(outcome(&fronto, Lens::FocalRadial(WAIVED), 0.5)));
    let (poses, points) = arc();
    let generic = Scene::new(poses, points, 600.0, false);
    assert!(full_rank(outcome(&generic, Lens::Focal(WAIVED), 0.5)));
    let three = few_observations(3);
    for lens in [Lens::Calibrated, Lens::Focal(REQUIRED)] {
        assert!(full_rank(outcome(&three, lens, 0.5)), "{lens:?}");
    }
}

/// The certificate runs on one thread: neither the verdict nor the solution depends on the pool.
#[cfg(feature = "parallel")]
#[test]
fn the_verdict_does_not_depend_on_the_thread_count() {
    let problem = problem(&few_observations(3), Lens::Focal(WAIVED), 0.5);
    let solve = |threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| NativeBundleAdjuster::new().solve(&problem, SolveConfig::default()))
            .unwrap()
    };
    let reference = solve(1);
    assert_eq!(
        reference.report().diagnostics().observability(),
        Observability::RankDeficient
    );
    for threads in [4, 9] {
        let solution = solve(threads);
        assert_eq!(solution.report().status(), reference.report().status());
        assert_eq!(
            solution.report().diagnostics().observability(),
            Observability::RankDeficient
        );
        assert_eq!(solution.poses(), reference.poses());
        assert_eq!(solution.intrinsics(), reference.intrinsics());
        assert_eq!(solution.points(), reference.points());
    }
}

/// The search runs on one thread, like the certificate: the located poses do not depend on the
/// pool.
#[cfg(feature = "parallel")]
#[test]
fn the_located_poses_do_not_depend_on_the_thread_count() {
    for scene in [few_observations(2), two_weak_cameras()] {
        let problem = problem(&scene, Lens::Calibrated, 0.5);
        let located = |threads| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| {
                    NativeBundleAdjuster::new()
                        .solve(&problem, SolveConfig::default().with_max_iterations(100))
                })
                .unwrap()
                .report()
                .rank_deficient_poses()
                .to_vec()
        };
        let reference = located(1);
        assert!(!reference.is_empty());
        for threads in [2, 7] {
            assert_eq!(located(threads), reference, "{threads} threads");
        }
    }
}
