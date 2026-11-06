// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! What a change of world units or of gauge anchor changes in a native solve.
//!
//! The formulation is dimensionless: every step, floor, bound and stop test is an angle or a ratio,
//! so a change of world units changes no decision. A power of two also scales every native
//! coordinate exactly, but the lengths that make the formulation dimensionless, each camera's
//! depth and the scene length, are geometric means formed from a sum of logarithms and an
//! exponential, whose rounding does not scale with the power of two. Where they only enter
//! comparisons, as in these fixtures, where no camera step bound is active, the solve repeats bit
//! for bit. An active bound multiplies the step by a depth, and the solve then reaches the same
//! decisions with objectives that agree to rounding
//! (`an_active_step_bound_reaches_the_same_decisions_in_any_world_units` in
//! `tests/native_capabilities.rs`). Other factors round differently and must still reach the same
//! decisions. The bounds are the measured values with a small margin.

use super::*;
use crate::{ResidualScale, RobustLoss};
use openmvg_core::PixelThreshold;

/// `problem` with every camera center, point and metric baseline multiplied by `scale`.
fn scaled(problem: &BundleProblem, scale: f64) -> BundleProblem {
    let poses = (problem.poses().iter())
        .map(|pose| {
            let center = Point3::from(pose.pose().center().coords * scale);
            let moved =
                WorldToCameraPose::from_rotation_center(*pose.pose().rotation(), center).unwrap();
            BundlePose::new(moved, pose.variables())
        })
        .collect();
    let points = (problem.points().iter())
        .map(|point| {
            BundlePoint::try_new(Point3::from(point.position().coords * scale))
                .unwrap()
                .with_fixed(point.is_fixed())
        })
        .collect();
    let gauge = match problem.gauge() {
        Gauge::FixedBaseline {
            first,
            second,
            distance,
        } => Gauge::FixedBaseline {
            first,
            second,
            distance: distance * scale,
        },
        gauge => gauge,
    };
    BundleProblem::builder(
        poses,
        problem.intrinsics().to_vec(),
        problem.views().to_vec(),
        points,
        problem.observations().to_vec(),
    )
    .with_residual_space(problem.residual_space())
    .with_robust_loss(problem.robust_loss())
    .with_gauge(gauge)
    .build()
    .unwrap()
}

/// `problem` under a Cauchy loss and a free gauge, with up to half a pixel of seeded noise on
/// every observation, every 37th one 25 px off, and one more point that a fixed camera behind
/// pose 0 sees on the same viewing ray: that point has no depth and the solve quarantines it.
fn rough(problem: &BundleProblem) -> BundleProblem {
    let mut state = 0x5eed_u64;
    let mut uniform = || {
        state =
            (state.wrapping_mul(6_364_136_223_846_793_005)).wrapping_add(1_442_695_040_888_963_407);
        (state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
    };
    let mut observations: Vec<_> = (problem.observations().iter().enumerate())
        .map(|(index, observation)| {
            let outlier = if index % 37 == 0 { 25.0 } else { 0.0 };
            let pixel = observation.pixel() + Vector2::new(uniform() + outlier, uniform());
            BundleObservation::try_new(observation.view(), observation.point(), pixel).unwrap()
        })
        .collect();
    let anchor = problem.poses()[0].pose();
    let lone =
        anchor.center() + 5.0 * (anchor.rotation().inverse() * Vector3::new(0.05, -0.04, 1.0));
    let behind = WorldToCameraPose::from_rotation_center(
        *anchor.rotation(),
        anchor.center() - 0.2 * (lone - anchor.center()),
    )
    .unwrap();
    let mut poses = problem.poses().to_vec();
    poses.push(BundlePose::new(behind, PoseVariables::FIXED));
    let mut points = problem.points().to_vec();
    points.push(BundlePoint::try_new(lone).unwrap());
    let camera = problem.intrinsics()[0].intrinsics().camera();
    let mut views = problem.views().to_vec();
    for pose in [0, poses.len() - 1] {
        let seen = poses[pose].pose().project_to_camera(&lone);
        let pixel = CameraModel::project(camera, &seen.coords).unwrap();
        let view = view_index(&mut views, pose, 0);
        observations.push(BundleObservation::try_new(view, points.len() - 1, pixel).unwrap());
    }
    let loss = RobustLoss::Cauchy(ResidualScale::Pixels(PixelThreshold::try_new(2.0).unwrap()));
    BundleProblem::builder(
        poses,
        problem.intrinsics().to_vec(),
        views,
        points,
        observations,
    )
    .with_robust_loss(loss)
    .with_gauge(Gauge::Free)
    .build()
    .unwrap()
}

/// [`mixed_model_fixture`] with only central pixels in the last three cameras, so the group they
/// share cannot be certified.
fn thin_third_group() -> BundleProblem {
    let (truth, initial) = mixed_cameras();
    mixed_model_fixture_observing(&truth, &initial, [SELF_CALIBRATE; 3], |camera, pixel| {
        camera < 6 || (pixel - Point2::new(320.0, 240.0)).norm() < 100.0
    })
}

fn relative(actual: f64, expected: f64) -> f64 {
    ((actual - expected) / expected).abs()
}

/// Both camera solvers, the exact one and PCG, repeat a solve bit for bit when a power of two
/// scales the scene, no camera step bound being active, and reach the same decisions in the same
/// iterations otherwise: no step, floor, bound or stop test depends on world units. The objectives
/// agree to 3e-15 relative on the exact solver and to 8e-12 on PCG, whose truncated steps round
/// differently.
#[test]
fn a_change_of_world_units_changes_no_decision() {
    let (truth, _) = mixed_cameras();
    let calibrated = mixed_model_fixture(&truth, &truth, [IntrinsicVariables::FIXED; 3]);
    let exact = SolveConfig::default();
    let iterative = exact.with_linear_solver(crate::LinearSolver::Iterative);
    for (config, solver, bound) in [
        (exact, crate::LinearSolver::Direct, 1e-14),
        (iterative, crate::LinearSolver::Iterative, 1e-10),
    ] {
        for (problem, held) in [
            (rough(&calibrated), &[][..]),
            (rough(&thin_third_group()), &[2][..]),
        ] {
            let solve = |problem: &BundleProblem| {
                NativeBundleAdjuster::new().solve(problem, config).unwrap()
            };
            let reference = solve(&problem);
            let report = reference.report();
            assert_eq!(reference.quarantined_points(), [problem.points().len() - 1]);
            assert_eq!(report.unconstrained_intrinsics(), held);
            assert_eq!(report.diagnostics().linear_solver(), Some(solver));

            for scale in [2f64.powi(-10), 2f64.powi(10)] {
                let scaled = solve(&scaled(&problem, scale));
                assert_eq!(scaled.report().status(), report.status());
                assert_eq!(scaled.report().iteration_count(), report.iteration_count());
                assert_eq!(
                    scaled.report().final_objective().to_bits(),
                    report.final_objective().to_bits()
                );
                assert_eq!(scaled.quarantined_points(), reference.quarantined_points());
                assert_eq!(scaled.report().unconstrained_intrinsics(), held);
                assert_eq!(scaled.intrinsics(), reference.intrinsics());
                for (pose, expected) in scaled.poses().iter().zip(reference.poses()) {
                    assert_eq!(pose.rotation(), expected.rotation());
                    assert_eq!(pose.center().coords, expected.center().coords * scale);
                }
                for (point, expected) in scaled.points().iter().zip(reference.points()) {
                    assert_eq!(point.coords, expected.coords * scale);
                }
            }

            for scale in [1e3, 1e-3, 1e8, 1e-8] {
                let solution = solve(&scaled(&problem, scale));
                assert_eq!(solution.report().status(), report.status(), "{scale}");
                assert_eq!(
                    solution.quarantined_points(),
                    reference.quarantined_points()
                );
                assert_eq!(solution.report().unconstrained_intrinsics(), held);
                assert_eq!(
                    solution.report().iteration_count(),
                    report.iteration_count()
                );
                let objective = solution.report().final_objective();
                assert!(
                    relative(objective, report.final_objective()) < bound,
                    "{scale}"
                );
            }
        }
    }
}

/// `problem` anchored at pose `anchor` instead of pose 0: `anchor` fixed at its input pose, pose
/// 0 free, and the baseline from `anchor` to the next pose held at its input length.
fn anchored_at(problem: &BundleProblem, anchor: usize) -> BundleProblem {
    let poses: Vec<_> = (problem.poses().iter().enumerate())
        .map(|(index, pose)| {
            let variables = match index {
                _ if index == anchor => PoseVariables::FIXED,
                0 => PoseVariables::FREE,
                _ => pose.variables(),
            };
            BundlePose::new(pose.pose().clone(), variables)
        })
        .collect();
    let distance = (poses[anchor + 1].pose().center() - poses[anchor].pose().center()).norm();
    BundleProblem::builder(
        poses,
        problem.intrinsics().to_vec(),
        problem.views().to_vec(),
        problem.points().to_vec(),
        problem.observations().to_vec(),
    )
    .with_gauge(Gauge::FixedBaseline {
        first: anchor,
        second: anchor + 1,
        distance,
    })
    .build()
    .unwrap()
}

#[test]
fn the_intrinsic_certificate_ignores_world_units_and_the_anchor() {
    // Exact observations, so every variant converges to the same scene up to a similarity, where
    // the intrinsic marginals are equal. Certification then holds the same group everywhere.
    let problem = thin_third_group();
    let deviations = super::super::self_calibration::first_solve_intrinsic_deviations;
    let held = |problem: &BundleProblem| {
        let solution = NativeBundleAdjuster::new()
            .solve(problem, SolveConfig::default())
            .unwrap();
        solution.report().unconstrained_intrinsics().to_vec()
    };
    let reference = deviations(&problem);
    assert_eq!(held(&problem), [2]);

    for scale in [2f64.powi(-10), 2f64.powi(10)] {
        let scaled = scaled(&problem, scale);
        assert_eq!(deviations(&scaled), reference);
        assert_eq!(held(&scaled), [2]);
    }

    // The largest relative difference is 1.2e-12 for a change of units, the rounding of the
    // converged state, and 1.2e-9 for the anchor change, which moves the converged state and the
    // certification damping. The anchor bound, about 100 times that drift, still pins the held
    // groups: the deviations sit far from the 0.01 corner threshold certification compares them
    // with.
    for (variant, bound) in [
        (scaled(&problem, 1e3), 3e-12),
        (scaled(&problem, 1e-3), 3e-12),
        (scaled(&problem, 1e8), 3e-12),
        (anchored_at(&problem, 3), 1e-7),
        (scaled(&anchored_at(&problem, 3), 1e3), 1e-7),
    ] {
        assert_eq!(held(&variant), [2]);
        let variant = deviations(&variant);
        assert_eq!(variant.len(), reference.len());
        for (group, expected) in variant.iter().zip(&reference) {
            assert_eq!(group.len(), expected.len());
            for (&actual, &expected) in group.iter().zip(expected) {
                assert!(relative(actual, expected) < bound, "{actual} != {expected}");
            }
        }
    }
}
