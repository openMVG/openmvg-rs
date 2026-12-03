// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The scene length of the candidate rule is not inflated by a far point.
//!
//! A camera counts as collapsed onto a point nearer than a fraction of the scene length. A scene
//! length taken as the root mean square of the point coordinates, or as the distance to the
//! farthest camera, grows with one far point or camera; every other point then falls under the
//! fraction and is held at its input position while only the cameras move.

use super::super::*;
use super::fixture::{FOCAL, Fixture, PRINCIPAL, fixture, project};
use crate::kernel::multi_view::PixelObservation;
use crate::kernel::multi_view::model::transform;
use crate::kernel::multi_view::self_calibration::{RadialCamera, SelfCalibratingMeasurements};

const NEAR_POINTS: usize = 24;

/// The 24-point fixture plus one point ten million units away, seen by the first two cameras. It
/// has no parallax, so it is held itself; the other points must still move.
fn fixture_with_a_far_point() -> Fixture {
    let mut fixture = fixture(4, NEAR_POINTS, 4);
    let far = [0.3, -0.2, 1.0e7];
    fixture.points.push(far);
    for observing in [0, 1] {
        let seen = transform(&fixture.poses[observing], &far);
        fixture
            .observations
            .push(PixelObservation::new(observing, project(&seen)));
    }
    fixture.offsets.push(fixture.observations.len());
    fixture
}

fn assert_every_near_point_moved(
    fixture: &Fixture,
    points: &[[f64; 3]],
    initial_rmse: f64,
    final_rmse: f64,
) {
    let held = (0..NEAR_POINTS)
        .filter(|&point| points[point] == fixture.points[point])
        .count();
    assert_eq!(held, 0);
    assert!(
        final_rmse < 0.01 * initial_rmse,
        "{initial_rmse} -> {final_rmse}"
    );
}

#[test]
fn one_far_point_does_not_hold_the_others() {
    let fixture = fixture_with_a_far_point();
    let measurements = MultiViewMeasurements::FixedPerspective {
        observations: &fixture.observations,
        point_offsets: &fixture.offsets,
        cameras: &fixture.cameras,
    };
    let gauge = ScaleGauge::Free;
    let backends = [
        SparseWorkspaceOptions::direct(),
        SparseWorkspaceOptions::iterative_schur(IterativeSchurOptions::new()),
        #[cfg(feature = "parallel")]
        SparseWorkspaceOptions::direct_parallel(2),
        #[cfg(feature = "parallel")]
        SparseWorkspaceOptions::iterative_schur(
            IterativeSchurOptions::new()
                .with_matvec(RetainedSchurMatvec::RecomputedParallel { threads: 2 }),
        ),
        #[cfg(feature = "parallel")]
        SparseWorkspaceOptions::iterative_schur(
            IterativeSchurOptions::new()
                .with_matvec(RetainedSchurMatvec::PointMajorParallel { threads: 2 }),
        ),
    ];
    for backend in backends {
        let mut poses = fixture.poses.clone();
        let mut points = fixture.points.clone();
        let mut workspace = SparseWorkspace::try_new(
            SparseTopology::calibrated(poses.len(), measurements, gauge),
            backend,
        )
        .expect("fixture topology is valid");

        let report = refine_ba_multi_view_sparse(
            &mut poses,
            &mut points,
            measurements,
            gauge,
            &mut workspace,
            Options::l2(50),
            NoiseModel::Unit,
        )
        .expect("noise-free fixture solves");

        assert_every_near_point_moved(&fixture, &points, report.initial_rmse, report.final_rmse);
    }
}

#[test]
fn one_far_point_does_not_hold_the_others_in_self_calibration() {
    let fixture = fixture_with_a_far_point();
    // Centered pixels of one radial camera with the fixture's focal length.
    let centered: Vec<PixelObservation> = fixture
        .observations
        .iter()
        .map(|observation| {
            PixelObservation::new(
                observation.camera,
                [
                    observation.point[0] - PRINCIPAL[0],
                    (observation.point[1] - PRINCIPAL[1]) * FOCAL[0] / FOCAL[1],
                ],
            )
        })
        .collect();
    let measurements = SelfCalibratingMeasurements::new(&centered, &fixture.offsets);
    let camera_to_group = [0; 4];
    let fixed = FixedVariableBlocks {
        intrinsics: &[true],
        ..FixedVariableBlocks::NONE
    };
    let gauge = ScaleGauge::Free;
    let workspace = |kind: usize| match kind {
        0 => SparseWorkspace::try_new(
            SparseTopology::grouped(4, 1, &camera_to_group, measurements, gauge)
                .with_fixed_blocks(fixed),
            SparseWorkspaceOptions::direct(),
        ),
        #[cfg(feature = "parallel")]
        1 => SparseWorkspace::try_new(
            SparseTopology::grouped(4, 1, &camera_to_group, measurements, gauge)
                .with_fixed_blocks(fixed),
            SparseWorkspaceOptions::direct_parallel(2),
        ),
        _ => SparseWorkspace::try_new(
            SparseTopology::grouped(4, 1, &camera_to_group, measurements, gauge)
                .with_fixed_blocks(fixed),
            SparseWorkspaceOptions::iterative_schur(IterativeSchurOptions::new()),
        ),
    };
    for kind in [
        0,
        #[cfg(feature = "parallel")]
        1,
        2,
    ] {
        let mut poses = fixture.poses.clone();
        let mut points = fixture.points.clone();
        let mut groups = [RadialCamera::new(FOCAL[0], 0.0, 0.0)];
        let mut workspace = workspace(kind).expect("grouped fixture topology is valid");

        let report = refine_ba_multi_view_self_calibrating_grouped_sparse_with_factors(
            &mut poses,
            &mut points,
            &mut [],
            &mut groups,
            &camera_to_group,
            measurements,
            gauge,
            fixed,
            BundleAdjustmentPriors::NONE,
            &mut workspace,
            Options::l2(50),
            NoiseModel::Unit,
        )
        .expect("noise-free fixture solves");

        assert_every_near_point_moved(&fixture, &points, report.initial_rmse, report.final_rmse);
    }
}
