// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Rows that name views solve like rows that name their cameras.

use super::super::*;
use super::fixture::fixture;
use crate::kernel::multi_view::PixelObservation;
use crate::kernel::multi_view::self_calibration::{RadialCamera, SelfCalibratingMeasurements};

/// The views of [`relabeled`]: view `v` is taken from camera `VIEW_CAMERAS[v]`.
const VIEW_CAMERAS: [usize; 8] = [3, 0, 7, 1, 6, 2, 5, 4];

/// `observations` with each row naming the view of its camera.
fn relabeled(observations: &[PixelObservation]) -> Vec<PixelObservation> {
    observations
        .iter()
        .map(|observation| {
            let view = VIEW_CAMERAS
                .iter()
                .position(|&camera| camera == observation.camera)
                .expect("every camera has a view");
            PixelObservation::new(view, observation.point)
        })
        .collect()
}

/// The workspace options of each camera solver; the views must give the same bits on each. The
/// third forces the exact fallback of the retained operator, with a tight tolerance and one PCG
/// step.
fn solvers() -> Vec<SparseWorkspaceOptions> {
    let solvers = vec![
        SparseWorkspaceOptions::direct(),
        SparseWorkspaceOptions::iterative_schur(IterativeSchurOptions::new()),
        SparseWorkspaceOptions::iterative_schur(
            IterativeSchurOptions::new()
                .with_maximum_iterations(1)
                .with_relative_tolerance(1e-14),
        ),
    ];
    // The parallel direct assembly and the sharded retained operator.
    #[cfg(feature = "parallel")]
    let solvers = solvers
        .into_iter()
        .chain([
            SparseWorkspaceOptions::direct_parallel(2),
            SparseWorkspaceOptions::iterative_schur(
                IterativeSchurOptions::new()
                    .with_matvec(RetainedSchurMatvec::PointMajorParallel { threads: 2 }),
            ),
        ])
        .collect();
    solvers
}

/// The bits of a solve's poses, points and lenses, its cost, and its step counts.
fn bits(
    poses: &[RelativePose],
    points: &[[f64; 3]],
    lenses: &[RadialCamera],
    report: &SparseBundleAdjustmentReport,
) -> (Vec<u64>, u64, usize, usize) {
    let values = poses
        .iter()
        .flat_map(|pose| pose.rotation.into_iter().flatten().chain(pose.translation))
        .chain(points.iter().copied().flatten())
        .chain(
            lenses
                .iter()
                .flat_map(|lens| [lens.focal, lens.k1, lens.k2]),
        )
        .map(f64::to_bits)
        .collect();
    (
        values,
        report.final_cost.to_bits(),
        report.accepted_step_count,
        report.direct_fallback_steps,
    )
}

/// A self-calibrating table whose rows name views, one per camera in another order, each seen
/// through its camera's group, solves to the same bits as the table that names the cameras, with
/// the exact, the iterative and the fallback camera solvers: the views change no pattern, run or
/// edge, only how a row finds them.
#[test]
fn self_calibrating_rows_that_name_views_solve_to_the_bits_of_their_cameras() {
    let fixture = fixture(8, 96, 5);
    let camera_to_group = [0, 0, 1, 1, 0, 1, 0, 1];
    let view_to_group = VIEW_CAMERAS.map(|camera| camera_to_group[camera]);
    let view_observations = relabeled(&fixture.observations);
    let gauge = ScaleGauge::FixedBaseline { camera: 1 };
    let solve = |options, views: bool| {
        let (observations, map, view_poses): (&[PixelObservation], &[usize], &[usize]) = if views {
            (&view_observations, &view_to_group, &VIEW_CAMERAS)
        } else {
            (&fixture.observations, &camera_to_group, &[])
        };
        let measurements = SelfCalibratingMeasurements::new(observations, &fixture.offsets)
            .with_view_poses(view_poses);
        let (mut poses, mut points) = (fixture.poses.clone(), fixture.points.clone());
        let mut lenses = [
            RadialCamera::new(500.0, 0.01, -0.001),
            RadialCamera::new(510.0, -0.01, 0.001),
        ];
        let mut workspace = SparseWorkspace::try_new(
            SparseTopology::grouped(poses.len(), lenses.len(), map, measurements, gauge),
            options,
        )
        .expect("the grouped fixture topology is valid");
        let report = refine_ba_multi_view_self_calibrating_grouped_sparse_with_factors(
            &mut poses,
            &mut points,
            &mut [],
            &mut lenses,
            map,
            measurements,
            gauge,
            FixedVariableBlocks::NONE,
            BundleAdjustmentPriors::NONE,
            &mut workspace,
            Options::l2(4),
            NoiseModel::Unit,
        )
        .expect("the grouped fixture solves");
        bits(&poses, &points, &lenses, &report)
    };
    for (solver, options) in solvers().into_iter().enumerate() {
        let cameras = solve(options, false);
        assert!(cameras.2 > 0);
        assert_eq!(cameras.3 > 0, solver == 2);
        assert_eq!(solve(options, true), cameras);
    }
}

/// A calibrated table whose rows name views, one per camera in another order, each through its
/// camera's lens, solves to the same bits as the table that names the cameras.
#[test]
fn calibrated_rows_that_name_views_solve_to_the_bits_of_their_cameras() {
    let fixture = fixture(8, 96, 5);
    let view_observations = relabeled(&fixture.observations);
    let view_cameras = VIEW_CAMERAS.map(|camera| fixture.cameras[camera].clone());
    let gauge = ScaleGauge::FixedBaseline { camera: 1 };
    let solve = |options, views: bool| {
        let measurements = if views {
            MultiViewMeasurements::FixedPerspectiveViews {
                observations: &view_observations,
                point_offsets: &fixture.offsets,
                cameras: &view_cameras,
                view_poses: &VIEW_CAMERAS,
                view_sensors: &[],
            }
        } else {
            MultiViewMeasurements::FixedPerspective {
                observations: &fixture.observations,
                point_offsets: &fixture.offsets,
                cameras: &fixture.cameras,
            }
        };
        let (mut poses, mut points) = (fixture.poses.clone(), fixture.points.clone());
        let mut workspace =
            SparseWorkspace::try_new(SparseTopology::calibrated(8, measurements, gauge), options)
                .expect("the fixture topology is valid");
        let report = refine_ba_multi_view_sparse_with_factors(
            &mut poses,
            &mut points,
            &mut [],
            measurements,
            gauge,
            FixedVariableBlocks::NONE,
            BundleAdjustmentPriors::NONE,
            &mut workspace,
            Options::l2(4),
            NoiseModel::Unit,
        )
        .expect("the fixture solves");
        bits(&poses, &points, &[], &report)
    };
    for (solver, options) in solvers().into_iter().enumerate() {
        let cameras = solve(options, false);
        assert!(cameras.2 > 0);
        assert_eq!(cameras.3 > 0, solver == 2);
        assert_eq!(solve(options, true), cameras);
    }
}
