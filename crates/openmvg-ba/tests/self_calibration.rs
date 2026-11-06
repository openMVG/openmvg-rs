// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

use openmvg_ba::kernel::{
    RelativePose, multi_view::BundleAdjustmentPriors, multi_view::FixedVariableBlocks,
    multi_view::MultiViewBundleAdjustmentError, multi_view::PixelObservation,
    multi_view::RadialIntrinsicPrior, multi_view::ScaleGauge,
    multi_view::dense::MultiViewBundleAdjustmentCovarianceError,
    multi_view::self_calibration::RadialCamera,
    multi_view::self_calibration::SelfCalibratingMeasurements,
    multi_view::self_calibration::SelfCalibrationWorkspace,
    multi_view::self_calibration::covariance_ba_multi_view_self_calibrating_dense,
    multi_view::self_calibration::covariance_ba_multi_view_self_calibrating_grouped_dense,
    multi_view::sparse::IterativeSchurOptions, multi_view::sparse::SparseBundleAdjustmentError,
    multi_view::sparse::SparseBundleAdjustmentReport,
    multi_view::sparse::SparseCameraRankAssessment, multi_view::sparse::SparseTopology,
    multi_view::sparse::SparseWorkspace, multi_view::sparse::SparseWorkspaceOptions,
    multi_view::sparse::refine_ba_multi_view_self_calibrating_grouped_sparse_with_factors,
};
use openmvg_ba::numerics::manifold;
use openmvg_ba::numerics::refine::{Loss, NoiseModel, Options};

/// One intrinsic group per camera: the per-view self-calibration model.
const PER_VIEW: [usize; 4] = [0, 1, 2, 3];

fn identity_pose() -> RelativePose {
    RelativePose::new(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        [0.0; 3],
    )
}

#[test]
fn self_calibration_contract_fixture_freezes_state_and_workspace_reuse() {
    let truth_poses = [
        identity_pose(),
        RelativePose::new(manifold::exp_so3(&[0.01, 0.05, -0.01]), [0.7, 0.03, 0.08]),
        RelativePose::new(manifold::exp_so3(&[-0.03, -0.04, 0.02]), [-0.6, 0.07, 0.12]),
    ];
    let truth_cameras = [
        RadialCamera::new(680.0, 0.03, -0.01),
        RadialCamera::new(720.0, -0.025, 0.008),
        RadialCamera::new(700.0, 0.015, -0.006),
    ];
    let truth_points: Vec<_> = (0..30)
        .map(|index| {
            [
                -1.2 + 0.42 * (index % 6) as f64,
                -0.8 + 0.38 * (index / 6) as f64,
                3.6 + 0.19 * (index % 5) as f64,
            ]
        })
        .collect();
    let mut observations = Vec::with_capacity(3 * truth_points.len());
    let mut offsets = Vec::with_capacity(truth_points.len() + 1);
    offsets.push(0);
    for point in &truth_points {
        for camera in 0..3 {
            observations.push(PixelObservation::new(
                camera,
                project(
                    truth_cameras[camera],
                    transform(truth_poses[camera], *point),
                ),
            ));
        }
        offsets.push(observations.len());
    }
    assert_eq!(
        offsets,
        (0..=truth_points.len())
            .map(|point| 3 * point)
            .collect::<Vec<_>>()
    );
    let (tracks, remainder) = observations.as_chunks::<3>();
    assert!(remainder.is_empty());
    assert!(
        tracks
            .iter()
            .all(|track| track.iter().map(|observation| observation.camera).eq(0..3))
    );
    let mut poses = truth_poses;
    poses[1].rotation = manifold::mat_mul(
        &manifold::exp_so3(&[0.004, -0.003, 0.002]),
        &poses[1].rotation,
    );
    poses[2].translation[1] -= 0.012;
    let baseline = poses[1]
        .translation
        .iter()
        .map(|value| value * value)
        .sum::<f64>()
        .sqrt();
    let mut estimated_points: Vec<_> = truth_points
        .iter()
        .enumerate()
        .map(|(index, point)| [point[0] + 0.01 * (index as f64).sin(), point[1], point[2]])
        .collect();
    let mut cameras = [
        truth_cameras[0],
        RadialCamera::new(735.0, -0.02, 0.006),
        RadialCamera::new(685.0, 0.01, -0.004),
    ];
    let initial_poses = poses;
    let initial_points = estimated_points.clone();
    let initial_cameras = cameras;
    let fixed_camera = cameras[0];
    let fixed_intrinsics = [true, false, false];
    let intrinsic_priors = [RadialIntrinsicPrior {
        intrinsic: 1,
        focal: truth_cameras[1].focal,
        k1: truth_cameras[1].k1,
        k2: truth_cameras[1].k2,
        sqrt_information: [[0.2, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
    }];
    let camera_to_group = &PER_VIEW[..3];
    let measurements = SelfCalibratingMeasurements::new(&observations, &offsets);
    let gauge = ScaleGauge::FixedBaseline { camera: 1 };
    let fixed = FixedVariableBlocks {
        camera_poses: &[],
        points: &[],
        intrinsics: &fixed_intrinsics,
        intrinsic_dimensions: &[],
    };
    let priors = BundleAdjustmentPriors {
        poses: &[],
        points: &[],
        intrinsics: &intrinsic_priors,
    };
    let new_workspace = || {
        SparseWorkspace::try_new(
            SparseTopology::grouped(3, 3, camera_to_group, measurements, gauge)
                .with_fixed_blocks(fixed),
            SparseWorkspaceOptions::direct(),
        )
        .expect("small workspace must fit")
    };
    let solve = |poses: &mut [RelativePose],
                 points: &mut [[f64; 3]],
                 cameras: &mut [RadialCamera],
                 workspace: &mut SparseWorkspace| {
        refine_ba_multi_view_self_calibrating_grouped_sparse_with_factors(
            poses,
            points,
            cameras,
            camera_to_group,
            measurements,
            gauge,
            fixed,
            priors,
            workspace,
            Options::l2(100),
            NoiseModel::Unit,
        )
    };
    let mut workspace = new_workspace();
    let report = solve(
        &mut poses,
        &mut estimated_points,
        &mut cameras,
        &mut workspace,
    )
    .expect("fixed and prior intrinsic blocks are valid");

    assert_eq!(cameras[0], fixed_camera);
    assert_eq!(report.fixed_baseline, Some(baseline));
    let final_baseline = poses[1]
        .translation
        .iter()
        .map(|value| value * value)
        .sum::<f64>()
        .sqrt();
    assert!((final_baseline - baseline).abs() <= 1e-12 * baseline);
    assert!((report.initial_cost - 863.644_893_653_298_3).abs() <= 1e-8);
    assert!(report.final_cost <= 1e-14, "{report:#?}");
    const FINAL_STATE_TOLERANCE: f64 = 5e-7;
    for (actual, expected) in poses.iter().zip(&truth_poses) {
        for (actual, expected) in actual
            .rotation
            .iter()
            .flatten()
            .zip(expected.rotation.iter().flatten())
        {
            assert!((actual - expected).abs() <= FINAL_STATE_TOLERANCE);
        }
        for (actual, expected) in actual.translation.iter().zip(expected.translation) {
            assert!((actual - expected).abs() <= FINAL_STATE_TOLERANCE);
        }
    }
    for (actual, expected) in estimated_points.iter().zip(&truth_points) {
        for (actual, expected) in actual.iter().zip(expected) {
            assert!((actual - expected).abs() <= FINAL_STATE_TOLERANCE);
        }
    }
    for (actual, expected) in cameras.iter().zip(&truth_cameras) {
        assert!((actual.focal - expected.focal).abs() <= FINAL_STATE_TOLERANCE);
        assert!((actual.k1 - expected.k1).abs() <= FINAL_STATE_TOLERANCE);
        assert!((actual.k2 - expected.k2).abs() <= FINAL_STATE_TOLERANCE);
    }

    let mut warm_poses = initial_poses;
    let mut warm_points = initial_points.clone();
    let mut warm_cameras = initial_cameras;
    let warm_report = solve(
        &mut warm_poses,
        &mut warm_points,
        &mut warm_cameras,
        &mut workspace,
    )
    .expect("a reused workspace must solve the same fixture");
    let mut fresh_poses = initial_poses;
    let mut fresh_points = initial_points.clone();
    let mut fresh_cameras = initial_cameras;
    let fresh_report = solve(
        &mut fresh_poses,
        &mut fresh_points,
        &mut fresh_cameras,
        &mut new_workspace(),
    )
    .expect("a fresh workspace must solve the same fixture");
    assert_eq!(warm_report, fresh_report);
    assert_eq!(warm_poses, fresh_poses);
    assert_eq!(warm_points, fresh_points);
    assert_eq!(warm_cameras, fresh_cameras);

    let mut invalid_cameras = initial_cameras;
    invalid_cameras[1].focal = 0.0;
    let invalid_cameras_before = invalid_cameras;
    let mut rollback_poses = initial_poses;
    let mut rollback_points = initial_points.clone();
    let rollback_error = solve(
        &mut rollback_poses,
        &mut rollback_points,
        &mut invalid_cameras,
        &mut workspace,
    );
    assert_eq!(
        rollback_error,
        Err(SparseBundleAdjustmentError::Problem(
            MultiViewBundleAdjustmentError::InvalidIntrinsics { camera: 1 }
        ))
    );
    assert_eq!(rollback_poses, initial_poses);
    assert_eq!(rollback_points, initial_points);
    assert_eq!(invalid_cameras, invalid_cameras_before);
}

#[test]
fn shared_intrinsic_groups_recover_one_block_for_multiple_views() {
    let truth_poses = [
        identity_pose(),
        RelativePose::new(manifold::exp_so3(&[0.02, 0.06, -0.01]), [0.7, 0.03, 0.08]),
        RelativePose::new(manifold::exp_so3(&[-0.04, -0.05, 0.02]), [-0.6, 0.07, 0.12]),
        RelativePose::new(manifold::exp_so3(&[0.05, -0.02, 0.03]), [0.2, -0.5, 0.1]),
    ];
    let camera_to_group = [0, 0, 1, 1];
    let truth_groups = [
        RadialCamera::new(680.0, 0.055, -0.022),
        RadialCamera::new(735.0, -0.042, 0.018),
    ];
    let truth_points: Vec<_> = (0..72)
        .map(|index| {
            [
                -1.4 + 0.34 * (index % 9) as f64,
                -1.0 + 0.3 * (index / 9) as f64,
                3.2 + 0.31 * (index % 7) as f64,
            ]
        })
        .collect();
    let mut observations = Vec::with_capacity(4 * truth_points.len());
    let mut offsets = Vec::with_capacity(truth_points.len() + 1);
    offsets.push(0);
    for point in &truth_points {
        for camera in 0..truth_poses.len() {
            observations.push(PixelObservation::new(
                camera,
                project(
                    truth_groups[camera_to_group[camera]],
                    transform(truth_poses[camera], *point),
                ),
            ));
        }
        offsets.push(observations.len());
    }

    let mut poses = truth_poses;
    for (camera, pose) in poses.iter_mut().enumerate().skip(1) {
        pose.rotation = manifold::mat_mul(
            &manifold::exp_so3(&[0.004, -0.003 * camera as f64, 0.002]),
            &pose.rotation,
        );
        pose.translation[0] += 0.01;
        pose.translation[1] -= 0.008;
    }
    let baseline = norm(&truth_poses[1].translation);
    let baseline_scale = baseline / norm(&poses[1].translation);
    poses[1].translation = poses[1].translation.map(|value| value * baseline_scale);
    let mut points: Vec<_> = truth_points
        .iter()
        .enumerate()
        .map(|(index, point)| {
            let phase = index as f64;
            [
                point[0] + 0.01 * phase.sin(),
                point[1] - 0.008 * phase.cos(),
                point[2] + 0.012 * (0.4 * phase).sin(),
            ]
        })
        .collect();
    let mut groups = [
        RadialCamera::new(700.0, 0.062, -0.026),
        RadialCamera::new(715.0, -0.035, 0.014),
    ];
    let initial_error: f64 = groups
        .iter()
        .zip(truth_groups)
        .map(|(estimate, truth)| {
            (estimate.focal / truth.focal - 1.0).abs()
                + (estimate.k1 - truth.k1).abs()
                + (estimate.k2 - truth.k2).abs()
        })
        .sum();
    let measurements = SelfCalibratingMeasurements::new(&observations, &offsets);
    let gauge = ScaleGauge::FixedBaseline { camera: 1 };
    let mut workspace = SparseWorkspace::try_new(
        SparseTopology::grouped(
            poses.len(),
            groups.len(),
            &camera_to_group,
            measurements,
            gauge,
        ),
        SparseWorkspaceOptions::direct(),
    )
    .expect("small grouped workspace must fit");
    let report = refine_ba_multi_view_self_calibrating_grouped_sparse_with_factors(
        &mut poses,
        &mut points,
        &mut groups,
        &camera_to_group,
        measurements,
        gauge,
        FixedVariableBlocks::NONE,
        BundleAdjustmentPriors::NONE,
        &mut workspace,
        Options::l2(100),
        NoiseModel::Unit,
    )
    .expect("well-conditioned grouped self-calibration must be valid");
    let final_error: f64 = groups
        .iter()
        .zip(truth_groups)
        .map(|(estimate, truth)| {
            (estimate.focal / truth.focal - 1.0).abs()
                + (estimate.k1 - truth.k1).abs()
                + (estimate.k2 - truth.k2).abs()
        })
        .sum();

    assert!(report.final_rmse < 1e-7, "{report:#?}");
    assert!(final_error < initial_error * 1e-3);
    assert_eq!(report.diagnostics.pose_dimension, 23);
    assert_eq!(
        report.diagnostics.pose_rank,
        SparseCameraRankAssessment::FullRank,
        "{report:#?}"
    );
    assert!((norm(&poses[1].translation) - baseline).abs() < 2e-13);

    let mut covariance_workspace = SelfCalibrationWorkspace::try_new(poses.len(), points.len())
        .expect("small grouped covariance workspace must fit");
    let covariance = covariance_ba_multi_view_self_calibrating_grouped_dense(
        &poses,
        &points,
        &groups,
        &camera_to_group,
        measurements,
        gauge,
        &mut covariance_workspace,
        Loss::L2,
        NoiseModel::Unit,
    )
    .expect("full-rank grouped self-calibration has finite covariance");
    assert_eq!(covariance.camera_parameter_range(0), Some(0..0));
    assert_eq!(covariance.camera_parameter_range(1), Some(0..5));
    assert_eq!(covariance.camera_parameter_range(2), Some(5..11));
    assert_eq!(covariance.camera_parameter_range(3), Some(11..17));
    assert_eq!(covariance.intrinsic_group_parameter_range(0), Some(17..20));
    assert_eq!(covariance.intrinsic_group_parameter_range(1), Some(20..23));

    // Every group is free in the dense covariance, so a group seen through a fixed lens is refused.
    let fixed_lenses = [
        Some(openmvg_core::camera::Camera::try_pinhole(730.0, 700.0, 320.0, 240.0).unwrap()),
        None,
    ];
    assert_eq!(
        covariance_ba_multi_view_self_calibrating_grouped_dense(
            &poses,
            &points,
            &groups,
            &camera_to_group,
            measurements.with_fixed_lenses(&fixed_lenses),
            gauge,
            &mut covariance_workspace,
            Loss::L2,
            NoiseModel::Unit,
        ),
        Err(MultiViewBundleAdjustmentCovarianceError::Problem(
            MultiViewBundleAdjustmentError::FixedLensNotHeld { group: 0 }
        ))
    );
}

fn transform(pose: RelativePose, point: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|row| {
        (0..3)
            .map(|column| pose.rotation[row][column] * point[column])
            .sum::<f64>()
            + pose.translation[row]
    })
}

fn project(camera: RadialCamera, point: [f64; 3]) -> [f64; 2] {
    let normalized = [point[0] / point[2], point[1] / point[2]];
    let radius_squared = normalized[0] * normalized[0] + normalized[1] * normalized[1];
    let distortion = 1.0 + camera.k1 * radius_squared + camera.k2 * radius_squared * radius_squared;
    normalized.map(|value| camera.focal * distortion * value)
}

fn norm(vector: &[f64; 3]) -> f64 {
    vector.iter().map(|value| value * value).sum::<f64>().sqrt()
}

/// Two LM iterations of per-view self-calibration from the exact state, so the report carries the
/// final rank and conditioning evidence of the true geometry.
fn exact_report(
    truth_poses: &[RelativePose],
    truth_points: &[[f64; 3]],
    truth_cameras: &[RadialCamera],
    gauge: ScaleGauge,
) -> SparseBundleAdjustmentReport {
    exact_report_with_options(
        truth_poses,
        truth_points,
        truth_cameras,
        gauge,
        SparseWorkspaceOptions::direct(),
    )
}

fn exact_report_with_options(
    truth_poses: &[RelativePose],
    truth_points: &[[f64; 3]],
    truth_cameras: &[RadialCamera],
    gauge: ScaleGauge,
    options: SparseWorkspaceOptions,
) -> SparseBundleAdjustmentReport {
    let mut observations = Vec::with_capacity(truth_poses.len() * truth_points.len());
    let mut offsets = Vec::with_capacity(truth_points.len() + 1);
    offsets.push(0);
    for point in truth_points {
        for camera in 0..truth_poses.len() {
            observations.push(PixelObservation::new(
                camera,
                project(
                    truth_cameras[camera],
                    transform(truth_poses[camera], *point),
                ),
            ));
        }
        offsets.push(observations.len());
    }
    let mut poses = truth_poses.to_vec();
    let mut points = truth_points.to_vec();
    let mut cameras = truth_cameras.to_vec();
    let camera_to_group = &PER_VIEW[..poses.len()];
    let measurements = SelfCalibratingMeasurements::new(&observations, &offsets);
    let mut workspace = SparseWorkspace::try_new(
        SparseTopology::grouped(
            poses.len(),
            cameras.len(),
            camera_to_group,
            measurements,
            gauge,
        ),
        options,
    )
    .expect("small diagnostic workspace must fit");
    refine_ba_multi_view_self_calibrating_grouped_sparse_with_factors(
        &mut poses,
        &mut points,
        &mut cameras,
        camera_to_group,
        measurements,
        gauge,
        FixedVariableBlocks::NONE,
        BundleAdjustmentPriors::NONE,
        &mut workspace,
        Options::l2(2),
        NoiseModel::Unit,
    )
    .expect("finite diagnostic geometry must be accepted")
}

/// Camera rank and conditioning of the undamped reduced system at the exact state, from the
/// dense covariance: `None` when the camera information is rank deficient, else the reciprocal
/// condition number of its observable part.
fn exact_camera_conditioning(
    truth_poses: &[RelativePose],
    truth_points: &[[f64; 3]],
    truth_cameras: &[RadialCamera],
) -> Option<f64> {
    let mut observations = Vec::with_capacity(truth_poses.len() * truth_points.len());
    let mut offsets = Vec::with_capacity(truth_points.len() + 1);
    offsets.push(0);
    for point in truth_points {
        for camera in 0..truth_poses.len() {
            observations.push(PixelObservation::new(
                camera,
                project(
                    truth_cameras[camera],
                    transform(truth_poses[camera], *point),
                ),
            ));
        }
        offsets.push(observations.len());
    }
    let mut workspace = SelfCalibrationWorkspace::try_new(truth_poses.len(), truth_points.len())
        .expect("small diagnostic covariance workspace must fit");
    let result = covariance_ba_multi_view_self_calibrating_dense(
        truth_poses,
        truth_points,
        truth_cameras,
        SelfCalibratingMeasurements::new(&observations, &offsets),
        ScaleGauge::FixedBaseline { camera: 1 },
        &mut workspace,
        Loss::L2,
        NoiseModel::Unit,
    );
    result.ok().map(|covariance| {
        covariance
            .diagnostics
            .observable_camera_hessian_reciprocal_condition_number
    })
}

#[test]
fn disabling_exact_rank_diagnostics_preserves_the_nonlinear_result() {
    let poses = [
        identity_pose(),
        RelativePose::new(manifold::exp_so3(&[0.01, 0.04, -0.02]), [0.8, 0.03, 0.1]),
        RelativePose::new(manifold::exp_so3(&[-0.03, 0.02, 0.01]), [-0.6, 0.08, 0.15]),
    ];
    let points: Vec<_> = (0..20)
        .map(|index| {
            [
                -1.0 + 0.4 * (index % 5) as f64,
                -0.6 + 0.4 * (index / 5) as f64,
                3.5 + 0.2 * (index % 3) as f64,
            ]
        })
        .collect();
    let cameras = [
        RadialCamera::new(680.0, 0.02, -0.005),
        RadialCamera::new(700.0, -0.01, 0.004),
        RadialCamera::new(720.0, 0.015, -0.003),
    ];

    // Exact rank diagnostics are optional only for the retained solver.
    let solve = |exact_rank: bool| {
        exact_report_with_options(
            &poses,
            &points,
            &cameras,
            ScaleGauge::FixedBaseline { camera: 1 },
            SparseWorkspaceOptions::iterative_schur(
                IterativeSchurOptions::new().with_exact_camera_rank_diagnostics(exact_rank),
            ),
        )
    };
    let assessed = solve(true);
    let unassessed = solve(false);

    assert_eq!(unassessed.status, assessed.status);
    assert_eq!(unassessed.iteration_count, assessed.iteration_count);
    assert_eq!(unassessed.final_cost, assessed.final_cost);
    assert_eq!(unassessed.final_rmse, assessed.final_rmse);
    assert_eq!(
        assessed.diagnostics.pose_rank,
        SparseCameraRankAssessment::FullRank,
        "{assessed:#?}"
    );
    assert_eq!(
        unassessed.diagnostics.pose_rank,
        SparseCameraRankAssessment::NotAssessed
    );
    assert_eq!(
        unassessed.diagnostics.weak_point_count,
        assessed.diagnostics.weak_point_count
    );
}

#[test]
fn four_view_self_calibration_recovers_focal_lengths_and_radial_distortion() {
    let truth_poses = [
        identity_pose(),
        RelativePose::new(
            manifold::exp_so3(&[0.025, 0.075, -0.018]),
            [0.72, 0.03, 0.08],
        ),
        RelativePose::new(
            manifold::exp_so3(&[-0.045, -0.065, 0.022]),
            [-0.61, 0.08, 0.13],
        ),
        RelativePose::new(
            manifold::exp_so3(&[0.06, -0.025, 0.035]),
            [0.18, -0.49, 0.1],
        ),
    ];
    let truth_cameras = [
        RadialCamera::new(690.0, 0.070, -0.030),
        RadialCamera::new(735.0, -0.045, 0.024),
        RadialCamera::new(665.0, 0.055, -0.018),
        RadialCamera::new(710.0, -0.065, 0.032),
    ];
    let truth_points: Vec<_> = (0..80)
        .map(|index| {
            let column = (index % 10) as f64;
            let row = (index / 10) as f64;
            [
                -1.65 + 0.37 * column,
                -1.15 + 0.33 * row,
                3.2 + 0.37 * (index % 7) as f64 + 0.08 * row,
            ]
        })
        .collect();
    let mut observations = Vec::with_capacity(4 * truth_points.len());
    let mut offsets = Vec::with_capacity(truth_points.len() + 1);
    offsets.push(0);
    for point in &truth_points {
        for camera in 0..truth_poses.len() {
            observations.push(PixelObservation::new(
                camera,
                project(
                    truth_cameras[camera],
                    transform(truth_poses[camera], *point),
                ),
            ));
        }
        offsets.push(observations.len());
    }

    let mut poses = truth_poses;
    for (camera, pose) in poses.iter_mut().enumerate().skip(1) {
        pose.rotation = manifold::mat_mul(
            &manifold::exp_so3(&[0.004 * camera as f64, -0.006, 0.003]),
            &pose.rotation,
        );
        pose.translation[0] += 0.012 * camera as f64;
        pose.translation[1] -= 0.008;
        pose.translation[2] += 0.006;
    }
    let baseline = norm(&truth_poses[1].translation);
    let scale = baseline / norm(&poses[1].translation);
    poses[1].translation = poses[1].translation.map(|value| scale * value);
    let mut points: Vec<_> = truth_points
        .iter()
        .enumerate()
        .map(|(index, point)| {
            let phase = index as f64;
            [
                point[0] + 0.012 * phase.sin(),
                point[1] - 0.009 * (0.7 * phase).cos(),
                point[2] + 0.018 * (0.3 * phase).sin(),
            ]
        })
        .collect();
    let focal_scales = [1.025, 0.978, 1.018, 0.972];
    let mut cameras: Vec<_> = truth_cameras
        .iter()
        .enumerate()
        .map(|(index, camera)| {
            RadialCamera::new(
                camera.focal * focal_scales[index],
                camera.k1 + if index % 2 == 0 { 0.008 } else { -0.007 },
                camera.k2 + if index % 2 == 0 { -0.004 } else { 0.003 },
            )
        })
        .collect();
    let initial_focal_error: f64 = cameras
        .iter()
        .zip(truth_cameras)
        .map(|(estimate, truth)| (estimate.focal / truth.focal - 1.0).abs())
        .sum();
    let initial_distortion_error: f64 = cameras
        .iter()
        .zip(truth_cameras)
        .map(|(estimate, truth)| (estimate.k1 - truth.k1).abs() + (estimate.k2 - truth.k2).abs())
        .sum();
    let measurements = SelfCalibratingMeasurements::new(&observations, &offsets);
    let gauge = ScaleGauge::FixedBaseline { camera: 1 };
    let mut workspace = SparseWorkspace::try_new(
        SparseTopology::grouped(poses.len(), cameras.len(), &PER_VIEW, measurements, gauge),
        SparseWorkspaceOptions::direct(),
    )
    .expect("small synthetic workspace must fit");
    let report = refine_ba_multi_view_self_calibrating_grouped_sparse_with_factors(
        &mut poses,
        &mut points,
        &mut cameras,
        &PER_VIEW,
        measurements,
        gauge,
        FixedVariableBlocks::NONE,
        BundleAdjustmentPriors::NONE,
        &mut workspace,
        Options::l2(100),
        NoiseModel::Unit,
    )
    .expect("well-conditioned synthetic self-calibration problem must be valid");

    let final_focal_error: f64 = cameras
        .iter()
        .zip(truth_cameras)
        .map(|(estimate, truth)| (estimate.focal / truth.focal - 1.0).abs())
        .sum();
    let final_distortion_error: f64 = cameras
        .iter()
        .zip(truth_cameras)
        .map(|(estimate, truth)| (estimate.k1 - truth.k1).abs() + (estimate.k2 - truth.k2).abs())
        .sum();
    assert!(report.final_rmse < 1e-7, "{report:#?}");
    assert!(
        report.final_cost < report.initial_cost * 1e-12,
        "{report:#?}"
    );
    assert!(final_focal_error < initial_focal_error * 1e-4);
    assert!(final_distortion_error < initial_distortion_error * 1e-3);
    assert_eq!(report.diagnostics.pose_dimension, 29);
    assert_eq!(
        report.diagnostics.pose_rank,
        SparseCameraRankAssessment::FullRank,
        "{report:#?}"
    );
    assert!((norm(&poses[1].translation) - baseline).abs() < 2e-13);
    assert_eq!(poses[0], identity_pose());

    let mut covariance_workspace = SelfCalibrationWorkspace::try_new(poses.len(), points.len())
        .expect("small synthetic covariance workspace must fit");
    let covariance = covariance_ba_multi_view_self_calibrating_dense(
        &poses,
        &points,
        &cameras,
        measurements,
        gauge,
        &mut covariance_workspace,
        Loss::L2,
        NoiseModel::Unit,
    )
    .expect("full-rank self-calibration has finite local covariance");
    assert_eq!(covariance.camera_dimension, 29);
    assert_eq!(covariance.camera_parameter_range(0), Some(0..3));
    assert_eq!(covariance.camera_parameter_range(1), Some(3..11));
    assert_eq!(covariance.camera_parameter_range(2), Some(11..20));
    assert_eq!(covariance.camera_parameter_range(3), Some(20..29));
    assert_eq!(covariance.camera_covariance.len(), 29 * 29);
    assert_eq!(covariance.point_covariances.len(), points.len());
    assert!(
        covariance
            .camera_covariance
            .iter()
            .all(|value| value.is_finite())
    );
}

#[test]
fn self_calibration_rejects_nonpositive_focal_length() {
    let mut poses = [
        identity_pose(),
        RelativePose::new(
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            [1.0, 0.0, 0.0],
        ),
        RelativePose::new(
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            [-1.0, 0.0, 0.0],
        ),
    ];
    let mut points = [
        [0.0, 0.0, 3.0],
        [0.2, 0.0, 3.2],
        [0.0, 0.2, 3.4],
        [-0.2, -0.1, 3.6],
    ];
    let mut cameras = [
        RadialCamera::new(500.0, 0.0, 0.0),
        RadialCamera::new(0.0, 0.0, 0.0),
        RadialCamera::new(500.0, 0.0, 0.0),
    ];
    let observations: [PixelObservation; 12] =
        std::array::from_fn(|index| PixelObservation::new(index % 3, [index as f64, 0.0]));
    let offsets = [0, 3, 6, 9, 12];
    let measurements = SelfCalibratingMeasurements::new(&observations, &offsets);
    let gauge = ScaleGauge::FixedBaseline { camera: 1 };
    let camera_to_group = &PER_VIEW[..3];
    let mut workspace = SparseWorkspace::try_new(
        SparseTopology::grouped(3, 3, camera_to_group, measurements, gauge),
        SparseWorkspaceOptions::direct(),
    )
    .expect("small workspace");
    let result = refine_ba_multi_view_self_calibrating_grouped_sparse_with_factors(
        &mut poses,
        &mut points,
        &mut cameras,
        camera_to_group,
        measurements,
        gauge,
        FixedVariableBlocks::NONE,
        BundleAdjustmentPriors::NONE,
        &mut workspace,
        Options::l2(1),
        NoiseModel::Unit,
    );
    assert_eq!(
        result,
        Err(SparseBundleAdjustmentError::Problem(
            MultiViewBundleAdjustmentError::InvalidIntrinsics { camera: 1 }
        ))
    );

    // A group map that misses a camera is rejected with the topology, before any solve.
    let result = SparseWorkspace::try_new(
        SparseTopology::grouped(3, 1, &[0, 0], measurements, gauge),
        SparseWorkspaceOptions::direct(),
    );
    assert_eq!(
        result.err(),
        Some(SparseBundleAdjustmentError::Problem(
            MultiViewBundleAdjustmentError::IntrinsicGroupMapCountMismatch {
                expected: 3,
                actual: 2,
            }
        ))
    );
}

#[test]
fn self_calibration_diagnostics_expose_critical_motion_and_narrow_field_of_view() {
    let cameras = [RadialCamera::new(700.0, 0.04, -0.01); 4];
    let points: Vec<_> = (0..48)
        .map(|index| {
            let x = (index % 8) as f64;
            let y = (index / 8) as f64;
            [
                -1.4 + 0.4 * x,
                -1.0 + 0.4 * y,
                3.5 + 0.2 * (index % 5) as f64,
            ]
        })
        .collect();

    let pure_rotation_poses = [
        identity_pose(),
        RelativePose::new(manifold::exp_so3(&[0.02, 0.08, -0.01]), [0.0; 3]),
        RelativePose::new(manifold::exp_so3(&[-0.05, -0.06, 0.03]), [0.0; 3]),
        RelativePose::new(manifold::exp_so3(&[0.07, -0.02, 0.04]), [0.0; 3]),
    ];
    let pure_rotation = exact_report(&pure_rotation_poses, &points, &cameras, ScaleGauge::Free);
    assert_eq!(pure_rotation.diagnostics.weak_point_count, points.len());
    assert!(matches!(
        pure_rotation.status,
        openmvg_ba::numerics::refine::RefinementStatus::Degenerate
    ));
    assert!(pure_rotation.final_cost.is_finite());
    assert!(pure_rotation.final_rmse.is_finite());

    let healthy_poses = [
        identity_pose(),
        RelativePose::new(manifold::exp_so3(&[0.01, 0.05, -0.01]), [0.7, 0.02, 0.08]),
        RelativePose::new(manifold::exp_so3(&[-0.03, -0.04, 0.02]), [-0.6, 0.08, 0.12]),
        RelativePose::new(manifold::exp_so3(&[0.04, -0.01, 0.03]), [0.15, -0.5, 0.1]),
    ];
    let healthy = exact_report(
        &healthy_poses,
        &points,
        &cameras,
        ScaleGauge::FixedBaseline { camera: 1 },
    );
    assert!(healthy.diagnostics.is_well_constrained(), "{healthy:#?}");
    let healthy_conditioning = exact_camera_conditioning(&healthy_poses, &points, &cameras)
        .expect("healthy geometry has full camera rank");
    // A critical configuration shows as a camera null direction or a much smaller reciprocal
    // condition number than the healthy one. The sparse rank certificate reports `FullRank` for
    // both, so the evidence comes from the dense spectral diagnostics of the same undamped system.
    let is_critical = |conditioning: Option<f64>| {
        conditioning.is_none_or(|rcond| rcond < healthy_conditioning * 1e-4)
    };

    let planar_points: Vec<_> = points
        .iter()
        .map(|point| [point[0], point[1], 4.0])
        .collect();
    let planar = exact_camera_conditioning(&healthy_poses, &planar_points, &cameras);
    assert!(
        is_critical(planar),
        "healthy={healthy_conditioning:e}, planar={planar:?}"
    );

    let low_parallax_poses = healthy_poses.map(|mut pose| {
        pose.translation = pose.translation.map(|value| value * 0.01);
        pose
    });
    let low_parallax = exact_report(
        &low_parallax_poses,
        &points,
        &cameras,
        ScaleGauge::FixedBaseline { camera: 1 },
    );
    assert!(
        low_parallax
            .diagnostics
            .minimum_point_hessian_reciprocal_condition_number
            < healthy
                .diagnostics
                .minimum_point_hessian_reciprocal_condition_number
                * 1e-3,
        "healthy={healthy:#?}\nlow_parallax={low_parallax:#?}"
    );

    let narrow_points: Vec<_> = points
        .iter()
        .map(|point| [point[0] * 1e-3, point[1] * 1e-3, point[2]])
        .collect();
    let narrow = exact_camera_conditioning(&healthy_poses, &narrow_points, &cameras);
    assert!(
        is_critical(narrow),
        "healthy={healthy_conditioning:e}, narrow={narrow:?}"
    );
}
