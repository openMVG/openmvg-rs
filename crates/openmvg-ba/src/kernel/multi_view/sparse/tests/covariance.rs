// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Selected sparse marginal covariance evidence.

use super::super::*;
use super::fixture::fixture;
use crate::kernel::multi_view::PosePrior;
use crate::kernel::multi_view::dense::{
    DenseBundleAdjustmentWorkspace, covariance_ba_multi_view_dense,
    covariance_ba_multi_view_dense_with_factors,
};
use crate::numerics::refine::UncertaintyModel;

#[test]
fn selected_sparse_camera_and_point_marginals_match_dense_covariance() {
    let fixture = fixture(4, 24, 4);
    let measurements = MultiViewMeasurements::FixedPerspective {
        observations: &fixture.observations,
        point_offsets: &fixture.offsets,
        cameras: &fixture.cameras,
    };
    let gauge = ScaleGauge::FixedBaseline { camera: 1 };
    let loss = Loss::Cauchy { scale: 2.0 };
    let mut dense_workspace =
        DenseBundleAdjustmentWorkspace::try_new(fixture.poses.len(), fixture.points.len())
            .expect("dense fixture capacity is valid");
    let dense = covariance_ba_multi_view_dense(
        &fixture.poses,
        &fixture.points,
        measurements,
        gauge,
        &mut dense_workspace,
        loss,
        NoiseModel::Unit,
    )
    .expect("fixture has full-rank covariance");
    let mut sparse_workspace = SparseWorkspace::try_new(
        SparseTopology::calibrated(fixture.poses.len(), measurements, gauge),
        SparseWorkspaceOptions::default(),
    )
    .expect("sparse fixture topology is valid");

    let selected = selected_marginal_covariances_ba_multi_view_sparse(
        &fixture.poses,
        &fixture.points,
        measurements,
        gauge,
        &[3, 2],
        &[7, 0, 13],
        &mut sparse_workspace,
        loss,
        NoiseModel::Unit,
    )
    .expect("selected sparse covariance is full rank");

    assert_eq!(
        selected
            .cameras
            .iter()
            .map(|entry| entry.camera)
            .collect::<Vec<_>>(),
        vec![3, 2]
    );
    assert_eq!(
        selected
            .points
            .iter()
            .map(|entry| entry.point)
            .collect::<Vec<_>>(),
        vec![7, 0, 13]
    );
    assert_eq!(
        selected.uncertainty_model,
        UncertaintyModel::RobustFixedWeightLinearized
    );
    assert!(selected.observation_noise_whitened);
    // Some translation variances exceed one, where `assert_close` turns relative, so the camera
    // bound is looser than the point bound.
    for marginal in &selected.cameras {
        let range = dense
            .camera_parameter_range(marginal.camera)
            .expect("selected camera exists");
        assert_eq!(range.len(), 6);
        for row in 0..6 {
            for column in 0..6 {
                let expected = dense.camera_covariance
                    [(range.start + row) * dense.camera_dimension + range.start + column];
                assert_close(marginal.matrix[row][column], expected, 5e-7);
            }
        }
    }
    for marginal in &selected.points {
        for row in 0..3 {
            for column in 0..3 {
                assert_close(
                    marginal.matrix[row][column],
                    dense.point_covariances[marginal.point][row][column],
                    1e-7,
                );
            }
        }
    }
}

#[test]
fn tiled_and_sparse_factors_return_the_same_selected_marginals() {
    // Large dense camera systems are factored as tiles; camera blocks come from the tiled inverse
    // block and points from the tiled solves.
    let fixture = fixture(5, 32, 4);
    let measurements = MultiViewMeasurements::FixedPerspective {
        observations: &fixture.observations,
        point_offsets: &fixture.offsets,
        cameras: &fixture.cameras,
    };
    let gauge = ScaleGauge::FixedBaseline { camera: 1 };
    let selected = |tiles| {
        crate::numerics::sparse::TILES_FOR_TEST.set(tiles);
        let mut workspace = SparseWorkspace::try_new(
            SparseTopology::calibrated(fixture.poses.len(), measurements, gauge),
            SparseWorkspaceOptions::default(),
        )
        .expect("sparse fixture topology is valid");
        let selected = selected_marginal_covariances_ba_multi_view_sparse(
            &fixture.poses,
            &fixture.points,
            measurements,
            gauge,
            &[4, 3, 2],
            &[9, 0, 31],
            &mut workspace,
            Loss::Cauchy { scale: 2.0 },
            NoiseModel::Unit,
        )
        .expect("selected sparse covariance is full rank");
        crate::numerics::sparse::TILES_FOR_TEST.set(false);
        selected
    };
    // Compares entry (row, column) relative to the geometric mean of its two variances.
    fn assert_same_block<const N: usize>(tiled: &[[f64; N]; N], sparse: &[[f64; N]; N]) {
        for row in 0..N {
            for column in 0..N {
                let scale = (sparse[row][row] * sparse[column][column]).sqrt();
                assert!(
                    (tiled[row][column] - sparse[row][column]).abs() <= 1e-8 * scale,
                    "({row}, {column}): {:e} vs {:e}",
                    tiled[row][column],
                    sparse[row][column]
                );
            }
        }
    }

    let (sparse, tiled) = (selected(false), selected(true));

    assert_eq!(tiled.cameras.len(), 3);
    for (tiled, sparse) in tiled.cameras.iter().zip(&sparse.cameras) {
        assert_eq!(tiled.camera, sparse.camera);
        assert_same_block(&tiled.matrix, &sparse.matrix);
    }
    assert_eq!(tiled.points.len(), 3);
    for (tiled, sparse) in tiled.points.iter().zip(&sparse.points) {
        assert_eq!(tiled.point, sparse.point);
        assert_same_block(&tiled.matrix, &sparse.matrix);
    }
}

#[test]
fn direct_and_iterative_workspaces_return_the_same_selected_marginals() {
    let fixture = fixture(5, 32, 4);
    let measurements = MultiViewMeasurements::FixedPerspective {
        observations: &fixture.observations,
        point_offsets: &fixture.offsets,
        cameras: &fixture.cameras,
    };
    let gauge = ScaleGauge::FixedBaseline { camera: 1 };
    let mut direct = SparseWorkspace::try_new(
        SparseTopology::calibrated(fixture.poses.len(), measurements, gauge),
        SparseWorkspaceOptions::default(),
    )
    .expect("direct topology is valid");
    let mut iterative = SparseWorkspace::try_new(
        SparseTopology::calibrated(fixture.poses.len(), measurements, gauge),
        SparseWorkspaceOptions::iterative_schur(
            IterativeSchurOptions::new().with_exact_camera_rank_diagnostics(false),
        ),
    )
    .expect("iterative topology is valid");
    assert_eq!(iterative.direct_numeric_bytes(), 0);
    let loss = Loss::L2;

    let direct_result = selected_marginal_covariances_ba_multi_view_sparse(
        &fixture.poses,
        &fixture.points,
        measurements,
        gauge,
        &[4, 2],
        &[1, 17],
        &mut direct,
        loss,
        NoiseModel::isotropic(1.7),
    )
    .expect("direct selected covariance is valid");
    let iterative_result = selected_marginal_covariances_ba_multi_view_sparse(
        &fixture.poses,
        &fixture.points,
        measurements,
        gauge,
        &[4, 2],
        &[1, 17],
        &mut iterative,
        loss,
        NoiseModel::isotropic(1.7),
    )
    .expect("iterative workspace uses the exact covariance query");

    assert!(iterative.direct_numeric_bytes() > 0);
    assert_eq!(
        direct_result.uncertainty_model,
        UncertaintyModel::ResidualLinearized
    );
    assert_eq!(direct_result, iterative_result);
}

#[test]
fn pose_prior_anchors_free_scale_and_matches_dense_covariance() {
    let fixture = fixture(4, 24, 4);
    let measurements = MultiViewMeasurements::FixedPerspective {
        observations: &fixture.observations,
        point_offsets: &fixture.offsets,
        cameras: &fixture.cameras,
    };
    let sqrt_information = std::array::from_fn(|row| {
        std::array::from_fn(|column| if row == column { 1.0 } else { 0.0 })
    });
    let pose_priors = [PosePrior {
        camera: 1,
        mean: fixture.poses[1],
        sqrt_information,
    }];
    let priors = BundleAdjustmentPriors {
        poses: &pose_priors,
        points: &[],
        intrinsics: &[],
    };
    let mut dense_workspace =
        DenseBundleAdjustmentWorkspace::try_new(fixture.poses.len(), fixture.points.len())
            .expect("dense fixture capacity is valid");
    let dense = covariance_ba_multi_view_dense_with_factors(
        &fixture.poses,
        &fixture.points,
        measurements,
        ScaleGauge::Free,
        FixedVariableBlocks::NONE,
        priors,
        &mut dense_workspace,
        Loss::L2,
        NoiseModel::Unit,
    )
    .expect("the pose prior anchors free scale");
    let mut sparse_workspace = SparseWorkspace::try_new(
        SparseTopology::calibrated(fixture.poses.len(), measurements, ScaleGauge::Free),
        SparseWorkspaceOptions::default(),
    )
    .expect("free-gauge sparse topology is valid");
    let selected = selected_marginal_covariances_ba_multi_view_sparse_with_factors(
        &fixture.poses,
        &fixture.points,
        &[],
        measurements,
        ScaleGauge::Free,
        FixedVariableBlocks::NONE,
        priors,
        &[2],
        &[4],
        &mut sparse_workspace,
        Loss::L2,
        NoiseModel::Unit,
    )
    .expect("the exact sparse information recognizes the prior anchor");

    let range = dense.camera_parameter_range(2).unwrap();
    assert_eq!(range.len(), 6);
    for row in 0..6 {
        for column in 0..6 {
            let expected = dense.camera_covariance
                [(range.start + row) * dense.camera_dimension + range.start + column];
            assert_close(selected.cameras[0].matrix[row][column], expected, 1e-7);
        }
    }
    for row in 0..3 {
        for column in 0..3 {
            assert_close(
                selected.points[0].matrix[row][column],
                dense.point_covariances[4][row][column],
                1e-7,
            );
        }
    }
}

#[test]
fn selected_covariance_rejects_invalid_duplicate_fixed_and_gauge_blocks() {
    let fixture = fixture(4, 24, 4);
    let measurements = MultiViewMeasurements::FixedPerspective {
        observations: &fixture.observations,
        point_offsets: &fixture.offsets,
        cameras: &fixture.cameras,
    };
    let gauge = ScaleGauge::FixedBaseline { camera: 1 };
    let mut workspace = SparseWorkspace::try_new(
        SparseTopology::calibrated(fixture.poses.len(), measurements, gauge),
        SparseWorkspaceOptions::default(),
    )
    .expect("fixture topology is valid");
    let mut query = |cameras: &[usize], points: &[usize]| {
        selected_marginal_covariances_ba_multi_view_sparse(
            &fixture.poses,
            &fixture.points,
            measurements,
            gauge,
            cameras,
            points,
            &mut workspace,
            Loss::L2,
            NoiseModel::Unit,
        )
    };

    assert!(matches!(
        query(&[2, 2], &[]),
        Err(SparseBundleAdjustmentCovarianceError::DuplicateSelectedCamera { camera: 2 })
    ));
    assert!(matches!(
        query(&[fixture.poses.len()], &[]),
        Err(
            SparseBundleAdjustmentCovarianceError::SelectedCameraOutOfBounds {
                selection: 0,
                camera: 4,
                camera_count: 4,
            }
        )
    ));
    assert!(matches!(
        query(&[0], &[]),
        Err(SparseBundleAdjustmentCovarianceError::SelectedCameraFixed { camera: 0 })
    ));
    assert!(matches!(
        query(&[1], &[]),
        Err(SparseBundleAdjustmentCovarianceError::SelectedCameraGaugeConstrained { camera: 1 })
    ));
    assert!(matches!(
        query(&[], &[3, 3]),
        Err(SparseBundleAdjustmentCovarianceError::DuplicateSelectedPoint { point: 3 })
    ));
    assert!(matches!(
        query(&[], &[fixture.points.len()]),
        Err(
            SparseBundleAdjustmentCovarianceError::SelectedPointOutOfBounds {
                selection: 0,
                point: 24,
                point_count: 24,
            }
        )
    ));

    let fixed_poses = [false, false, true, false];
    let mut fixed_points = vec![false; fixture.points.len()];
    fixed_points[3] = true;
    let fixed = FixedVariableBlocks {
        camera_poses: &fixed_poses,
        points: &fixed_points,
        intrinsics: &[],
        intrinsic_dimensions: &[],
    };
    let mut fixed_workspace = SparseWorkspace::try_new(
        SparseTopology::calibrated(fixture.poses.len(), measurements, gauge)
            .with_fixed_blocks(fixed),
        SparseWorkspaceOptions::direct(),
    )
    .expect("fixed topology is valid");
    assert!(matches!(
        selected_marginal_covariances_ba_multi_view_sparse_with_factors(
            &fixture.poses,
            &fixture.points,
            &[],
            measurements,
            gauge,
            fixed,
            BundleAdjustmentPriors::NONE,
            &[2],
            &[],
            &mut fixed_workspace,
            Loss::L2,
            NoiseModel::Unit,
        ),
        Err(SparseBundleAdjustmentCovarianceError::SelectedCameraFixed { camera: 2 })
    ));
    assert!(matches!(
        selected_marginal_covariances_ba_multi_view_sparse_with_factors(
            &fixture.poses,
            &fixture.points,
            &[],
            measurements,
            gauge,
            fixed,
            BundleAdjustmentPriors::NONE,
            &[],
            &[3],
            &mut fixed_workspace,
            Loss::L2,
            NoiseModel::Unit,
        ),
        Err(SparseBundleAdjustmentCovarianceError::SelectedPointFixed { point: 3 })
    ));

    let mut free_workspace = SparseWorkspace::try_new(
        SparseTopology::calibrated(fixture.poses.len(), measurements, ScaleGauge::Free),
        SparseWorkspaceOptions::default(),
    )
    .expect("free-gauge topology is valid");
    assert!(matches!(
        selected_marginal_covariances_ba_multi_view_sparse(
            &fixture.poses,
            &fixture.points,
            measurements,
            ScaleGauge::Free,
            &[2],
            &[3],
            &mut free_workspace,
            Loss::L2,
            NoiseModel::Unit,
        ),
        Err(SparseBundleAdjustmentCovarianceError::FreeScaleGauge)
    ));
}

/// Pose masks that hold only camera 0 leave the scale free under a free gauge, and the selected
/// covariance refuses that information even though a bare LLT of it succeeds on rounding, with
/// huge translation variances. A fixed baseline on the same masks or on the uniform chart, or a
/// second held pose, fixes the scale and the covariance is returned.
#[test]
fn masks_that_leave_the_scale_free_have_no_selected_covariance() {
    use crate::PoseVariables;
    let fixture = fixture(4, 24, 4);
    let measurements = MultiViewMeasurements::FixedPerspective {
        observations: &fixture.observations,
        point_offsets: &fixture.offsets,
        cameras: &fixture.cameras,
    };
    let query = |topology: SparseTopology<'_>, gauge, cameras: &[usize]| {
        let mut workspace = SparseWorkspace::try_new(topology, SparseWorkspaceOptions::default())
            .expect("the fixture topology is valid");
        selected_marginal_covariances_ba_multi_view_sparse(
            &fixture.poses,
            &fixture.points,
            measurements,
            gauge,
            cameras,
            &[7, 13],
            &mut workspace,
            Loss::L2,
            NoiseModel::Unit,
        )
    };
    let masked = |masks, gauge| {
        SparseTopology::calibrated_with_pose_masks(fixture.poses.len(), measurements, gauge, masks)
    };
    let (fixed, free) = (PoseVariables::FIXED, PoseVariables::FREE);
    let anchor_only = [fixed, free, free, free];

    assert_eq!(
        query(
            masked(&anchor_only, ScaleGauge::Free),
            ScaleGauge::Free,
            &[2, 3]
        ),
        Err(SparseBundleAdjustmentCovarianceError::RankDeficientOrIndefinite)
    );

    let baseline = ScaleGauge::FixedBaseline { camera: 1 };
    let with_baseline = query(masked(&anchor_only, baseline), baseline, &[2, 3])
        .expect("a fixed baseline fixes the scale");
    let uniform = query(
        SparseTopology::calibrated(fixture.poses.len(), measurements, baseline),
        baseline,
        &[2, 3],
    )
    .expect("the uniform chart with a fixed baseline is full rank");
    for (masked, uniform) in with_baseline.cameras.iter().zip(&uniform.cameras) {
        for (masked, uniform) in masked
            .matrix
            .iter()
            .flatten()
            .zip(uniform.matrix.iter().flatten())
        {
            assert_close(*masked, *uniform, 1e-9);
        }
    }
    for (masked, uniform) in with_baseline.points.iter().zip(&uniform.points) {
        for (masked, uniform) in masked
            .matrix
            .iter()
            .flatten()
            .zip(uniform.matrix.iter().flatten())
        {
            assert_close(*masked, *uniform, 1e-9);
        }
    }

    let two_held = [fixed, free, free, fixed];
    let held = query(
        masked(&two_held, ScaleGauge::Free),
        ScaleGauge::Free,
        &[1, 2],
    )
    .expect("a second held pose fixes the scale");
    let largest_variance = held
        .cameras
        .iter()
        .flat_map(|marginal| (0..6).map(|axis| marginal.matrix[axis][axis]))
        .chain(
            held.points
                .iter()
                .flat_map(|marginal| (0..3).map(|axis| marginal.matrix[axis][axis])),
        )
        .fold(0.0, f64::max);
    assert!(largest_variance < 1e3, "{largest_variance:e}");
}

fn assert_close(actual: f64, expected: f64, relative_tolerance: f64) {
    let scale = actual.abs().max(expected.abs()).max(1.0);
    assert!(
        (actual - expected).abs() <= relative_tolerance * scale,
        "actual={actual:e}, expected={expected:e}, relative error={:e}",
        (actual - expected).abs() / scale
    );
}
