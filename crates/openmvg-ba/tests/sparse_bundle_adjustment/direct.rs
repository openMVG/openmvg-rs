// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Direct sparse solves: a structure-only problem, the initial damping, the fixed-gauge rank,
//! and fixed blocks with priors.

use super::*;
use openmvg_ba::kernel::multi_view::sparse::SparseTopology;

#[test]
fn calibrated_structure_only_solve_supports_zero_camera_dimension() {
    let fixture = fixture();
    let measurements = MultiViewMeasurements::FixedPerspective {
        observations: &fixture.observations,
        point_offsets: &fixture.offsets,
        cameras: &fixture.cameras,
    };
    let gauge = ScaleGauge::Free;
    let fixed_poses = [true; 4];
    let fixed = FixedVariableBlocks {
        camera_poses: &fixed_poses,
        points: &[],
        intrinsics: &[],
        intrinsic_dimensions: &[],
    };
    let (_, mut points) = perturbed(&fixture.truth_poses, &fixture.truth_points);
    let mut poses = fixture.truth_poses.clone();
    let mut workspace = SparseWorkspace::try_new(
        SparseTopology::calibrated(4, measurements, gauge).with_fixed_blocks(fixed),
        SparseWorkspaceOptions::direct(),
    )
    .unwrap();
    assert_eq!(workspace.reduced_dimension(), 0);

    let report = refine_ba_multi_view_sparse_with_factors(
        &mut poses,
        &mut points,
        &mut [],
        measurements,
        gauge,
        fixed,
        BundleAdjustmentPriors::NONE,
        &mut workspace,
        Options::l2(30),
        NoiseModel::Unit,
    )
    .unwrap();

    assert_eq!(poses, fixture.truth_poses);
    assert!(report.final_cost < report.initial_cost, "{report:#?}");
    assert_eq!(report.diagnostics.pose_dimension, 0);
    assert!(report.diagnostics.is_well_constrained(), "{report:#?}");
}

#[test]
fn calibrated_sparse_zero_budget_reports_its_initial_damping() {
    let fixture = fixture();
    let measurements = MultiViewMeasurements::FixedPerspective {
        observations: &fixture.observations,
        point_offsets: &fixture.offsets,
        cameras: &fixture.cameras,
    };
    let gauge = ScaleGauge::FixedBaseline { camera: 1 };
    let (mut poses, mut points) = perturbed(&fixture.truth_poses, &fixture.truth_points);
    let mut workspace = SparseWorkspace::try_new(
        SparseTopology::calibrated(4, measurements, gauge),
        SparseWorkspaceOptions::default(),
    )
    .expect("fixture topology is valid");

    let report = refine_ba_multi_view_sparse(
        &mut poses,
        &mut points,
        measurements,
        gauge,
        &mut workspace,
        Options::l2(0),
        NoiseModel::Unit,
    )
    .expect("zero-budget diagnostics are valid");

    assert_eq!(report.initial_damping, 1e-4);
    assert_eq!(report.final_damping, 1e-4);
    assert_eq!(report.last_gain_ratio, None);
    assert_eq!(
        report.solver_working_set_bytes,
        workspace.solver_specific_working_set_bytes()
    );
}

#[test]
fn calibrated_sparse_initial_damping_override_is_reported_and_validated() {
    let fixture = fixture();
    let measurements = MultiViewMeasurements::FixedPerspective {
        observations: &fixture.observations,
        point_offsets: &fixture.offsets,
        cameras: &fixture.cameras,
    };
    let gauge = ScaleGauge::FixedBaseline { camera: 1 };
    let (mut poses, mut points) = perturbed(&fixture.truth_poses, &fixture.truth_points);
    let workspace = |initial_damping| {
        SparseWorkspace::try_new(
            SparseTopology::calibrated(4, measurements, gauge),
            SparseWorkspaceOptions::direct(),
        )
        .expect("fixture topology is valid")
        .with_initial_damping(initial_damping)
    };

    let report = refine_ba_multi_view_sparse(
        &mut poses,
        &mut points,
        measurements,
        gauge,
        &mut workspace(0.025),
        Options::l2(0),
        NoiseModel::Unit,
    )
    .expect("zero-budget diagnostics are valid");
    assert_eq!(report.initial_damping, 0.025);
    assert_eq!(report.final_damping, 0.025);

    assert!(matches!(
        refine_ba_multi_view_sparse(
            &mut poses,
            &mut points,
            measurements,
            gauge,
            &mut workspace(0.0),
            Options::l2(0),
            NoiseModel::Unit,
        ),
        Err(SparseBundleAdjustmentError::InitialDampingInvalid)
    ));
}

#[test]
fn calibrated_fixed_gauge_solve_certifies_full_rank_on_a_sparse_reduced_system() {
    let fixture = fixture();
    let measurements = MultiViewMeasurements::FixedPerspective {
        observations: &fixture.observations,
        point_offsets: &fixture.offsets,
        cameras: &fixture.cameras,
    };
    let gauge = ScaleGauge::FixedBaseline { camera: 1 };
    let (mut poses, mut points) = perturbed(&fixture.truth_poses, &fixture.truth_points);
    let mut workspace = SparseWorkspace::try_new(
        SparseTopology::calibrated(4, measurements, gauge),
        SparseWorkspaceOptions::default(),
    )
    .expect("fixture topology is valid");

    let report = refine_ba_multi_view_sparse(
        &mut poses,
        &mut points,
        measurements,
        gauge,
        &mut workspace,
        Options::l2(60),
        NoiseModel::Unit,
    )
    .expect("sparse fixture is valid");

    assert!(report.final_rmse < 1e-7, "{report:#?}");
    assert_eq!(
        report.diagnostics.pose_rank,
        SparseCameraRankAssessment::FullRank
    );
    assert!(report.diagnostics.is_well_constrained(), "{report:#?}");
    // Camera 3 sees two thirds of the points, so the 17-dimensional reduced system keeps
    // some of its lower-triangle blocks empty.
    assert!(workspace.reduced_nonzero_count() < 17 * 17);
}

#[test]
fn calibrated_direct_solve_holds_fixed_blocks_with_pose_and_point_priors() {
    let fixture = fixture();
    let measurements = MultiViewMeasurements::FixedPerspective {
        observations: &fixture.observations,
        point_offsets: &fixture.offsets,
        cameras: &fixture.cameras,
    };
    let gauge = ScaleGauge::FixedBaseline { camera: 1 };
    let (mut poses, mut points) = perturbed(&fixture.truth_poses, &fixture.truth_points);
    let fixed_pose_mask = [false, false, false, true];
    let mut fixed_point_mask = vec![false; fixture.truth_points.len()];
    fixed_point_mask[0] = true;
    let fixed = FixedVariableBlocks {
        camera_poses: &fixed_pose_mask,
        points: &fixed_point_mask,
        intrinsics: &[],
        intrinsic_dimensions: &[],
    };
    let pose_priors = [PosePrior {
        camera: 2,
        mean: fixture.truth_poses[2],
        sqrt_information: std::array::from_fn(|row| {
            std::array::from_fn(|column| if row == column { 4.0 } else { 0.0 })
        }),
    }];
    let point_priors = [PointPrior {
        point: 1,
        mean: fixture.truth_points[1],
        sqrt_information: [[3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 3.0]],
    }];
    let priors = BundleAdjustmentPriors {
        poses: &pose_priors,
        points: &point_priors,
        intrinsics: &[],
    };
    let fixed_pose = poses[3];
    let fixed_point = points[0];
    let mut workspace = SparseWorkspace::try_new(
        SparseTopology::calibrated(4, measurements, gauge).with_fixed_blocks(fixed),
        SparseWorkspaceOptions::direct(),
    )
    .unwrap();

    let report = refine_ba_multi_view_sparse_with_factors(
        &mut poses,
        &mut points,
        &mut [],
        measurements,
        gauge,
        fixed,
        priors,
        &mut workspace,
        Options::l2(60),
        NoiseModel::Unit,
    )
    .unwrap();

    assert_eq!(poses[3], fixed_pose);
    assert_eq!(points[0], fixed_point);
    assert!(report.final_cost < report.initial_cost, "{report:#?}");
    assert!(report.diagnostics.is_well_constrained(), "{report:#?}");
}
