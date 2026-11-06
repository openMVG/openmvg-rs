// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Direct sparse self-calibration: a structure-only problem, per-view groups against retained
//! PCG, the parallel direct assembly with fixed blocks and priors, and partially free intrinsic
//! groups.

use super::*;
use openmvg_ba::kernel::multi_view::sparse::{SparseTopology, SparseWorkspaceOptions};

#[test]
fn radial_structure_only_solve_supports_zero_reduced_dimension() {
    let (truth_poses, truth_points) = scene();
    let truth_cameras = [
        RadialCamera::new(680.0, 0.055, -0.022),
        RadialCamera::new(725.0, -0.041, 0.017),
        RadialCamera::new(695.0, 0.032, -0.013),
        RadialCamera::new(740.0, -0.048, 0.020),
    ];
    let (observations, offsets) =
        observations(&truth_poses, &truth_points, |camera| truth_cameras[camera]);
    let measurements = SelfCalibratingMeasurements::new(&observations, &offsets);
    let fixed_poses = [true; CAMERA_COUNT];
    let fixed_intrinsics = [true; CAMERA_COUNT];
    let fixed = FixedVariableBlocks {
        camera_poses: &fixed_poses,
        points: &[],
        intrinsics: &fixed_intrinsics,
        intrinsic_dimensions: &[],
    };
    let (_, mut points) = perturbed_scene(&truth_poses, &truth_points);
    let mut poses = truth_poses;
    let mut cameras = truth_cameras;
    let mut workspace = SparseWorkspace::try_new(
        SparseTopology::grouped(
            CAMERA_COUNT,
            CAMERA_COUNT,
            &PER_VIEW,
            measurements,
            ScaleGauge::Free,
        )
        .with_fixed_blocks(fixed),
        SparseWorkspaceOptions::direct(),
    )
    .expect("zero-dimensional sparse topology must be valid");
    assert_eq!(workspace.reduced_dimension(), 0);
    assert_eq!(
        workspace.initial_damping(),
        SparseCameraSolver::DirectLlt.default_initial_damping()
    );

    let report = refine_ba_multi_view_self_calibrating_grouped_sparse_with_factors(
        &mut poses,
        &mut points,
        &mut [],
        &mut cameras,
        &PER_VIEW,
        measurements,
        ScaleGauge::Free,
        fixed,
        BundleAdjustmentPriors::NONE,
        &mut workspace,
        Options::l2(30),
        NoiseModel::Unit,
    )
    .expect("sparse structure-only self-calibration must be valid");

    assert_eq!(poses, truth_poses);
    assert_eq!(cameras, truth_cameras);
    assert!(report.final_cost < report.initial_cost, "{report:#?}");
    assert_eq!(report.diagnostics.pose_dimension, 0);
    assert_eq!(
        report.diagnostics.pose_rank,
        SparseCameraRankAssessment::FullRank
    );
}

#[test]
fn per_view_retained_solve_matches_the_direct_solve() {
    let (truth_poses, truth_points) = scene();
    let truth_cameras = [
        RadialCamera::new(680.0, 0.055, -0.022),
        RadialCamera::new(725.0, -0.041, 0.017),
        RadialCamera::new(695.0, 0.032, -0.013),
        RadialCamera::new(740.0, -0.048, 0.020),
    ];
    let (observations, offsets) =
        observations(&truth_poses, &truth_points, |camera| truth_cameras[camera]);
    let measurements = SelfCalibratingMeasurements::new(&observations, &offsets);
    let gauge = ScaleGauge::FixedBaseline { camera: 1 };
    let (initial_poses, initial_points) = perturbed_scene(&truth_poses, &truth_points);
    let initial_cameras = [
        RadialCamera::new(688.0, 0.058, -0.023),
        RadialCamera::new(718.0, -0.038, 0.016),
        RadialCamera::new(701.0, 0.030, -0.012),
        RadialCamera::new(733.0, -0.045, 0.019),
    ];
    let solve = |options: SparseWorkspaceOptions| {
        let mut poses = initial_poses;
        let mut points = initial_points.clone();
        let mut cameras = initial_cameras;
        let mut workspace = SparseWorkspace::try_new(
            SparseTopology::grouped(CAMERA_COUNT, CAMERA_COUNT, &PER_VIEW, measurements, gauge),
            options,
        )
        .expect("per-view topology must be valid");
        let report = refine_ba_multi_view_self_calibrating_grouped_sparse_with_factors(
            &mut poses,
            &mut points,
            &mut [],
            &mut cameras,
            &PER_VIEW,
            measurements,
            gauge,
            FixedVariableBlocks::NONE,
            BundleAdjustmentPriors::NONE,
            &mut workspace,
            Options::l2(80),
            NoiseModel::Unit,
        )
        .expect("per-view self-calibration must be valid");
        (poses, points, cameras, report, workspace)
    };

    let (direct_poses, direct_points, direct_cameras, direct, direct_workspace) =
        solve(SparseWorkspaceOptions::direct());
    let (retained_poses, retained_points, retained_cameras, retained, _) =
        solve(SparseWorkspaceOptions::iterative_schur(
            IterativeSchurOptions::new()
                .with_matvec(RetainedSchurMatvec::Fused)
                .with_maximum_iterations(300),
        ));

    assert!(direct_workspace.reduced_nonzero_count() > 0);
    assert!(direct_workspace.direct_pattern_bytes() > 0);
    assert!(direct.final_rmse < 1e-6, "{direct:#?}");
    assert!(retained.final_rmse < 1e-6, "{retained:#?}");
    assert!(
        matches!(
            retained.camera_solve_quality,
            SparseCameraSolveQuality::ResidualBoundedIterativeSchur
                | SparseCameraSolveQuality::IterativeSchurWithDirectFallback
        ),
        "{retained:#?}"
    );
    assert!(retained.retained_camera_steps > 0, "{retained:#?}");
    assert_objective_close(direct.final_cost, retained.final_cost);
    assert_state_close(
        &direct_poses,
        &direct_points,
        &direct_cameras,
        &retained_poses,
        &retained_points,
        &retained_cameras,
    );
}

#[cfg(feature = "parallel")]
#[test]
fn grouped_parallel_direct_solve_with_fixed_blocks_and_priors_is_thread_count_identical() {
    use openmvg_ba::kernel::multi_view::{PointPrior, PosePrior, RadialIntrinsicPrior};

    fn diagonal<const N: usize>(value: f64) -> [[f64; N]; N] {
        std::array::from_fn(|row| {
            std::array::from_fn(|column| if row == column { value } else { 0.0 })
        })
    }

    let (truth_poses, truth_points) = scene();
    // Each camera pair shares one intrinsic block, so every point track references each group
    // twice, which exercises the grouped back-substitution.
    let camera_to_group = [0, 0, 1, 1];
    let truth_groups = [
        RadialCamera::new(685.0, 0.052, -0.021),
        RadialCamera::new(735.0, -0.043, 0.018),
    ];
    let (observations, offsets) = observations(&truth_poses, &truth_points, |camera| {
        truth_groups[camera_to_group[camera]]
    });
    let measurements = SelfCalibratingMeasurements::new(&observations, &offsets);
    let gauge = ScaleGauge::FixedBaseline { camera: 1 };
    let (mut initial_poses, mut initial_points) = perturbed_scene(&truth_poses, &truth_points);
    initial_poses[3] = truth_poses[3];
    initial_points[0] = truth_points[0];
    let initial_groups = [truth_groups[0], RadialCamera::new(726.0, -0.039, 0.016)];
    let fixed_poses = [false, false, false, true];
    let mut fixed_points = vec![false; truth_points.len()];
    fixed_points[0] = true;
    let fixed_intrinsics = [true, false];
    let fixed = FixedVariableBlocks {
        camera_poses: &fixed_poses,
        points: &fixed_points,
        intrinsics: &fixed_intrinsics,
        intrinsic_dimensions: &[],
    };
    let pose_priors = [PosePrior {
        camera: 2,
        mean: truth_poses[2],
        sqrt_information: diagonal::<6>(0.5),
    }];
    let point_priors = [PointPrior {
        point: 1,
        mean: truth_points[1],
        sqrt_information: diagonal::<3>(1.0),
    }];
    let intrinsic_priors = [RadialIntrinsicPrior {
        intrinsic: 1,
        focal: truth_groups[1].focal,
        k1: truth_groups[1].k1,
        k2: truth_groups[1].k2,
        sqrt_information: [[0.1, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]],
    }];
    let priors = BundleAdjustmentPriors {
        poses: &pose_priors,
        points: &point_priors,
        intrinsics: &intrinsic_priors,
    };

    // Auto picks the parallel direct assembly once the problem has enough points.
    let mut auto_observations = Vec::new();
    let mut auto_offsets = Vec::with_capacity(129);
    auto_offsets.push(0);
    for point in 0..128 {
        let source = point % truth_points.len();
        auto_observations.extend_from_slice(&observations[offsets[source]..offsets[source + 1]]);
        auto_offsets.push(auto_observations.len());
    }
    let auto_workspace = SparseWorkspace::try_new(
        SparseTopology::grouped(
            CAMERA_COUNT,
            truth_groups.len(),
            &camera_to_group,
            SelfCalibratingMeasurements::new(&auto_observations, &auto_offsets),
            gauge,
        ),
        SparseWorkspaceOptions::direct_auto(),
    )
    .expect("auto grouped direct topology must be valid");
    assert!(auto_workspace.direct_schur_parallel_threads().is_some());

    let solve = |options: SparseWorkspaceOptions| {
        let mut poses = initial_poses;
        let mut points = initial_points.clone();
        let mut groups = initial_groups;
        let mut workspace = SparseWorkspace::try_new(
            SparseTopology::grouped(
                CAMERA_COUNT,
                truth_groups.len(),
                &camera_to_group,
                measurements,
                gauge,
            )
            .with_fixed_blocks(fixed),
            options,
        )
        .expect("grouped direct topology must be valid");
        let report = refine_ba_multi_view_self_calibrating_grouped_sparse_with_factors(
            &mut poses,
            &mut points,
            &mut [],
            &mut groups,
            &camera_to_group,
            measurements,
            gauge,
            fixed,
            priors,
            &mut workspace,
            Options::l2(80),
            NoiseModel::Unit,
        )
        .expect("grouped direct solve must be valid");
        (poses, points, groups, report, workspace)
    };
    let (serial_poses, serial_points, serial_groups, serial, _) =
        solve(SparseWorkspaceOptions::direct());
    let (one_poses, one_points, one_groups, one, one_workspace) =
        solve(SparseWorkspaceOptions::direct_parallel(1));
    let (four_poses, four_points, four_groups, four, four_workspace) =
        solve(SparseWorkspaceOptions::direct_parallel(4));

    assert!(serial.final_rmse < 1e-6, "{serial:#?}");
    assert_eq!(one_workspace.direct_schur_parallel_threads(), Some(1));
    assert_eq!(four_workspace.direct_schur_parallel_threads(), Some(4));
    assert!(four_workspace.direct_schur_assembly_bytes() > 0);
    assert!(four_workspace.retains_cross_rows());
    assert_eq!(one_poses, four_poses);
    assert_eq!(one_points, four_points);
    assert_eq!(one_groups, four_groups);
    assert_eq!(one.final_cost.to_bits(), four.final_cost.to_bits());
    assert_eq!(one.final_rmse.to_bits(), four.final_rmse.to_bits());
    assert_objective_close(serial.final_cost, one.final_cost);
    assert_state_close(
        &serial_poses,
        &serial_points,
        &serial_groups,
        &one_poses,
        &one_points,
        &one_groups,
    );
    assert_eq!(one_poses[3], initial_poses[3]);
    assert_eq!(one_points[0], initial_points[0]);
    assert_eq!(one_groups[0], initial_groups[0]);
}

#[test]
fn grouped_prefix_intrinsic_dimensions_refine_only_the_declared_parameters() {
    let (truth_poses, truth_points) = scene();
    let camera_to_group = [0, 0, 1, 1];
    let truth_groups = [
        RadialCamera::new(685.0, 0.052, -0.021),
        RadialCamera::new(735.0, -0.043, 0.018),
    ];
    let (observations, offsets) = observations(&truth_poses, &truth_points, |camera| {
        truth_groups[camera_to_group[camera]]
    });
    let measurements = SelfCalibratingMeasurements::new(&observations, &offsets);
    let gauge = ScaleGauge::FixedBaseline { camera: 1 };
    let (initial_poses, initial_points) = perturbed_scene(&truth_poses, &truth_points);
    // Group 0 refines its focal length only and group 1 adds k1; every trailing
    // parameter starts at the truth and must come back bit-identical.
    let initial_groups = [
        RadialCamera::new(699.0, truth_groups[0].k1, truth_groups[0].k2),
        RadialCamera::new(722.0, -0.031, truth_groups[1].k2),
    ];
    let intrinsic_dimensions = [1, 2];
    let prefix = FixedVariableBlocks {
        intrinsic_dimensions: &intrinsic_dimensions,
        ..FixedVariableBlocks::NONE
    };
    let solve = |fixed: FixedVariableBlocks<'_>, options: SparseWorkspaceOptions| {
        let mut poses = initial_poses;
        let mut points = initial_points.clone();
        let mut groups = initial_groups;
        let mut workspace = SparseWorkspace::try_new(
            SparseTopology::grouped(
                CAMERA_COUNT,
                truth_groups.len(),
                &camera_to_group,
                measurements,
                gauge,
            )
            .with_fixed_blocks(fixed),
            options,
        )
        .expect("grouped sparse topology must be valid");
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
            Options::l2(80),
            NoiseModel::Unit,
        )
        .expect("grouped sparse solve must be valid");
        (poses, points, groups, report)
    };

    let (_, _, direct_groups, direct) = solve(prefix, SparseWorkspaceOptions::direct());
    let (_, _, retained_groups, retained) = solve(
        prefix,
        SparseWorkspaceOptions::iterative_schur(
            IterativeSchurOptions::new().with_maximum_iterations(300),
        ),
    );

    assert!(direct.final_rmse < 1e-6, "{direct:#?}");
    assert!(retained.final_rmse < 1e-6, "{retained:#?}");
    for groups in [&direct_groups, &retained_groups] {
        assert!((groups[0].focal / truth_groups[0].focal - 1.0).abs() < 1e-8);
        assert!((groups[1].focal / truth_groups[1].focal - 1.0).abs() < 1e-8);
        assert!((groups[1].k1 - truth_groups[1].k1).abs() < 1e-8);
        assert_eq!(groups[0].k1.to_bits(), initial_groups[0].k1.to_bits());
        assert_eq!(groups[0].k2.to_bits(), initial_groups[0].k2.to_bits());
        assert_eq!(groups[1].k2.to_bits(), initial_groups[1].k2.to_bits());
    }
    assert_objective_close(direct.final_cost, retained.final_cost);

    // Declaring all three parameters free is the empty mask, bit for bit.
    let all_free = [3, 3];
    let bits = |fixed| {
        let (poses, points, groups, report) = solve(fixed, SparseWorkspaceOptions::direct());
        (poses, points, groups, report.final_cost.to_bits())
    };
    assert_eq!(
        bits(FixedVariableBlocks {
            intrinsic_dimensions: &all_free,
            ..FixedVariableBlocks::NONE
        }),
        bits(FixedVariableBlocks::NONE)
    );
}
