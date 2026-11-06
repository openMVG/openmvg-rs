// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Backend selection, storage accounting, and workspace topology checks.

use super::*;
use openmvg_ba::kernel::multi_view::sparse::{SparseTopology, SparseWorkspaceOptions};

#[test]
fn self_calibrating_auto_uses_the_lowest_memory_supported_backend() {
    let (truth_poses, truth_points) = scene();
    let truth_cameras = [RadialCamera::new(700.0, 0.01, -0.002); CAMERA_COUNT];
    let (observations, offsets) =
        observations(&truth_poses, &truth_points, |camera| truth_cameras[camera]);
    let measurements = SelfCalibratingMeasurements::new(&observations, &offsets);
    let mut workspace = SparseWorkspace::try_new(
        SparseTopology::grouped(
            CAMERA_COUNT,
            CAMERA_COUNT,
            &PER_VIEW,
            measurements,
            ScaleGauge::FixedBaseline { camera: 1 },
        ),
        SparseWorkspaceOptions::auto_with_memory_budget(SparseWorkspaceMemoryBudget::Bytes(1)),
    )
    .expect("the soft budget selects retained self-calibration");
    assert_eq!(
        workspace.execution_decision().selected_backend(),
        SparseExecutionBackend::CachedIterativeSchur
    );
    assert_eq!(
        workspace.initial_damping(),
        SparseCameraSolver::IterativeSchur.default_initial_damping()
    );
    assert_eq!(
        workspace.execution_decision().reason(),
        SparseExecutionReason::LowestMemoryBackend
    );
    assert_eq!(
        workspace.execution_decision().selected_workspace_bytes(),
        workspace.solver_specific_working_set_bytes()
    );
    assert!(workspace.reduced_nonzero_count() > 0);
    assert_eq!(
        workspace.try_reserve_direct_storage(),
        Err(SparseBundleAdjustmentError::DirectStorageExceedsMemoryBudget),
        "lazy direct storage must respect the budget that excluded it"
    );
}

#[cfg(feature = "parallel")]
#[test]
fn candidate_metric_storage_is_counted_with_or_without_fixed_points() {
    let (truth_poses, truth_points) = scene();
    let truth_cameras = [RadialCamera::new(700.0, 0.01, -0.002); CAMERA_COUNT];
    let (observations, offsets) =
        observations(&truth_poses, &truth_points, |camera| truth_cameras[camera]);
    let measurements = SelfCalibratingMeasurements::new(&observations, &offsets);
    let options = IterativeSchurOptions::new()
        .with_matvec(RetainedSchurMatvec::PointMajorParallel { threads: 2 })
        .with_exact_camera_rank_diagnostics(false);
    let workspace = |points: &[bool]| {
        SparseWorkspace::try_new(
            SparseTopology::grouped(
                CAMERA_COUNT,
                CAMERA_COUNT,
                &PER_VIEW,
                measurements,
                ScaleGauge::FixedBaseline { camera: 1 },
            )
            .with_fixed_blocks(FixedVariableBlocks {
                camera_poses: &[],
                points,
                intrinsics: &[],
                intrinsic_dimensions: &[],
            }),
            SparseWorkspaceOptions::iterative_schur(options),
        )
        .expect("the candidate topology is valid")
    };
    let no_mask = workspace(&[]);
    // An explicit mask fixing nothing is the same topology as no mask.
    let mut fixed_points = vec![false; truth_points.len()];
    let explicit_free = workspace(&fixed_points);
    assert_eq!(
        explicit_free.solver_specific_working_set_bytes(),
        no_mask.solver_specific_working_set_bytes()
    );
    fixed_points[0] = true;
    let one_fixed_point = workspace(&fixed_points);

    // The parallel operator sums every point's candidate metrics, its cost and damping norm, in
    // point order, a fixed point's too, and the working set counts that buffer on its own.
    let metric_bytes = truth_points.len() * std::mem::size_of::<[f64; 2]>();
    for workspace in [&no_mask, &explicit_free, &one_fixed_point] {
        assert_eq!(
            workspace.solver_specific_working_set_bytes(),
            workspace.retained_working_set_bytes()
                + workspace.direct_schur_assembly_bytes()
                + workspace.direct_numeric_bytes()
                + metric_bytes
        );
    }
}

#[test]
fn grouped_sparse_workspace_rejects_a_changed_intrinsic_assignment() {
    let (truth_poses, truth_points) = scene();
    let camera_to_group = [0, 0, 1, 1];
    let changed_assignment = [0, 1, 0, 1];
    let truth_groups = [
        RadialCamera::new(685.0, 0.052, -0.021),
        RadialCamera::new(735.0, -0.043, 0.018),
    ];
    let (observations, offsets) = observations(&truth_poses, &truth_points, |camera| {
        truth_groups[camera_to_group[camera]]
    });
    let measurements = SelfCalibratingMeasurements::new(&observations, &offsets);
    let gauge = ScaleGauge::FixedBaseline { camera: 1 };
    let mut workspace = SparseWorkspace::try_new(
        SparseTopology::grouped(
            CAMERA_COUNT,
            truth_groups.len(),
            &camera_to_group,
            measurements,
            gauge,
        ),
        SparseWorkspaceOptions::direct(),
    )
    .expect("the original grouped topology is valid");
    let (mut poses, mut points) = perturbed_scene(&truth_poses, &truth_points);
    let mut groups = truth_groups;
    let error = refine_ba_multi_view_self_calibrating_grouped_sparse_with_factors(
        &mut poses,
        &mut points,
        &mut [],
        &mut groups,
        &changed_assignment,
        measurements,
        gauge,
        FixedVariableBlocks::NONE,
        BundleAdjustmentPriors::NONE,
        &mut workspace,
        Options::l2(1),
        NoiseModel::Unit,
    )
    .expect_err("changing shared-intrinsic ownership requires a new workspace");
    assert_eq!(error, SparseBundleAdjustmentError::TopologyMismatch);
}

#[test]
fn grouped_workspace_rejects_impossible_group_count_before_allocation() {
    let (truth_poses, truth_points) = scene();
    let truth_camera = RadialCamera::new(700.0, 0.0, 0.0);
    let (observations, offsets) = observations(&truth_poses, &truth_points, |_| truth_camera);
    let measurements = SelfCalibratingMeasurements::new(&observations, &offsets);
    let error = SparseWorkspace::try_new(
        SparseTopology::grouped(
            CAMERA_COUNT,
            usize::MAX,
            &[0; CAMERA_COUNT],
            measurements,
            ScaleGauge::FixedBaseline { camera: 1 },
        ),
        SparseWorkspaceOptions::direct(),
    )
    .err()
    .expect("an impossible group count must be rejected before allocation");
    assert_eq!(
        error,
        SparseBundleAdjustmentError::Problem(
            openmvg_ba::kernel::multi_view::MultiViewBundleAdjustmentError::InvalidIntrinsicGroupCount {
                cameras: CAMERA_COUNT,
                groups: usize::MAX,
            }
        )
    );
}
