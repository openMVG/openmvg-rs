// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Sparse-workspace topology and scatter regression tests.

use std::collections::BTreeSet;

use crate::numerics::sparse::SymmetricPattern;

use super::pattern::{
    reduced_block_columns, reduced_block_columns_with_bitmap_limit, reduced_nonzero_count,
    reduced_pattern,
};
use super::topology::ReducedLayout;
use super::{SparseScatter, SparseWorkspace};
use crate::kernel::multi_view::BundleAdjustmentBlock;
use crate::kernel::multi_view::PixelObservation;
use crate::kernel::multi_view::model::ObservationModel;
use crate::kernel::multi_view::self_calibration::SelfCalibratingMeasurements;
use crate::kernel::multi_view::sparse::SparseTopology;
use crate::kernel::multi_view::sparse::api::{
    DirectSchurAssembly, SparseBundleAdjustmentError, SparsePointBackSubstitution,
    SparseWorkspaceOptions,
};
#[cfg(feature = "parallel")]
use crate::kernel::multi_view::sparse::api::{
    SparseExecutionBackend, SparseExecutionDecision, SparseWorkspaceMemoryBudget,
};
use crate::kernel::multi_view::{
    FixedVariableBlocks, MultiViewBundleAdjustmentError, MultiViewMeasurements, ScaleGauge,
};
use openmvg_core::camera::Camera;

#[test]
fn calibrated_signature_ignores_coordinates_and_rejects_topology_changes() {
    fn measurements<'a>(
        observations: &'a [PixelObservation],
        offsets: &'a [usize],
        cameras: &'a [Camera],
    ) -> MultiViewMeasurements<'a> {
        MultiViewMeasurements::FixedPerspective {
            observations,
            point_offsets: offsets,
            cameras,
        }
    }

    let observations: [PixelObservation; 12] = std::array::from_fn(|index| {
        PixelObservation::new(index % 3, [index as f64, -(index as f64)])
    });
    let changed_coordinates =
        observations.map(|observation| PixelObservation::new(observation.camera, [37.0, -19.0]));
    let changed_camera_order = observations
        .map(|observation| PixelObservation::new((observation.camera + 1) % 3, observation.point));
    let point_offsets = [0, 3, 6, 9, 12];
    let changed_offsets = [0, 2, 6, 9, 12];
    let cameras = vec![Camera::try_pinhole(500.0, 500.0, 0.0, 0.0).unwrap(); 3];
    let gauge = ScaleGauge::FixedBaseline { camera: 1 };
    let workspace = SparseWorkspace::try_new(
        SparseTopology::calibrated(
            3,
            measurements(&observations, &point_offsets, &cameras),
            gauge,
        ),
        SparseWorkspaceOptions::default(),
    )
    .unwrap();

    assert!(workspace.matches_calibrated(
        3,
        measurements(&changed_coordinates, &point_offsets, &cameras),
        gauge,
        FixedVariableBlocks::NONE,
    ));
    for (candidate, candidate_gauge, fixed) in [
        (
            measurements(&changed_coordinates, &changed_offsets, &cameras),
            gauge,
            FixedVariableBlocks::NONE,
        ),
        (
            measurements(&changed_camera_order, &point_offsets, &cameras),
            gauge,
            FixedVariableBlocks::NONE,
        ),
        (
            measurements(&changed_coordinates, &point_offsets, &cameras),
            ScaleGauge::Free,
            FixedVariableBlocks::NONE,
        ),
        (
            measurements(&changed_coordinates, &point_offsets, &cameras),
            gauge,
            FixedVariableBlocks {
                camera_poses: &[false, false, true],
                points: &[],
                intrinsics: &[],
                intrinsic_dimensions: &[],
            },
        ),
        (
            measurements(&changed_coordinates, &point_offsets, &cameras),
            gauge,
            FixedVariableBlocks {
                camera_poses: &[],
                points: &[true, false, false, false],
                intrinsics: &[],
                intrinsic_dimensions: &[],
            },
        ),
    ] {
        assert!(!workspace.matches_calibrated(3, candidate, candidate_gauge, fixed));
    }
}

#[test]
fn direct_assembly_policy_rejects_invalid_fixed_worker_requests() {
    let observations: [PixelObservation; 12] = std::array::from_fn(|index| {
        PixelObservation::new(index % 3, [index as f64, -(index as f64)])
    });
    let point_offsets = [0, 3, 6, 9, 12];
    let cameras = vec![Camera::try_pinhole(500.0, 500.0, 0.0, 0.0).unwrap(); 3];
    let measurements = MultiViewMeasurements::FixedPerspective {
        observations: &observations,
        point_offsets: &point_offsets,
        cameras: &cameras,
    };
    let gauge = ScaleGauge::FixedBaseline { camera: 1 };

    let zero = SparseWorkspace::try_new(
        SparseTopology::calibrated(3, measurements, gauge),
        SparseWorkspaceOptions::direct_parallel(0),
    )
    .err()
    .expect("zero direct workers must be rejected");
    assert_eq!(
        zero,
        SparseBundleAdjustmentError::DirectSchurThreadsMustBePositive
    );

    let recomputed = SparseWorkspace::try_new(
        SparseTopology::calibrated(3, measurements, gauge),
        SparseWorkspaceOptions::direct_with_assembly(
            SparsePointBackSubstitution::Recompute,
            DirectSchurAssembly::Parallel { threads: 2 },
        ),
    )
    .err()
    .expect("parallel direct assembly needs cached calibrated point rows");
    assert_eq!(
        recomputed,
        SparseBundleAdjustmentError::DirectSchurParallelRequiresCachedPoints
    );

    let radial = SparseWorkspace::try_new(
        SparseTopology::grouped(
            3,
            3,
            &[0, 1, 2],
            SelfCalibratingMeasurements::new(&observations, &point_offsets),
            gauge,
        ),
        SparseWorkspaceOptions::direct_parallel(0),
    )
    .err()
    .expect("zero radial direct workers must be rejected");
    assert_eq!(
        radial,
        SparseBundleAdjustmentError::DirectSchurThreadsMustBePositive
    );
}

#[test]
fn self_calibration_signature_rejects_group_and_fixed_changes() {
    let observations: [PixelObservation; 12] = std::array::from_fn(|index| {
        PixelObservation::new(index % 3, [index as f64, index as f64 + 0.5])
    });
    let changed_coordinates =
        observations.map(|observation| PixelObservation::new(observation.camera, [-7.0, 11.0]));
    let point_offsets = [0, 3, 6, 9, 12];
    let measurements = SelfCalibratingMeasurements::new(&observations, &point_offsets);
    let changed_measurements =
        SelfCalibratingMeasurements::new(&changed_coordinates, &point_offsets);
    let gauge = ScaleGauge::FixedBaseline { camera: 1 };
    let camera_to_group = [0, 0, 1];
    let workspace = SparseWorkspace::try_new(
        SparseTopology::grouped(3, 2, &camera_to_group, measurements, gauge),
        SparseWorkspaceOptions::direct(),
    )
    .unwrap();

    assert!(workspace.matches_self_calibrating(
        3,
        2,
        &camera_to_group,
        changed_measurements,
        gauge,
        FixedVariableBlocks::NONE,
    ));
    assert!(!workspace.matches_self_calibrating(
        3,
        2,
        &[0, 1, 1],
        changed_measurements,
        gauge,
        FixedVariableBlocks::NONE,
    ));
    assert!(!workspace.matches_self_calibrating(
        3,
        2,
        &camera_to_group,
        changed_measurements,
        gauge,
        FixedVariableBlocks {
            camera_poses: &[],
            points: &[],
            intrinsics: &[false, true],
            intrinsic_dimensions: &[],
        },
    ));
}

#[test]
fn a_workspace_matches_only_the_kind_it_was_built_for() {
    // One workspace type serves both kinds; the same observations still give two topologies.
    let observations: [PixelObservation; 12] = std::array::from_fn(|index| {
        PixelObservation::new(index % 3, [index as f64, index as f64 + 0.5])
    });
    let point_offsets = [0, 3, 6, 9, 12];
    let cameras = vec![Camera::try_pinhole(500.0, 500.0, 0.0, 0.0).unwrap(); 3];
    let calibrated_measurements = MultiViewMeasurements::FixedPerspective {
        observations: &observations,
        point_offsets: &point_offsets,
        cameras: &cameras,
    };
    let grouped_measurements = SelfCalibratingMeasurements::new(&observations, &point_offsets);
    let gauge = ScaleGauge::FixedBaseline { camera: 1 };
    let camera_to_group = [0, 0, 1];
    let calibrated = SparseWorkspace::try_new(
        SparseTopology::calibrated(3, calibrated_measurements, gauge),
        SparseWorkspaceOptions::default(),
    )
    .unwrap();
    let grouped = SparseWorkspace::try_new(
        SparseTopology::grouped(3, 2, &camera_to_group, grouped_measurements, gauge),
        SparseWorkspaceOptions::direct(),
    )
    .unwrap();

    assert!(calibrated.matches_calibrated(
        3,
        calibrated_measurements,
        gauge,
        FixedVariableBlocks::NONE
    ));
    assert!(!grouped.matches_calibrated(
        3,
        calibrated_measurements,
        gauge,
        FixedVariableBlocks::NONE
    ));
    assert!(grouped.matches_self_calibrating(
        3,
        2,
        &camera_to_group,
        grouped_measurements,
        gauge,
        FixedVariableBlocks::NONE,
    ));
    assert!(!calibrated.matches_self_calibrating(
        3,
        2,
        &camera_to_group,
        grouped_measurements,
        gauge,
        FixedVariableBlocks::NONE,
    ));
}

#[test]
fn self_calibration_workspace_reports_a_malformed_intrinsic_mask() {
    let observations: [PixelObservation; 12] = std::array::from_fn(|index| {
        PixelObservation::new(index % 3, [index as f64, index as f64 + 0.5])
    });
    let point_offsets = [0, 3, 6, 9, 12];
    let measurements = SelfCalibratingMeasurements::new(&observations, &point_offsets);
    let error = SparseWorkspace::try_new(
        SparseTopology::grouped(
            3,
            2,
            &[0, 0, 1],
            measurements,
            ScaleGauge::FixedBaseline { camera: 1 },
        )
        .with_fixed_blocks(FixedVariableBlocks {
            camera_poses: &[],
            points: &[],
            intrinsics: &[true],
            intrinsic_dimensions: &[],
        }),
        SparseWorkspaceOptions::direct(),
    )
    .err()
    .expect("a short intrinsic mask must be rejected without panicking");

    assert_eq!(
        error,
        SparseBundleAdjustmentError::Problem(
            MultiViewBundleAdjustmentError::FixedBlockCountMismatch {
                block: BundleAdjustmentBlock::RadialIntrinsics,
                expected: 2,
                actual: 1,
            }
        )
    );
}

#[test]
fn block_reduced_pattern_matches_scalar_reference() {
    let observations = [
        PixelObservation::new(0, [0.0; 2]),
        PixelObservation::new(1, [0.0; 2]),
        PixelObservation::new(2, [0.0; 2]),
        PixelObservation::new(1, [0.0; 2]),
        PixelObservation::new(3, [0.0; 2]),
        PixelObservation::new(2, [0.0; 2]),
        PixelObservation::new(2, [0.0; 2]),
        PixelObservation::new(3, [0.0; 2]),
    ];
    let point_offsets = [0, 3, 5, 8];
    let cameras = vec![Camera::try_pinhole(1.0, 1.0, 0.0, 0.0).unwrap(); 4];
    let model = ObservationModel::from(MultiViewMeasurements::FixedPerspective {
        observations: &observations,
        point_offsets: &point_offsets,
        cameras: &cameras,
    });
    let offsets = [0, 0, 5, 11];
    let dimensions = [0, 5, 6, 6];
    let dimension = 17;
    let observation_cameras: Vec<_> = observations
        .iter()
        .map(|observation| observation.camera as u32)
        .collect();
    let block_columns = reduced_block_columns(
        &point_offsets,
        &observation_cameras,
        &[],
        &dimensions,
        &[],
        &[],
    );
    let actual = reduced_pattern(&block_columns, dimension, &offsets, &dimensions);
    assert_eq!(
        reduced_nonzero_count(&block_columns, &dimensions),
        actual.1.len()
    );

    let mut columns: Vec<BTreeSet<usize>> = (0..dimension)
        .map(|column| BTreeSet::from([column]))
        .collect();
    let mut active = Vec::new();
    for point in 0..3 {
        active.clear();
        for observation in model.offsets()[point]..model.offsets()[point + 1] {
            let camera = model.camera(observation);
            active.extend(offsets[camera]..offsets[camera] + dimensions[camera]);
        }
        active.sort_unstable();
        active.dedup();
        for (right_index, &row) in active.iter().enumerate() {
            for &column in &active[..=right_index] {
                columns[column].insert(row);
            }
        }
    }
    let mut expected = (vec![0], Vec::new());
    for column in columns {
        expected.1.extend(column);
        expected.0.push(expected.1.len());
    }

    assert_eq!(actual, expected);
}

#[test]
fn visibility_bitmap_and_tree_fallback_match() {
    let point_offsets = [0, 4, 7, 9, 11];
    let observation_cameras = [0, 1, 2, 3, 1, 3, 4, 0, 4, 2, 3];
    let camera_dimensions = [0, 6, 6, 5, 6];
    let columns = |camera_to_group: &[usize],
                   intrinsic_dimensions: &[usize],
                   fixed_points: &[bool],
                   maximum_bitmap_bytes| {
        reduced_block_columns_with_bitmap_limit(
            &point_offsets,
            &observation_cameras,
            camera_to_group,
            &camera_dimensions,
            intrinsic_dimensions,
            fixed_points,
            maximum_bitmap_bytes,
        )
    };
    // Calibrated cameras, then intrinsic groups, one of them held, with a fixed point that
    // couples only its cameras with their groups.
    for (camera_to_group, intrinsic_dimensions, fixed_points) in [
        (&[][..], &[][..], &[][..]),
        (&[0, 0, 1, 1, 2], &[3, 0, 1], &[false, false, true, false]),
    ] {
        let bitmap = columns(
            camera_to_group,
            intrinsic_dimensions,
            fixed_points,
            usize::MAX,
        );
        let tree = columns(camera_to_group, intrinsic_dimensions, fixed_points, 0);
        assert_eq!(bitmap, tree);
        assert!(bitmap.iter().all(|rows| rows.is_sorted()));
    }
}

#[test]
fn block_scatter_resolves_every_calibrated_and_grouped_scalar_entry() {
    let observations = [
        PixelObservation::new(0, [0.0; 2]),
        PixelObservation::new(1, [0.0; 2]),
        PixelObservation::new(2, [0.0; 2]),
        PixelObservation::new(3, [0.0; 2]),
        PixelObservation::new(1, [0.0; 2]),
        PixelObservation::new(3, [0.0; 2]),
    ];
    let point_offsets = [0, 4, 6];
    // Camera 0 is the anchor and camera 1 carries the baseline.
    let masks = [
        crate::PoseVariables::FIXED,
        crate::PoseVariables::FREE,
        crate::PoseVariables::FREE,
        crate::PoseVariables::FREE,
    ];
    let calibrated_layout = ReducedLayout::try_new(
        &masks,
        ScaleGauge::FixedBaseline { camera: 1 },
        0,
        FixedVariableBlocks::NONE,
    )
    .unwrap();
    let offsets = calibrated_layout.camera_offsets();
    let dimensions = calibrated_layout.camera_dimensions();
    let dimension = calibrated_layout.dimension();
    let observation_cameras: Vec<_> = observations
        .iter()
        .map(|observation| observation.camera as u32)
        .collect();
    let block_columns = reduced_block_columns(
        &point_offsets,
        &observation_cameras,
        &[],
        dimensions,
        &[],
        &[],
    );
    let (col_ptr, row_idx) = reduced_pattern(&block_columns, dimension, offsets, dimensions);
    let pattern = SymmetricPattern::new(dimension, col_ptr, row_idx).unwrap();
    let scatter = SparseScatter::try_new(&pattern, offsets, dimensions).unwrap();
    assert_scatter_matches_pattern(&pattern, &scatter);

    let camera_to_group = [0, 0, 1, 1];
    let layout = ReducedLayout::try_new(
        &masks,
        ScaleGauge::FixedBaseline { camera: 1 },
        2,
        FixedVariableBlocks::NONE,
    )
    .unwrap();
    let radial_columns = reduced_block_columns(
        &point_offsets,
        &observation_cameras,
        &camera_to_group,
        layout.camera_dimensions(),
        layout.intrinsic_dimensions(),
        &[],
    );
    let mut block_offsets = layout.camera_offsets().to_vec();
    block_offsets.extend_from_slice(layout.intrinsic_offsets());
    let mut block_dimensions = layout.camera_dimensions().to_vec();
    block_dimensions.extend_from_slice(layout.intrinsic_dimensions());
    let (col_ptr, row_idx) = reduced_pattern(
        &radial_columns,
        layout.dimension(),
        &block_offsets,
        &block_dimensions,
    );
    let pattern = SymmetricPattern::new(layout.dimension(), col_ptr, row_idx).unwrap();
    let scatter = SparseScatter::try_new(&pattern, &block_offsets, &block_dimensions).unwrap();
    assert_scatter_matches_pattern(&pattern, &scatter);
}

/// Auto counts its workers from the topology alone, so its estimates, the backends they select
/// under a budget, and the bytes a budget check compares are the same at every pool width. The
/// first two budgets just fit the direct estimate of a one-thread pool, so an estimate that grew
/// with the pool would flip the choice; the third leaves only the retained self-calibration
/// operator, whose point-major workers a narrow pool caps. The fourth problem repeats 200 of its
/// 8 200 observations: the direct assembly shards the 8 000 unique ones, so the estimate counts
/// those too; counting all 8 200 would budget a third shard on a pool of one or two threads.
#[cfg(feature = "parallel")]
#[test]
fn auto_decides_alike_at_every_pool_width() {
    // 35 000 observations: 16 direct-assembly workers, more than the blocks, which bound the
    // materialization partitions, and five retained shards.
    let (camera_count, point_count, track) = (8, 7_000, 5);
    let observations: Vec<_> = (0..point_count)
        .flat_map(|point| {
            (0..track)
                .map(move |step| PixelObservation::new((point + step) % camera_count, [0.0; 2]))
        })
        .collect();
    let point_offsets: Vec<_> = (0..=point_count).map(|point| point * track).collect();
    // 1 600 points seen 5 times, and their first 200 seen again by the same camera: 8 200
    // observations in three logical shards, 8 000 unique ones in two.
    let (repeated_points, repeated_track, repeats) = (1_600, 5, 200);
    let mut repeated_observations = Vec::new();
    let mut repeated_offsets = vec![0];
    for point in 0..repeated_points {
        for step in 0..repeated_track {
            repeated_observations.push(PixelObservation::new(
                (point + step) % camera_count,
                [0.0; 2],
            ));
        }
        if point < repeats {
            repeated_observations.push(PixelObservation::new(point % camera_count, [0.0; 2]));
        }
        repeated_offsets.push(repeated_observations.len());
    }
    let cameras = vec![Camera::try_pinhole(500.0, 500.0, 0.0, 0.0).unwrap(); camera_count];
    let camera_to_group: Vec<_> = (0..camera_count).map(|camera| camera % 4).collect();
    let gauge = ScaleGauge::FixedBaseline { camera: 1 };
    let calibrated = |observations: &[PixelObservation], point_offsets: &[usize], budget| {
        SparseWorkspace::try_new(
            SparseTopology::calibrated(
                camera_count,
                MultiViewMeasurements::FixedPerspective {
                    observations,
                    point_offsets,
                    cameras: &cameras,
                },
                gauge,
            ),
            SparseWorkspaceOptions::auto_with_iterative_relative_tolerance(budget, 0.1),
        )
        .expect("calibrated topology is valid")
        .execution_decision()
    };
    let self_calibrating = |budget| {
        SparseWorkspace::try_new(
            SparseTopology::grouped(
                camera_count,
                4,
                &camera_to_group,
                SelfCalibratingMeasurements::new(&observations, &point_offsets),
                gauge,
            ),
            SparseWorkspaceOptions::auto_with_memory_budget(budget),
        )
        .expect("self-calibrating topology is valid")
        .execution_decision()
    };
    let decide = |threads: usize, budgets: [SparseWorkspaceMemoryBudget; 4]| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("test pool is constructible");
        let decisions: [SparseExecutionDecision; 4] = pool.install(|| {
            [
                calibrated(&observations, &point_offsets, budgets[0]),
                self_calibrating(budgets[1]),
                self_calibrating(budgets[2]),
                calibrated(&repeated_observations, &repeated_offsets, budgets[3]),
            ]
        });
        decisions.map(|decision| {
            (
                decision.selected_backend,
                decision.estimated_direct_bytes,
                decision.estimated_cached_retained_bytes,
                decision.estimated_recomputed_retained_bytes,
                decision.budgeted_workspace_bytes,
            )
        })
    };
    let unbounded = decide(1, [SparseWorkspaceMemoryBudget::Unbounded; 4]);
    let fits_direct = |decision: (_, Option<usize>, _, _, _)| {
        let direct = decision.1.expect("Auto estimates the direct backend");
        SparseWorkspaceMemoryBudget::Bytes(direct / 4 * 5 + 5)
    };
    let budgets = [
        fits_direct(unbounded[0]),
        fits_direct(unbounded[1]),
        SparseWorkspaceMemoryBudget::Bytes(1),
        fits_direct(unbounded[3]),
    ];
    let expected = decide(1, budgets);
    assert_eq!(expected[2].0, SparseExecutionBackend::CachedIterativeSchur);
    assert_eq!(expected[3].0, SparseExecutionBackend::DirectLlt);
    for threads in 2..=64 {
        assert_eq!(decide(threads, budgets), expected, "{threads} threads");
    }
}

fn assert_scatter_matches_pattern(pattern: &SymmetricPattern, scatter: &SparseScatter) {
    let column_pointers = pattern.column_pointers();
    for column in 0..pattern.dimension() {
        let range = column_pointers[column]..column_pointers[column + 1];
        for (local, &row) in pattern.row_indices()[range.clone()].iter().enumerate() {
            assert_eq!(scatter.position(row, column), Some(range.start + local));
        }
    }
}
