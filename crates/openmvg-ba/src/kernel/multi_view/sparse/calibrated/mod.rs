// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The calibrated sparse entry point, which runs the one sparse driver with fixed intrinsics.

#[cfg(all(test, feature = "parallel"))]
mod mixed_controls_and_free_points_tests;
#[cfg(all(test, feature = "parallel"))]
mod shared_pose_tests;

use crate::kernel::RelativePose;
use crate::kernel::multi_view::sparse::api::{
    SparseBundleAdjustmentError, SparseBundleAdjustmentReport,
};
use crate::kernel::multi_view::sparse::driver::{self, BundleState, ModelSource, SparseProblem};
use crate::kernel::multi_view::sparse::workspace::SparseWorkspace;
use crate::kernel::multi_view::{
    BundleAdjustmentPriors, FixedVariableBlocks, MultiViewMeasurements, ScaleGauge,
};
use crate::numerics::refine::{NoiseModel, Options};

/// Refine calibrated cameras and points with the workspace's sparse Schur solver.
///
/// The workspace must have been constructed from the same camera count,
/// visibility graph, and gauge. Intrinsic values and measured coordinates may
/// change without rebuilding it. An error leaves `poses` and `points`
/// unchanged.
#[cfg(any(test, feature = "unstable-internals"))]
pub fn refine_ba_multi_view_sparse(
    poses: &mut [RelativePose],
    points: &mut [[f64; 3]],
    measurements: MultiViewMeasurements<'_>,
    gauge: ScaleGauge,
    workspace: &mut SparseWorkspace,
    options: Options,
    noise: NoiseModel<'_>,
) -> Result<SparseBundleAdjustmentReport, SparseBundleAdjustmentError> {
    refine_ba_multi_view_sparse_with_factors(
        poses,
        points,
        &mut [],
        measurements,
        gauge,
        FixedVariableBlocks::NONE,
        BundleAdjustmentPriors::NONE,
        workspace,
        options,
        noise,
    )
}

/// Refine a calibrated sparse problem with fixed blocks and unary priors.
///
/// The workspace must have been built with the same fixed-block masks. Prior
/// values may change between solves without rebuilding the workspace. `sensors`
/// holds the body-to-sensor transforms the views of `measurements` are seen
/// through, empty when no view has a sensor. An error leaves `poses`, `points`
/// and `sensors` unchanged.
#[allow(clippy::too_many_arguments)]
pub fn refine_ba_multi_view_sparse_with_factors(
    poses: &mut [RelativePose],
    points: &mut [[f64; 3]],
    sensors: &mut [RelativePose],
    measurements: MultiViewMeasurements<'_>,
    gauge: ScaleGauge,
    fixed: FixedVariableBlocks<'_>,
    priors: BundleAdjustmentPriors<'_>,
    workspace: &mut SparseWorkspace,
    options: Options,
    noise: NoiseModel<'_>,
) -> Result<SparseBundleAdjustmentReport, SparseBundleAdjustmentError> {
    driver::refine(
        BundleState {
            poses,
            points,
            lenses: &mut [],
            sensors,
        },
        SparseProblem {
            source: ModelSource::Calibrated(measurements),
            gauge,
            fixed,
            priors,
            noise,
        },
        workspace,
        options,
    )
}

#[cfg(all(test, feature = "parallel"))]
mod calibrated_exact_final_information_tests {
    use super::*;
    use crate::kernel::multi_view::PixelObservation;
    use crate::kernel::multi_view::sparse::api::{RetainedCrossPrecision, RetainedSchurMatvec};
    use crate::kernel::multi_view::sparse::{
        IterativeSchurOptions, SparseTopology, SparseWorkspaceOptions,
    };
    use openmvg_core::camera::Camera;

    #[test]
    fn calibrated_exact_final_information_avoids_parallel_f32_cross_rows() {
        let identity = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let initial_poses = [
            RelativePose::new(identity, [0.0; 3]),
            RelativePose::new(identity, [-1.0, 0.0, 0.0]),
            RelativePose::new(identity, [0.15, -0.8, 0.07]),
        ];
        let initial_points = [
            [-0.4, -0.3, 4.0],
            [0.6, -0.2, 4.7],
            [0.2, 0.7, 5.2],
            [-0.7, 0.5, 5.8],
            [0.3, -0.6, 6.3],
            [0.8, 0.4, 4.5],
        ];
        let cameras = vec![Camera::try_pinhole(401.3, 397.1, 0.0, 0.0).unwrap(); 3];
        let observations = (0..initial_points.len())
            .flat_map(|_| {
                [
                    PixelObservation::new(0, [0.0; 2]),
                    PixelObservation::new(1, [0.0; 2]),
                    PixelObservation::new(2, [0.0; 2]),
                ]
            })
            .collect::<Vec<_>>();
        let offsets = [0, 3, 6, 9, 12, 15, 18];
        let measurements = MultiViewMeasurements::FixedPerspective {
            observations: &observations,
            point_offsets: &offsets,
            cameras: &cameras,
        };
        let gauge = ScaleGauge::FixedBaseline { camera: 1 };
        let fixed = FixedVariableBlocks::NONE;
        let mut direct = SparseWorkspace::try_new(
            SparseTopology::calibrated(3, measurements, gauge),
            SparseWorkspaceOptions::direct(),
        )
        .unwrap();
        let mut retained = SparseWorkspace::try_new(
            SparseTopology::calibrated(3, measurements, gauge),
            SparseWorkspaceOptions::iterative_schur(
                IterativeSchurOptions::new()
                    .with_cross_precision(RetainedCrossPrecision::F32)
                    .with_matvec(RetainedSchurMatvec::PointMajorParallel { threads: 2 })
                    .with_exact_camera_rank_diagnostics(true),
            ),
        )
        .unwrap();
        assert!(retained.core.exact_camera_rank_diagnostics);
        assert_eq!(retained.retained_schur_parallel_threads(), Some(2));
        for workspace in [&mut direct, &mut retained] {
            let mut poses = initial_poses;
            let mut points = initial_points;
            // Zero nonlinear iterations isolates the mandatory exact final information pass.
            let _ = refine_ba_multi_view_sparse_with_factors(
                &mut poses,
                &mut points,
                &mut [],
                measurements,
                gauge,
                fixed,
                BundleAdjustmentPriors::NONE,
                workspace,
                Options::l2(0),
                NoiseModel::Unit,
            )
            .unwrap();
        }
        assert_eq!(direct.core.values.len(), retained.core.values.len());
        let matrix_scale = direct
            .core
            .values
            .iter()
            .map(|value| value.abs())
            .fold(1.0, f64::max);
        // f64 reductions can differ in summation order; compare against the information scale.
        let tolerance = 512.0 * f64::EPSILON * matrix_scale;
        for (&expected, &actual) in direct.core.values.iter().zip(&retained.core.values) {
            assert!(
                (actual - expected).abs() <= tolerance,
                "calibrated exact information used rounded cross rows: expected {expected:e}, actual {actual:e}, tolerance {tolerance:e}"
            );
        }
    }
}

#[cfg(all(test, feature = "parallel"))]
mod zero_dimension_point_major_tests {
    use super::*;
    use crate::kernel::multi_view::PixelObservation;
    use crate::kernel::multi_view::sparse::api::RetainedSchurMatvec;
    use crate::kernel::multi_view::sparse::{
        IterativeSchurOptions, SparseTopology, SparseWorkspaceOptions,
    };
    use openmvg_core::camera::Camera;

    #[test]
    fn point_major_all_fixed_cameras_can_still_refine_free_points() {
        let identity = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let poses = [
            RelativePose::new(identity, [0.0; 3]),
            RelativePose::new(identity, [-1.0, 0.0, 0.0]),
            RelativePose::new(identity, [0.15, -0.8, 0.07]),
        ];
        let truth = [
            [-0.4, -0.3, 4.0],
            [0.6, -0.2, 4.7],
            [0.2, 0.7, 5.2],
            [-0.7, 0.5, 5.8],
            [0.3, -0.6, 6.3],
            [0.8, 0.4, 4.5],
        ];
        let points = truth.map(|point| [point[0] + 0.02, point[1], point[2]]);
        let cameras = vec![Camera::try_pinhole(401.3, 397.1, 0.0, 0.0).unwrap(); 3];
        let observations = truth
            .iter()
            .flat_map(|point| {
                poses.iter().enumerate().map(move |(camera, pose)| {
                    let q: [f64; 3] =
                        std::array::from_fn(|axis| point[axis] + pose.translation[axis]);
                    PixelObservation::new(camera, [401.3 * q[0] / q[2], 397.1 * q[1] / q[2]])
                })
            })
            .collect::<Vec<_>>();
        let offsets = [0, 3, 6, 9, 12, 15, 18];
        let measurements = MultiViewMeasurements::FixedPerspective {
            observations: &observations,
            point_offsets: &offsets,
            cameras: &cameras,
        };
        let fixed = FixedVariableBlocks {
            camera_poses: &[true; 3],
            points: &[],
            intrinsics: &[],
            intrinsic_dimensions: &[],
        };
        let gauge = ScaleGauge::Free;
        for matvec in [
            RetainedSchurMatvec::PointMajorParallel { threads: 2 },
            RetainedSchurMatvec::RecomputedParallel { threads: 2 },
        ] {
            let mut run_poses = poses;
            let mut run_points = points;
            // The constructor derives recomputed point storage from the matvec policy
            // and binds the same all-fixed camera mask to both variants.
            let mut workspace = SparseWorkspace::try_new(
                SparseTopology::calibrated(3, measurements, gauge).with_fixed_blocks(fixed),
                SparseWorkspaceOptions::iterative_schur(
                    IterativeSchurOptions::new().with_matvec(matvec),
                ),
            )
            .unwrap();
            assert_eq!(workspace.core.layout.dimension(), 0);
            let report = refine_ba_multi_view_sparse_with_factors(
                &mut run_poses,
                &mut run_points,
                &mut [],
                measurements,
                gauge,
                fixed,
                BundleAdjustmentPriors::NONE,
                &mut workspace,
                Options::l2(1),
                NoiseModel::Unit,
            )
            .unwrap();
            assert!(report.accepted_step_count > 0);
            assert!(report.final_cost < report.initial_cost);
        }
    }
}
