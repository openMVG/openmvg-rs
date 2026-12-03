// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The self-calibrating sparse entry point, which runs the one sparse driver with radial lens
//! groups.

use crate::kernel::RelativePose;
use crate::kernel::multi_view::self_calibration::{RadialCamera, SelfCalibratingMeasurements};
use crate::kernel::multi_view::sparse::api::{
    SparseBundleAdjustmentError, SparseBundleAdjustmentReport,
};
use crate::kernel::multi_view::sparse::driver::{self, BundleState, ModelSource, SparseProblem};
use crate::kernel::multi_view::sparse::workspace::SparseWorkspace;
use crate::kernel::multi_view::{BundleAdjustmentPriors, FixedVariableBlocks, ScaleGauge};
use crate::numerics::refine::{NoiseModel, Options};

/// Jointly refine shared radial intrinsic groups with fixed blocks and priors.
///
/// Observation topology, group assignment, gauge, and fixed masks must match
/// workspace construction; coordinates, parameters, and priors may change.
/// `sensors` holds the body-to-sensor transforms the views of `measurements`
/// are seen through, empty when no view has a sensor. An error leaves all
/// caller-owned state unchanged.
#[allow(clippy::too_many_arguments)]
pub fn refine_ba_multi_view_self_calibrating_grouped_sparse_with_factors(
    poses: &mut [RelativePose],
    points: &mut [[f64; 3]],
    sensors: &mut [RelativePose],
    intrinsic_groups: &mut [RadialCamera],
    camera_to_group: &[usize],
    measurements: SelfCalibratingMeasurements<'_>,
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
            lenses: intrinsic_groups,
            sensors,
        },
        SparseProblem {
            source: ModelSource::Grouped {
                measurements,
                camera_to_group,
            },
            gauge,
            fixed,
            priors,
            noise,
        },
        workspace,
        options,
    )
}

#[cfg(test)]
mod exact_final_information_tests {
    use super::*;
    use crate::kernel::multi_view::PixelObservation;
    use crate::kernel::multi_view::sparse::api::RetainedCrossPrecision;
    use crate::kernel::multi_view::sparse::{
        IterativeSchurOptions, SparseTopology, SparseWorkspaceOptions,
    };

    #[test]
    fn exact_final_information_does_not_use_f32_retained_cross_rows() {
        let rotation = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let mut poses = [
            RelativePose::new(rotation, [0.0; 3]),
            RelativePose::new(rotation, [-1.0, 0.0, 0.0]),
        ];
        let mut points = [
            [-0.4, -0.3, 4.0],
            [0.6, -0.2, 4.7],
            [0.2, 0.7, 5.2],
            [-0.7, 0.5, 5.8],
        ];
        let mut cameras = [RadialCamera::new(401.3, 0.03, -0.01)];
        let observations = (0..points.len())
            .flat_map(|_| {
                [
                    PixelObservation::new(0, [0.0; 2]),
                    PixelObservation::new(1, [0.0; 2]),
                ]
            })
            .collect::<Vec<_>>();
        let offsets = [0, 2, 4, 6, 8];
        let measurements = SelfCalibratingMeasurements::new(&observations, &offsets);
        let mapping = [0, 0];
        let gauge = ScaleGauge::FixedBaseline { camera: 1 };
        let fixed = FixedVariableBlocks {
            camera_poses: &[true, false],
            points: &[],
            intrinsics: &[false],
            intrinsic_dimensions: &[1],
        };
        let mut direct = SparseWorkspace::try_new(
            SparseTopology::grouped(2, 1, &mapping, measurements, gauge).with_fixed_blocks(fixed),
            SparseWorkspaceOptions::direct(),
        )
        .unwrap();
        let mut retained = SparseWorkspace::try_new(
            SparseTopology::grouped(2, 1, &mapping, measurements, gauge).with_fixed_blocks(fixed),
            SparseWorkspaceOptions::iterative_schur(
                IterativeSchurOptions::new().with_cross_precision(RetainedCrossPrecision::F32),
            ),
        )
        .unwrap();
        let mut direct_poses = poses;
        let mut direct_points = points;
        let mut direct_cameras = cameras;
        for (poses, points, cameras, workspace) in [
            (
                &mut direct_poses,
                &mut direct_points,
                &mut direct_cameras,
                &mut direct,
            ),
            (&mut poses, &mut points, &mut cameras, &mut retained),
        ] {
            // Zero iterations isolates the mandatory final information pass.
            let _ = refine_ba_multi_view_self_calibrating_grouped_sparse_with_factors(
                poses,
                points,
                &mut [],
                cameras,
                &mapping,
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
        for (&expected, &actual) in direct.core.values.iter().zip(&retained.core.values) {
            let tolerance = 512.0 * f64::EPSILON * (1.0 + expected.abs());
            assert!(
                (actual - expected).abs() <= tolerance,
                "exact final information used a rounded cache: expected {expected:e}, actual {actual:e}"
            );
        }
    }
}
