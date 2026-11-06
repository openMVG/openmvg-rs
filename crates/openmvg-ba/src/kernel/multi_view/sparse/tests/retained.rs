// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Retained Schur representation regression tests.

use super::super::*;
use super::fixture::fixture;
#[cfg(feature = "parallel")]
use crate::kernel::multi_view::{PointPrior, PosePrior};

#[test]
fn retained_materialization_matches_direct_schur() {
    let fixture = fixture(8, 96, 5);
    let measurements = MultiViewMeasurements::FixedPerspective {
        observations: &fixture.observations,
        point_offsets: &fixture.offsets,
        cameras: &fixture.cameras,
    };
    let gauge = ScaleGauge::FixedBaseline { camera: 1 };
    let model = ObservationModel::from(measurements);
    let scene_scale = optimizer::scene_scale(&fixture.poses, &fixture.points, gauge);
    for damping in [0.0, 1e-4, 0.3] {
        let mut direct = SparseWorkspace::try_new(
            SparseTopology::calibrated(fixture.poses.len(), measurements, gauge),
            SparseWorkspaceOptions::default(),
        )
        .expect("direct topology is valid");
        let mut retained = SparseWorkspace::try_new(
            SparseTopology::calibrated(fixture.poses.len(), measurements, gauge),
            SparseWorkspaceOptions::iterative_schur(IterativeSchurOptions::new()),
        )
        .expect("retained topology is valid");
        let gauge_state = GaugeState::new(gauge, &fixture.poses, scene_scale);
        let direct_assembly = assemble_sparse(
            model,
            &fixture.poses,
            &fixture.points,
            gauge_state,
            Loss::L2,
            NoiseModel::Unit,
            damping,
            false,
            FixedVariableBlocks::NONE,
            BundleAdjustmentPriors::NONE,
            &mut direct,
        );
        let retained_assembly = assemble_sparse(
            model,
            &fixture.poses,
            &fixture.points,
            gauge_state,
            Loss::L2,
            NoiseModel::Unit,
            damping,
            true,
            FixedVariableBlocks::NONE,
            BundleAdjustmentPriors::NONE,
            &mut retained,
        );
        assert!(direct_assembly.valid && retained_assembly.valid);
        let context = RecomputedSchurContext {
            model,
            poses: &fixture.poses,
            points: &fixture.points,
            gauge: gauge_state,
            loss: Loss::L2,
            noise: NoiseModel::Unit,
        };
        assert!(
            materialize_retained_schur(context, &mut retained)
                .expect("direct fallback storage is available")
        );

        let matrix_scale = maximum_absolute_value(&direct.core.values);
        let matrix_error = maximum_absolute_difference(&direct.core.values, &retained.core.values)
            / matrix_scale.max(f64::MIN_POSITIVE);
        let gradient_scale = maximum_absolute_value(&direct.core.gradient);
        let gradient_error =
            maximum_absolute_difference(&direct.core.gradient, &retained.core.gradient)
                / gradient_scale.max(f64::MIN_POSITIVE);
        assert!(
            matrix_error < 2e-12,
            "damping={damping} error={matrix_error:e}"
        );
        assert!(
            gradient_error < 2e-14,
            "damping={damping} error={gradient_error:e}"
        );
    }
}

#[test]
fn packed_retained_storage_is_smaller_than_the_previous_layout() {
    let camera_count = 32;
    let point_count = 128;
    let fixture = fixture(camera_count, point_count, 5);
    let measurements = MultiViewMeasurements::FixedPerspective {
        observations: &fixture.observations,
        point_offsets: &fixture.offsets,
        cameras: &fixture.cameras,
    };
    let workspace = SparseWorkspace::try_new(
        SparseTopology::calibrated(
            camera_count,
            measurements,
            ScaleGauge::FixedBaseline { camera: 1 },
        ),
        SparseWorkspaceOptions::iterative_schur(IterativeSchurOptions::new()),
    )
    .expect("retained topology is valid");
    let dimension = workspace.reduced_dimension();
    let previous_bytes = 632 * camera_count + 72 * point_count + 48 * dimension;
    assert!(workspace.retained_schur_bytes() < previous_bytes);
}

/// A PCG step that misses its tolerance falls back to a direct step. A recomputed workspace
/// retains no Schur rows, so its fallback must assemble fresh terms in the serial branch: the
/// parallel direct branch materializes retained rows and would reject every fallback step.
/// Neither the problem size nor the thread count matters.
#[cfg(feature = "parallel")]
#[test]
fn recomputed_parallel_schur_takes_its_direct_fallback() {
    let fixture = fixture(8, 96, 5);
    let measurements = MultiViewMeasurements::FixedPerspective {
        observations: &fixture.observations,
        point_offsets: &fixture.offsets,
        cameras: &fixture.cameras,
    };
    let gauge = ScaleGauge::FixedBaseline { camera: 1 };
    let (mut poses, mut points) = (fixture.poses.clone(), fixture.points.clone());
    let mut workspace = SparseWorkspace::try_new(
        SparseTopology::calibrated(poses.len(), measurements, gauge),
        SparseWorkspaceOptions::iterative_schur(
            IterativeSchurOptions::new()
                .with_matvec(RetainedSchurMatvec::RecomputedParallel { threads: 2 })
                .with_maximum_iterations(1)
                .with_relative_tolerance(1e-14)
                .with_exact_camera_rank_diagnostics(false),
        ),
    )
    .expect("fixture topology is valid");

    let report = refine_ba_multi_view_sparse(
        &mut poses,
        &mut points,
        measurements,
        gauge,
        &mut workspace,
        Options::l2(1),
        NoiseModel::Unit,
    )
    .expect("a rejected fallback is not an error");

    assert!(report.direct_fallback_steps > 0, "{report:#?}");
    assert_eq!(report.unavailable_direct_fallback_steps, 0, "{report:#?}");
}

/// Fixed cameras live in the pose masks, which the parallel retained assembly reads, so a
/// workspace with a fixed anchor and mixed masks, like the ones native builds, assembles in
/// parallel and agrees with the serial assembly. The parallel assembly reads no prior, so a call
/// with a camera prior and a point prior must stay serial, and agrees too.
#[cfg(feature = "parallel")]
#[test]
fn parallel_retained_assembly_with_fixed_cameras_matches_serial() {
    let fixture = fixture(24, 768, 9);
    let camera_count = fixture.poses.len();
    let measurements = MultiViewMeasurements::FixedPerspective {
        observations: &fixture.observations,
        point_offsets: &fixture.offsets,
        cameras: &fixture.cameras,
    };
    let model = ObservationModel::from(measurements);
    let gauge = ScaleGauge::Free;
    // Cameras 0 and 5 fixed, the others rotation-only, translation-only or free in turn.
    let fixed_cameras: Vec<_> = (0..camera_count)
        .map(|camera| camera == 0 || camera == 5)
        .collect();
    let masks: Vec<_> = (0..camera_count)
        .map(|camera| match camera % 3 {
            1 => crate::PoseVariables::FIXED.with_rotation(true),
            2 => crate::PoseVariables::FIXED.with_translation(true),
            _ => crate::PoseVariables::FREE,
        })
        .collect();
    let fixed = FixedVariableBlocks {
        camera_poses: &fixed_cameras,
        ..FixedVariableBlocks::NONE
    };
    let gauge_state = GaugeState::new(
        gauge,
        &fixture.poses,
        optimizer::observed_scene_scale(&fixture.poses, &fixture.points, model, gauge),
    );
    let (loss, damping) = (Loss::Cauchy { scale: 2.0 }, 1e-3);
    let assemble = |matvec, priors| {
        let mut workspace = SparseWorkspace::try_new(
            SparseTopology::calibrated_with_pose_masks(camera_count, measurements, gauge, &masks)
                .with_fixed_blocks(fixed),
            SparseWorkspaceOptions::iterative_schur(
                IterativeSchurOptions::new().with_matvec(matvec),
            ),
        )
        .expect("fixture topology is valid");
        let assembly = assemble_sparse(
            model,
            &fixture.poses,
            &fixture.points,
            gauge_state,
            loss,
            NoiseModel::Unit,
            damping,
            true,
            fixed.canonical_with_camera_zero(),
            priors,
            &mut workspace,
        );
        assert!(assembly.valid);
        (assembly, workspace)
    };
    let (serial_assembly, serial) =
        assemble(RetainedSchurMatvec::Fused, BundleAdjustmentPriors::NONE);
    let (parallel_assembly, mut parallel) = assemble(
        RetainedSchurMatvec::PointMajorParallel { threads: 4 },
        BundleAdjustmentPriors::NONE,
    );

    // The gate took the parallel path: assembling directly on it gives the same bits.
    let gradient = parallel.core.gradient.clone();
    let SparseWorkspace { core, backend, .. } = &mut parallel;
    let workspace::SparseBackend::Retained(retained) = backend else {
        panic!("the iterative workspace keeps a retained backend");
    };
    let direct = retained
        .assemble_on_shards(
            crate::kernel::multi_view::schur::BaProblemView {
                model,
                poses: &fixture.poses,
                points: &fixture.points,
                fixed: fixed.canonical_with_camera_zero(),
                priors: BundleAdjustmentPriors::NONE,
            },
            crate::kernel::multi_view::schur::LinearizationPolicy {
                gauge: gauge_state,
                loss,
                noise: NoiseModel::Unit,
                damping,
                prior_sqrt_scale: 1.0,
            },
            core,
        )
        .expect("the point-major operator assembles on its shards");
    assert_eq!(direct.cost.to_bits(), parallel_assembly.cost.to_bits());
    assert_eq!(core.gradient, gradient);

    let relative = |actual: &[f64], expected: &[f64]| {
        maximum_absolute_difference(actual, expected)
            / maximum_absolute_value(expected).max(f64::MIN_POSITIVE)
    };
    type Assembled = (crate::kernel::multi_view::schur::Assembly, SparseWorkspace);
    let assert_agree = |(serial_assembly, mut serial): Assembled,
                        (parallel_assembly, mut parallel): Assembled| {
        assert!(relative(&parallel.core.gradient, &serial.core.gradient) < 1e-12);
        assert!(relative(&parallel.core.full_gradient, &serial.core.full_gradient) < 1e-12);
        assert!(relative(&parallel.core.diagonal, &serial.core.diagonal) < 1e-12);
        for (actual, expected) in [
            (parallel_assembly.cost, serial_assembly.cost),
            (
                parallel_assembly.point_model_reduction,
                serial_assembly.point_model_reduction,
            ),
        ] {
            assert!((actual - expected).abs() <= 1e-12 * expected.abs());
        }
        let context = RecomputedSchurContext {
            model,
            poses: &fixture.poses,
            points: &fixture.points,
            gauge: gauge_state,
            loss,
            noise: NoiseModel::Unit,
        };
        for workspace in [&mut serial, &mut parallel] {
            assert!(
                materialize_retained_schur(context, workspace)
                    .expect("direct fallback storage is available")
            );
        }
        assert!(relative(&parallel.core.values, &serial.core.values) < 1e-12);
    };
    assert_agree((serial_assembly, serial), (parallel_assembly, parallel));

    // Camera 3 is free; both means sit off the fixture, so the priors add cost and gradient.
    let mut pose_mean = fixture.poses[3];
    pose_mean.translation[0] += 0.01;
    let pose_priors = [PosePrior {
        camera: 3,
        mean: pose_mean,
        sqrt_information: std::array::from_fn(|row| {
            std::array::from_fn(|column| if row == column { 0.5 } else { 0.0 })
        }),
    }];
    let mut point_mean = fixture.points[4];
    point_mean[2] += 0.03;
    let point_priors = [PointPrior {
        point: 4,
        mean: point_mean,
        sqrt_information: std::array::from_fn(|row| {
            std::array::from_fn(|column| if row == column { 0.75 } else { 0.0 })
        }),
    }];
    let priors = BundleAdjustmentPriors {
        poses: &pose_priors,
        points: &point_priors,
        intrinsics: &[],
    };
    assert_agree(
        assemble(RetainedSchurMatvec::Fused, priors),
        assemble(
            RetainedSchurMatvec::PointMajorParallel { threads: 4 },
            priors,
        ),
    );
}

fn maximum_absolute_value(values: &[f64]) -> f64 {
    values.iter().map(|value| value.abs()).fold(0.0, f64::max)
}

fn maximum_absolute_difference(left: &[f64], right: &[f64]) -> f64 {
    left.iter()
        .zip(right)
        .map(|(left, right)| (left - right).abs())
        .fold(0.0, f64::max)
}
