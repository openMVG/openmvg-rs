// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

#![cfg(feature = "faer")]

mod direct;
mod iterative_schur;
mod workspace;

use openmvg_ba::kernel::multi_view::sparse::{
    SparseExecutionBackend, SparseExecutionReason, SparseWorkspaceMemoryBudget,
};

use openmvg_ba::kernel::{
    RelativePose, multi_view::BundleAdjustmentPriors, multi_view::FixedVariableBlocks,
    multi_view::PixelObservation, multi_view::ScaleGauge,
    multi_view::self_calibration::RadialCamera,
    multi_view::self_calibration::SelfCalibratingMeasurements,
    multi_view::sparse::IterativeSchurOptions, multi_view::sparse::RetainedCrossPrecision,
    multi_view::sparse::RetainedSchurMatvec, multi_view::sparse::SparseBundleAdjustmentError,
    multi_view::sparse::SparseCameraRankAssessment, multi_view::sparse::SparseCameraSolveQuality,
    multi_view::sparse::SparseCameraSolver, multi_view::sparse::SparseWorkspace,
    multi_view::sparse::refine_ba_multi_view_self_calibrating_grouped_sparse_with_factors,
};

use openmvg_ba::numerics::manifold;

use openmvg_ba::numerics::refine::{
    ConvergenceCriteria, ConvergenceCriterion, NoiseModel, Options, RefinementStatus,
};

const CAMERA_COUNT: usize = 4;

/// One intrinsic group per camera.
const PER_VIEW: [usize; CAMERA_COUNT] = [0, 1, 2, 3];

fn identity_pose() -> RelativePose {
    RelativePose::new(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        [0.0; 3],
    )
}

fn scene() -> ([RelativePose; CAMERA_COUNT], Vec<[f64; 3]>) {
    let poses = [
        identity_pose(),
        RelativePose::new(
            manifold::exp_so3(&[0.018, 0.065, -0.012]),
            [0.72, 0.025, 0.08],
        ),
        RelativePose::new(
            manifold::exp_so3(&[-0.042, -0.052, 0.024]),
            [-0.61, 0.075, 0.13],
        ),
        RelativePose::new(
            manifold::exp_so3(&[0.052, -0.024, 0.032]),
            [0.19, -0.51, 0.11],
        ),
    ];
    let points = (0..36)
        .map(|index| {
            let column = (index % 6) as f64;
            let row = (index / 6) as f64;
            [
                -1.3 + 0.5 * column,
                -0.95 + 0.38 * row,
                3.25 + 0.28 * (index % 7) as f64 + 0.05 * row,
            ]
        })
        .collect();
    (poses, points)
}

fn observations(
    poses: &[RelativePose; CAMERA_COUNT],
    points: &[[f64; 3]],
    camera: impl Fn(usize) -> RadialCamera,
) -> (Vec<PixelObservation>, Vec<usize>) {
    let mut observations = Vec::with_capacity(CAMERA_COUNT * points.len());
    let mut offsets = Vec::with_capacity(points.len() + 1);
    offsets.push(0);
    for point in points {
        for (camera_index, pose) in poses.iter().enumerate() {
            observations.push(PixelObservation::new(
                camera_index,
                project(camera(camera_index), transform(*pose, *point)),
            ));
        }
        offsets.push(observations.len());
    }
    (observations, offsets)
}

fn perturbed_scene(
    truth_poses: &[RelativePose; CAMERA_COUNT],
    truth_points: &[[f64; 3]],
) -> ([RelativePose; CAMERA_COUNT], Vec<[f64; 3]>) {
    let mut poses = *truth_poses;
    for (camera, pose) in poses.iter_mut().enumerate().skip(1) {
        pose.rotation = manifold::mat_mul(
            &manifold::exp_so3(&[0.002 * camera as f64, -0.003, 0.0015 * camera as f64]),
            &pose.rotation,
        );
        pose.translation[0] += 0.006 * camera as f64;
        pose.translation[1] -= 0.004;
        pose.translation[2] += 0.003;
    }
    let truth_baseline = norm(&truth_poses[1].translation);
    let initial_baseline = norm(&poses[1].translation);
    poses[1].translation = poses[1]
        .translation
        .map(|value| value * truth_baseline / initial_baseline);
    let points = truth_points
        .iter()
        .enumerate()
        .map(|(index, point)| {
            let phase = index as f64;
            [
                point[0] + 0.006 * phase.sin(),
                point[1] - 0.005 * (0.7 * phase).cos(),
                point[2] + 0.008 * (0.4 * phase).sin(),
            ]
        })
        .collect();
    (poses, points)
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

fn assert_objective_close(reference: f64, candidate: f64) {
    let tolerance = 5e-8 * (1.0 + reference.abs().max(candidate.abs()));
    assert!(
        (reference - candidate).abs() <= tolerance,
        "reference cost {reference:.16e}, candidate cost {candidate:.16e}, tolerance {tolerance:.3e}"
    );
}

fn assert_state_close(
    reference_poses: &[RelativePose],
    reference_points: &[[f64; 3]],
    reference_intrinsics: &[RadialCamera],
    candidate_poses: &[RelativePose],
    candidate_points: &[[f64; 3]],
    candidate_intrinsics: &[RadialCamera],
) {
    for (reference, candidate) in reference_poses.iter().zip(candidate_poses) {
        for (reference, candidate) in reference
            .rotation
            .iter()
            .flatten()
            .zip(candidate.rotation.iter().flatten())
        {
            assert!(
                (reference - candidate).abs() < 2e-5,
                "rotation: {reference} != {candidate}"
            );
        }
        for (reference, candidate) in reference.translation.iter().zip(candidate.translation) {
            assert!(
                (reference - candidate).abs() < 2e-5,
                "translation: {reference} != {candidate}"
            );
        }
    }
    for (reference, candidate) in reference_points
        .iter()
        .flatten()
        .zip(candidate_points.iter().flatten())
    {
        assert!(
            (reference - candidate).abs() < 3e-5,
            "point: {reference} != {candidate}"
        );
    }
    for (reference, candidate) in reference_intrinsics.iter().zip(candidate_intrinsics) {
        assert!(
            ((reference.focal - candidate.focal) / reference.focal).abs() < 2e-5,
            "focal: {} != {}",
            reference.focal,
            candidate.focal
        );
        assert!(
            (reference.k1 - candidate.k1).abs() < 2e-5,
            "k1: {} != {}",
            reference.k1,
            candidate.k1
        );
        assert!(
            (reference.k2 - candidate.k2).abs() < 2e-5,
            "k2: {} != {}",
            reference.k2,
            candidate.k2
        );
    }
}

#[cfg(feature = "parallel")]
fn exact_state_bits(
    poses: &[RelativePose],
    points: &[[f64; 3]],
    intrinsics: &[RadialCamera],
) -> Vec<u64> {
    let mut bits = Vec::with_capacity(poses.len() * 12 + points.len() * 3 + intrinsics.len() * 3);
    for pose in poses {
        bits.extend(pose.rotation.iter().flatten().map(|value| value.to_bits()));
        bits.extend(pose.translation.iter().map(|value| value.to_bits()));
    }
    bits.extend(points.iter().flatten().map(|value| value.to_bits()));
    for camera in intrinsics {
        bits.extend([
            camera.focal.to_bits(),
            camera.k1.to_bits(),
            camera.k2.to_bits(),
        ]);
    }
    bits
}
