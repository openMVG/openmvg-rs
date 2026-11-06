// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The retraction, camera-step bound and model-reduction arithmetic of the sparse driver, and the
//! scene scale it shares with the covariance.

#[cfg(feature = "faer")]
use crate::numerics::manifold;

use super::super::RelativePose;
use super::ScaleGauge;
#[cfg(feature = "faer")]
use super::camera_kernel::CameraKernel;
#[cfg(feature = "faer")]
use super::schur::{GaugeState, VariableLayout};
#[cfg(feature = "faer")]
use super::self_calibration::RadialCamera;

/// Retract `step` onto every camera's pose chart and, with `lenses`, onto every free lens group.
///
/// A camera with no pose block keeps its pose. Otherwise its mask in `layout` picks the chart: a
/// free rotation moves as `Exp(omega) R`; a free translation moves by `scene_scale` times its
/// coordinates, or on the sphere of radius `baseline` for the fixed-baseline camera; a
/// rotation-only camera keeps its center `C = -R^T t`. Sparse layouts list every camera's mask;
/// an empty list leaves every camera with a pose block free. A lens group moves its free prefix
/// as `f exp(d)`, `k1 + d`, `k2 + d` and keeps the rest of its parameters.
#[cfg(feature = "faer")]
pub(super) fn retract(
    layout: VariableLayout<'_>,
    gauge: GaugeState,
    step: &[f64],
    poses: &[RelativePose],
    candidates: &mut [RelativePose],
    lenses: Option<(&[RadialCamera], &mut [RadialCamera])>,
) {
    for (camera, (pose, candidate)) in poses.iter().zip(candidates.iter_mut()).enumerate() {
        let dimension = layout.pose_dimensions[camera];
        if dimension == 0 {
            *candidate = *pose;
            continue;
        }
        let mask = layout.pose_mask(camera);
        debug_assert_eq!(
            dimension,
            3 * usize::from(mask.rotation())
                + match (mask.translation(), gauge.fixed_camera == Some(camera)) {
                    (false, _) => 0,
                    (true, true) => 2,
                    (true, false) => 3,
                },
            "camera {camera}'s pose block does not match its mask"
        );
        let offset = layout.offsets[camera];
        let (rotation, rotation_update, translation_start) = if mask.rotation() {
            let update = manifold::exp_so3(&[step[offset], step[offset + 1], step[offset + 2]]);
            (manifold::mat_mul(&update, &pose.rotation), Some(update), 3)
        } else {
            (pose.rotation, None, 0)
        };
        let translation = if !mask.translation() {
            // t' = Exp(omega)t keeps C=-R^T t fixed under the same left update.
            match rotation_update {
                Some(update) => std::array::from_fn(|row| {
                    (0..3)
                        .map(|column| update[row][column] * pose.translation[column])
                        .sum()
                }),
                None => pose.translation,
            }
        } else if gauge.fixed_camera == Some(camera) {
            let direction = manifold::retract_s2(
                &gauge.direction,
                &gauge.basis,
                &[
                    step[offset + translation_start],
                    step[offset + translation_start + 1],
                ],
            );
            direction.map(|value| gauge.baseline * value)
        } else {
            std::array::from_fn(|coordinate| {
                pose.translation[coordinate]
                    + gauge.scene_scale * step[offset + translation_start + coordinate]
            })
        };
        *candidate = RelativePose::new(rotation, translation);
    }
    let Some((cameras, candidates)) = lenses else {
        return;
    };
    for (group, (camera, candidate)) in cameras.iter().zip(candidates.iter_mut()).enumerate() {
        let Some((offset, dimension)) = layout.intrinsic(group) else {
            *candidate = *camera;
            continue;
        };
        let mut delta = [0.0; 3];
        delta[..dimension].copy_from_slice(&step[offset..offset + dimension]);
        *candidate = <RadialCamera as CameraKernel<3>>::plus(*camera, &delta);
    }
}

/// The largest norm [`limit_camera_step`] lets a camera block of the step take.
#[cfg(feature = "faer")]
const CAMERA_BLOCK_STEP_LIMIT: f64 = 0.5;

/// Shrink the whole of `step` so that no block of the first `camera_count` cameras exceeds norm
/// [`CAMERA_BLOCK_STEP_LIMIT`]. A camera's blocks are its first three coordinates and the rest:
/// its rotation and translation, or the whole translation of a camera with a fixed rotation.
///
/// Calibrated solves bound their camera step this way before they retract it; self-calibration
/// does not. The gain ratio rejects a step its model does not predict, yet from a far start a
/// translation-only solve can accept long steps that leave it stalled far from the minimum or
/// settled in a wrong one; the bound keeps it on the way to the minimum. It reads scaled
/// coordinates, so it depends on the conditioning length.
#[cfg(feature = "faer")]
pub(super) fn limit_camera_step(
    step: &mut [f64],
    offsets: &[usize],
    dimensions: &[usize],
    camera_count: usize,
) {
    let mut largest_block = 0.0f64;
    for camera in 0..camera_count {
        let offset = offsets[camera];
        if dimensions[camera] == 0 {
            continue;
        }
        let first_dimension = dimensions[camera].min(3);
        largest_block = largest_block.max(norm(&step[offset..offset + first_dimension]));
        largest_block = largest_block.max(norm(
            &step[offset + first_dimension..offset + dimensions[camera]],
        ));
    }
    if largest_block > CAMERA_BLOCK_STEP_LIMIT {
        let scale = CAMERA_BLOCK_STEP_LIMIT / largest_block;
        for value in step {
            *value *= scale;
        }
    }
}

pub(super) fn norm(vector: &[f64]) -> f64 {
    squared_norm(vector).sqrt()
}

pub(super) fn squared_norm(vector: &[f64]) -> f64 {
    vector.iter().map(|value| value * value).sum()
}

#[cfg(feature = "faer")]
pub(super) fn reduced_model_reduction(
    point_model_reduction: f64,
    gradient: &[f64],
    step: &[f64],
    hessian_quadratic: f64,
) -> f64 {
    point_model_reduction
        - gradient
            .iter()
            .zip(step)
            .map(|(gradient, step)| gradient * step)
            .sum::<f64>()
        - 0.5 * hessian_quadratic
}

#[cfg(feature = "faer")]
pub(super) fn undamped_model_reduction(
    damped_reduction: f64,
    diagonal: &[f64],
    step: &[f64],
    damping: f64,
    point_damping_norm: f64,
) -> f64 {
    let camera_damping_norm = diagonal
        .iter()
        .zip(step)
        .map(|(curvature, step)| curvature * step * step)
        .sum::<f64>();
    damped_reduction + 0.5 * damping * (camera_damping_norm + point_damping_norm)
}

pub(super) fn scene_scale(poses: &[RelativePose], points: &[[f64; 3]], gauge: ScaleGauge) -> f64 {
    if let ScaleGauge::FixedBaseline { camera } = gauge {
        return norm(&poses[camera].translation);
    }
    let point_rms =
        (points.iter().map(|point| squared_norm(point)).sum::<f64>() / points.len() as f64).sqrt();
    point_rms.max(f64::MIN_POSITIVE)
}

/// Conditioning length from observations only; inactive inventory is not geometry.
#[cfg(feature = "faer")]
pub(super) fn observed_scene_scale(
    poses: &[RelativePose],
    points: &[[f64; 3]],
    model: crate::kernel::multi_view::model::ObservationModel<'_>,
    gauge: ScaleGauge,
) -> f64 {
    if let ScaleGauge::FixedBaseline { camera } = gauge {
        return norm(&poses[camera].translation);
    }
    let mut scale = 0.0_f64;
    let mut squared = 1.0_f64;
    let mut count = 0usize;
    for (point, track) in points.iter().zip(model.offsets().windows(2)) {
        if track[0] == track[1] {
            continue;
        }
        count += 1;
        for &coordinate in point {
            let magnitude = coordinate.abs();
            if magnitude == 0.0 {
                continue;
            }
            if scale < magnitude {
                let ratio = scale / magnitude;
                squared = 1.0 + squared * ratio * ratio;
                scale = magnitude;
            } else {
                let ratio = magnitude / scale;
                squared += ratio * ratio;
            }
        }
    }
    if scale == 0.0 || count == 0 {
        return f64::MIN_POSITIVE;
    }
    let rms = scale * (squared / count as f64).sqrt();
    // This is a coordinate-conditioning length, not a physical constraint.
    // If the Euclidean RMS exceeds f64 range, the largest finite coordinate
    // still gives a usable scaling without changing the requested objective.
    if rms.is_finite() {
        rms.max(f64::MIN_POSITIVE)
    } else {
        scale
    }
}

#[cfg(all(test, feature = "faer"))]
mod tests {
    use super::*;

    #[test]
    fn the_camera_step_limit_shrinks_the_whole_step_to_its_longest_block() {
        let mut camera_zero_step = [2.0, 0.0, 0.0];
        limit_camera_step(&mut camera_zero_step, &[0], &[3], 1);
        assert_eq!(camera_zero_step, [0.5, 0.0, 0.0]);
        // A full pose then a baseline camera's two sphere coordinates: the sphere block is the
        // longest, and the pose block shrinks with it.
        let mut sphere_step = [0.0, 0.0, 0.0, 0.4, 0.0, 0.0, 2.0, 0.0];
        limit_camera_step(&mut sphere_step, &[0, 6], &[6, 2], 2);
        assert_eq!(sphere_step, [0.0, 0.0, 0.0, 0.1, 0.0, 0.0, 0.5, 0.0]);
        let mut short_step = [0.3, 0.0, 0.0, 0.0, 0.4, 0.0];
        limit_camera_step(&mut short_step, &[0], &[6], 1);
        assert_eq!(short_step, [0.3, 0.0, 0.0, 0.0, 0.4, 0.0]);
    }

    #[test]
    fn mixed_retraction_moves_camera_zero_and_preserves_held_pose_coordinates() {
        let rotation = manifold::exp_so3(&[0.12, -0.08, 0.03]);
        let poses = [RelativePose::new(rotation, [0.6, -0.2, 0.4]); 4];
        let mut candidates = poses;
        let masks = [
            crate::PoseVariables::FREE,
            crate::PoseVariables::FREE.with_rotation(false),
            crate::PoseVariables::FREE.with_translation(false),
            crate::PoseVariables::FIXED,
        ];
        let offsets = [0, 6, 9, 12];
        let dimensions = [6, 3, 3, 0];
        let step = [
            0.02, -0.03, 0.01, 0.04, 0.01, -0.02, 0.04, -0.03, 0.02, 0.03, 0.01, -0.02,
        ];
        retract(
            VariableLayout::calibrated(&offsets, &dimensions).with_pose_masks(&masks),
            GaugeState::new(ScaleGauge::Free, &poses, 1.0),
            &step,
            &poses,
            &mut candidates,
            None,
        );
        assert_ne!(candidates[0].rotation, poses[0].rotation);
        assert_ne!(candidates[0].translation, poses[0].translation);
        assert_eq!(candidates[1].rotation, poses[1].rotation);
        assert_ne!(candidates[1].translation, poses[1].translation);
        let center = |pose: RelativePose| -> [f64; 3] {
            std::array::from_fn(|axis| {
                -(0..3)
                    .map(|row| pose.rotation[row][axis] * pose.translation[row])
                    .sum::<f64>()
            })
        };
        for (before, after) in center(poses[2]).into_iter().zip(center(candidates[2])) {
            assert!((before - after).abs() < 8.0e-16);
        }
        assert_ne!(candidates[2].rotation, poses[2].rotation);
        assert_eq!(candidates[3], poses[3]);

        let observations = [crate::kernel::multi_view::AngularObservation::new(
            0,
            [0.0, 0.0, 1.0],
        )];
        let measurements = crate::kernel::multi_view::MultiViewMeasurements::Angular {
            observations: &observations,
            point_offsets: &[0, 1, 1],
        };
        let model = crate::kernel::multi_view::model::ObservationModel::from(measurements);
        let inventory = [[3.0, 4.0, 0.0], [1.0e200, -1.0e200, 1.0e200]];
        assert_eq!(
            observed_scene_scale(&poses, &inventory, model, ScaleGauge::Free),
            5.0
        );
    }

    #[test]
    fn lens_retraction_moves_only_the_free_prefix_of_free_groups() {
        let cameras = [
            RadialCamera::new(730.0, 0.08, -0.025),
            RadialCamera::new(410.0, -0.03, 0.004),
            RadialCamera::new(520.0, 0.01, 0.002),
        ];
        let mut candidates = [RadialCamera::new(1.0, 1.0, 1.0); 3];
        let step = [9.0, 0.013, -0.004, 0.0007, -0.02];
        retract(
            VariableLayout {
                offsets: &[],
                pose_dimensions: &[],
                intrinsic_offsets: &[0, 1, 4],
                intrinsic_dimensions: &[0, 3, 1],
                pose_masks: &[],
                #[cfg(feature = "faer")]
                pose_variables: super::super::CameraPoseVariables::RotationAndTranslation,
            },
            GaugeState::new(ScaleGauge::Free, &[], 1.0),
            &step,
            &[],
            &mut [],
            Some((&cameras, &mut candidates)),
        );
        let expected = RadialCamera::new(
            cameras[1].focal * step[1].exp(),
            cameras[1].k1 + step[2],
            cameras[1].k2 + step[3],
        );
        assert_eq!(candidates[0], cameras[0]);
        assert_eq!(candidates[1].focal.to_bits(), expected.focal.to_bits());
        assert_eq!(candidates[1].k1.to_bits(), expected.k1.to_bits());
        assert_eq!(candidates[1].k2.to_bits(), expected.k2.to_bits());
        assert_eq!(
            candidates[2].focal.to_bits(),
            (cameras[2].focal * step[4].exp()).to_bits()
        );
        assert_eq!(candidates[2].k1.to_bits(), cameras[2].k1.to_bits());
        assert_eq!(candidates[2].k2.to_bits(), cameras[2].k2.to_bits());
    }
}
