// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The retraction, camera-step bound and model-reduction arithmetic of the sparse driver.

#[cfg(feature = "faer")]
use crate::numerics::manifold;

#[cfg(feature = "faer")]
use super::super::RelativePose;
#[cfg(feature = "faer")]
use super::schur::{GaugeState, VariableLayout};
#[cfg(feature = "faer")]
use super::self_calibration::RadialCamera;

/// Retract `step` onto every camera's pose chart and, with `lenses`, onto every free lens group.
///
/// A camera with no pose block keeps its pose. Otherwise its mask in `layout` picks the chart: a
/// free rotation moves as `Exp(omega) R`; a free translation moves by its coordinates, or on the
/// sphere of radius `baseline` for the fixed-baseline camera; a rotation-only camera keeps its
/// center `C = -Rᵀ t`. Sparse layouts list every camera's mask;
/// an empty list leaves every camera with a pose block free. A lens group moves its free prefix
/// as `f exp(d)`, `k1 + d`, `k2 + d` and keeps the rest of its parameters. A free sensor of
/// `sensors` moves like a free camera, `Exp(omega) R` and `t + d`; a fixed one keeps its
/// transform.
#[cfg(feature = "faer")]
pub(super) fn retract(
    layout: VariableLayout<'_>,
    gauge: GaugeState,
    step: &[f64],
    poses: &[RelativePose],
    candidates: &mut [RelativePose],
    lenses: Option<(&[RadialCamera], &mut [RadialCamera])>,
    sensors: (&[RelativePose], &mut [RelativePose]),
) {
    let (sensors, candidate_sensors) = sensors;
    for (index, (sensor, candidate)) in sensors.iter().zip(candidate_sensors.iter_mut()).enumerate()
    {
        *candidate = match layout.sensor(index) {
            Some((offset, _)) => {
                let update = manifold::exp_so3(&[step[offset], step[offset + 1], step[offset + 2]]);
                RelativePose::new(
                    manifold::mat_mul(&update, &sensor.rotation),
                    std::array::from_fn(|axis| sensor.translation[axis] + step[offset + 3 + axis]),
                )
            }
            None => *sensor,
        };
    }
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
                pose.translation[coordinate] + step[offset + translation_start + coordinate]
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
        *candidate = camera.plus(&delta);
    }
}

/// The largest angle, in radians, by which one step may turn a camera.
#[cfg(feature = "faer")]
const CAMERA_STEP_ANGLE_LIMIT: f64 = 0.5;

/// Shrink the whole of `step` so that no camera of `layout` turns by more than
/// [`CAMERA_STEP_ANGLE_LIMIT`], and return the factor applied: 1 for a step within the bound.
///
/// A camera turns by its rotation, by its angle on the baseline sphere, and by about
/// `‖δt‖ / dᵢ` for a translation `δt`: the angle that moves its rays to points at its depth `dᵢ`
/// (`camera_depths`, the geometric mean of its distances to the points it observes; zero leaves
/// its translation unbounded). Each is an angle, so the bound does not depend on world units. A
/// free sensor turns its camera the same way, by its rotation and by its translation over its
/// depth, which `camera_depths` lists after the cameras'.
///
/// The gain ratio alone lets a translation-only solve from a far start accept long steps that
/// stall it far from the minimum or settle it in a wrong one; the bound prevents them. The
/// camera and intrinsic coordinates shrink together and the points then take their best step for
/// the shrunk camera step, so the model reduction of the applied step stays exact.
#[cfg(feature = "faer")]
pub(super) fn bound_camera_step(
    layout: VariableLayout<'_>,
    gauge: GaugeState,
    camera_depths: &[f64],
    step: &mut [f64],
) -> f64 {
    let mut largest = 0.0f64;
    for (camera, (&offset, &dimension)) in layout
        .offsets
        .iter()
        .zip(layout.pose_dimensions)
        .enumerate()
    {
        if dimension == 0 {
            continue;
        }
        let mask = layout.pose_mask(camera);
        let mut start = offset;
        if mask.rotation() {
            largest = largest.max(norm(&step[start..start + 3]));
            start += 3;
        }
        if !mask.translation() {
            continue;
        }
        let depth = camera_depths[camera];
        if gauge.fixed_camera == Some(camera) {
            largest = largest.max(norm(&step[start..start + 2]));
        } else if depth > 0.0 {
            largest = largest.max(norm(&step[start..start + 3]) / depth);
        }
    }
    let camera_count = layout.offsets.len();
    for sensor in 0..layout.sensor_offsets.len() {
        let Some((offset, _)) = layout.sensor(sensor) else {
            continue;
        };
        largest = largest.max(norm(&step[offset..offset + 3]));
        let depth = camera_depths
            .get(camera_count + sensor)
            .copied()
            .unwrap_or(0.0);
        if depth > 0.0 {
            largest = largest.max(norm(&step[offset + 3..offset + 6]) / depth);
        }
    }
    if largest <= CAMERA_STEP_ANGLE_LIMIT {
        return 1.0;
    }
    let factor = CAMERA_STEP_ANGLE_LIMIT / largest;
    for value in step {
        *value *= factor;
    }
    factor
}

#[cfg(feature = "faer")]
pub(super) fn norm(vector: &[f64]) -> f64 {
    squared_norm(vector).sqrt()
}

#[cfg(feature = "faer")]
pub(super) fn squared_norm(vector: &[f64]) -> f64 {
    vector.iter().map(|value| value * value).sum()
}

/// The model reduction of the reduced camera step `step`: the point elimination's constant
/// `point_model_reduction`, minus `gᵀ δc`, minus half the quadratic `δcᵀ S δc` passed as
/// `hessian_quadratic`.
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

/// The undamped model reduction of a step from its damped one: adds back `½ λ δᵀ D δ`, over the
/// camera coordinates with their damping `diagonal` and over the points through
/// `point_damping_norm`.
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

#[cfg(all(test, feature = "faer"))]
mod tests {
    use super::*;
    use crate::kernel::multi_view::ScaleGauge;

    #[test]
    fn the_camera_step_bound_shrinks_the_whole_step_to_the_camera_that_turns_most() {
        let poses = [RelativePose::new(manifold::exp_so3(&[0.0; 3]), [0.0, 0.0, 2.0]); 3];
        let free = GaugeState::new(ScaleGauge::Free, &poses);
        let full = VariableLayout::calibrated(&[0, 6], &[6, 6]);
        let depths = [10.0, 100.0];
        // A rotation of 2 rad in the second camera: the whole step shrinks to a quarter.
        let mut rotation_step = [0.1, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0];
        assert_eq!(
            bound_camera_step(full, free, &depths, &mut rotation_step),
            0.25
        );
        assert_eq!(
            rotation_step,
            [
                0.025, 0.0, 0.0, 0.25, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0
            ]
        );
        // A translation of 8 at a depth of 10 turns the rays by about 0.8 rad, and a rotation of
        // 0.4 rad stays within the bound: the translation sets the factor. The second camera's
        // translation of 40 at its depth of 100 turns it by 0.4 rad only.
        let mut translation_step = [0.4, 0.0, 0.0, 0.0, 8.0, 0.0, 0.0, 0.0, 0.0, 40.0, 0.0, 0.0];
        assert_eq!(
            bound_camera_step(full, free, &depths, &mut translation_step),
            0.625
        );
        assert_eq!(translation_step[4], 5.0);
        // A baseline camera turns by its two sphere coordinates, whatever its depth, and a
        // camera without depth has no translation bound.
        let baseline = GaugeState::new(ScaleGauge::FixedBaseline { camera: 1 }, &poses);
        let mut sphere_step = [0.0, 0.0, 0.0, 9.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0];
        let with_sphere = VariableLayout::calibrated(&[0, 6], &[6, 5]);
        assert_eq!(
            bound_camera_step(with_sphere, baseline, &[0.0, 1.0e-3], &mut sphere_step),
            0.25
        );
        assert_eq!(sphere_step[9], 0.5);
        // A step within the bound is left as it is.
        let mut short_step = [0.3, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0];
        let expected = short_step;
        assert_eq!(bound_camera_step(full, free, &depths, &mut short_step), 1.0);
        assert_eq!(short_step, expected);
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
            GaugeState::new(ScaleGauge::Free, &poses),
            &step,
            &poses,
            &mut candidates,
            None,
            (&[], &mut []),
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
                sensor_offsets: &[],
                sensor_dimensions: &[],
                pose_masks: &[],
                #[cfg(feature = "faer")]
                pose_variables: super::super::CameraPoseVariables::RotationAndTranslation,
            },
            GaugeState::new(ScaleGauge::Free, &[]),
            &step,
            &[],
            &mut [],
            Some((&cameras, &mut candidates)),
            (&[], &mut []),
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
