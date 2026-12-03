// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The seven similarity motions of a reconstruction, written in the solver chart.
//!
//! ```text
//! world motion   X ← e^σ Q X + τ,  Q = exp(φ):  3 rotations φ, 3 translations τ, 1 scale σ
//!                  |
//!                  v  every image stays the same:  R ← R Qᵀ,  t ← e^σ t − R Qᵀ τ
//! chart rows     rotation     δω = −R φ                 (chart R ← exp(δω) R)
//!  (first order) translation  δt = σ t − R τ           (chart t ← t + δt)
//!                baseline     δu = Bᵀ (σ t − R τ) / b   (chart t ← b · S²-step of t/b along B δu)
//!                point        δX = σ X + φ × X + τ
//!                lens         0
//!                sensor       δω_s = 0,  δt_s = σ t_s       (a free mounting's lever arm scales)
//! ```
//!
//! When every camera and point is free, the residuals do not change to first order along these
//! seven directions: they are the gauge of bundle adjustment. A solve fixes an anchor camera and
//! a baseline length, so their rows are absent: the restricted generators are then not null
//! directions but the slowest physical motions, the rest of the scene turning, sliding and
//! scaling against the anchor as one body. Krylov solvers converge slowest along them, which is
//! why the camera preconditioner corrects them as a coarse space.

use super::{GaugeState, VariableLayout};
use crate::kernel::RelativePose;

/// Three rotations about the world axes, three translations along them, and one scale.
pub(in crate::kernel::multi_view) const SIMILARITY_GENERATORS: usize = 7;

/// Write the camera rows of the seven generators at `poses` and `sensors` into `generators`,
/// column-major, one column of the reduced dimension per generator, in the chart of `layout` and
/// `gauge`. Fixed coordinates have no row, intrinsic rows are zero, and a free sensor has its
/// lever arm in the scale's column.
///
/// A camera whose translation is held keeps only its rotation rows, and one whose rotation is
/// held only its translation rows: the motion they cannot follow is left out.
pub(in crate::kernel::multi_view) fn camera_generators(
    layout: VariableLayout<'_>,
    gauge: GaugeState,
    poses: &[RelativePose],
    sensors: &[RelativePose],
    generators: &mut [f64],
) {
    generators.fill(0.0);
    let dimension = generators.len() / SIMILARITY_GENERATORS;
    for (camera, pose) in poses.iter().enumerate() {
        if layout.pose_dimensions[camera] == 0 {
            continue;
        }
        let mask = layout.pose_mask(camera);
        let offset = layout.offsets[camera];
        let rotation = &pose.rotation;
        let mut translation_offset = offset;
        if mask.rotation() {
            for axis in 0..3 {
                for row in 0..3 {
                    generators[axis * dimension + offset + row] = -rotation[row][axis];
                }
            }
            translation_offset += 3;
        }
        if !mask.translation() {
            continue;
        }
        // The change of `t` along translation `axis` (−R eₐ) and along the scale (t).
        let displacement = |generator: usize| -> [f64; 3] {
            if generator < 6 {
                std::array::from_fn(|row| -rotation[row][generator - 3])
            } else {
                pose.translation
            }
        };
        for generator in 3..SIMILARITY_GENERATORS {
            let change = displacement(generator);
            let column = &mut generators[generator * dimension..(generator + 1) * dimension];
            if gauge.fixed_camera == Some(camera) {
                for (tangent, basis) in gauge.basis.iter().enumerate() {
                    column[translation_offset + tangent] =
                        (basis[0] * change[0] + basis[1] * change[1] + basis[2] * change[2])
                            / gauge.baseline;
                }
            } else {
                column[translation_offset..translation_offset + 3].copy_from_slice(&change);
            }
        }
    }
    let scale = &mut generators[(SIMILARITY_GENERATORS - 1) * dimension..];
    for (index, sensor) in sensors.iter().enumerate() {
        if let Some((offset, _)) = layout.sensor(index) {
            scale[offset + 3..offset + 6].copy_from_slice(&sensor.translation);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::PoseVariables;
    use crate::kernel::multi_view::ScaleGauge;
    use crate::numerics::manifold;

    /// Generator `generator`'s step of a point, in the chart `X ← X + δX`.
    fn point_generator(point: [f64; 3], generator: usize) -> [f64; 3] {
        let mut change = [0.0; 3];
        match generator {
            0..=2 => {
                // eₐ × X
                let (next, last) = ((generator + 1) % 3, (generator + 2) % 3);
                change[next] = -point[last];
                change[last] = point[next];
            }
            3..=5 => change[generator - 3] = 1.0,
            _ => change = point,
        }
        change
    }

    fn rotate(rotation: &[[f64; 3]; 3], vector: &[f64; 3]) -> [f64; 3] {
        std::array::from_fn(|row| {
            (0..3)
                .map(|column| rotation[row][column] * vector[column])
                .sum()
        })
    }

    /// The projections `(x/z, y/z)` of every point in every camera.
    fn projections(poses: &[RelativePose], points: &[[f64; 3]]) -> Vec<f64> {
        let mut values = Vec::new();
        for pose in poses {
            for point in points {
                let camera = rotate(&pose.rotation, point);
                let camera: [f64; 3] =
                    std::array::from_fn(|axis| camera[axis] + pose.translation[axis]);
                values.extend([camera[0] / camera[2], camera[1] / camera[2]]);
            }
        }
        values
    }

    fn scene() -> (Vec<RelativePose>, Vec<[f64; 3]>) {
        let poses = (0..4)
            .map(|camera| {
                let phase = 0.3 * camera as f64;
                RelativePose::new(
                    manifold::exp_so3(&[0.05 * phase, -0.2 * phase, 0.03]),
                    [0.4 * phase.cos(), -0.3 * phase.sin(), 0.1 + 0.05 * phase],
                )
            })
            .collect();
        let points = (0..6)
            .map(|point| {
                let phase = 0.7 * point as f64;
                [0.5 * phase.sin(), 0.3 * phase.cos(), 4.0 + 0.2 * phase]
            })
            .collect();
        (poses, points)
    }

    /// Every camera free, six coordinates each.
    fn free_layout(camera_count: usize) -> (Vec<usize>, Vec<usize>) {
        (
            (0..camera_count).map(|camera| 6 * camera).collect(),
            vec![6; camera_count],
        )
    }

    #[test]
    fn the_generators_leave_every_image_unchanged_when_all_is_free() {
        let (poses, points) = scene();
        let (offsets, dimensions) = free_layout(poses.len());
        let layout = VariableLayout::calibrated(&offsets, &dimensions);
        let gauge = GaugeState::new(ScaleGauge::Free, &poses);
        let dimension = 6 * poses.len();
        let mut generators = vec![0.0; SIMILARITY_GENERATORS * dimension];
        camera_generators(layout, gauge, &poses, &[], &mut generators);
        let before = projections(&poses, &points);
        let step = 1e-6;
        for generator in 0..SIMILARITY_GENERATORS {
            let column = &generators[generator * dimension..(generator + 1) * dimension];
            let moved_poses: Vec<_> = poses
                .iter()
                .enumerate()
                .map(|(camera, pose)| {
                    let rows = &column[6 * camera..6 * camera + 6];
                    let update =
                        manifold::exp_so3(&[step * rows[0], step * rows[1], step * rows[2]]);
                    RelativePose::new(
                        manifold::mat_mul(&update, &pose.rotation),
                        std::array::from_fn(|axis| pose.translation[axis] + step * rows[3 + axis]),
                    )
                })
                .collect();
            let moved_points: Vec<_> = points
                .iter()
                .map(|point| {
                    let change = point_generator(*point, generator);
                    std::array::from_fn(|axis| point[axis] + step * change[axis])
                })
                .collect();
            let after = projections(&moved_poses, &moved_points);
            // Along a null direction the images move by O(step²), else by O(step).
            let largest = before
                .iter()
                .zip(&after)
                .map(|(before, after)| (after - before).abs())
                .fold(0.0, f64::max);
            assert!(
                largest <= 1e-3 * step,
                "generator {generator} moves an image by {largest:e}"
            );
            assert!(column.iter().any(|&value| value != 0.0));
        }
    }

    #[test]
    fn the_baseline_camera_takes_the_tangent_part_and_fixed_coordinates_have_no_row() {
        let (poses, _) = scene();
        // Camera 0 fixed, camera 1 on the baseline sphere, camera 2 rotation only, camera 3 free.
        let offsets = [0, 0, 5, 8];
        let dimensions = [0, 5, 3, 6];
        let masks = [
            PoseVariables::FIXED,
            PoseVariables::FREE,
            PoseVariables::FIXED.with_rotation(true),
            PoseVariables::FREE,
        ];
        let layout = VariableLayout {
            pose_masks: &masks,
            ..VariableLayout::calibrated(&offsets, &dimensions)
        };
        let gauge = GaugeState::new(ScaleGauge::FixedBaseline { camera: 1 }, &poses);
        let dimension = 14;
        let mut generators = vec![f64::NAN; SIMILARITY_GENERATORS * dimension];
        camera_generators(layout, gauge, &poses, &[], &mut generators);
        let (free_offsets, free_dimensions) = free_layout(poses.len());
        let free_gauge = GaugeState::new(ScaleGauge::Free, &poses);
        let mut free = vec![0.0; SIMILARITY_GENERATORS * 24];
        camera_generators(
            VariableLayout::calibrated(&free_offsets, &free_dimensions),
            free_gauge,
            &poses,
            &[],
            &mut free,
        );
        for generator in 0..SIMILARITY_GENERATORS {
            let column = &generators[generator * dimension..(generator + 1) * dimension];
            let free_column = &free[generator * 24..(generator + 1) * 24];
            // Camera 1: the rotation rows, then the tangent part of the free translation change.
            assert_eq!(column[..3], free_column[6..9]);
            for (tangent, basis) in gauge.basis.iter().enumerate() {
                let change: f64 = (0..3).map(|axis| basis[axis] * free_column[9 + axis]).sum();
                let expected = change / gauge.baseline;
                assert!((column[3 + tangent] - expected).abs() <= 1e-15 * expected.abs().max(1.0));
            }
            // Camera 2 keeps its rotation rows only; camera 3 is free.
            assert_eq!(column[5..8], free_column[12..15]);
            assert_eq!(column[8..14], free_column[18..24]);
        }
        // The scale leaves the baseline's direction alone.
        assert!(generators[6 * dimension + 3].abs() <= 1e-15);
        assert!(generators[6 * dimension + 4].abs() <= 1e-15);
    }
}
