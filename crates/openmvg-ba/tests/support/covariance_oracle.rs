// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Test-local covariance oracle: the full information of a small bundle adjustment, inverted.
//!
//! ```text
//! poses, points, lenses, pixel noise σ
//!   │  J: one row pair per observation, one column per free coordinate:
//!   │  every camera's chart in camera order, then three per point
//!   ▼
//! H = JᵀJ / σ²  ──Jacobi-scaled Cholesky──▶  Σ = H⁻¹
//!   ▼
//! camera NEES eᵀ (Σ_cc)⁻¹ e over every camera coordinate jointly,
//! point NEES  eᵀ (Σ_pp)⁻¹ e over each point's 3×3 block
//! ```
//!
//! The oracle shares no code with the kernel's covariance: it builds the Jacobian of its own
//! projection and inverts the whole information, points included, without eliminating them. It
//! shares only the chart, which the tests' error vectors use too. A camera's coordinates are its
//! rotation `ω` (`R ← exp(ω) R`), then its translation (`t ← t + δ`, or on the baseline sphere
//! `t ← ‖t‖ retract(t/‖t‖, B α)` with `B` the public `s2_tangent_basis`), then, for a free lens,
//! `(log focal, k1, k2)`. The gauge is the charts' fixed blocks: the anchor has no pose coordinate
//! and the baseline camera two translation coordinates. Under L2 the information does not depend on
//! the residuals, so the observations are only their cameras and tracks.

use nalgebra::{DMatrix, DVector};
use openmvg_ba::kernel::{RelativePose, multi_view::PixelObservation};
use openmvg_ba::numerics::manifold;

/// The pose coordinates of one camera.
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Chart {
    /// No pose coordinate: the camera fixes the frame.
    Anchor,
    /// Rotation and two coordinates on the sphere of its translation: the camera fixes the scale.
    Baseline,
    /// Rotation and translation.
    Free,
}

/// A lens `pixel = principal + focal ⊙ (1 + k1 r² + k2 r⁴) (x/z, y/z)`, with `r² = (x² + y²)/z²`;
/// the principal point does not enter the Jacobian.
#[derive(Clone, Copy)]
pub(crate) struct Lens {
    pub(crate) focal: [f64; 2],
    pub(crate) k1: f64,
    pub(crate) k2: f64,
    /// Whether `(log focal, k1, k2)` are coordinates; `log focal` scales both focal lengths.
    pub(crate) free: bool,
}

/// The inverse of the full information and the number of camera coordinates leading it.
pub(crate) struct Covariance {
    matrix: DMatrix<f64>,
    camera_dimension: usize,
}

impl Covariance {
    /// The NEES of the joint error of every camera coordinate, in the oracle's column order.
    pub(crate) fn camera_nees(&self, error: &[f64]) -> f64 {
        assert_eq!(error.len(), self.camera_dimension);
        self.nees(0, error)
    }

    /// The NEES of the error of point `point`.
    pub(crate) fn point_nees(&self, point: usize, error: &[f64; 3]) -> f64 {
        self.nees(self.camera_dimension + 3 * point, error)
    }

    /// `eᵀ Σ_bb⁻¹ e` for the diagonal block `b` of `e`'s length starting at `start`.
    fn nees(&self, start: usize, error: &[f64]) -> f64 {
        let size = error.len();
        let marginal = self.matrix.view((start, start), (size, size)).into_owned();
        let error = DVector::from_column_slice(error);
        let whitened = marginal
            .cholesky()
            .expect("a marginal of a positive definite covariance is positive definite")
            .solve(&error);
        error.dot(&whitened)
    }
}

/// The covariance of every free coordinate at `poses`, `points` and `lenses`, for isotropic pixel
/// noise `sigma`; `offsets` delimit each point's observations.
pub(crate) fn covariance(
    poses: &[RelativePose],
    charts: &[Chart],
    lenses: &[Lens],
    points: &[[f64; 3]],
    observations: &[PixelObservation],
    offsets: &[usize],
    sigma: f64,
) -> Covariance {
    let mut camera_columns = Vec::with_capacity(poses.len());
    let mut camera_dimension = 0;
    for (chart, lens) in charts.iter().zip(lenses) {
        camera_columns.push(camera_dimension);
        camera_dimension += match chart {
            Chart::Anchor => 0,
            Chart::Baseline => 5,
            Chart::Free => 6,
        } + if lens.free { 3 } else { 0 };
    }
    let dimension = camera_dimension + 3 * points.len();
    let mut jacobian = DMatrix::zeros(2 * observations.len(), dimension);
    for (point, world) in points.iter().enumerate() {
        for row in offsets[point]..offsets[point + 1] {
            let camera = observations[row].camera;
            let (pose, lens) = (&poses[camera], &lenses[camera]);
            let rotated = rotate(&pose.rotation, world);
            let local: [f64; 3] =
                std::array::from_fn(|axis| rotated[axis] + pose.translation[axis]);
            let (x, y) = (local[0] / local[2], local[1] / local[2]);
            let radius_squared = x * x + y * y;
            let distortion = 1.0 + lens.k1 * radius_squared + lens.k2 * radius_squared.powi(2);
            let slope = lens.k1 + 2.0 * lens.k2 * radius_squared;
            // d pixel / d (x, y), then d (x, y) / d camera point.
            let [fx, fy] = lens.focal;
            let image = [
                [
                    fx * (distortion + 2.0 * x * x * slope),
                    fx * 2.0 * x * y * slope,
                ],
                [
                    fy * 2.0 * x * y * slope,
                    fy * (distortion + 2.0 * y * y * slope),
                ],
            ];
            let inverse_depth = local[2].recip();
            let normalized = [
                [inverse_depth, 0.0, -x * inverse_depth],
                [0.0, inverse_depth, -y * inverse_depth],
            ];
            let pixel_motion = |motion: [f64; 3]| -> [f64; 2] {
                let plane: [f64; 2] = std::array::from_fn(|axis| {
                    (0..3).map(|k| normalized[axis][k] * motion[k]).sum()
                });
                std::array::from_fn(|axis| image[axis][0] * plane[0] + image[axis][1] * plane[1])
            };
            let mut set = |column: usize, value: [f64; 2]| {
                jacobian[(2 * row, column)] = value[0] / sigma;
                jacobian[(2 * row + 1, column)] = value[1] / sigma;
            };
            let mut column = camera_columns[camera];
            if charts[camera] != Chart::Anchor {
                for axis in 0..3 {
                    set(column + axis, pixel_motion(cross(&unit(axis), &rotated)));
                }
                column += 3;
            }
            match charts[camera] {
                Chart::Anchor => {}
                Chart::Baseline => {
                    let baseline = norm(&pose.translation);
                    let direction = pose.translation.map(|value| value / baseline);
                    let basis = manifold::s2_tangent_basis(&direction);
                    for (offset, tangent) in basis.iter().enumerate() {
                        set(column + offset, pixel_motion(tangent.map(|v| baseline * v)));
                    }
                    column += 2;
                }
                Chart::Free => {
                    for axis in 0..3 {
                        set(column + axis, pixel_motion(unit(axis)));
                    }
                    column += 3;
                }
            }
            if lens.free {
                set(column, [fx * distortion * x, fy * distortion * y]);
                set(
                    column + 1,
                    [fx * radius_squared * x, fy * radius_squared * y],
                );
                let quartic = radius_squared * radius_squared;
                set(column + 2, [fx * quartic * x, fy * quartic * y]);
            }
            let point_column = camera_dimension + 3 * point;
            for axis in 0..3 {
                let motion = std::array::from_fn(|k| pose.rotation[k][axis]);
                set(point_column + axis, pixel_motion(motion));
            }
        }
    }
    let information = jacobian.transpose() * &jacobian;
    // Jacobi scaling keeps the inverse accurate whatever the units of the coordinates.
    let scale = information.diagonal().map(|value| value.sqrt().recip());
    let scaled = DMatrix::from_fn(dimension, dimension, |row, column| {
        scale[row] * information[(row, column)] * scale[column]
    });
    let inverse = scaled
        .cholesky()
        .expect("the fixture's information is positive definite")
        .inverse();
    Covariance {
        matrix: DMatrix::from_fn(dimension, dimension, |row, column| {
            scale[row] * inverse[(row, column)] * scale[column]
        }),
        camera_dimension,
    }
}

fn rotate(rotation: &[[f64; 3]; 3], vector: &[f64; 3]) -> [f64; 3] {
    std::array::from_fn(|row| (0..3).map(|k| rotation[row][k] * vector[k]).sum())
}

fn cross(left: &[f64; 3], right: &[f64; 3]) -> [f64; 3] {
    [
        left[1] * right[2] - left[2] * right[1],
        left[2] * right[0] - left[0] * right[2],
        left[0] * right[1] - left[1] * right[0],
    ]
}

fn unit(axis: usize) -> [f64; 3] {
    std::array::from_fn(|k| if k == axis { 1.0 } else { 0.0 })
}

fn norm(vector: &[f64; 3]) -> f64 {
    vector.iter().map(|value| value * value).sum::<f64>().sqrt()
}
