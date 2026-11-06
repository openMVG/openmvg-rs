// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The model reduction of the applied step, which the gain ratio compares with the actual one.
//!
//! ```text
//! camera step s, point constant c_p, reduced gradient g, reduced system S
//!   |
//!   |  damped reduction, by DriverQuirks::prediction:
//!   |    direct step      QuadraticForm:  c_p - g^T s - 1/2 s^T S s
//!   |                     HalfGradient:   c_p - 1/2 g^T s           (exact when S s = -g)
//!   |    iterative step   QuadraticForm:  the retained operator applied to s again
//!   |                     HalfGradient:   the product S s that PCG leaves
//!   v
//! + 1/2 lambda (s^T D_c s + sum over moved points of dp^T D_p dp) = predicted reduction
//! ```

use super::camera_step::CameraStep;
use super::direct::hessian_quadratic_form;
use super::quirks::PredictionArm;
use super::workspace::SparseWorkspaceCore;
use crate::kernel::multi_view::optimizer::{reduced_model_reduction, undamped_model_reduction};

/// The undamped model reduction of the camera step in `core.step` and of the point steps whose
/// damping norm is `point_damping_norm`; NaN, which rejects the step, when it has none.
///
/// `iterative` gives the retained operator's damped reduction of an iterative step in the same
/// arm; the damping energy is added back to it as to a direct step's.
pub(super) fn predicted_reduction(
    core: &SparseWorkspaceCore,
    arm: PredictionArm,
    camera_step: CameraStep,
    point_model_reduction: f64,
    damping: f64,
    point_damping_norm: f64,
    iterative: impl FnOnce() -> Option<f64>,
) -> f64 {
    let damped = match (camera_step, arm) {
        (CameraStep::Iterative(_), _) => iterative(),
        (CameraStep::Direct | CameraStep::DirectFallback(_), PredictionArm::QuadraticForm) => {
            Some(reduced_model_reduction(
                point_model_reduction,
                &core.gradient,
                &core.step,
                hessian_quadratic_form(core, &core.step),
            ))
        }
        (CameraStep::Direct | CameraStep::DirectFallback(_), PredictionArm::HalfGradient) => Some(
            point_model_reduction
                - 0.5
                    * core
                        .gradient
                        .iter()
                        .zip(&core.step)
                        .map(|(gradient, step)| gradient * step)
                        .sum::<f64>(),
        ),
    };
    damped.map_or(f64::NAN, |damped| {
        undamped_model_reduction(
            damped,
            &core.diagonal,
            &core.step,
            damping,
            point_damping_norm,
        )
    })
}
