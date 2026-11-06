// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The model reduction of a camera step with every free point at its conditional step, which the
//! gain ratio compares with the actual reduction; the step test reads it less the held energy.
//!
//! ```text
//! camera step s, point constant c_p, reduced gradient g, damped reduced system S
//!   |
//!   |  S s from one product:
//!   |    direct step      the materialized system times s
//!   |    iterative step   the product S x that PCG leaves for its solution x, times the
//!   |                     factor the step bound shrank x by
//!   v
//! c_p - g^T s - 1/2 s^T S s                                  damped reduction
//! + 1/2 lambda (s^T D_c s + sum over moved points of dp^T D_p dp)
//!                                                            = model reduction (gain ratio)
//! - sum over held points of 1/2 dp^T V̂ dp                    = predicted reduction (step test)
//! ```
//!
//! The formula holds for any camera step, exact or truncated, because it reads the true product
//! `S s`. The reduced model credits every point with its conditional step `dp`, and the model
//! reduction counts the damping norm of the points that moved only: it is the undamped reduction
//! of the whole step less `1/2 lambda dp^T D_p dp` for each point the candidate held, the
//! prediction of a step before any point was held. A held point loses `1/2 dp^T (V + 2 lambda D_p)
//! dp` of the undamped reduction, so the model reduction less the held energy `1/2 dp^T V̂ dp` is
//! the undamped model reduction of the step actually applied.

use super::camera_step::CameraStep;
use super::direct::hessian_quadratic_form;
use super::workspace::{SparseBackend, SparseWorkspaceCore};
use crate::kernel::multi_view::optimizer::{reduced_model_reduction, undamped_model_reduction};

/// The model reduction of the camera step in `core.step` and of the conditional point steps of the
/// candidate, with the damping norm `point_damping_norm` of the points that moved (module docs);
/// NaN, which rejects the step, for an iterative step without a retained backend.
///
/// `step_factor` is the factor the step bound multiplied the solved step by; an iterative step
/// reads the product that its PCG solve left in the retained `backend`.
pub(super) fn model_reduction(
    core: &SparseWorkspaceCore,
    backend: &SparseBackend,
    camera_step: CameraStep,
    step_factor: f64,
    point_model_reduction: f64,
    damping: f64,
    point_damping_norm: f64,
) -> f64 {
    let quadratic = match (camera_step, backend) {
        (CameraStep::Iterative(_), SparseBackend::Retained(retained)) => {
            step_factor
                * core
                    .step
                    .iter()
                    .zip(retained.solve_product())
                    .map(|(step, product)| step * product)
                    .sum::<f64>()
        }
        (CameraStep::Iterative(_), SparseBackend::Direct(_)) => f64::NAN,
        (CameraStep::Direct | CameraStep::DirectFallback(_), _) => {
            hessian_quadratic_form(core, &core.step)
        }
    };
    let damped =
        reduced_model_reduction(point_model_reduction, &core.gradient, &core.step, quadratic);
    undamped_model_reduction(
        damped,
        &core.diagonal,
        &core.step,
        damping,
        point_damping_norm,
    )
}
