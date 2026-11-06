// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Allocation-free PCG recurrence shared by retained Schur backends.
//!
//! The calibrated route stops on the relative preconditioned residual `√(rᵀB⁻¹r / r₀ᵀB⁻¹r₀)`,
//! with `B` the block-diagonal preconditioner and `r₀ = b` (the solve starts at zero), which does
//! not depend on the units of the camera coordinates. When the preconditioner adds a coarse
//! correction to `B⁻¹`, it reports `rᵀB⁻¹r` beside its output, so the stop measure stays the
//! same. The self-calibrating route stops on `‖r‖/‖b‖` in a norm its caller gives, which weights
//! each camera's translation residual by the camera's depth so that it too does not depend on
//! world units. A recursive residual that passes, or that is exactly zero, is recomputed as
//! `b − S x` and must pass again.

use super::retained::{RejectedSchurSolve, SchurAttempt, SchurSolve};

pub(super) struct PcgBuffers<'a> {
    pub(super) solution: &'a mut [f64],
    pub(super) residual: &'a mut [f64],
    pub(super) preconditioned: &'a mut [f64],
    pub(super) direction: &'a mut [f64],
    pub(super) product: &'a mut [f64],
}

/// Residual measure that the stop test compares with the relative tolerance.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum PcgStop {
    /// `‖r‖/‖b‖`, in the norm the caller gives.
    EuclideanResidual,
    /// `√(rᵀB⁻¹r / bᵀB⁻¹b)`, with `B` the block-diagonal preconditioner, invariant to a
    /// block-diagonal change of camera units.
    PreconditionedResidual,
}

#[derive(Clone, Copy)]
pub(super) struct PcgOptions {
    pub(super) maximum_iterations: usize,
    pub(super) relative_tolerance: f64,
    /// Stop at the tolerance and reject a solve that ends its budget above it; without it, the
    /// solve runs its whole budget and accepts the last iterate whenever its residual is finite.
    pub(super) require_bounded_residual: bool,
    pub(super) stop: PcgStop,
}

/// Solve `S x = −gradient` by PCG. `apply_preconditioner` writes `M⁻¹ r` and returns the
/// block-diagonal energy `rᵀB⁻¹r` when `M⁻¹` adds more than `B⁻¹`, or `None` when the energy is
/// `rᵀM⁻¹r`. `residual_norm` measures the residual of the Euclidean stop and checks that every
/// residual is finite.
pub(super) fn solve(
    gradient: &[f64],
    buffers: PcgBuffers<'_>,
    options: PcgOptions,
    mut apply_operator: impl FnMut(&[f64], &mut [f64]),
    mut apply_preconditioner: impl FnMut(&[f64], &mut [f64]) -> Option<f64>,
    residual_norm: impl Fn(&[f64]) -> f64,
) -> SchurAttempt {
    let PcgBuffers {
        solution,
        residual,
        preconditioned,
        direction,
        product,
    } = buffers;
    solution.fill(0.0);
    for (value, gradient) in residual.iter_mut().zip(gradient) {
        *value = -*gradient;
    }
    let initial_euclidean_norm = residual_norm(residual);
    if !initial_euclidean_norm.is_finite() {
        return rejected(0, None);
    }
    if initial_euclidean_norm == 0.0 {
        product.fill(0.0);
        return accepted(0, 0.0);
    }

    let stop_energy = apply_preconditioner(residual, preconditioned);
    direction.copy_from_slice(preconditioned);
    let mut rho = dot(residual, preconditioned);
    if !(rho.is_finite() && rho > 0.0) {
        return rejected(0, None);
    }
    let initial_energy = stop_energy.unwrap_or(rho);
    let euclidean = options.stop == PcgStop::EuclideanResidual;

    for iteration in 1..=options.maximum_iterations {
        apply_operator(direction, product);
        let curvature = dot(direction, product);
        if !(curvature.is_finite() && curvature > 0.0) {
            return rejected(iteration - 1, None);
        }
        let alpha = rho / curvature;
        if !alpha.is_finite() {
            return rejected(iteration - 1, None);
        }
        for index in 0..solution.len() {
            solution[index] += alpha * direction[index];
            residual[index] -= alpha * product[index];
        }

        let recursive_ratio = residual_norm(residual) / initial_euclidean_norm;
        if !recursive_ratio.is_finite() {
            return rejected(iteration, None);
        }
        // An exactly zero residual has zero energy `rᵀM⁻¹r`, which the energy guard below
        // rejects, so accept it first when the true residual `b − S x` is exactly zero too.
        if residual.iter().all(|&value| value == 0.0) {
            recompute_residual(gradient, solution, residual, product, &mut apply_operator);
            if residual.iter().all(|&value| value == 0.0) {
                return accepted(iteration, 0.0);
            }
        }
        if euclidean
            && options.require_bounded_residual
            && recursive_ratio <= options.relative_tolerance
        {
            recompute_residual(gradient, solution, residual, product, &mut apply_operator);
            let true_ratio = residual_norm(residual) / initial_euclidean_norm;
            if true_ratio.is_finite() && true_ratio <= options.relative_tolerance {
                return accepted(iteration, true_ratio);
            }
            if !true_ratio.is_finite() {
                return rejected(iteration, None);
            }
            let _ = apply_preconditioner(residual, preconditioned);
            direction.copy_from_slice(preconditioned);
            rho = dot(residual, preconditioned);
            if !(rho.is_finite() && rho > 0.0) {
                return rejected(iteration, Some(true_ratio));
            }
            continue;
        }

        let stop_energy = apply_preconditioner(residual, preconditioned);
        let next_rho = dot(residual, preconditioned);
        if !(next_rho.is_finite() && next_rho > 0.0) {
            return rejected(iteration, None);
        }
        if !euclidean
            && options.require_bounded_residual
            && (stop_energy.unwrap_or(next_rho) / initial_energy).sqrt()
                <= options.relative_tolerance
        {
            recompute_residual(gradient, solution, residual, product, &mut apply_operator);
            let stop_energy = apply_preconditioner(residual, preconditioned);
            let true_rho = dot(residual, preconditioned);
            let true_ratio = (stop_energy.unwrap_or(true_rho) / initial_energy).sqrt();
            if !true_ratio.is_finite() {
                return rejected(iteration, None);
            }
            if true_ratio <= options.relative_tolerance {
                return accepted(iteration, true_ratio);
            }
            if true_rho <= 0.0 {
                return rejected(iteration, Some(true_ratio));
            }
            direction.copy_from_slice(preconditioned);
            rho = true_rho;
            continue;
        }
        let beta = next_rho / rho;
        if !beta.is_finite() {
            return rejected(iteration, None);
        }
        for (direction, preconditioned) in direction.iter_mut().zip(&*preconditioned) {
            *direction = *preconditioned + beta * *direction;
        }
        rho = next_rho;
    }

    recompute_residual(gradient, solution, residual, product, &mut apply_operator);
    let relative_residual = if euclidean {
        residual_norm(residual) / initial_euclidean_norm
    } else {
        let stop_energy = apply_preconditioner(residual, preconditioned);
        (stop_energy.unwrap_or_else(|| dot(residual, preconditioned)) / initial_energy).sqrt()
    };
    if relative_residual.is_finite() && !options.require_bounded_residual {
        accepted(options.maximum_iterations, relative_residual)
    } else {
        rejected(
            options.maximum_iterations,
            relative_residual.is_finite().then_some(relative_residual),
        )
    }
}

fn recompute_residual(
    gradient: &[f64],
    solution: &[f64],
    residual: &mut [f64],
    product: &mut [f64],
    apply_operator: &mut impl FnMut(&[f64], &mut [f64]),
) {
    apply_operator(solution, product);
    for ((residual, gradient), product) in residual.iter_mut().zip(gradient).zip(product) {
        *residual = -*gradient - *product;
    }
}

fn accepted(terms: usize, relative_residual: f64) -> SchurAttempt {
    SchurAttempt::Accepted(SchurSolve {
        terms,
        relative_residual,
    })
}

fn rejected(terms: usize, relative_residual: Option<f64>) -> SchurAttempt {
    SchurAttempt::Rejected(RejectedSchurSolve {
        terms,
        relative_residual,
    })
}

fn dot(left: &[f64], right: &[f64]) -> f64 {
    left.iter()
        .zip(right)
        .map(|(left, right)| left * right)
        .sum()
}

pub(super) fn norm(values: &[f64]) -> f64 {
    dot(values, values).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_right_hand_side_leaves_a_certified_zero_product() {
        let mut solution = [1.0; 2];
        let mut residual = [1.0; 2];
        let mut preconditioned = [1.0; 2];
        let mut direction = [1.0; 2];
        let mut product = [1.0; 2];
        let attempt = solve(
            &[0.0; 2],
            PcgBuffers {
                solution: &mut solution,
                residual: &mut residual,
                preconditioned: &mut preconditioned,
                direction: &mut direction,
                product: &mut product,
            },
            PcgOptions {
                maximum_iterations: 2,
                relative_tolerance: 1e-2,
                require_bounded_residual: true,
                stop: PcgStop::PreconditionedResidual,
            },
            |_, output| output.fill(f64::NAN),
            |_, output| {
                output.fill(f64::NAN);
                None
            },
            norm,
        );
        let SchurAttempt::Accepted(evidence) = attempt else {
            panic!("zero right-hand side was rejected");
        };
        assert_eq!(evidence.terms, 0);
        assert_eq!(evidence.relative_residual, 0.0);
        assert_eq!(solution, [0.0; 2]);
        assert_eq!(product, [0.0; 2]);
    }

    /// Solve `S x = −g` over two 2×2 camera blocks with the exact block-diagonal preconditioner,
    /// and return the iteration count and the relative residual.
    fn block_jacobi_solve(
        system: [[f64; 4]; 4],
        gradient: [f64; 4],
        stop: PcgStop,
    ) -> (usize, f64) {
        let block_inverse = |offset: usize| {
            let [a, b, c, d] = [
                system[offset][offset],
                system[offset][offset + 1],
                system[offset + 1][offset],
                system[offset + 1][offset + 1],
            ];
            let determinant = a * d - b * c;
            [
                d / determinant,
                -b / determinant,
                -c / determinant,
                a / determinant,
            ]
        };
        let inverses = [block_inverse(0), block_inverse(2)];
        let (mut solution, mut residual, mut preconditioned) = ([0.0; 4], [0.0; 4], [0.0; 4]);
        let (mut direction, mut product) = ([0.0; 4], [0.0; 4]);
        let attempt = solve(
            &gradient,
            PcgBuffers {
                solution: &mut solution,
                residual: &mut residual,
                preconditioned: &mut preconditioned,
                direction: &mut direction,
                product: &mut product,
            },
            PcgOptions {
                maximum_iterations: 4,
                relative_tolerance: 0.3,
                require_bounded_residual: true,
                stop,
            },
            |input, output| {
                for (row, output) in output.iter_mut().enumerate() {
                    *output = (0..4)
                        .map(|column| system[row][column] * input[column])
                        .sum();
                }
            },
            |input, output| {
                for (block, inverse) in inverses.iter().enumerate() {
                    let offset = 2 * block;
                    output[offset] = inverse[0] * input[offset] + inverse[1] * input[offset + 1];
                    output[offset + 1] =
                        inverse[2] * input[offset] + inverse[3] * input[offset + 1];
                }
                None
            },
            norm,
        );
        let SchurAttempt::Accepted(evidence) = attempt else {
            panic!("a well-posed 4x4 system was rejected");
        };
        (evidence.terms, evidence.relative_residual)
    }

    #[test]
    fn the_preconditioned_stop_does_not_depend_on_camera_units() {
        let system = [
            [4.0, 1.0, 1.0, 0.5],
            [1.0, 3.0, 0.2, 0.7],
            [1.0, 0.2, 5.0, 1.5],
            [0.5, 0.7, 1.5, 2.0],
        ];
        let gradient = [1.0, -2.0, 0.5, 1.0];
        // Change the units of the second camera: S -> T S T and g -> T g with T = diag(1, 1,
        // 1e-3, 1e-3). PCG with the block-diagonal preconditioner runs the same iteration in the
        // scaled units, so the preconditioned stop takes the same decisions.
        let scale = [1.0, 1.0, 1e-3, 1e-3];
        let scaled_system: [[f64; 4]; 4] = std::array::from_fn(|row| {
            std::array::from_fn(|column| scale[row] * system[row][column] * scale[column])
        });
        let scaled_gradient: [f64; 4] = std::array::from_fn(|row| scale[row] * gradient[row]);
        let (terms, residual) =
            block_jacobi_solve(system, gradient, PcgStop::PreconditionedResidual);
        let (scaled_terms, scaled_residual) = block_jacobi_solve(
            scaled_system,
            scaled_gradient,
            PcgStop::PreconditionedResidual,
        );
        assert_eq!(terms, scaled_terms);
        assert!(
            (residual - scaled_residual).abs() <= 1e-12,
            "{residual} vs {scaled_residual}"
        );
        assert!(residual <= 0.3);
        // The Euclidean residual weighs the camera in the larger units most, so it moves.
        let (_, euclidean) = block_jacobi_solve(system, gradient, PcgStop::EuclideanResidual);
        let (_, scaled_euclidean) =
            block_jacobi_solve(scaled_system, scaled_gradient, PcgStop::EuclideanResidual);
        assert!(
            (euclidean - scaled_euclidean).abs() > 1e-3,
            "{euclidean} vs {scaled_euclidean}"
        );
    }

    #[test]
    fn an_exactly_zero_residual_is_accepted() {
        // S = I and g = [1, 0]: the first step lands on x = [−1, 0] with a zero residual, whose
        // zero energy rᵀM⁻¹r must not read as a failed recurrence.
        let (mut solution, mut residual, mut preconditioned) = ([0.0; 2], [0.0; 2], [0.0; 2]);
        let (mut direction, mut product) = ([0.0; 2], [0.0; 2]);
        let attempt = solve(
            &[1.0, 0.0],
            PcgBuffers {
                solution: &mut solution,
                residual: &mut residual,
                preconditioned: &mut preconditioned,
                direction: &mut direction,
                product: &mut product,
            },
            PcgOptions {
                maximum_iterations: 2,
                relative_tolerance: 1e-6,
                require_bounded_residual: true,
                stop: PcgStop::PreconditionedResidual,
            },
            |input, output| output.copy_from_slice(input),
            |input, output| {
                output.copy_from_slice(input);
                None
            },
            norm,
        );
        let SchurAttempt::Accepted(evidence) = attempt else {
            panic!("an exact solution was rejected");
        };
        assert_eq!(evidence.terms, 1);
        assert_eq!(evidence.relative_residual, 0.0);
        assert_eq!(solution, [-1.0, 0.0]);
        assert_eq!(product, [-1.0, 0.0]);
    }
}
