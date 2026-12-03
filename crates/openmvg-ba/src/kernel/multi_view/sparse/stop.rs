// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The stop tests of sparse multi-view bundle adjustment.
//!
//! ```text
//! tolerances (gradient, step, relative cost) from the solve's convergence criteria
//! cost floor F_floor = sum over observations of loss(2^13 u |z|_inf): the cost of residuals at
//!                      the rounding level of the measurements z
//! reduction floor R_floor = 2 sqrt(F F_floor) + F_floor: the largest change of the cost that
//!                      residuals moved by that rounding level make, the cost's sensitivity to
//!                      the rounding of the measurements
//!   |
//!   |  at every linearization of the final loss stage, before the step:
//!   |    gradient test: max_i |g_i| / sqrt(D_ii) <= gradient * sqrt(2 max(F, F_floor))
//!   |    cost test:     F <= F_floor
//!   |
//!   |  after every step D of the final loss stage that held points gave up at most
//!   |  max(relative cost * max(F, F_floor), R_floor) of the model's reduction, first test first:
//!   |    accepted step:
//!   |      step test:  D^T H D <= step^2 * 2 max(F, F_floor),  D^T H D = 2 (-g^T D) - 2 pred
//!   |      cost test:  F(x) - F(x + D) <= max(relative cost * F, R_floor),
//!   |                  or F(x + D) <= F_floor
//!   |    step the gain test rejects:
//!   |      cost test:  F(x) - F(x + D) >= -R_floor and (-g^T D)^2 / 2 D^T H D <= R_floor: the
//!   |                  cost rose by no more than rounding explains, and no multiple of D lowers
//!   |                  the model by more
//!   v
//! the reason that passed, or none
//! ```
//!
//! `D_ii` is the diagonal the damping scales, `F` the cost of the final loss stage at the
//! linearization, `H` the Gauss-Newton matrix and `pred = -g^T D - 1/2 D^T H D` the predicted
//! reduction of the step. The gradient test is normalized by the objective: each gradient entry,
//! divided by `sqrt(D_ii)`, against `sqrt(2F)`. Under L2, with `D_ii` the squared norm of its
//! Jacobian column (no floor raised it), `sqrt(2F)` is the norm of the residual vector and the
//! test bounds the largest cosine between a Jacobian column and the residual. Under a robust loss
//! `F` is the robust cost, not half the squared norm of the reweighted residual, so the test is
//! not a cosine there; it still compares the gradient with the objective. The step test is Bates
//! and Watts' relative offset, the step's Gauss-Newton energy against the cost; at `SolveConfig`'s
//! default tolerance 1e-8 it is a backstop near the rounding level. The cost test compares the
//! reduction with the cost, and passes once the cost reaches the floor, below which a reduction
//! is rounding. It runs at a linearization too: a solve that starts at the floor, where the
//! gradient test cannot pass, stops there instead of rejecting every step. None of the three
//! depends on the units of the coordinates, on the scale of the residuals or on the gauge, and the
//! floor keeps them meaningful on exact data, where `F` falls to the rounding level.
//!
//! On noisy data the cost stays far above the floor, and `R_floor` takes its place: the
//! sensitivity of the cost to the rounding of the measurements. Moving every residual by its
//! rounding charge `rho_i` changes the cost by at most
//! `sum |r_i| rho_i + F_floor <= 2 sqrt(F F_floor) + F_floor` (under a robust loss, `|r_i|`
//! becomes its influence, whose square is at most twice the loss). The charge, 2^13 unit roundoffs
//! of each measurement, is far above the few roundoffs of evaluating a residual, so an accepted
//! step can lower the cost by less than `R_floor`; that reduction is still within what the
//! rounding of the measurements explains, and no evidence of progress. Near the minimum the gain
//! test rejects the steps that evaluation rounding makes negative, so with a smaller cost
//! tolerance a solve could run on until a step is accepted by chance. The cost test therefore
//! passes at `R_floor`, and a rejected step ends the solve when the cost rose by at most `R_floor`
//! and the best multiple of the step lowers the model by at most `R_floor`: a rejection that only
//! rounding explains. At `SolveConfig`'s default cost tolerance 1e-6, `R_floor` exceeds
//! `relative cost * F` only for costs below about `4e12 F_floor`.
//!
//! The step `D` is the applied step: the camera step with every free point that moved at its
//! conditional step. Point elimination gives its first-order term without a pass over the points:
//! `-g^T D = 2 c_p - g_S^T dc`, plus `g_p^T dp` for each held point `p`, with `c_p` the point
//! constant and `g_S` the reduced gradient.
//!
//! A point the candidate keeps in place gives up `1/2 dp^T V̂ dp` of the model's reduction (the
//! held energy), while the camera step still assumes it moves. A step whose held points gave up
//! more than the cost test's bound, `max(relative cost * max(F, F_floor), R_floor)`, is no
//! evidence of convergence: its own reduction can be tiny while the model still promises the
//! held energy. Such a step stops nothing, and the gain ratio, which counts the held energy in
//! the model's reduction, raises the damping until the points can take their steps.
//!
//! This postpones a stop; it does not place the next stop at the minimum. A point that stays
//! held keeps raising the damping, which shrinks the steps and the held energy with them, and
//! once the held energy falls under the bound a heavily damped step can pass the cost test short
//! of the minimum. Each postponed stop costs at least one iteration, so a solve with a small
//! budget can end with `MaxIterations` where it would have stopped on the cost test.
//!
//! Two-view problems use these tests too. The commit audit (`Solution::audit_for_commit`)
//! checks the gradient against `gradient · (1 + F)`, which `√(2F)` never exceeds.

use super::super::model::ObservationModel;
use crate::numerics::refine::{ConvergenceCriteria, ConvergenceCriterion, Loss, NoiseModel};

/// The gradient, step and relative-cost tolerances of the stop tests.
#[derive(Clone, Copy, Debug)]
pub(super) struct StopTolerances {
    gradient: f64,
    step: f64,
    relative_cost: f64,
}

impl From<ConvergenceCriteria> for StopTolerances {
    fn from(criteria: ConvergenceCriteria) -> Self {
        Self {
            gradient: criteria.gradient,
            step: criteria.step,
            relative_cost: criteria.relative_cost,
        }
    }
}

/// The model and the actual reduction of a step the gain test judged.
#[derive(Clone, Copy, Debug)]
pub(super) struct TrialStep {
    /// The cost `F` at the linearization the step was solved at.
    pub(super) cost: f64,
    /// The actual reduction `F(x) - F(x + D)`.
    pub(super) reduction: f64,
    /// The predicted reduction `-g^T D - 1/2 D^T H D`.
    pub(super) predicted_reduction: f64,
    /// Its first-order term `-g^T D`.
    pub(super) gradient_reduction: f64,
    /// The model reduction the points the step held gave up, `sum 1/2 dp^T V̂ dp`.
    pub(super) held_energy: f64,
}

impl TrialStep {
    /// `D^T H D`, the Gauss-Newton energy of the step.
    fn curvature(self) -> f64 {
        2.0 * (self.gradient_reduction - self.predicted_reduction)
    }

    /// The model reduction of the best multiple of the step, `(-g^T D)^2 / 2 D^T H D`; none
    /// without positive curvature along it.
    fn best_reduction(self) -> Option<f64> {
        let curvature = self.curvature();
        (curvature > 0.0 && curvature.is_finite())
            .then(|| self.gradient_reduction * self.gradient_reduction / (2.0 * curvature))
    }

    /// Whether the points the step held gave up more of the model's reduction than the cost test
    /// allows, `max(relative cost * max(F, F_floor), R_floor)`, which makes the step no evidence
    /// of convergence.
    fn held_back(self, relative_cost: f64, cost_floor: f64) -> bool {
        self.held_energy
            > (relative_cost * self.cost.max(cost_floor))
                .max(reduction_floor(self.cost, cost_floor))
    }
}

impl StopTolerances {
    /// Whether the gradient test passes at a linearization of cost `cost`.
    pub(super) fn gradient_converged(
        self,
        scaled_gradient_inf_norm: f64,
        cost: f64,
        cost_floor: f64,
    ) -> bool {
        scaled_gradient_inf_norm.is_finite()
            && scaled_gradient_inf_norm >= 0.0
            && cost.is_finite()
            && scaled_gradient_inf_norm <= self.gradient * (2.0 * cost.max(cost_floor)).sqrt()
    }

    /// The step or cost test that accepted `step` passes, the step test first; none when the
    /// points it held gave up more of the model's reduction than the cost test allows, which
    /// postpones the stop to a later step, not necessarily one at the minimum (module docs).
    pub(super) fn accepted_step_converged(
        self,
        step: TrialStep,
        cost_floor: f64,
    ) -> Option<ConvergenceCriterion> {
        let cost = step.cost.max(cost_floor);
        if !cost.is_finite() || step.held_back(self.relative_cost, cost_floor) {
            None
        } else if step.curvature() <= self.step * self.step * 2.0 * cost {
            Some(ConvergenceCriterion::Step)
        } else if step.reduction <= self.relative_cost * step.cost
            || step.reduction <= reduction_floor(step.cost, cost_floor)
            || step.cost - step.reduction <= cost_floor
        {
            Some(ConvergenceCriterion::Cost)
        } else {
            None
        }
    }

    /// The cost test that `step`, which the gain test rejected, passes: the cost rose by at most
    /// the reduction floor and no multiple of the step lowers the model by more, so the rejection
    /// is explained by rounding; none when the points it held gave up more than the cost test
    /// allows (module docs).
    pub(super) fn rejected_step_converged(
        self,
        step: TrialStep,
        cost_floor: f64,
    ) -> Option<ConvergenceCriterion> {
        let floor = reduction_floor(step.cost, cost_floor);
        (step.cost.is_finite()
            && !step.held_back(self.relative_cost, cost_floor)
            && step.reduction >= -floor
            && step.best_reduction().is_some_and(|best| best <= floor))
        .then_some(ConvergenceCriterion::Cost)
    }
}

/// The largest change of a cost `F` that moving every residual by its rounding charge makes,
/// `2 sqrt(F F_floor) + F_floor`: the cost's sensitivity to the rounding of the measurements, a
/// reduction below which is no evidence of progress (module docs).
fn reduction_floor(cost: f64, cost_floor: f64) -> f64 {
    2.0 * (cost.max(0.0) * cost_floor).sqrt() + cost_floor
}

/// The size of `step` that the step test compares with its tolerance,
/// `√(D^T H D / 2·max(F, F_floor))`: the step's Gauss-Newton energy relative to the cost.
pub(super) fn relative_step(step: TrialStep, cost_floor: f64) -> f64 {
    let scale = (2.0 * step.cost.max(cost_floor)).max(f64::MIN_POSITIVE);
    (step.curvature().max(0.0) / scale).sqrt()
}

/// Measurement rounding scale the cost floor charges each residual, in units of the
/// measurement's largest absolute coordinate: 2^13 unit roundoffs.
const FLOOR_RESIDUAL: f64 = 8192.0 * 0.5 * f64::EPSILON;

/// The cost of residuals at the rounding level of the measurements, under `loss` and `noise`.
pub(super) fn cost_floor(model: ObservationModel<'_>, loss: Loss, noise: NoiseModel<'_>) -> f64 {
    observation_cost_floor(model, 0..model.observation_count(), loss, noise)
}

/// [`cost_floor`] over the observations of point `point`'s track.
pub(super) fn track_cost_floor(
    model: ObservationModel<'_>,
    point: usize,
    loss: Loss,
    noise: NoiseModel<'_>,
) -> f64 {
    let track = model.offsets()[point]..model.offsets()[point + 1];
    observation_cost_floor(model, track, loss, noise)
}

fn observation_cost_floor(
    model: ObservationModel<'_>,
    observations: std::ops::Range<usize>,
    loss: Loss,
    noise: NoiseModel<'_>,
) -> f64 {
    observations
        .map(|observation| {
            loss.cost(
                FLOOR_RESIDUAL
                    * model.measurement_magnitude(observation)
                    * noise.inverse_standard_deviation(observation),
            )
        })
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    const TOLERANCES: StopTolerances = StopTolerances {
        gradient: 1e-10,
        step: 1e-8,
        relative_cost: 1e-6,
    };

    /// A step of cost `cost` and reduction `reduction` whose Gauss-Newton energy is `curvature`,
    /// taken at the Gauss-Newton step, where `-g^T D = D^T H D`.
    fn gauss_newton_step(cost: f64, reduction: f64, curvature: f64) -> TrialStep {
        TrialStep {
            cost,
            reduction,
            predicted_reduction: 0.5 * curvature,
            gradient_reduction: curvature,
            held_energy: 0.0,
        }
    }

    #[test]
    fn a_step_whose_held_points_gave_up_more_than_the_cost_test_allows_stops_nothing() {
        // The applied step's reduction and energy would pass both tests, but holding points gave
        // up model reduction: up to 1e-6 F the step still stops, above it nothing does, when
        // R_floor is below 1e-6 F (here 0.2 at F_floor = 1e-8).
        for (cost, floor) in [(1e6_f64, 0.0), (1e6, 1e-8)] {
            let scale = cost.max(floor);
            let step = gauss_newton_step(cost, 0.0, 1e-30 * scale);
            assert_eq!(
                TOLERANCES.accepted_step_converged(step, floor),
                Some(ConvergenceCriterion::Step)
            );
            let at_tolerance = TrialStep {
                held_energy: 1e-6 * scale,
                ..step
            };
            assert_eq!(
                TOLERANCES.accepted_step_converged(at_tolerance, floor),
                Some(ConvergenceCriterion::Step)
            );
            let held = TrialStep {
                held_energy: 2e-6 * scale,
                ..step
            };
            assert_eq!(TOLERANCES.accepted_step_converged(held, floor), None);
        }
        // Where R_floor exceeds the relative bound, held energy up to R_floor still lets a step
        // stop, on an accepted step and a rejected one: below the floor (F = 1e-20, F_floor =
        // 1e-17), and at a tolerance of 1e-12 (F = 4, F_floor = 1e-16, R_floor = 4e-8).
        let tight = StopTolerances {
            relative_cost: 1e-12,
            ..TOLERANCES
        };
        for (tolerances, cost, floor) in [(TOLERANCES, 1e-20_f64, 1e-17), (tight, 4.0, 1e-16)] {
            let reduction_floor = 2.0 * (cost * floor).sqrt() + floor;
            let scale = cost.max(floor);
            let accepted = gauss_newton_step(cost, 0.0, 1e-30 * scale);
            let rejected = TrialStep {
                reduction: -0.5 * reduction_floor,
                ..accepted
            };
            for (held_energy, stops) in [
                (0.9 * reduction_floor, true),
                (1.1 * reduction_floor, false),
            ] {
                assert_eq!(
                    tolerances.accepted_step_converged(
                        TrialStep {
                            held_energy,
                            ..accepted
                        },
                        floor
                    ),
                    stops.then_some(ConvergenceCriterion::Step)
                );
                assert_eq!(
                    tolerances.rejected_step_converged(
                        TrialStep {
                            held_energy,
                            ..rejected
                        },
                        floor
                    ),
                    stops.then_some(ConvergenceCriterion::Cost)
                );
            }
        }
    }

    #[test]
    fn the_step_and_cost_tests_do_not_depend_on_the_scale_of_the_residuals() {
        // Scaling every residual by c scales the cost, the reductions and D^T H D by c².
        for (cost, reduction, curvature) in [
            (1e6, 2.0, 4.0),
            (1e6, 0.5, 1e-12),
            (1e6, 0.5, 1e-9),
            (2.5, 1e-7, 1e-4),
        ] {
            let decision = TOLERANCES
                .accepted_step_converged(gauss_newton_step(cost, reduction, curvature), 0.0);
            for scale in [1e-6, 1e-3, 1e3, 1e6] {
                let squared = scale * scale;
                let scaled =
                    gauss_newton_step(squared * cost, squared * reduction, squared * curvature);
                assert_eq!(TOLERANCES.accepted_step_converged(scaled, 0.0), decision);
            }
        }
    }

    #[test]
    fn the_step_test_comes_first_and_the_cost_test_is_relative() {
        let tolerances = TOLERANCES;
        // The step test passes at D^T H D <= 1e-16 · 2F.
        let step = gauss_newton_step(1e6, 1e-11, 1e-10);
        assert_eq!(
            tolerances.accepted_step_converged(step, 0.0),
            Some(ConvergenceCriterion::Step)
        );
        assert_eq!(relative_step(step, 0.0), (1e-10_f64 / 2e6).sqrt());
        // The cost test passes at a reduction of at most 1e-6 F, whatever F.
        for cost in [1e-6, 1.0, 1e6] {
            assert_eq!(
                tolerances.accepted_step_converged(gauss_newton_step(cost, 1e-6 * cost, cost), 0.0),
                Some(ConvergenceCriterion::Cost)
            );
            assert_eq!(
                tolerances.accepted_step_converged(gauss_newton_step(cost, 2e-6 * cost, cost), 0.0),
                None
            );
        }
        // A step that ends at or below the floor stops, whatever its relative reduction.
        let to_floor = gauss_newton_step(1e-17, 5e-18, 1e-17);
        assert_eq!(
            tolerances.accepted_step_converged(to_floor, 1e-17),
            Some(ConvergenceCriterion::Cost)
        );
        assert_eq!(tolerances.accepted_step_converged(to_floor, 1e-20), None);
    }

    #[test]
    fn a_reduction_below_the_reduction_floor_passes_the_cost_test() {
        // At a tolerance of 1e-12 F, below the reduction floor 2 sqrt(F F_floor) + F_floor, the
        // cost test passes at the floor; scaling every residual by c scales F, F_floor, the
        // reductions and D^T H D by c², and leaves the decision.
        let tolerances = StopTolerances {
            relative_cost: 1e-12,
            ..TOLERANCES
        };
        let (cost, floor) = (4.0_f64, 1e-16);
        let reduction_floor = 2.0 * (cost * floor).sqrt() + floor;
        for scale in [1e-3, 1.0, 1e3] {
            let squared = scale * scale;
            let decide = |reduction: f64| {
                tolerances.accepted_step_converged(
                    gauss_newton_step(squared * cost, squared * reduction, squared * 1e-4),
                    squared * floor,
                )
            };
            assert_eq!(
                decide(0.75 * reduction_floor),
                Some(ConvergenceCriterion::Cost)
            );
            assert_eq!(decide(1.25 * reduction_floor), None);
        }
        // At the default tolerance 1e-6 F, the relative test passes first.
        assert_eq!(
            TOLERANCES.accepted_step_converged(gauss_newton_step(cost, 1e-6 * cost, 1e-4), floor),
            Some(ConvergenceCriterion::Cost)
        );
    }

    #[test]
    fn a_rejected_step_stops_only_when_rounding_explains_its_rejection() {
        // A damped step with -g^T D = 2e-8 and D^T H D = 1e-8: its best multiple lowers the model
        // by (2e-8)² / 2e-8 = 2e-8, against a reduction floor of 4e-8 at F = 4, F_floor = 1e-16.
        let (cost, floor) = (4.0, 1e-16);
        let rejected = TrialStep {
            cost,
            reduction: -1e-13,
            predicted_reduction: 2e-8 - 0.5e-8,
            gradient_reduction: 2e-8,
            held_energy: 0.0,
        };
        assert_eq!(
            TOLERANCES.rejected_step_converged(rejected, floor),
            Some(ConvergenceCriterion::Cost)
        );
        // Ten times the gradient term: the best multiple lowers the model by 2e-6, above it.
        let promising = TrialStep {
            predicted_reduction: 2e-7 - 0.5e-8,
            gradient_reduction: 2e-7,
            ..rejected
        };
        assert_eq!(TOLERANCES.rejected_step_converged(promising, floor), None);
        // No curvature along the step, or held points beyond the cost tolerance: no stop.
        let flat = TrialStep {
            predicted_reduction: rejected.gradient_reduction,
            ..rejected
        };
        assert_eq!(TOLERANCES.rejected_step_converged(flat, floor), None);
        let held = TrialStep {
            held_energy: 1e-5 * cost,
            ..rejected
        };
        assert_eq!(TOLERANCES.rejected_step_converged(held, floor), None);
        // A cost that rose beyond the floor is not rounding, however little the model promised:
        // the step that raised F = 4 by 25% stops nothing; one that raised it by 0.75 R_floor
        // stops, one that raised it by 1.25 R_floor does not.
        let reduction_floor = 2.0 * (cost * floor).sqrt() + floor;
        for (reduction, expected) in [
            (-0.25 * cost, None),
            (-0.75 * reduction_floor, Some(ConvergenceCriterion::Cost)),
            (-1.25 * reduction_floor, None),
            (f64::NEG_INFINITY, None),
            (f64::NAN, None),
        ] {
            let raised = TrialStep {
                reduction,
                ..rejected
            };
            assert_eq!(
                TOLERANCES.rejected_step_converged(raised, floor),
                expected,
                "{reduction:e}"
            );
        }
    }

    #[test]
    fn the_gradient_test_does_not_depend_on_the_scale_of_the_residuals() {
        // Scaling every residual by c scales the gradient by c and the cost by c².
        for (gradient, cost) in [(1e-7, 1e6), (1e-6, 1e6), (3e-13, 2.5), (1e-11, 1e-4)] {
            let passes = TOLERANCES.gradient_converged(gradient, cost, 0.0);
            for scale in [1e-6, 1e-3, 1e3, 1e6] {
                assert_eq!(
                    TOLERANCES.gradient_converged(scale * gradient, scale * scale * cost, 0.0),
                    passes,
                    "gradient {gradient:e}, cost {cost:e}, scale {scale:e}"
                );
            }
        }
    }

    #[test]
    fn a_kernel_gradient_stop_passes_the_audit_bound() {
        // The audit accepts a scaled gradient up to tolerance · (1 + F), and √(2F) < 1 + F.
        for cost in [0.0, 1e-12, 1e-3, 0.5, 1.0, 2.0, 1e3, 1e12] {
            let largest = TOLERANCES.gradient * (2.0_f64 * cost).sqrt();
            assert!(TOLERANCES.gradient_converged(largest, cost, 0.0));
            assert!(largest <= TOLERANCES.gradient * (1.0 + cost));
        }
    }

    #[test]
    fn the_cost_floor_stands_in_for_a_cost_below_it() {
        let floor = 1e-18_f64;
        let at_floor = TOLERANCES.gradient * (2.0 * floor).sqrt();
        assert!(TOLERANCES.gradient_converged(at_floor, 0.0, floor));
        assert!(!TOLERANCES.gradient_converged(2.0 * at_floor, 0.0, floor));
        assert!(!TOLERANCES.gradient_converged(at_floor, 0.0, 0.0));
        for invalid in [f64::NAN, f64::INFINITY, -1.0] {
            assert!(!TOLERANCES.gradient_converged(invalid, 1.0, floor));
        }
        assert!(!TOLERANCES.gradient_converged(0.0, f64::NAN, floor));
    }
}
