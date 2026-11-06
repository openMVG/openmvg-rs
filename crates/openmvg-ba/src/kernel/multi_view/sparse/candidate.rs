// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Candidate evaluation of the sparse driver for both kinds: each point's conditional step, the
//! candidate rule, and the objective at the candidate.
//!
//! ```text
//! cameras and lenses retracted onto the candidate; camera step dc in the core
//!   |
//!   |  every point p, in index order, or in parallel on the backend's pool:
//!   |    inactive  ->  left where it is, out of the cost
//!   |    fixed  ->  cost of its track at the candidate cameras
//!   |    free   ->  dp = -(V^-1 g_p + sum over rows r of (V^-1 W_p^T)_r dc_r)  cached rows
//!   |               or the same step re-linearized from the track              recomputed
//!   |           ->  candidate rule: Moved(p + s dp) | Held(p) | reject
//!   v
//! [cost, dp^T D_p dp] per point, summed in index order at any thread count
//!   ->  point damping norm, cost + priors
//!       a failed or non-finite point rejects the candidate
//!   ->  every free point left at its current position, serially in index order:
//!       1/2 dp^T V̂ dp and g_p^T dp re-linearized from its track, for the prediction
//! ```

use crate::kernel::RelativePose;
use crate::kernel::multi_view::BundleAdjustmentPriors;
use crate::kernel::multi_view::CameraPoseVariables;
use crate::kernel::multi_view::model::ObservationModel;
use crate::kernel::multi_view::schur::{self, VariableLayout};
use crate::kernel::multi_view::self_calibration::RadialCamera;
use crate::kernel::multi_view::sparse::api::SparsePointBackSubstitution;
use crate::kernel::multi_view::sparse::retained::{
    BlockRun, BlockRuns, PointCrossRows, RecomputedSchurContext, RetainedSchurWorkspace,
};
#[cfg(feature = "parallel")]
use crate::kernel::multi_view::sparse::workspace::SparseBackend;
use crate::kernel::multi_view::sparse::workspace::{
    PointCrossCache, SparseWorkspace, SparseWorkspaceCore, block_runs,
};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

/// What every point of a candidate is evaluated against.
#[derive(Clone, Copy)]
pub(super) struct CandidateInputs<'a> {
    /// The linearized state the camera step solved: the model at the current lenses, the current
    /// poses and points, the gauge, the stage loss and the noise.
    pub(super) current: RecomputedSchurContext<'a>,
    /// The model at the candidate lenses; the current model when no lens moves.
    pub(super) candidate_model: ObservationModel<'a>,
    pub(super) damping: f64,
    pub(super) fixed_points: &'a [bool],
    pub(super) priors: BundleAdjustmentPriors<'a>,
}

/// One point's cost at the candidate and the damping norm `dp^T D_p dp` of its step, zero unless
/// it moves.
pub(super) type PointMetrics = [f64; 2];

/// The point metrics and the objective of an evaluated candidate.
pub(super) struct EvaluatedCandidate {
    /// `dp^T D_p dp` summed over the points that moved.
    pub(super) point_damping_norm: f64,
    /// `1/2 dp^T V̂ dp` summed over the free points the candidate keeps at their current position.
    pub(super) held_energy: f64,
    /// `g_p^T dp` summed over the same points.
    pub(super) held_gradient_step: f64,
    /// Objective at the candidate, priors included.
    pub(super) cost: f64,
}

/// Where the points of a candidate run.
pub(super) enum CandidateExecutor<'a> {
    /// In index order, stopping at the first point that fails.
    Serial,
    /// On a backend's pool, for cached point steps; recomputed steps stay serial.
    #[cfg(feature = "parallel")]
    Pool(&'a rayon::ThreadPool),
    /// On the recomputed retained operator's pool, one point-step scratch per shard; never built
    /// without the `parallel` feature.
    #[cfg_attr(not(feature = "parallel"), allow(dead_code))]
    RecomputedShards(&'a mut RetainedSchurWorkspace),
}

/// The parts of a workspace a candidate evaluation reads: the core, the candidate lenses, and
/// where the points run.
pub(super) struct CandidateRoute<'a> {
    pub(super) core: &'a mut SparseWorkspaceCore,
    /// The lens values the step retracted to; empty for calibrated cameras.
    pub(super) lenses: &'a [RadialCamera],
    pub(super) executor: CandidateExecutor<'a>,
}

impl SparseWorkspace {
    /// Split the workspace for a candidate evaluation. The points run on the backend's pool, on
    /// the recomputed operator's shards, or in order.
    pub(super) fn candidate_route<'a>(&'a mut self) -> CandidateRoute<'a> {
        let Self {
            core,
            backend,
            lenses,
        } = self;
        let lenses = lenses
            .as_ref()
            .map_or(&[][..], |lenses| lenses.candidates.as_slice());
        #[cfg(feature = "parallel")]
        let executor = match backend {
            SparseBackend::Retained(retained) => retained.candidate_executor(),
            SparseBackend::Direct(state) => state
                .thread_pool()
                .map_or(CandidateExecutor::Serial, |pool| {
                    CandidateExecutor::Pool(pool)
                }),
        };
        #[cfg(not(feature = "parallel"))]
        let executor = {
            let _ = backend;
            CandidateExecutor::Serial
        };
        CandidateRoute {
            core,
            lenses,
            executor,
        }
    }
}

/// Evaluate the candidate of the camera step in `core.step`, whose cameras and lenses are already
/// retracted into `core.candidate_poses` and `inputs.candidate_model`.
///
/// Writes `core.candidate_points` and returns `None` when a point or a prior fails or a point's
/// metrics are not finite. The result does not depend on `executor`.
pub(super) fn evaluate_candidate(
    core: &mut SparseWorkspaceCore,
    inputs: CandidateInputs<'_>,
    executor: CandidateExecutor<'_>,
) -> Option<EvaluatedCandidate> {
    let sums = match core.point_back_substitution {
        SparsePointBackSubstitution::Cached => evaluate_cached(core, &inputs, executor)?,
        SparsePointBackSubstitution::Recompute => evaluate_recomputed(core, &inputs, executor)?,
    };
    let prior_cost = schur::prior_cost(
        inputs.candidate_model,
        &core.candidate_poses,
        &core.candidate_points,
        inputs.priors,
    )?;
    let held = held_point_terms(core, &inputs)?;
    Some(EvaluatedCandidate {
        point_damping_norm: sums.damping_norm,
        held_energy: held.energy,
        held_gradient_step: held.gradient_step,
        cost: sums.cost + prior_cost,
    })
}

/// The held-point terms of a candidate, summed in index order.
#[derive(Default)]
struct HeldTerms {
    energy: f64,
    gradient_step: f64,
}

/// The terms of the free points the candidate leaves at their current position, recomputed from
/// each such point's track at the current state; `None` when one fails or is not finite.
///
/// The candidate rule holds a point by keeping its current position, so a point whose candidate
/// equals its current position took no step, whatever the rule said. Held points are rare, and
/// the serial pass needs no storage beyond the recomputed-step scratch.
fn held_point_terms(
    core: &mut SparseWorkspaceCore,
    inputs: &CandidateInputs<'_>,
) -> Option<HeldTerms> {
    let SparseWorkspaceCore {
        signature,
        layout,
        candidate_points,
        step,
        cross,
        active_parameters,
        parameter_marks,
        ..
    } = core;
    let current = inputs.current;
    let layout = layout.variable_layout(signature);
    let priors = inputs.priors.points;
    let mut terms = HeldTerms::default();
    for (point, (candidate, position)) in candidate_points.iter().zip(current.points).enumerate() {
        let fixed = !inputs.fixed_points.is_empty() && inputs.fixed_points[point];
        let inactive = !current.inactive_points.is_empty() && current.inactive_points[point];
        if fixed || inactive || candidate != position {
            continue;
        }
        let prior = priors
            .binary_search_by_key(&point, |prior| prior.point)
            .ok()
            .map(|index| &priors[index]);
        let (energy, gradient_step) = schur::held_point_terms(
            current.model,
            current.poses,
            position,
            point,
            current.gauge,
            current.loss,
            current.noise,
            inputs.damping,
            step,
            layout,
            cross,
            active_parameters,
            parameter_marks,
            prior,
        )?;
        if !(energy.is_finite() && gradient_step.is_finite()) {
            return None;
        }
        terms.energy += energy;
        terms.gradient_step += gradient_step;
    }
    Some(terms)
}

/// Evaluate point `point` of the candidate: its position and its metrics. `step` gives a free
/// point's step and damping norm.
pub(super) fn evaluate_point(
    inputs: &CandidateInputs<'_>,
    candidate_poses: &[RelativePose],
    point: usize,
    step: impl FnOnce() -> Option<([f64; 3], f64)>,
) -> Option<([f64; 3], PointMetrics)> {
    let current = inputs.current;
    let position = &current.points[point];
    if !current.inactive_points.is_empty() && current.inactive_points[point] {
        return Some((*position, [0.0, 0.0]));
    }
    if !inputs.fixed_points.is_empty() && inputs.fixed_points[point] {
        let cost = schur::fixed_point_cost(
            inputs.candidate_model,
            candidate_poses,
            position,
            point,
            current.loss,
            current.noise,
        )?;
        return Some((*position, [cost, 0.0]));
    }
    let (step, damping_norm) = step()?;
    let evaluated = schur::candidate_point(
        inputs.candidate_model,
        current.poses,
        candidate_poses,
        position,
        std::array::from_fn(|coordinate| position[coordinate] + step[coordinate]),
        point,
        current.loss,
        current.noise,
        current.gauge.scene_length,
    )?;
    let metrics = if evaluated.moved {
        [evaluated.cost, damping_norm]
    } else {
        [evaluated.cost, 0.0]
    };
    Some((evaluated.position, metrics))
}

/// Point steps re-linearized from each track at the current state.
#[derive(Clone, Copy)]
pub(super) struct RecomputedSteps<'a> {
    inputs: CandidateInputs<'a>,
    layout: VariableLayout<'a>,
    camera_step: &'a [f64],
}

/// Scratch of one recomputed point step.
pub(super) struct PointStepScratch<'a> {
    pub(super) cross: &'a mut [f64],
    pub(super) active_parameters: &'a mut [usize],
    pub(super) parameter_marks: &'a mut [bool],
}

impl RecomputedSteps<'_> {
    /// The step and damping norm of free point `point`.
    pub(super) fn step(
        &self,
        point: usize,
        scratch: PointStepScratch<'_>,
    ) -> Option<([f64; 3], f64)> {
        let current = self.inputs.current;
        let priors = self.inputs.priors.points;
        // Point priors are validated strictly increasing.
        let prior = priors
            .binary_search_by_key(&point, |prior| prior.point)
            .ok()
            .map(|index| &priors[index]);
        let point_step = match self.layout.pose_variables {
            CameraPoseVariables::RotationAndTranslation => {
                schur::point_step_with_prior_and_damping_norm
            }
            CameraPoseVariables::TranslationOnly => {
                schur::point_step_with_prior_and_damping_norm_translation_only
            }
        };
        point_step(
            current.model,
            current.poses,
            &current.points[point],
            point,
            current.gauge,
            current.loss,
            current.noise,
            self.inputs.damping,
            self.camera_step,
            self.layout,
            scratch.cross,
            scratch.active_parameters,
            scratch.parameter_marks,
            prior,
        )
    }
}

/// Point steps back-substituted from the rows the assembly cached:
/// `dp = -(V^-1 g_p + sum over rows r of (V^-1 W_p^T)_r dc_r)`.
#[derive(Clone, Copy)]
struct CachedSteps<'a, R> {
    valid: &'a [bool],
    inverse_gradients: &'a [[f64; 3]],
    damping_diagonals: &'a [[f64; 3]],
    cross_offsets: &'a [usize],
    rows: R,
    runs: BlockRuns<'a>,
    camera_step: &'a [f64],
}

impl<'a> CachedSteps<'a, ()> {
    fn with_rows<R>(self, rows: R) -> CachedSteps<'a, R> {
        CachedSteps {
            valid: self.valid,
            inverse_gradients: self.inverse_gradients,
            damping_diagonals: self.damping_diagonals,
            cross_offsets: self.cross_offsets,
            rows,
            runs: self.runs,
            camera_step: self.camera_step,
        }
    }
}

impl<R: PointCrossRows> CachedSteps<'_, R> {
    /// The step and damping norm of free point `point`, where rows name views (`VIEWS`,
    /// [`BlockRuns::names_views`]) or cameras.
    fn step<const VIEWS: bool>(&self, point: usize) -> Option<([f64; 3], f64)> {
        if !self.valid[point] {
            return None;
        }
        let mut step = self.inverse_gradients[point];
        let rows = self.cross_offsets[point]..self.cross_offsets[point + 1];
        if rows.end > self.rows.len() {
            return None;
        }
        let mut row = rows.start;
        let mut matches = true;
        self.runs.for_each_with::<VIEWS>(
            point,
            |BlockRun {
                 offset, dimension, ..
             }| {
                matches &= row + dimension <= rows.end;
                if !matches {
                    return;
                }
                for local in 0..dimension {
                    let cross = self.rows.row(row);
                    let parameter_step = self.camera_step[offset + local];
                    for coordinate in 0..3 {
                        step[coordinate] += cross[coordinate] * parameter_step;
                    }
                    row += 1;
                }
            },
        );
        if !matches || row != rows.end {
            return None;
        }
        let step = step.map(|value| -value);
        let damping_norm = self.damping_diagonals[point]
            .iter()
            .zip(&step)
            .map(|(diagonal, step)| diagonal * step * step)
            .sum();
        Some((step, damping_norm))
    }
}

/// Index-order sums of the point metrics.
#[derive(Default)]
struct PointSums {
    cost: f64,
    damping_norm: f64,
}

impl PointSums {
    /// Add one point's metrics; `None` when one is not finite.
    fn add(&mut self, [cost, damping_norm]: PointMetrics) -> Option<()> {
        if !(cost.is_finite() && damping_norm.is_finite()) {
            return None;
        }
        self.cost += cost;
        self.damping_norm += damping_norm;
        Some(())
    }

    #[cfg(feature = "parallel")]
    fn of(point_metrics: &[PointMetrics]) -> Option<Self> {
        let mut sums = Self::default();
        for &metrics in point_metrics {
            sums.add(metrics)?;
        }
        Some(sums)
    }
}

fn evaluate_serial(
    inputs: &CandidateInputs<'_>,
    candidate_poses: &[RelativePose],
    candidate_points: &mut [[f64; 3]],
    mut step: impl FnMut(usize) -> Option<([f64; 3], f64)>,
) -> Option<PointSums> {
    let mut sums = PointSums::default();
    for (point, candidate) in candidate_points.iter_mut().enumerate() {
        let (position, metrics) = evaluate_point(inputs, candidate_poses, point, || step(point))?;
        *candidate = position;
        sums.add(metrics)?;
    }
    Some(sums)
}

fn evaluate_cached(
    core: &mut SparseWorkspaceCore,
    inputs: &CandidateInputs<'_>,
    executor: CandidateExecutor<'_>,
) -> Option<PointSums> {
    let SparseWorkspaceCore {
        signature,
        layout,
        group_runs,
        candidate_poses,
        candidate_points,
        candidate_point_metrics,
        step,
        point_cache_valid,
        point_inverse_gradients,
        point_damping_diagonals,
        point_cross_offsets,
        point_inverse_cross_values,
        ..
    } = core;
    let steps = CachedSteps {
        valid: point_cache_valid,
        inverse_gradients: point_inverse_gradients,
        damping_diagonals: point_damping_diagonals,
        cross_offsets: point_cross_offsets,
        rows: (),
        runs: block_runs(signature, layout, group_runs),
        camera_step: step,
    };
    match point_inverse_cross_values {
        PointCrossCache::F64(rows) => evaluate_cached_steps(
            inputs,
            steps.with_rows(rows.as_slice()),
            candidate_poses,
            candidate_points,
            candidate_point_metrics,
            executor,
        ),
        PointCrossCache::F32(rows) => evaluate_cached_steps(
            inputs,
            steps.with_rows(rows.as_slice()),
            candidate_poses,
            candidate_points,
            candidate_point_metrics,
            executor,
        ),
        PointCrossCache::Recomputed { .. } => None,
    }
}

fn evaluate_cached_steps<R: PointCrossRows>(
    inputs: &CandidateInputs<'_>,
    steps: CachedSteps<'_, R>,
    candidate_poses: &[RelativePose],
    candidate_points: &mut [[f64; 3]],
    point_metrics: &mut [PointMetrics],
    executor: CandidateExecutor<'_>,
) -> Option<PointSums> {
    if steps.runs.names_views() {
        evaluate_cached_steps_with::<R, true>(
            inputs,
            steps,
            candidate_poses,
            candidate_points,
            point_metrics,
            executor,
        )
    } else {
        evaluate_cached_steps_with::<R, false>(
            inputs,
            steps,
            candidate_poses,
            candidate_points,
            point_metrics,
            executor,
        )
    }
}

/// [`evaluate_cached_steps`] where rows name views (`VIEWS`) or cameras.
fn evaluate_cached_steps_with<R: PointCrossRows, const VIEWS: bool>(
    inputs: &CandidateInputs<'_>,
    steps: CachedSteps<'_, R>,
    candidate_poses: &[RelativePose],
    candidate_points: &mut [[f64; 3]],
    point_metrics: &mut [PointMetrics],
    executor: CandidateExecutor<'_>,
) -> Option<PointSums> {
    #[cfg(feature = "parallel")]
    if point_metrics.len() == candidate_points.len()
        && let CandidateExecutor::Pool(pool) = executor
    {
        pool.install(|| {
            candidate_points
                .par_iter_mut()
                .zip(point_metrics.par_iter_mut())
                .enumerate()
                .for_each(|(point, (candidate, metrics))| {
                    match evaluate_point(inputs, candidate_poses, point, || {
                        steps.step::<VIEWS>(point)
                    }) {
                        Some((position, evaluated)) => {
                            *candidate = position;
                            *metrics = evaluated;
                        }
                        None => *metrics = [f64::NAN; 2],
                    }
                });
        });
        return PointSums::of(point_metrics);
    }
    #[cfg(not(feature = "parallel"))]
    let _ = (point_metrics, executor);
    evaluate_serial(inputs, candidate_poses, candidate_points, |point| {
        steps.step::<VIEWS>(point)
    })
}

fn evaluate_recomputed(
    core: &mut SparseWorkspaceCore,
    inputs: &CandidateInputs<'_>,
    executor: CandidateExecutor<'_>,
) -> Option<PointSums> {
    let SparseWorkspaceCore {
        signature,
        layout,
        candidate_poses,
        candidate_points,
        candidate_point_metrics,
        step,
        cross,
        active_parameters,
        parameter_marks,
        ..
    } = core;
    let steps = RecomputedSteps {
        inputs: *inputs,
        layout: layout.variable_layout(signature),
        camera_step: step,
    };
    #[cfg(feature = "parallel")]
    if candidate_point_metrics.len() == candidate_points.len()
        && let CandidateExecutor::RecomputedShards(retained) = executor
    {
        if !retained.evaluate_recomputed_candidates(
            inputs,
            steps,
            candidate_poses,
            candidate_points,
            candidate_point_metrics,
        ) {
            return None;
        }
        return PointSums::of(candidate_point_metrics);
    }
    #[cfg(not(feature = "parallel"))]
    let _ = (candidate_point_metrics, executor);
    evaluate_serial(inputs, candidate_poses, candidate_points, |point| {
        steps.step(
            point,
            PointStepScratch {
                cross,
                active_parameters,
                parameter_marks,
            },
        )
    })
}

/// Visit, in index order, every free active point that rejects the candidate of the camera step
/// in `core.step`: its step fails or the candidate rule vetoes it. Serial, without stopping at
/// the first; `visit` gets the recomputed-step scratch, free between points. Runs only after a
/// candidate failed, to name its offenders.
pub(super) fn visit_vetoing_points(
    core: &mut SparseWorkspaceCore,
    inputs: &CandidateInputs<'_>,
    mut visit: impl FnMut(usize, VariableLayout<'_>, PointStepScratch<'_>),
) {
    let point_count = core.candidate_points.len();
    let SparseWorkspaceCore {
        signature,
        layout,
        group_runs,
        point_back_substitution,
        candidate_poses,
        step,
        point_cache_valid,
        point_inverse_gradients,
        point_damping_diagonals,
        point_cross_offsets,
        point_inverse_cross_values,
        cross,
        active_parameters,
        parameter_marks,
        ..
    } = core;
    let variable_layout = layout.variable_layout(signature);
    match point_back_substitution {
        SparsePointBackSubstitution::Cached => {
            let steps = CachedSteps {
                valid: point_cache_valid,
                inverse_gradients: point_inverse_gradients,
                damping_diagonals: point_damping_diagonals,
                cross_offsets: point_cross_offsets,
                rows: (),
                runs: block_runs(signature, layout, group_runs),
                camera_step: step,
            };
            let mut scan = |step: &dyn Fn(usize) -> Option<([f64; 3], f64)>| {
                for point in 0..point_count {
                    if evaluate_point(inputs, candidate_poses, point, || step(point)).is_none() {
                        visit(
                            point,
                            variable_layout,
                            PointStepScratch {
                                cross,
                                active_parameters,
                                parameter_marks,
                            },
                        );
                    }
                }
            };
            match point_inverse_cross_values {
                PointCrossCache::F64(rows) => {
                    let steps = steps.with_rows(rows.as_slice());
                    if steps.runs.names_views() {
                        scan(&|point| steps.step::<true>(point));
                    } else {
                        scan(&|point| steps.step::<false>(point));
                    }
                }
                PointCrossCache::F32(rows) => {
                    let steps = steps.with_rows(rows.as_slice());
                    if steps.runs.names_views() {
                        scan(&|point| steps.step::<true>(point));
                    } else {
                        scan(&|point| steps.step::<false>(point));
                    }
                }
                PointCrossCache::Recomputed { .. } => {}
            }
        }
        SparsePointBackSubstitution::Recompute => {
            let steps = RecomputedSteps {
                inputs: *inputs,
                layout: variable_layout,
                camera_step: step,
            };
            for point in 0..point_count {
                let evaluated = evaluate_point(inputs, candidate_poses, point, || {
                    steps.step(
                        point,
                        PointStepScratch {
                            cross,
                            active_parameters,
                            parameter_marks,
                        },
                    )
                });
                if evaluated.is_none() {
                    visit(
                        point,
                        variable_layout,
                        PointStepScratch {
                            cross,
                            active_parameters,
                            parameter_marks,
                        },
                    );
                }
            }
        }
    }
}

/// Visit, in index order, every free active point the evaluated candidate in `core` keeps at its
/// current position; `visit` gets the recomputed-step scratch.
pub(super) fn visit_held_points(
    core: &mut SparseWorkspaceCore,
    inputs: &CandidateInputs<'_>,
    mut visit: impl FnMut(usize, VariableLayout<'_>, PointStepScratch<'_>),
) {
    let SparseWorkspaceCore {
        signature,
        layout,
        candidate_points,
        cross,
        active_parameters,
        parameter_marks,
        ..
    } = core;
    let current = inputs.current;
    let variable_layout = layout.variable_layout(signature);
    for (point, (candidate, position)) in candidate_points.iter().zip(current.points).enumerate() {
        let fixed = !inputs.fixed_points.is_empty() && inputs.fixed_points[point];
        let inactive = !current.inactive_points.is_empty() && current.inactive_points[point];
        if !fixed && !inactive && candidate == position {
            visit(
                point,
                variable_layout,
                PointStepScratch {
                    cross,
                    active_parameters,
                    parameter_marks,
                },
            );
        }
    }
}
