// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! In-solve deactivation of the weak points that block a step.
//!
//! ```text
//! candidate of a camera step
//!   |  a point vetoes it            every vetoing point, in index order
//!   |  or the gain test rejects it  every point the candidate held, in index order
//!   v
//! offender: free, no prior, budget left, every free camera it sees keeps 3 active points,
//!           and weak at the current iterate (eigenvalue ratio of its block <= 1e-5)
//!   |  none  ->  the usual rejection: lambda grows
//!   v
//! the first offender of the final stage keeps a copy of the current iterate, every point active
//! but those that left during the warm-up (where the final stage started, if there are any)
//! its observations leave the objective: the assembly, the cost, the candidate and the final
//! certificate skip it; the iteration re-linearizes at the same state, lambda and nu kept
//!
//! with reactivation, at the end of the solve, every deactivated point:
//!   re-triangulated at the final cameras, held: point-only Gauss-Newton steps, each halved
//!   until admissible and lowering its cost, until the next step would lower the cost by at most
//!   1e-6 of it or the cost reaches its rounding floor (its conditional minimum), 50 steps at most
//!   |  no minimum reached, or weak at it  ->  stays out: the caller quarantines it
//!   v
//! back in the objective at its minimum; one warm round of the final stage then runs on the
//! iterations the budget has left, at least 8, takes no point out and decides the status: the
//! solve converges only if the warm round does
//!
//! at the end of a solve in which a point left, over the points active at the end and where the
//! final stage started, in the final stage's loss:
//!   cost at the end <= cost at the input  and  <= cost at the copy
//!     ->  the end stands
//!   otherwise, the copy at most the input's over its own points
//!     ->  the copy comes back, every point active but those that left during the warm-up
//!   otherwise  ->  the input comes back, every point active
//!   (the status is then no convergence)
//! ```
//!
//! A point that vetoes a step, or that the candidate holds on a rejected step, makes the reduced
//! system credit the cameras with a correction the point cannot take; a veto rejects the step
//! before any gain ratio and doubles `nu`. Only the weak ones leave, those the public weak-point
//! rule would quarantine, so the caller, which reads the deactivated points after the solve and
//! quarantines them, quarantines only weak points. A point stays out until the end of the solve,
//! and at most `max(16, free points / 1000)` leave.
//!
//! A point weak where it left can be well placed once the cameras have moved on. With
//! reactivation, each deactivated point is re-triangulated at the final cameras, and those that
//! reach their conditional minimum and are not weak there come back for one warm round, which
//! takes no point out. Every point still out at the end was therefore judged at the cameras the
//! schedule ended with: it is weak at its conditional minimum there, or its re-triangulation
//! found none within 50 steps, because it kept moving (a point running off along its rays), no
//! halving of a step lowered its cost, or a camera did not project it. The one exception is a
//! copy that comes back (below) with points that left during the warm-up of a Cauchy loss: those
//! were judged at the warm-up's cameras.
//!
//! Taking a point out changes the objective, so descent bounds only the cost of the points that
//! stay, and only from that moment: the iterations before it left could raise their cost while
//! lowering its own. The end of the solve must therefore cost no more, over the points active at
//! the end, than the input (which every solve checks, in the driver) and than the copy of the
//! iterate before the first deactivation of the final stage. A point out of the objective has no
//! position at which its cost would mean anything, so it counts on neither side. An end that
//! fails gives way to the copy, unless the copy costs more than the input over its own points:
//! descent bounds nothing across the L2 warm-up of a Cauchy loss, so the final stage can start,
//! and the copy sit, above the input. The input then comes back, with every point.
//!
//! A point that left during the warm-up is out where the final stage starts and counts on neither
//! side; the copy is then that start, and a copy that comes back keeps such a point out.

use super::candidate::PointStepScratch;
use super::driver::ModelSource;
use super::retained::RecomputedSchurContext;
use super::stop::track_cost_floor;
use crate::kernel::RelativePose;
use crate::kernel::multi_view::model::{ObservationModel, SensorState};
use crate::kernel::multi_view::schur;
use crate::kernel::multi_view::self_calibration::RadialCamera;
use crate::kernel::multi_view::{BundleAdjustmentPriors, FixedVariableBlocks};
use crate::numerics::refine::{Loss, NoiseModel};

/// Fewest active points a deactivation leaves any free camera.
const MINIMUM_CAMERA_SUPPORT: usize = 3;
/// A camera without free coordinates, which needs no support.
const UNSUPPORTED: usize = usize::MAX;
/// Most point-only Gauss-Newton steps that re-triangulate a deactivated point at the end; large
/// enough that a point with a minimum in reach stops on its own test.
const RETRIANGULATION_STEPS: usize = 50;
/// Most halvings of one re-triangulation step.
const RETRIANGULATION_HALVINGS: usize = 20;
/// The largest model reduction, relative to the point's cost, of the next Gauss-Newton step of a
/// re-triangulated point at its conditional minimum: `SolveConfig`'s default cost tolerance.
const RETRIANGULATION_TOLERANCE: f64 = 1e-6;

/// The storage and state of in-solve deactivation, sized when a workspace enables it.
pub(super) struct PointDeactivation {
    /// The points whose observations have left the objective in the current solve; the driver
    /// moves it out for the solve, so that the linearizations can borrow it.
    pub(super) inactive: Vec<bool>,
    /// The deactivated points, in the order they left.
    deactivated: Vec<usize>,
    /// The points one offence selects, in index order.
    selected: Vec<usize>,
    /// The active free points that observe each camera; [`UNSUPPORTED`] for a camera without
    /// free coordinates.
    camera_support: Vec<usize>,
    /// The last point counted for each camera.
    camera_marks: Vec<usize>,
    /// The most points the current solve may take out; zero once [`Self::reactivate`] ran.
    budget: usize,
    /// The points [`Self::reactivate`] brings back and their re-triangulated positions, kept
    /// apart until every deactivated point is decided.
    placed: Vec<(usize, [f64; 3])>,
    /// Whether the end of a solve re-triangulates the deactivated points and brings back those
    /// that are not weak ([`Self::reactivate`]).
    pub(super) reactivates: bool,
    /// Whether a point that vetoed a candidate left the objective in the last solve.
    pub(super) vetoed: bool,
    /// The state just before the first point left during the final stage, every point in its
    /// objective but those out at the stage's start; that start itself when points were out
    /// there. Meaningful once [`Self::left`] is set.
    before: SolveState,
    /// The points out of the objective when the final stage started, which left during the
    /// warm-up, in index order.
    out_at_start: Vec<usize>,
    /// Whether the final stage of the current solve has started.
    final_stage: bool,
    /// Whether a point left the objective during the final stage, even one that came back, or
    /// was out when it started.
    left: bool,
    /// Points every solve takes out of its objective before its first iteration.
    #[cfg(test)]
    pub(super) seeded: Vec<usize>,
}

/// The poses, points, radial lens groups and sensors of a solve, with the view poses the sensors
/// compose, copied into storage reserved for them.
pub(super) struct SolveState {
    poses: Vec<RelativePose>,
    points: Vec<[f64; 3]>,
    lenses: Vec<RadialCamera>,
    sensors: Vec<RelativePose>,
    view_cameras: Vec<RelativePose>,
}

impl SolveState {
    /// Storage for `camera_count` cameras, `point_count` points, `lens_count` radial lens groups,
    /// and the views and sensors of `rig`, `(view_count, sensor_count)`.
    pub(super) fn with_capacity(
        camera_count: usize,
        point_count: usize,
        lens_count: usize,
        (view_count, sensor_count): (usize, usize),
    ) -> Self {
        Self {
            poses: Vec::with_capacity(camera_count),
            points: Vec::with_capacity(point_count),
            lenses: Vec::with_capacity(lens_count),
            sensors: Vec::with_capacity(sensor_count),
            view_cameras: Vec::with_capacity(view_count),
        }
    }

    /// [`Self::with_capacity`] for a copy of `state`, or `None` when the allocator refuses it.
    pub(super) fn try_for(state: StateView<'_>) -> Option<Self> {
        fn reserved<T>(count: usize) -> Option<Vec<T>> {
            let mut storage = Vec::new();
            storage.try_reserve_exact(count).ok()?;
            Some(storage)
        }
        Some(Self {
            poses: reserved(state.poses.len())?,
            points: reserved(state.points.len())?,
            lenses: reserved(state.lenses.len())?,
            sensors: reserved(state.sensors.len())?,
            view_cameras: reserved(state.view_cameras.len())?,
        })
    }

    pub(super) fn bytes(&self) -> usize {
        (self.poses.capacity() + self.sensors.capacity() + self.view_cameras.capacity())
            * std::mem::size_of::<RelativePose>()
            + self.points.capacity() * std::mem::size_of::<[f64; 3]>()
            + self.lenses.capacity() * std::mem::size_of::<RadialCamera>()
    }

    pub(super) fn view(&self) -> StateView<'_> {
        StateView {
            poses: &self.poses,
            points: &self.points,
            lenses: &self.lenses,
            sensors: &self.sensors,
            view_cameras: &self.view_cameras,
        }
    }

    /// Copy `state` in, within the reserved capacity; a sensor table longer than the reserved one
    /// grows at its first solve.
    pub(super) fn copy_from(&mut self, state: StateView<'_>) {
        self.poses.clear();
        self.poses.extend_from_slice(state.poses);
        self.points.clear();
        self.points.extend_from_slice(state.points);
        self.lenses.clear();
        self.lenses.extend_from_slice(state.lenses);
        self.sensors.clear();
        self.sensors.extend_from_slice(state.sensors);
        self.view_cameras.clear();
        self.view_cameras.extend_from_slice(state.view_cameras);
    }
}

/// A borrowed solve state.
#[derive(Clone, Copy)]
pub(super) struct StateView<'a> {
    pub(super) poses: &'a [RelativePose],
    pub(super) points: &'a [[f64; 3]],
    pub(super) lenses: &'a [RadialCamera],
    /// The sensor transforms, and the view poses they compose; empty without sensors.
    pub(super) sensors: &'a [RelativePose],
    pub(super) view_cameras: &'a [RelativePose],
}

impl PointDeactivation {
    /// Storage for `point_count` points, the cameras whose free coordinate counts are
    /// `camera_dimensions`, `lens_count` radial lens groups, and the views and sensors of `rig`,
    /// `(view_count, sensor_count)`.
    pub(super) fn new(
        point_count: usize,
        camera_dimensions: &[usize],
        lens_count: usize,
        rig: (usize, usize),
    ) -> Self {
        let budget = (point_count / 1000).max(16).min(point_count);
        let state =
            || SolveState::with_capacity(camera_dimensions.len(), point_count, lens_count, rig);
        Self {
            inactive: vec![false; point_count],
            deactivated: Vec::with_capacity(budget),
            selected: Vec::with_capacity(budget),
            camera_support: vec![0; camera_dimensions.len()],
            camera_marks: vec![usize::MAX; camera_dimensions.len()],
            budget,
            placed: Vec::with_capacity(budget),
            reactivates: false,
            vetoed: false,
            before: state(),
            out_at_start: Vec::with_capacity(budget),
            final_stage: false,
            left: false,
            #[cfg(test)]
            seeded: Vec::new(),
        }
    }

    /// Bytes this storage holds.
    pub(super) fn bytes(&self) -> usize {
        self.inactive.capacity() * std::mem::size_of::<bool>()
            + (self.deactivated.capacity()
                + self.selected.capacity()
                + self.out_at_start.capacity()
                + self.camera_support.capacity()
                + self.camera_marks.capacity())
                * std::mem::size_of::<usize>()
            + self.placed.capacity() * std::mem::size_of::<(usize, [f64; 3])>()
            + self.before.bytes()
    }

    /// The deactivated points of the last solve, in the order they left, or in index order when
    /// the copy came back with points that left before the final stage.
    pub(super) fn deactivated(&self) -> &[usize] {
        &self.deactivated
    }

    /// Start a solve: every point active, the budget of `max(16, free points / 1000)` and each
    /// free camera's count of the free points it observes.
    pub(super) fn reset(
        &mut self,
        model: ObservationModel<'_>,
        fixed: FixedVariableBlocks<'_>,
        camera_dimensions: &[usize],
    ) {
        self.inactive.fill(false);
        self.vetoed = false;
        self.out_at_start.clear();
        self.final_stage = false;
        self.left = false;
        let point_count = self.inactive.len();
        self.deactivated.clear();
        self.selected.clear();
        self.camera_marks.fill(usize::MAX);
        for (support, &dimension) in self.camera_support.iter_mut().zip(camera_dimensions) {
            *support = if dimension > 0 { 0 } else { UNSUPPORTED };
        }
        let mut free_points = 0;
        for point in 0..point_count {
            if is_set(fixed.points, point) {
                continue;
            }
            free_points += 1;
            for observation in model.offsets()[point]..model.offsets()[point + 1] {
                let camera = model.camera(observation);
                if self.camera_marks[camera] != point && self.camera_support[camera] != UNSUPPORTED
                {
                    self.camera_marks[camera] = point;
                    self.camera_support[camera] += 1;
                }
            }
        }
        self.budget = (free_points / 1000)
            .max(16)
            .min(self.deactivated.capacity());
        #[cfg(test)]
        {
            let mut inactive = std::mem::take(&mut self.inactive);
            self.selected.extend_from_slice(&self.seeded);
            // Before the final stage, a deactivation copies no state.
            let none = StateView {
                poses: &[],
                points: &[],
                lenses: &[],
                sensors: &[],
                view_cameras: &[],
            };
            self.deactivate_selected(model, &mut inactive, none);
            self.inactive = inactive;
        }
    }

    /// Select offender `point` when it may leave: free, without a prior, within the budget,
    /// leaving every free camera it observes at least three active points, and weak at the
    /// state of `context`.
    pub(super) fn offer(
        &mut self,
        point: usize,
        context: RecomputedSchurContext<'_>,
        fixed: FixedVariableBlocks<'_>,
        priors: BundleAdjustmentPriors<'_>,
    ) {
        if self.deactivated.len() + self.selected.len() >= self.budget
            || is_set(context.inactive_points, point)
            || is_set(fixed.points, point)
            || priors
                .points
                .binary_search_by_key(&point, |prior| prior.point)
                .is_ok()
        {
            return;
        }
        let model = context.model;
        let supported = (model.offsets()[point]..model.offsets()[point + 1]).all(|observation| {
            let support = self.camera_support[model.camera(observation)];
            support == UNSUPPORTED || support > MINIMUM_CAMERA_SUPPORT
        });
        if !supported {
            return;
        }
        if schur::point_is_weak(
            model,
            context.poses,
            &context.points[point],
            point,
            context.loss,
            context.noise,
        ) {
            self.selected.push(point);
        }
    }

    /// Start the final stage of the schedule at `state`, the current iterate. Points already out
    /// left during the warm-up: this start is then also the copy the end gives way to, and they
    /// count on neither side of the comparison.
    pub(super) fn begin_final_stage(&mut self, state: StateView<'_>) {
        self.final_stage = true;
        if !self.deactivated.is_empty() {
            self.out_at_start.extend_from_slice(&self.deactivated);
            self.out_at_start.sort_unstable();
            self.before.copy_from(state);
            self.left = true;
        }
    }

    /// Deactivate the selected points at `state`, the current iterate; whether any left. A point
    /// whose cameras an earlier selection of the same offence brought to the support bound stays.
    /// The first point to leave in the final stage keeps a copy of `state`, every point still in
    /// the objective.
    pub(super) fn deactivate_selected(
        &mut self,
        model: ObservationModel<'_>,
        inactive: &mut [bool],
        state: StateView<'_>,
    ) -> bool {
        let mut any = false;
        for index in 0..self.selected.len() {
            let point = self.selected[index];
            let track = model.offsets()[point]..model.offsets()[point + 1];
            let supported = track.clone().all(|observation| {
                let support = self.camera_support[model.camera(observation)];
                support == UNSUPPORTED || support > MINIMUM_CAMERA_SUPPORT
            });
            if !supported {
                continue;
            }
            if self.final_stage && !self.left {
                self.before.copy_from(state);
                self.left = true;
            }
            for observation in track {
                let camera = model.camera(observation);
                if self.camera_marks[camera] != usize::MAX - point
                    && self.camera_support[camera] != UNSUPPORTED
                {
                    self.camera_marks[camera] = usize::MAX - point;
                    self.camera_support[camera] -= 1;
                }
            }
            inactive[point] = true;
            self.deactivated.push(point);
            any = true;
        }
        self.selected.clear();
        any
    }
}

impl PointDeactivation {
    /// Re-triangulate every deactivated point at `poses` from where it left ([`retriangulate`])
    /// and bring back those it places that are not weak there, at their new positions; whether
    /// any came back. A point that comes back counts again in its cameras' support; the others
    /// stay deactivated, in the order they left, at the positions they left with. No point leaves
    /// after this for the rest of the solve: the warm round takes none out, so each point still
    /// out was re-triangulated at `poses`.
    ///
    /// Every point is decided at the same state, its new position kept apart; `points` and
    /// `inactive` change once all are decided, and only for the points that come back.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn reactivate(
        &mut self,
        model: ObservationModel<'_>,
        poses: &[RelativePose],
        points: &mut [[f64; 3]],
        gauge: schur::GaugeState,
        loss: Loss,
        noise: NoiseModel<'_>,
        layout: schur::VariableLayout<'_>,
        scratch: PointStepScratch<'_>,
        inactive: &mut [bool],
    ) -> bool {
        let PointStepScratch {
            cross,
            active_parameters,
            parameter_marks,
        } = scratch;
        self.placed.clear();
        let mut stays = 0;
        for index in 0..self.deactivated.len() {
            let point = self.deactivated[index];
            let placed = retriangulate(
                model,
                poses,
                points[point],
                point,
                gauge,
                loss,
                noise,
                layout,
                PointStepScratch {
                    cross,
                    active_parameters,
                    parameter_marks,
                },
            );
            match placed.filter(|position| {
                !schur::point_is_weak(model, poses, position, point, loss, noise)
            }) {
                Some(position) => self.placed.push((point, position)),
                None => {
                    self.deactivated[stays] = point;
                    stays += 1;
                }
            }
        }
        self.deactivated.truncate(stays);
        self.budget = 0;
        for index in 0..self.placed.len() {
            let (point, position) = self.placed[index];
            points[point] = position;
            inactive[point] = false;
            for observation in model.offsets()[point]..model.offsets()[point + 1] {
                let camera = model.camera(observation);
                // Its deactivation marked every camera of its track `usize::MAX - point`, and no
                // later mark equals `point`: each camera counts once.
                if self.camera_marks[camera] != point && self.camera_support[camera] != UNSUPPORTED
                {
                    self.camera_marks[camera] = point;
                    self.camera_support[camera] += 1;
                }
            }
        }
        !self.placed.is_empty()
    }
}

/// The state a solve returns.
#[derive(Clone, Copy)]
pub(super) enum Returned {
    /// The state it ended at.
    End,
    /// The state before the first deactivation of its final stage.
    Before,
    /// Its input.
    Input,
}

impl PointDeactivation {
    /// The state a solve that ended at `end` returns, judged in the final stage's loss: the end
    /// when, over the points in the objective at the end and at the start of the final stage, it
    /// costs no more than the `input` and, when a point left, than the state before the first
    /// deactivation of that stage; otherwise that state when, over the points in its objective,
    /// it costs no more than the input; otherwise the input. When every point came back and none
    /// left during the warm-up, the end is compared over the whole objective. A point out of the
    /// objective has no place to judge it at, so it counts on neither side.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn returned(
        &self,
        source: ModelSource<'_>,
        end: StateView<'_>,
        input: StateView<'_>,
        inactive: &[bool],
        loss: Loss,
        noise: NoiseModel<'_>,
        priors: BundleAdjustmentPriors<'_>,
    ) -> Returned {
        let in_before = |point: usize| self.out_at_start.binary_search(&point).is_err();
        let compared = |point: usize| !is_set(inactive, point) && in_before(point);
        let cost = |state, compared: &dyn Fn(usize) -> bool| {
            objective(source, state, compared, loss, noise, priors)
        };
        let end_cost = cost(end, &compared);
        if end_cost <= cost(input, &compared)
            && (!self.left || end_cost <= cost(self.before.view(), &compared))
        {
            Returned::End
        } else if self.left && cost(self.before.view(), &in_before) <= cost(input, &in_before) {
            Returned::Before
        } else {
            Returned::Input
        }
    }

    /// Whether a point left the objective during the current solve's final stage, or was out
    /// when it started.
    pub(super) fn left(&self) -> bool {
        self.left
    }

    /// Bring every point back in the objective, for a solve that returns its input.
    pub(super) fn bring_back_all(&mut self, inactive: &mut [bool]) {
        inactive.fill(false);
        self.deactivated.clear();
    }

    /// Return the solve to the state before the first deactivation of its final stage, every
    /// point back in the objective but those out when that stage started.
    pub(super) fn restore_before(
        &mut self,
        poses: &mut [RelativePose],
        points: &mut [[f64; 3]],
        lenses: &mut [RadialCamera],
        sensors: &mut [RelativePose],
        view_cameras: &mut [RelativePose],
        inactive: &mut [bool],
    ) {
        poses.copy_from_slice(&self.before.poses);
        points.copy_from_slice(&self.before.points);
        lenses.copy_from_slice(&self.before.lenses);
        sensors.copy_from_slice(&self.before.sensors);
        view_cameras.copy_from_slice(&self.before.view_cameras);
        inactive.fill(false);
        self.deactivated.clear();
        for &point in &self.out_at_start {
            inactive[point] = true;
            self.deactivated.push(point);
        }
    }
}

/// The objective at `state` in `loss`: the cost of the observations of the points `compared`
/// accepts, and of the priors.
pub(super) fn objective(
    source: ModelSource<'_>,
    state: StateView<'_>,
    compared: impl Fn(usize) -> bool,
    loss: Loss,
    noise: NoiseModel<'_>,
    priors: BundleAdjustmentPriors<'_>,
) -> f64 {
    let sensors = SensorState {
        sensors: state.sensors,
        view_cameras: state.view_cameras,
    };
    let model = source.model(state.lenses).with_sensors(&sensors);
    schur::observation_cost(
        model,
        state.poses,
        |point| compared(point).then(|| &state.points[point]),
        loss,
        noise,
    ) + schur::prior_cost(model, state.poses, state.points, priors).unwrap_or(f64::INFINITY)
}

/// Point `point` re-triangulated at `poses` from `start`, its cameras held: Gauss-Newton steps,
/// each halved until it is admissible (projected by every observing camera, none on it) and
/// lowers the point's cost, until the point reaches its conditional minimum: the
/// next step would lower the cost by at most [`RETRIANGULATION_TOLERANCE`] of it, or the cost is
/// at most its floor, that of residuals at the rounding level of the point's measurements, below
/// which a reduction is rounding. `None` unless the point reaches that minimum, admissible, within
/// [`RETRIANGULATION_STEPS`] steps: a point that keeps moving, that no halving of a step lowers,
/// near a camera say, or that a camera does not project is not placed.
#[allow(clippy::too_many_arguments)]
fn retriangulate(
    model: ObservationModel<'_>,
    poses: &[RelativePose],
    start: [f64; 3],
    point: usize,
    gauge: schur::GaugeState,
    loss: Loss,
    noise: NoiseModel<'_>,
    layout: schur::VariableLayout<'_>,
    scratch: PointStepScratch<'_>,
) -> Option<[f64; 3]> {
    let PointStepScratch {
        cross,
        active_parameters,
        parameter_marks,
    } = scratch;
    let cost_at = |position: &[f64; 3]| {
        schur::admissible_point_cost(
            model,
            poses,
            position,
            point,
            loss,
            noise,
            gauge.scene_length,
        )
    };
    let floor = track_cost_floor(model, point, loss, noise);
    let mut position = start;
    let mut cost = cost_at(&position).unwrap_or(f64::INFINITY);
    for taken in 0..=RETRIANGULATION_STEPS {
        let (step, reduction) = schur::point_gauss_newton_step(
            model,
            poses,
            &position,
            point,
            gauge,
            loss,
            noise,
            layout,
            cross,
            active_parameters,
            parameter_marks,
        )?;
        if cost <= floor || (cost.is_finite() && reduction <= RETRIANGULATION_TOLERANCE * cost) {
            return Some(position);
        }
        if taken == RETRIANGULATION_STEPS {
            return None;
        }
        // A full step from a point near a camera can overshoot behind it.
        let mut length = 1.0;
        let mut moved = false;
        for _ in 0..RETRIANGULATION_HALVINGS {
            let trial: [f64; 3] = std::array::from_fn(|axis| position[axis] + length * step[axis]);
            match cost_at(&trial) {
                Some(trial_cost) if trial_cost < cost => {
                    position = trial;
                    cost = trial_cost;
                    moved = true;
                    break;
                }
                _ => length *= 0.5,
            }
        }
        if !moved {
            return None;
        }
    }
    None
}

fn is_set(mask: &[bool], index: usize) -> bool {
    !mask.is_empty() && mask[index]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernel::multi_view::{MultiViewMeasurements, PixelObservation};
    use openmvg_core::camera::Camera;

    #[test]
    fn the_budget_is_a_thousandth_of_the_free_points_and_at_least_16() {
        // 20 000 points seen by a fixed camera 0 and a free camera 1; fixed points do not count.
        let point_count = 20_000;
        let observations: Vec<_> = (0..point_count)
            .flat_map(|_| {
                [
                    PixelObservation::new(0, [300.0, 200.0]),
                    PixelObservation::new(1, [340.0, 260.0]),
                ]
            })
            .collect();
        let offsets: Vec<usize> = (0..=point_count).map(|point| 2 * point).collect();
        let cameras = vec![Camera::try_pinhole(500.0, 500.0, 320.0, 240.0).unwrap(); 2];
        let model = ObservationModel::from(MultiViewMeasurements::FixedPerspective {
            observations: &observations,
            point_offsets: &offsets,
            cameras: &cameras,
        });
        let dimensions = [0, 6];
        let mut deactivation = PointDeactivation::new(point_count, &dimensions, 0, (0, 0));
        for (fixed_count, budget) in [(0, 20), (3_000, 17), (5_000, 16), (19_990, 16)] {
            let fixed: Vec<bool> = (0..point_count).map(|point| point < fixed_count).collect();
            let blocks = FixedVariableBlocks {
                points: &fixed,
                ..FixedVariableBlocks::NONE
            };
            deactivation.reset(model, blocks, &dimensions);
            assert_eq!(deactivation.budget, budget, "{fixed_count} fixed points");
            assert_eq!(
                deactivation.camera_support,
                [UNSUPPORTED, point_count - fixed_count]
            );
        }
    }
}
