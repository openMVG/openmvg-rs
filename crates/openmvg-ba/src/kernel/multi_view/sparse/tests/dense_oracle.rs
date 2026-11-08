// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Full-Jacobian dense Levenberg-Marquardt oracle for the sparse driver.
//!
//! ```text
//! state x, damping λ
//!   │  J, r: one weighted row pair per observation and the rows of every prior;
//!   │  one column per free pose, intrinsic and point coordinate of the
//!   │  kernel's chart; no elimination
//!   ▼
//! H = JᵀJ,  g = Jᵀr,  D = diag(H) floored per variable block
//!   │  (H + λD) δ = −g by a Jacobi-scaled dense Cholesky
//!   ▼
//! pred = −(gᵀδ + ½ δᵀHδ),   x' = x ⊞ δ,   F(x')
//! ```
//!
//! The oracle shares only the objective with the kernel: each observation's residual and its
//! derivative with respect to the camera-frame point and the intrinsics (`ObservationModel`),
//! the loss, the prior residuals, and the chart primitives `exp_so3`, `log_so3`,
//! `so3_left_jacobian_inverse`, `s2_tangent_basis` and `retract_s2`. It builds the chart
//! Jacobian itself, which a finite-difference test checks, and never touches the sparse
//! workspace, the point elimination, the PCG solver or the prediction formulas.
//!
//! The drivers are reached through their refine entry points with one LM iteration:
//! `refine_ba_multi_view_sparse_with_factors` and
//! `refine_ba_multi_view_self_calibrating_grouped_sparse_with_factors`. The first step is read
//! from the refined state, the damping from `initial_damping`, the accepted cost from
//! `final_cost` (the undamped reassembly at the accepted state) and the reduction the gain ratio
//! compares with from `(initial_cost - final_cost) / last_gain_ratio`: the predicted reduction of
//! the applied step plus the held energy of the points it held.

use super::super::*;
use super::fixture::{FOCAL, PRINCIPAL, fixture};
use crate::PoseVariables;
use crate::kernel::multi_view::factors::{PointPrior, PosePrior, RadialIntrinsicPrior};
use crate::kernel::multi_view::model::transform;
use crate::kernel::multi_view::self_calibration::{
    RadialCamera, SelfCalibratingMeasurements, radial_model,
};
use crate::kernel::multi_view::{
    AngularObservation, BundleAdjustmentBlock, CameraPoseVariables, MultiViewBundleAdjustmentError,
    PixelObservation,
};
use crate::numerics::manifold;
use api::SparsePointBackSubstitution;
use nalgebra::{DMatrix, DVector};
use std::ops::Range;

/// The measurements of a problem. A self-calibrating model borrows the intrinsics it is
/// evaluated at, so the oracle rebuilds it for every state.
#[derive(Clone, Copy)]
enum Measurements<'a> {
    Calibrated(MultiViewMeasurements<'a>),
    /// Radial intrinsic groups and the group of each camera.
    Radial(SelfCalibratingMeasurements<'a>, &'a [usize]),
}

/// The pose coordinates a workspace optimizes.
#[derive(Clone, Copy)]
enum Poses<'a> {
    /// Camera 0 is the fixed anchor; every other camera optimizes these variables.
    Uniform(CameraPoseVariables),
    /// One rotation and center mask per camera and no implicit anchor, as native builds.
    Masks(&'a [PoseVariables]),
}

/// A problem in the kernel's convention. The gauge is `Free` or `FixedBaseline`.
#[derive(Clone, Copy)]
struct Problem<'a> {
    name: &'static str,
    measurements: Measurements<'a>,
    poses: Poses<'a>,
    gauge: ScaleGauge,
    fixed: FixedVariableBlocks<'a>,
    /// The sensors refined with the cameras; empty holds every sensor.
    free_sensors: &'a [bool],
    priors: BundleAdjustmentPriors<'a>,
    loss: Loss,
    noise: NoiseModel<'a>,
}

#[derive(Clone)]
struct State {
    poses: Vec<RelativePose>,
    points: Vec<[f64; 3]>,
    /// Radial intrinsic blocks; empty for a calibrated problem.
    intrinsics: Vec<RadialCamera>,
    /// The body-to-sensor transforms the views of a rig problem are seen through, which other
    /// problems ignore.
    sensors: Vec<RelativePose>,
}

/// Points the applied step leaves in place (`held`) or whose observations leave the problem
/// (`inactive`). [`lm_step`] solves the problem without the inactive points' observations, whose
/// columns then carry no curvature and a zero step, and zeroes the steps of the held points.
#[derive(Clone, Copy, Default)]
struct PointRoles<'a> {
    held: &'a [usize],
    inactive: &'a [usize],
}

struct OracleStep {
    cost: f64,
    /// The factor by which the camera step bound shrank the solved step.
    step_factor: f64,
    /// The applied step over the free coordinates: the damped Gauss-Newton step, shrunk by the
    /// camera step bound, with the held points' coordinates zeroed.
    step: DVector<f64>,
    /// Undamped Gauss-Newton model reduction of the applied step.
    predicted_reduction: f64,
    /// The same for the step that moves the held points too.
    moving_predicted_reduction: f64,
    /// The model reduction the held points give up, `Σ ½ δpᵀ (V + λD) δp` over their damped
    /// steps `δp`, which the gain ratio adds to the predicted reduction.
    held_energy: f64,
    candidate: State,
    candidate_cost: f64,
}

/// First column of every free block (`None` when fixed), and the blocks the damping floor is
/// relative to: each pose, intrinsic block, sensor and point.
struct Columns {
    poses: Vec<Option<usize>>,
    intrinsics: Vec<Option<usize>>,
    sensors: Vec<Option<usize>>,
    points: Vec<Option<usize>>,
    blocks: Vec<Range<usize>>,
}

impl Problem<'_> {
    fn baseline_camera(self) -> Option<usize> {
        match self.gauge {
            ScaleGauge::Free => None,
            ScaleGauge::FixedBaseline { camera } => Some(camera),
        }
    }

    fn pose_mask(self, camera: usize) -> PoseVariables {
        let fixed = self
            .fixed
            .camera_poses
            .get(camera)
            .copied()
            .unwrap_or(false);
        match self.poses {
            _ if fixed => PoseVariables::FIXED,
            Poses::Masks(masks) => masks[camera],
            Poses::Uniform(_) if camera == 0 => PoseVariables::FIXED,
            Poses::Uniform(CameraPoseVariables::TranslationOnly) => {
                PoseVariables::FIXED.with_translation(true)
            }
            Poses::Uniform(_) => PoseVariables::FREE,
        }
    }

    /// Camera-point motion along each translation coordinate: two S² coordinates of the
    /// direction for the baseline camera, else the axes.
    fn translation_motions(self, camera: usize, pose: &RelativePose) -> Vec<[f64; 3]> {
        if Some(camera) == self.baseline_camera() {
            let (baseline, _, basis) = s2_frame(pose);
            basis
                .iter()
                .map(|axis| axis.map(|value| baseline * value))
                .collect()
        } else {
            (0..3).map(unit).collect()
        }
    }

    fn pose_dimension(self, camera: usize) -> usize {
        let mask = self.pose_mask(camera);
        let translation = match Some(camera) == self.baseline_camera() {
            true => 2,
            false => 3,
        };
        3 * usize::from(mask.rotation()) + translation * usize::from(mask.translation())
    }

    fn point_is_fixed(self, point: usize) -> bool {
        self.fixed.points.get(point).copied().unwrap_or(false)
    }

    fn sensor_is_free(self, sensor: usize) -> bool {
        self.free_sensors.get(sensor).copied().unwrap_or(false)
    }

    fn columns(self, state: &State) -> Columns {
        let mut blocks: Vec<Range<usize>> = Vec::new();
        let mut place = |dimension: usize| {
            let start = blocks.last().map_or(0, |block| block.end);
            (dimension > 0).then(|| {
                blocks.push(start..start + dimension);
                start
            })
        };
        let poses = (0..state.poses.len())
            .map(|camera| place(self.pose_dimension(camera)))
            .collect();
        let intrinsics = (0..state.intrinsics.len())
            .map(|block| place(self.fixed.intrinsic_dimension(block)))
            .collect();
        let sensors = (0..state.sensors.len())
            .map(|sensor| place(6 * usize::from(self.sensor_is_free(sensor))))
            .collect();
        let points = (0..state.points.len())
            .map(|point| place(3 * usize::from(!self.point_is_fixed(point))))
            .collect();
        Columns {
            poses,
            intrinsics,
            sensors,
            points,
            blocks,
        }
    }

    /// The column blocks of one unit each: a pose's rotation, its translation, an intrinsic
    /// block, a sensor's rotation, its translation, and a point.
    fn floor_blocks(self, state: &State) -> Vec<Range<usize>> {
        let columns = self.columns(state);
        let mut blocks = Vec::new();
        for (camera, column) in columns.poses.iter().enumerate() {
            let Some(column) = *column else {
                continue;
            };
            let end = column + self.pose_dimension(camera);
            let rotation = if self.pose_mask(camera).rotation() {
                3
            } else {
                0
            };
            blocks.extend([column..column + rotation, column + rotation..end]);
        }
        // The intrinsic blocks follow the pose blocks, then the sensors and the points.
        let poses = columns.poses.iter().flatten().count();
        let intrinsics = columns.intrinsics.iter().flatten().count();
        blocks.extend(columns.blocks[poses..poses + intrinsics].iter().cloned());
        for column in columns.sensors.iter().flatten() {
            blocks.extend([*column..column + 3, column + 3..column + 6]);
        }
        let sensors = columns.sensors.iter().flatten().count();
        blocks.extend(
            columns.blocks[poses + intrinsics + sensors..]
                .iter()
                .cloned(),
        );
        blocks
    }

    /// The number of pose, intrinsic and sensor columns, which come before the point columns.
    fn camera_column_count(self, state: &State) -> usize {
        let columns = self.columns(state);
        let cameras = columns.blocks.len() - columns.points.iter().flatten().count();
        columns.blocks[..cameras]
            .last()
            .map_or(0, |block| block.end)
    }

    /// The factor that brings every camera of `step` within 0.5 rad of turn: its rotation, its
    /// angle on the baseline sphere, or its translation over its depth, the geometric mean of
    /// its distances to the points it observes.
    fn camera_step_factor(self, state: &State, step: &[f64]) -> f64 {
        let model = self.model(&state.intrinsics);
        let mut logarithms = vec![(0.0, 0.0); state.poses.len()];
        let mut sensor_logarithms = vec![(0.0, 0.0); state.sensors.len()];
        for (point, world) in state.points.iter().enumerate() {
            for observation in model.offsets()[point]..model.offsets()[point + 1] {
                let camera = model.camera(observation);
                let body = transform(&state.poses[camera], world);
                let camera_point = model
                    .sensor_index(observation)
                    .map_or(body, |sensor| mount(&state.sensors[sensor], &body));
                logarithms[camera].0 += dot(&camera_point, &camera_point).ln();
                logarithms[camera].1 += 1.0;
                if let Some(sensor) = model.sensor_index(observation) {
                    sensor_logarithms[sensor].0 += dot(&camera_point, &camera_point).ln();
                    sensor_logarithms[sensor].1 += 1.0;
                }
            }
        }
        let columns = self.columns(state);
        let mut largest = 0.0_f64;
        for (camera, column) in columns.poses.iter().enumerate() {
            let Some(mut column) = *column else {
                continue;
            };
            let mask = self.pose_mask(camera);
            if mask.rotation() {
                largest = largest.max(norm(&step[column..column + 3]));
                column += 3;
            }
            let (sum, count) = logarithms[camera];
            let depth = (0.5 * sum / count).exp();
            if mask.translation() && Some(camera) == self.baseline_camera() {
                largest = largest.max(norm(&step[column..column + 2]));
            } else if mask.translation() {
                largest = largest.max(norm(&step[column..column + 3]) / depth);
            }
        }
        // A free sensor turns its camera by its rotation and its translation over its depth.
        for (sensor, column) in columns.sensors.iter().enumerate() {
            let Some(column) = *column else {
                continue;
            };
            largest = largest.max(norm(&step[column..column + 3]));
            let (sum, count) = sensor_logarithms[sensor];
            let depth = (0.5 * sum / count).exp();
            largest = largest.max(norm(&step[column + 3..column + 6]) / depth);
        }
        if largest > 0.5 { 0.5 / largest } else { 1.0 }
    }

    fn model<'b>(&'b self, intrinsics: &'b [RadialCamera]) -> ObservationModel<'b> {
        match self.measurements {
            Measurements::Calibrated(measurements) => ObservationModel::from(measurements),
            Measurements::Radial(measurements, groups) => {
                radial_model(measurements, intrinsics, Some(groups))
            }
        }
    }

    /// The kernel's chart: `R ← exp(ω) R`; `t ← t + δt`, an S² step of the direction for the
    /// baseline camera, or `t ← exp(ω) t` when the center is held; `f ← f exp(δ)`, `k ← k + δ`
    /// for the free leading intrinsics; `X ← X + δX`.
    fn retract(self, state: &State, step: &[f64]) -> State {
        let columns = self.columns(state);
        let mut next = state.clone();
        for (camera, pose) in next.poses.iter_mut().enumerate() {
            let Some(mut column) = columns.poses[camera] else {
                continue;
            };
            let mask = self.pose_mask(camera);
            let update = mask.rotation().then(|| {
                column += 3;
                manifold::exp_so3(&[step[column - 3], step[column - 2], step[column - 1]])
            });
            let translation = if mask.translation() && Some(camera) == self.baseline_camera() {
                let (baseline, direction, basis) = s2_frame(pose);
                let tangent = [step[column], step[column + 1]];
                manifold::retract_s2(&direction, &basis, &tangent).map(|value| baseline * value)
            } else if mask.translation() {
                std::array::from_fn(|axis| pose.translation[axis] + step[column + axis])
            } else if let Some(update) = update {
                rotate(&update, &pose.translation)
            } else {
                pose.translation
            };
            let rotation = update.map_or(pose.rotation, |update| {
                manifold::mat_mul(&update, &pose.rotation)
            });
            *pose = RelativePose::new(rotation, translation);
        }
        for (block, camera) in next.intrinsics.iter_mut().enumerate() {
            let Some(column) = columns.intrinsics[block] else {
                continue;
            };
            let free = self.fixed.intrinsic_dimension(block);
            let mut delta = [0.0; 3];
            delta[..free].copy_from_slice(&step[column..column + free]);
            let focal = camera.focal * delta[0].exp();
            *camera = RadialCamera::new(focal, camera.k1 + delta[1], camera.k2 + delta[2]);
        }
        for (sensor, transform) in next.sensors.iter_mut().enumerate() {
            if let Some(column) = columns.sensors[sensor] {
                let update = manifold::exp_so3(&[step[column], step[column + 1], step[column + 2]]);
                *transform = RelativePose::new(
                    manifold::mat_mul(&update, &transform.rotation),
                    std::array::from_fn(|axis| {
                        transform.translation[axis] + step[column + 3 + axis]
                    }),
                );
            }
        }
        for (point, position) in next.points.iter_mut().enumerate() {
            if let Some(column) = columns.points[point] {
                *position = std::array::from_fn(|axis| position[axis] + step[column + axis]);
            }
        }
        next
    }
}

/// Weighted residuals, the cost and, on request, the weighted chart Jacobian at `state`.
fn evaluate(
    problem: Problem<'_>,
    state: &State,
    with_jacobian: bool,
) -> (DVector<f64>, f64, Option<DMatrix<f64>>) {
    evaluate_without(problem, state, with_jacobian, &[])
}

/// [`evaluate`] without the observations of the `inactive` points, whose rows stay zero.
fn evaluate_without(
    problem: Problem<'_>,
    state: &State,
    with_jacobian: bool,
    inactive: &[usize],
) -> (DVector<f64>, f64, Option<DMatrix<f64>>) {
    let model = problem.model(&state.intrinsics);
    let columns = problem.columns(state);
    let dimension = columns.blocks.last().map_or(0, |block| block.end);
    let priors = problem.priors;
    let prior_rows = 6 * priors.poses.len() + 3 * (priors.points.len() + priors.intrinsics.len());
    let rows = 2 * model.observation_count() + prior_rows;
    let mut residual = DVector::zeros(rows);
    let mut jacobian = with_jacobian.then(|| DMatrix::zeros(rows, dimension));
    let mut cost = 0.0;
    for (point, world) in state.points.iter().enumerate() {
        if inactive.contains(&point) {
            continue;
        }
        for observation in model.offsets()[point]..model.offsets()[point + 1] {
            let camera = model.camera(observation);
            let pose = state.poses[camera];
            let body = transform(&pose, world);
            // A view through a sensor sees the body point from its mounting: X = R_s B + t_s.
            let sensor = model
                .sensor_index(observation)
                .map(|sensor| &state.sensors[sensor]);
            let camera_point = sensor.map_or(body, |sensor| mount(sensor, &body));
            let projection = model
                .project(observation, &camera_point)
                .expect("oracle states stay in the projection domain");
            let inverse_sigma = problem.noise.inverse_standard_deviation(observation);
            let whitened = norm(&projection.residual) * inverse_sigma;
            cost += problem.loss.cost(whitened);
            let sqrt_weight = inverse_sigma * problem.loss.sqrt_weight(whitened);
            let row = 2 * observation;
            for axis in 0..2 {
                residual[row + axis] = sqrt_weight * projection.residual[axis];
            }
            let Some(jacobian) = jacobian.as_mut() else {
                continue;
            };
            // Each column is the motion of the camera point along one chart coordinate.
            let mut motions = Vec::new();
            if let Some(column) = columns.points[point] {
                let along = |axis| pose.rotation.map(|row| row[axis]);
                motions.extend((0..3).map(|axis| (column + axis, along(axis))));
            }
            if let Some(mut column) = columns.poses[camera] {
                let mask = problem.pose_mask(camera);
                if mask.rotation() {
                    // exp(ω) R X ≈ R X + ω × R X; a held center rotates t as well.
                    let lever = match mask.translation() {
                        true => rotate(&pose.rotation, world),
                        false => body,
                    };
                    motions.extend((0..3).map(|axis| (column + axis, cross(&unit(axis), &lever))));
                    column += 3;
                }
                if mask.translation() {
                    let translation = problem.translation_motions(camera, &pose);
                    motions.extend((column..).zip(translation));
                }
            }
            // The motions above are of the body point; the mounting turns them.
            let mut motions: Vec<(usize, [f64; 3])> = motions
                .into_iter()
                .map(|(column, motion)| {
                    (
                        column,
                        sensor.map_or(motion, |sensor| rotate(&sensor.rotation, &motion)),
                    )
                })
                .collect();
            // A free sensor moves the camera point: `w x R_s B` and its translation.
            if let Some(index) = model.sensor_index(observation)
                && let Some(column) = columns.sensors[index]
            {
                let mounted = rotate(&state.sensors[index].rotation, &body);
                motions.extend((0..3).map(|axis| (column + axis, cross(&unit(axis), &mounted))));
                motions.extend((0..3).map(|axis| (column + 3 + axis, unit(axis))));
            }
            for (column, motion) in motions {
                for axis in 0..2 {
                    jacobian[(row + axis, column)] =
                        sqrt_weight * dot(&projection.jacobian[axis], &motion);
                }
            }
            if let Some(block) = model.observation_group(observation)
                && let Some(column) = columns.intrinsics[block]
            {
                let derivative = model
                    .linearize(observation, &camera_point)
                    .and_then(|(_, intrinsics)| intrinsics)
                    .expect("oracle states stay in the intrinsic domain");
                let free = problem.fixed.intrinsic_dimension(block);
                for axis in 0..2 {
                    for parameter in 0..free {
                        jacobian[(row + axis, column + parameter)] =
                            sqrt_weight * derivative[axis][parameter];
                    }
                }
            }
        }
    }
    // A prior adds the rows L r and L ∂r/∂c for each of its chart columns c.
    let mut row = 2 * model.observation_count();
    let mut add_prior = |sqrt_information: DMatrix<f64>,
                         prior_residual: DVector<f64>,
                         derivatives: Vec<(usize, DVector<f64>)>| {
        let weighted = &sqrt_information * prior_residual;
        let count = weighted.len();
        cost += 0.5 * weighted.norm_squared();
        residual.rows_mut(row, count).copy_from(&weighted);
        if let Some(jacobian) = jacobian.as_mut() {
            for (column, derivative) in derivatives {
                let weighted = &sqrt_information * derivative;
                jacobian
                    .view_mut((row, column), (count, 1))
                    .copy_from(&weighted);
            }
        }
        row += count;
    };
    for prior in priors.poses {
        let pose = state.poses[prior.camera];
        let mean_inverse = transpose(&prior.mean.rotation);
        let rotation = manifold::log_so3(&manifold::mat_mul(&pose.rotation, &mean_inverse));
        let translation = (0..3).map(|axis| pose.translation[axis] - prior.mean.translation[axis]);
        let prior_residual = DVector::from_iterator(6, rotation.into_iter().chain(translation));
        let mut derivatives = Vec::new();
        if let Some(mut column) = columns.poses[prior.camera] {
            let mask = problem.pose_mask(prior.camera);
            if mask.rotation() {
                // Log(exp(ω) E) ≈ Log(E) + J_l⁻¹(Log E) ω.
                let inverse = manifold::so3_left_jacobian_inverse(&rotation);
                for axis in 0..3 {
                    let moved = match mask.translation() {
                        true => [0.0; 3],
                        false => cross(&unit(axis), &pose.translation),
                    };
                    let rows = inverse.map(|row| row[axis]).into_iter().chain(moved);
                    derivatives.push((column + axis, DVector::from_iterator(6, rows)));
                }
                column += 3;
            }
            if mask.translation() {
                let translation = problem.translation_motions(prior.camera, &pose);
                for (column, motion) in (column..).zip(translation) {
                    let rows = [0.0; 3].into_iter().chain(motion);
                    derivatives.push((column, DVector::from_iterator(6, rows)));
                }
            }
        }
        add_prior(
            DMatrix::from_fn(6, 6, |row, column| prior.sqrt_information[row][column]),
            prior_residual,
            derivatives,
        );
    }
    for prior in priors.points {
        let point = state.points[prior.point];
        let prior_residual = DVector::from_fn(3, |axis, _| point[axis] - prior.mean[axis]);
        let derivatives = columns.points[prior.point].map_or_else(Vec::new, |column| {
            let along = |axis| DVector::from_fn(3, |row, _| unit(axis)[row]);
            (0..3).map(|axis| (column + axis, along(axis))).collect()
        });
        let sqrt_information =
            DMatrix::from_fn(3, 3, |row, column| prior.sqrt_information[row][column]);
        add_prior(sqrt_information, prior_residual, derivatives);
    }
    for prior in priors.intrinsics {
        let camera = state.intrinsics[prior.intrinsic];
        let differences = [
            (camera.focal / prior.focal).ln(),
            camera.k1 - prior.k1,
            camera.k2 - prior.k2,
        ];
        let free = problem.fixed.intrinsic_dimension(prior.intrinsic);
        let derivatives = columns.intrinsics[prior.intrinsic].map_or_else(Vec::new, |column| {
            let along = |parameter| DVector::from_fn(3, |row, _| unit(parameter)[row]);
            (0..free)
                .map(|parameter| (column + parameter, along(parameter)))
                .collect()
        });
        let sqrt_information =
            DMatrix::from_fn(3, 3, |row, column| prior.sqrt_information[row][column]);
        add_prior(
            sqrt_information,
            DVector::from_row_slice(&differences),
            derivatives,
        );
    }
    (residual, cost, jacobian)
}

/// One damped Gauss-Newton step of the whole problem at `state`, applied without moving the
/// held points.
fn lm_step(problem: Problem<'_>, state: &State, damping: f64, roles: PointRoles<'_>) -> OracleStep {
    let (residual, cost, jacobian) = evaluate_without(problem, state, true, roles.inactive);
    let jacobian = jacobian.expect("requested");
    let hessian = jacobian.transpose() * &jacobian;
    let gradient = jacobian.transpose() * &residual;
    // Marquardt diagonal, floored at 64 ε of the largest curvature of each block of one unit, a
    // pose's rotation and translation apart (unit curvature for a block without any).
    let mut diagonal = hessian.diagonal();
    for block in problem.floor_blocks(state) {
        let largest = block
            .clone()
            .map(|index| diagonal[index])
            .fold(0.0, f64::max);
        let floor = if largest > 0.0 {
            64.0 * f64::EPSILON * largest
        } else {
            1.0
        };
        for index in block {
            diagonal[index] = diagonal[index].max(floor);
        }
    }
    let damped = &hessian + DMatrix::from_diagonal(&(damping * diagonal));
    // Jacobi scaling keeps the dense factorization as accurate as the sparse one.
    let jacobi = damped.diagonal().map(|value| value.sqrt().recip());
    let scaled = DMatrix::from_fn(damped.nrows(), damped.ncols(), |row, column| {
        jacobi[row] * damped[(row, column)] * jacobi[column]
    });
    let step = scaled
        .cholesky()
        .expect("the damped system is positive definite")
        .solve(&-gradient.component_mul(&jacobi))
        .component_mul(&jacobi);
    // The camera step bound shrinks the camera coordinates; the points then take their best step
    // for the shrunk camera step, as the sparse back-substitution gives them.
    let step_factor = problem.camera_step_factor(state, step.as_slice());
    let mut step = if step_factor < 1.0 {
        let cameras = problem.camera_column_count(state);
        let points = step.len() - cameras;
        let camera_step = step_factor * step.rows(0, cameras);
        let right = -(gradient.rows(cameras, points)
            + damped.view((cameras, 0), (points, cameras)) * &camera_step);
        let point_step = damped
            .view((cameras, cameras), (points, points))
            .into_owned()
            .cholesky()
            .expect("the damped point system is positive definite")
            .solve(&right);
        DVector::from_iterator(step.len(), camera_step.iter().chain(&point_step).copied())
    } else {
        step
    };
    let model_reduction =
        |step: &DVector<f64>| -(gradient.dot(step) + 0.5 * step.dot(&(&hessian * step)));
    let moving_predicted_reduction = model_reduction(&step);
    let columns = problem.columns(state);
    let mut held_energy = 0.0;
    for &point in roles.held {
        let column = columns.points[point].expect("a held point is free");
        let block = damped.view((column, column), (3, 3));
        let point_step = step.rows(column, 3);
        held_energy += 0.5 * point_step.dot(&(block * point_step));
        step.rows_mut(column, 3).fill(0.0);
    }
    let predicted_reduction = model_reduction(&step);
    let candidate = problem.retract(state, step.as_slice());
    let (_, candidate_cost, _) = evaluate_without(problem, &candidate, false, roles.inactive);
    OracleStep {
        cost,
        step_factor,
        step,
        predicted_reduction,
        moving_predicted_reduction,
        held_energy,
        candidate,
        candidate_cost,
    }
}

/// `a ⊟ b` in chart units over every block, fixed ones included, as (pose and intrinsic part,
/// point part).
fn chart_difference(a: &State, b: &State) -> (Vec<f64>, Vec<f64>) {
    let mut cameras = Vec::new();
    for (a, b) in a.poses.iter().zip(&b.poses) {
        let rotation = manifold::mat_mul(&a.rotation, &transpose(&b.rotation));
        cameras.extend(manifold::log_so3(&rotation));
        cameras.extend((0..3).map(|axis| a.translation[axis] - b.translation[axis]));
    }
    for (a, b) in a.intrinsics.iter().zip(&b.intrinsics) {
        cameras.extend([(a.focal / b.focal).ln(), a.k1 - b.k1, a.k2 - b.k2]);
    }
    for (a, b) in a.sensors.iter().zip(&b.sensors) {
        let rotation = manifold::mat_mul(&a.rotation, &transpose(&b.rotation));
        cameras.extend(manifold::log_so3(&rotation));
        cameras.extend((0..3).map(|axis| a.translation[axis] - b.translation[axis]));
    }
    let points = a.points.iter().zip(&b.points);
    let points = points.flat_map(|(a, b)| (0..3).map(move |axis| a[axis] - b[axis]));
    (cameras, points.collect())
}

/// Relative differences between a driver's first LM iteration and the oracle.
#[derive(Debug)]
struct Agreement {
    camera_step: f64,
    point_step: f64,
    predicted_reduction: f64,
    accepted_cost: f64,
}

impl Agreement {
    fn largest(&self) -> f64 {
        [
            self.camera_step,
            self.point_step,
            self.predicted_reduction,
            self.accepted_cost,
        ]
        .into_iter()
        .fold(0.0, f64::max)
    }
}

/// Compare a driver's one-iteration solve from `initial` to `refined` with the oracle.
fn agreement(
    problem: Problem<'_>,
    initial: &State,
    refined: &State,
    report: &SparseBundleAdjustmentReport,
) -> Agreement {
    agreement_with_roles(problem, initial, refined, report, PointRoles::default())
}

/// [`agreement`] for a step that holds or deactivates the points in `roles`.
fn agreement_with_roles(
    problem: Problem<'_>,
    initial: &State,
    refined: &State,
    report: &SparseBundleAdjustmentReport,
    roles: PointRoles<'_>,
) -> Agreement {
    let counts = (report.iteration_count, report.accepted_step_count);
    assert_eq!(counts, (1, 1), "{report:#?}");
    let oracle = lm_step(problem, initial, report.initial_damping, roles);
    assert!(relative(report.initial_cost, oracle.cost) <= 1e-12);
    let (camera_error, point_error) = chart_difference(refined, &oracle.candidate);
    let (camera_step, point_step) = chart_difference(&oracle.candidate, initial);
    let gain = report
        .last_gain_ratio
        .expect("an accepted step has a gain ratio");
    let predicted_reduction = (report.initial_cost - report.final_cost) / gain;
    // Without free camera coordinates the camera error is absolute.
    let camera_step = norm(&camera_step);
    Agreement {
        camera_step: norm(&camera_error) / if camera_step > 0.0 { camera_step } else { 1.0 },
        point_step: norm(&point_error) / norm(&point_step),
        predicted_reduction: relative(
            predicted_reduction,
            oracle.predicted_reduction + oracle.held_energy,
        ),
        accepted_cost: relative(report.final_cost, oracle.candidate_cost),
    }
}

/// The coordinates a problem holds come back bit for bit: fixed poses and points, the rotation of
/// a translation-only camera and the fixed intrinsic parameters. A fixed baseline keeps its length.
fn assert_held_coordinates(problem: Problem<'_>, initial: &State, refined: &State) {
    let name = problem.name;
    for (camera, (before, after)) in initial.poses.iter().zip(&refined.poses).enumerate() {
        let mask = problem.pose_mask(camera);
        if !mask.rotation() {
            assert_eq!(after.rotation, before.rotation, "{name}: camera {camera}");
        }
        if mask.is_fixed() {
            assert_eq!(
                after.translation, before.translation,
                "{name}: camera {camera}"
            );
        }
    }
    for (point, (before, after)) in initial.points.iter().zip(&refined.points).enumerate() {
        if problem.point_is_fixed(point) {
            assert_eq!(after, before, "{name}: point {point}");
        }
    }
    let values = |camera: &RadialCamera| [camera.focal, camera.k1, camera.k2];
    for (block, (before, after)) in initial
        .intrinsics
        .iter()
        .zip(&refined.intrinsics)
        .enumerate()
    {
        let free = problem.fixed.intrinsic_dimension(block);
        assert_eq!(
            values(after)[free..],
            values(before)[free..],
            "{name}: block {block}"
        );
    }
    if let Some(camera) = problem.baseline_camera() {
        let length = |state: &State| norm(&state.poses[camera].translation);
        assert!(
            relative(length(refined), length(initial)) <= 1e-14,
            "{name}"
        );
    }
}

fn s2_frame(pose: &RelativePose) -> (f64, [f64; 3], [[f64; 3]; 2]) {
    let baseline = norm(&pose.translation);
    let direction = pose.translation.map(|value| value / baseline);
    (baseline, direction, manifold::s2_tangent_basis(&direction))
}

/// A body point seen from a camera mounted by `sensor`: `R_s B + t_s`.
fn mount(sensor: &RelativePose, body: &[f64; 3]) -> [f64; 3] {
    let turned = rotate(&sensor.rotation, body);
    std::array::from_fn(|axis| turned[axis] + sensor.translation[axis])
}

fn relative(value: f64, reference: f64) -> f64 {
    (value - reference).abs() / reference.abs()
}

fn norm(vector: &[f64]) -> f64 {
    vector.iter().map(|value| value * value).sum::<f64>().sqrt()
}

fn dot(left: &[f64; 3], right: &[f64; 3]) -> f64 {
    left.iter()
        .zip(right)
        .map(|(left, right)| left * right)
        .sum()
}

fn cross(left: &[f64; 3], right: &[f64; 3]) -> [f64; 3] {
    [
        left[1] * right[2] - left[2] * right[1],
        left[2] * right[0] - left[0] * right[2],
        left[0] * right[1] - left[1] * right[0],
    ]
}

fn rotate(rotation: &[[f64; 3]; 3], vector: &[f64; 3]) -> [f64; 3] {
    rotation.map(|row| dot(&row, vector))
}

fn transpose(rotation: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    std::array::from_fn(|row| rotation.map(|entries| entries[row]))
}

fn unit(axis: usize) -> [f64; 3] {
    std::array::from_fn(|coordinate| f64::from(u8::from(coordinate == axis)))
}

const CAMERA_TO_GROUP: [usize; 8] = [0, 1, 2, 0, 1, 2, 0, 1];
/// The camera of each view of [`Scene::view_rows`]: one per camera, then camera 1 again, through
/// group 0, and camera 3 again, through group 2, so that cameras 1 and 3 couple with two groups.
const VIEW_POSES: [usize; 10] = [0, 1, 2, 3, 4, 5, 6, 7, 1, 3];
/// The group of each view of [`Scene::view_rows`].
const VIEW_GROUPS: [usize; 10] = [0, 1, 2, 0, 1, 2, 0, 1, 0, 2];

/// The views of [`view_sensor`] in sensor order: the identity first, the sensor of every view
/// seen directly, then one sensor per mounted view.
const SENSOR_VIEWS: [usize; 6] = [0, 1, 4, 5, 8, 9];
/// The sensors of views 8 and 9, free: camera 1 is also seen through the fixed sensor of view 1,
/// and camera 3 directly, so each rig has a reference that fixes its body frame.
const REFERENCED_FREE_SENSORS: [bool; 6] = [false, false, false, false, true, true];

/// The fixed sensor each view of [`Scene::sensor_rows`] is seen through: views 1, 4, 5, 8 and 9
/// are mounted with a small turn and a lever arm of up to 0.2 per axis on their body, the others
/// see it directly. View 5 is camera 5, which the pose masks let only rotate: its chart moves the
/// body point, which the mounting then turns.
fn view_sensor(view: usize) -> RelativePose {
    let (turn, lever) = match view {
        1 => ([0.02, -0.01, 0.015], [0.12, 0.0, 0.01]),
        4 => ([-0.01, 0.02, 0.0], [-0.05, 0.08, 0.0]),
        5 => ([0.01, 0.015, -0.02], [0.09, -0.06, 0.04]),
        8 => ([0.0, 0.03, -0.01], [0.2, 0.05, -0.02]),
        9 => ([0.015, 0.0, 0.02], [-0.1, -0.1, 0.03]),
        _ => return RelativePose::new(manifold::exp_so3(&[0.0; 3]), [0.0; 3]),
    };
    RelativePose::new(manifold::exp_so3(&turn), lever)
}
/// Agreement every first step must reach.
const TOLERANCE: f64 = 1e-9;

/// One truth seen as pixels, bearings and centered radial pixels, a perturbed initial state,
/// and the fixed-block masks, pose masks, noise and priors the cases combine.
struct Scene {
    initial: State,
    pixels: Vec<PixelObservation>,
    bearings: Vec<AngularObservation>,
    centered: Vec<PixelObservation>,
    /// The centered pixels, except group 0's, which are raw pixels through the fixed camera of
    /// `lenses`.
    mixed: Vec<PixelObservation>,
    /// Group 0 seen through a fixed Brown-Conrady camera with unequal focal lengths, `k3` and
    /// tangential distortion; groups 1 and 2 keep their radial lens.
    lenses: Vec<Option<openmvg_core::camera::Camera>>,
    /// The centered pixels with rows that name views: view `c` is camera `c` through its group,
    /// and every third row of cameras 1 and 3 is seen through another group instead, by the views
    /// [`VIEW_POSES`] adds on them.
    view_rows: Vec<PixelObservation>,
    /// The views of `view_rows` seen through [`view_sensor`]: pixels through the fixture camera
    /// and centered pixels through each view's group, at the mounted camera point.
    sensor_pixels: Vec<PixelObservation>,
    /// The bearings of `sensor_pixels` through the fixture camera.
    sensor_bearings: Vec<AngularObservation>,
    sensor_rows: Vec<PixelObservation>,
    /// The sensor of each view of `sensor_rows`: index 0, the identity, for a view seen directly,
    /// the view's own mounting for one of [`SENSOR_VIEWS`].
    view_sensors: Vec<usize>,
    view_cameras: Vec<openmvg_core::camera::Camera>,
    offsets: Vec<usize>,
    cameras: Vec<openmvg_core::camera::Camera>,
    /// The truth seen through `wide_cameras`, the pinhole fixture camera, a fisheye or a spherical
    /// camera by pose, with every other spherical pixel given one turn to the right: the same
    /// pixel, which the residual brings back across the seam.
    wide_pixels: Vec<PixelObservation>,
    wide_cameras: Vec<openmvg_core::camera::Camera>,
    pixel_sigmas: Vec<f64>,
    angular_sigmas: Vec<f64>,
    fixed_cameras: Vec<bool>,
    all_cameras: Vec<bool>,
    fixed_points: Vec<bool>,
    fixed_intrinsics: Vec<bool>,
    all_intrinsics: Vec<bool>,
    masks: Vec<PoseVariables>,
    translation_masks: Vec<PoseVariables>,
    pose_priors: [PosePrior; 1],
    point_priors: [PointPrior; 1],
    intrinsic_priors: [RadialIntrinsicPrior; 1],
}

/// The shared fixture's geometry and tracks are the truth. Its observations are remade with up to
/// 0.3 px of noise per axis and an outlier of (6, −3) px on every eleventh observation, so that no
/// cost is near zero after a step and the robust loss down-weights some residuals.
fn scene() -> Scene {
    let truth = fixture(CAMERA_TO_GROUP.len(), 64, 4);
    let groups = [
        RadialCamera::new(500.0, -0.06, 0.012),
        RadialCamera::new(520.0, 0.04, -0.008),
        RadialCamera::new(480.0, -0.02, 0.004),
    ];
    let fixed_lens = openmvg_core::camera::Camera::try_brown_conrady(
        510.0,
        495.0,
        322.0,
        236.0,
        openmvg_core::camera::RadialDistortion::K1K2K3(-0.05, 0.01, 0.002),
        openmvg_core::camera::TangentialDistortion::P1P2(0.0009, -0.0006),
    )
    .unwrap();
    let spherical_width = 2048_u32;
    let wide_cameras: Vec<_> = (0..CAMERA_TO_GROUP.len())
        .map(|camera| match camera % 3 {
            0 => truth.cameras[camera].clone(),
            1 => openmvg_core::camera::Camera::Fisheye(
                openmvg_core::camera::FisheyeCamera::try_new(
                    openmvg_core::camera::PinholeCamera::try_new(300.0, 302.0, 330.0, 236.0)
                        .unwrap(),
                    openmvg_core::camera::FisheyeDistortion::K1K2K3K4(
                        0.02, -0.003, 0.0004, -0.00002,
                    ),
                )
                .unwrap(),
            ),
            _ => openmvg_core::camera::Camera::Spherical(
                openmvg_core::camera::SphericalCamera::try_new(spherical_width).unwrap(),
            ),
        })
        .collect();
    let (mut pixels, mut bearings, mut centered) = (Vec::new(), Vec::new(), Vec::new());
    let (mut mixed, mut wide_pixels, mut view_rows) = (Vec::new(), Vec::new(), Vec::new());
    let (mut sensor_pixels, mut sensor_bearings, mut sensor_rows) =
        (Vec::new(), Vec::new(), Vec::new());
    for (observation, measured) in truth.observations.iter().enumerate() {
        let camera = measured.camera;
        let point = truth
            .offsets
            .partition_point(|&offset| offset <= observation)
            - 1;
        let seen = transform(&truth.poses[camera], &truth.points[point]);
        let normalized = [seen[0] / seen[2], seen[1] / seen[2]];
        let phase = observation as f64;
        let outlier = if observation % 11 == 5 { 6.0 } else { 0.0 };
        let noise = [
            0.3 * (1.7 * phase + 0.2).sin() + outlier,
            0.3 * (2.3 * phase).cos() - 0.5 * outlier,
        ];
        let pixel = [
            FOCAL[0] * normalized[0] + PRINCIPAL[0] + noise[0],
            FOCAL[1] * normalized[1] + PRINCIPAL[1] + noise[1],
        ];
        pixels.push(PixelObservation::new(camera, pixel));
        let ray = [
            (pixel[0] - PRINCIPAL[0]) / FOCAL[0],
            (pixel[1] - PRINCIPAL[1]) / FOCAL[1],
            1.0,
        ];
        bearings.push(AngularObservation::new(camera, ray));
        let radial = groups[CAMERA_TO_GROUP[camera]];
        let squared = normalized[0] * normalized[0] + normalized[1] * normalized[1];
        let distortion = 1.0 + radial.k1 * squared + radial.k2 * squared * squared;
        let distorted =
            std::array::from_fn(|axis| radial.focal * distortion * normalized[axis] + noise[axis]);
        centered.push(PixelObservation::new(camera, distorted));
        let view = match camera {
            1 if observation % 3 == 0 => 8,
            3 if observation % 3 == 0 => 9,
            _ => camera,
        };
        let lens = groups[VIEW_GROUPS[view]];
        let distortion = 1.0 + lens.k1 * squared + lens.k2 * squared * squared;
        view_rows.push(PixelObservation::new(
            view,
            std::array::from_fn(|axis| lens.focal * distortion * normalized[axis] + noise[axis]),
        ));
        let mounted = transform(&view_sensor(view), &seen);
        let mounted_normalized = [mounted[0] / mounted[2], mounted[1] / mounted[2]];
        let sensor_pixel = std::array::from_fn(|axis| {
            FOCAL[axis] * mounted_normalized[axis] + PRINCIPAL[axis] + noise[axis]
        });
        sensor_pixels.push(PixelObservation::new(view, sensor_pixel));
        sensor_bearings.push(AngularObservation::new(
            view,
            [
                (sensor_pixel[0] - PRINCIPAL[0]) / FOCAL[0],
                (sensor_pixel[1] - PRINCIPAL[1]) / FOCAL[1],
                1.0,
            ],
        ));
        let mounted_squared = mounted_normalized[0] * mounted_normalized[0]
            + mounted_normalized[1] * mounted_normalized[1];
        let mounted_distortion =
            1.0 + lens.k1 * mounted_squared + lens.k2 * mounted_squared * mounted_squared;
        sensor_rows.push(PixelObservation::new(
            view,
            std::array::from_fn(|axis| {
                lens.focal * mounted_distortion * mounted_normalized[axis] + noise[axis]
            }),
        ));
        let seen_through_lens = if CAMERA_TO_GROUP[camera] == 0 {
            let raw = openmvg_core::camera::CameraModel::project(
                &fixed_lens,
                &nalgebra::Vector3::from(seen),
            )
            .unwrap();
            [raw.x + noise[0], raw.y + noise[1]]
        } else {
            distorted
        };
        mixed.push(PixelObservation::new(camera, seen_through_lens));
        let wide = openmvg_core::camera::CameraModel::project(
            &wide_cameras[camera],
            &nalgebra::Vector3::from(seen),
        )
        .unwrap();
        let turn = match wide_cameras[camera] {
            openmvg_core::camera::Camera::Spherical(_) if observation % 2 == 0 => {
                f64::from(spherical_width)
            }
            _ => 0.0,
        };
        wide_pixels.push(PixelObservation::new(
            camera,
            [wide.x + noise[0] + turn, wide.y + noise[1]],
        ));
    }
    let poses = truth.poses.iter().enumerate().map(|(camera, pose)| {
        let phase = camera as f64;
        let update = manifold::exp_so3(&[0.002 * phase.sin(), -0.0015 * phase.cos(), 0.001]);
        let translation =
            std::array::from_fn(|axis| pose.translation[axis] + 0.01 * (phase + axis as f64).cos());
        match camera {
            0 => *pose,
            _ => RelativePose::new(manifold::mat_mul(&update, &pose.rotation), translation),
        }
    });
    let points = truth.points.iter().enumerate().map(|(point, position)| {
        let phase = 0.7 * point as f64;
        std::array::from_fn(|axis| position[axis] + 0.01 * (phase + 1.3 * axis as f64).sin())
    });
    let intrinsics = groups
        .iter()
        .map(|camera| RadialCamera::new(1.02 * camera.focal, camera.k1 + 0.02, camera.k2));
    let sigmas =
        (0..truth.observations.len()).map(|observation| 1.0 + 0.5 * (observation as f64).sin());
    let sigmas: Vec<f64> = sigmas.collect();
    let cameras = CAMERA_TO_GROUP.len();
    let rotation_only = PoseVariables::FIXED.with_rotation(true);
    let translation_only = PoseVariables::FIXED.with_translation(true);
    // A lower-triangular square-root information couples the coordinates of each prior.
    let lower = |diagonal: f64, row: usize, column: usize| {
        diagonal * [0.0, 0.1, 1.0][usize::from(row >= column) + usize::from(row == column)]
    };
    Scene {
        initial: State {
            poses: poses.collect(),
            points: points.collect(),
            intrinsics: intrinsics.collect(),
            sensors: SENSOR_VIEWS.iter().map(|&view| view_sensor(view)).collect(),
        },
        pixels,
        bearings,
        centered,
        mixed,
        lenses: vec![Some(fixed_lens), None, None],
        view_rows,
        sensor_pixels,
        sensor_bearings,
        sensor_rows,
        view_sensors: (0..VIEW_POSES.len())
            .map(|view| {
                SENSOR_VIEWS
                    .iter()
                    .position(|&mounted| mounted == view)
                    .unwrap_or(0)
            })
            .collect(),
        view_cameras: VIEW_POSES
            .iter()
            .map(|&camera| truth.cameras[camera].clone())
            .collect(),
        offsets: truth.offsets,
        cameras: truth.cameras,
        wide_pixels,
        wide_cameras,
        angular_sigmas: sigmas.iter().map(|sigma| 2e-3 * sigma).collect(),
        pixel_sigmas: sigmas,
        fixed_cameras: (0..cameras).map(|camera| camera == 3).collect(),
        all_cameras: vec![true; cameras],
        fixed_points: (0..truth.points.len())
            .map(|point| point == 0 || point == 5)
            .collect(),
        fixed_intrinsics: vec![true, false, false],
        all_intrinsics: vec![true; groups.len()],
        masks: vec![
            PoseVariables::FIXED,
            PoseVariables::FREE,
            rotation_only,
            translation_only,
            PoseVariables::FREE,
            rotation_only,
            PoseVariables::FREE,
            translation_only,
        ],
        translation_masks: (0..cameras)
            .map(|camera| {
                if camera == 0 {
                    PoseVariables::FIXED
                } else {
                    translation_only
                }
            })
            .collect(),
        pose_priors: [PosePrior {
            camera: 4,
            mean: truth.poses[4],
            sqrt_information: std::array::from_fn(|row| {
                std::array::from_fn(|column| lower(if row < 3 { 300.0 } else { 30.0 }, row, column))
            }),
        }],
        point_priors: [PointPrior {
            point: 1,
            mean: truth.points[1],
            sqrt_information: std::array::from_fn(|row| {
                std::array::from_fn(|column| lower(20.0, row, column))
            }),
        }],
        intrinsic_priors: [RadialIntrinsicPrior {
            intrinsic: 1,
            focal: groups[1].focal,
            k1: groups[1].k1,
            k2: groups[1].k2,
            sqrt_information: std::array::from_fn(|row| {
                std::array::from_fn(|column| lower([20.0, 50.0, 50.0][row], row, column))
            }),
        }],
    }
}

impl Scene {
    fn calibrated_initial(&self) -> State {
        State {
            intrinsics: Vec::new(),
            ..self.initial.clone()
        }
    }

    fn priors(&self, intrinsics: bool) -> BundleAdjustmentPriors<'_> {
        BundleAdjustmentPriors {
            poses: &self.pose_priors,
            points: &self.point_priors,
            intrinsics: if intrinsics {
                &self.intrinsic_priors[..]
            } else {
                &[]
            },
        }
    }

    /// Uniform poses, the free gauge, no fixed block or prior, L2 and unit noise.
    fn problem<'a>(name: &'static str, measurements: Measurements<'a>) -> Problem<'a> {
        Problem {
            name,
            measurements,
            poses: Poses::Uniform(CameraPoseVariables::RotationAndTranslation),
            gauge: ScaleGauge::Free,
            fixed: FixedVariableBlocks::NONE,
            free_sensors: &[],
            priors: BundleAdjustmentPriors::NONE,
            loss: Loss::L2,
            noise: NoiseModel::Unit,
        }
    }

    /// Pixel and angular problems over gauges, fixed blocks, priors, per-observation noise,
    /// structure only, translation only and pose masks, and pixels through fisheye and spherical
    /// cameras last.
    fn calibrated_problems(&self) -> Vec<Problem<'_>> {
        let pixel = Self::problem(
            "pixel",
            Measurements::Calibrated(MultiViewMeasurements::FixedPerspective {
                observations: &self.pixels,
                point_offsets: &self.offsets,
                cameras: &self.cameras,
            }),
        );
        let angular = Problem {
            noise: NoiseModel::isotropic(2e-3),
            ..Self::problem(
                "angular",
                Measurements::Calibrated(MultiViewMeasurements::Angular {
                    observations: &self.bearings,
                    point_offsets: &self.offsets,
                }),
            )
        };
        let wide = Self::problem(
            "pixel, fisheye and spherical cameras",
            Measurements::Calibrated(MultiViewMeasurements::FixedPerspective {
                observations: &self.wide_pixels,
                point_offsets: &self.offsets,
                cameras: &self.wide_cameras,
            }),
        );
        let fixed = FixedVariableBlocks {
            camera_poses: &self.fixed_cameras,
            points: &self.fixed_points,
            ..FixedVariableBlocks::NONE
        };
        let baseline = ScaleGauge::FixedBaseline { camera: 2 };
        let translation_only = Poses::Uniform(CameraPoseVariables::TranslationOnly);
        let mounted = Self::problem(
            "pixel, views through fixed sensors",
            Measurements::Calibrated(MultiViewMeasurements::FixedPerspectiveViews {
                observations: &self.sensor_pixels,
                point_offsets: &self.offsets,
                cameras: &self.view_cameras,
                view_poses: &VIEW_POSES,
                view_sensors: &self.view_sensors,
            }),
        );
        let mounted_angular = Problem {
            noise: NoiseModel::isotropic(2e-3),
            ..Self::problem(
                "angular, views through fixed sensors",
                Measurements::Calibrated(MultiViewMeasurements::AngularViews {
                    observations: &self.sensor_bearings,
                    point_offsets: &self.offsets,
                    view_poses: &VIEW_POSES,
                    view_sensors: &self.view_sensors,
                }),
            )
        };
        with_losses(&[
            pixel,
            Problem {
                name: "pixel, fixed baseline",
                gauge: baseline,
                ..pixel
            },
            angular,
            Problem {
                name: "pixel, fixed blocks, priors, per-observation noise, fixed baseline",
                gauge: baseline,
                fixed,
                priors: self.priors(false),
                noise: NoiseModel::PerObservation {
                    standard_deviations: &self.pixel_sigmas,
                },
                ..pixel
            },
            Problem {
                name: "angular, fixed blocks, priors, per-observation noise",
                fixed,
                priors: self.priors(false),
                noise: NoiseModel::PerObservation {
                    standard_deviations: &self.angular_sigmas,
                },
                ..angular
            },
            Problem {
                name: "pixel, structure only",
                fixed: FixedVariableBlocks {
                    camera_poses: &self.all_cameras,
                    ..FixedVariableBlocks::NONE
                },
                ..pixel
            },
            Problem {
                name: "pixel, translation only, priors",
                poses: translation_only,
                priors: self.priors(false),
                ..pixel
            },
            Problem {
                name: "pixel, translation only, fixed baseline",
                poses: translation_only,
                gauge: baseline,
                ..pixel
            },
            Problem {
                name: "pixel, pose masks, fixed points, priors",
                poses: Poses::Masks(&self.masks),
                fixed: FixedVariableBlocks {
                    points: &self.fixed_points,
                    ..FixedVariableBlocks::NONE
                },
                priors: self.priors(false),
                ..pixel
            },
            Problem {
                name: "pixel, pose masks, fixed baseline on a translation-only camera",
                poses: Poses::Masks(&self.masks),
                gauge: ScaleGauge::FixedBaseline { camera: 3 },
                ..pixel
            },
            Problem {
                name: "angular, translation masks, fixed baseline",
                poses: Poses::Masks(&self.translation_masks),
                gauge: ScaleGauge::FixedBaseline { camera: 1 },
                ..angular
            },
            wide,
            Problem {
                name: "pixel, fisheye and spherical cameras, pose masks, per-observation noise, \
                       fixed baseline",
                poses: Poses::Masks(&self.masks),
                gauge: baseline,
                noise: NoiseModel::PerObservation {
                    standard_deviations: &self.pixel_sigmas,
                },
                ..wide
            },
            mounted,
            Problem {
                name: "pixel, views through fixed sensors, pose masks, fixed baseline",
                poses: Poses::Masks(&self.masks),
                gauge: baseline,
                ..mounted
            },
            Problem {
                name: "pixel, views through fixed sensors, translation only, fixed baseline",
                poses: translation_only,
                gauge: baseline,
                ..mounted
            },
            mounted_angular,
            Problem {
                name: "angular, views through fixed sensors, translation masks, fixed blocks, \
                       fixed baseline",
                poses: Poses::Masks(&self.translation_masks),
                gauge: ScaleGauge::FixedBaseline { camera: 1 },
                fixed,
                ..mounted_angular
            },
        ])
    }

    /// The views through sensors with free sensors: the two whose rig a fixed sensor or a view
    /// seen directly references, on pixels and bearings, with pose masks (a rotation-only camera
    /// among them) and a fixed baseline; then every mounting free.
    fn free_sensor_problems(&self) -> Vec<Problem<'_>> {
        let calibrated = self.calibrated_problems();
        let mounted = |name: &str| {
            *calibrated
                .iter()
                .find(|problem| problem.name == name && problem.loss == Loss::L2)
                .expect("listed")
        };
        let pixel = mounted("pixel, views through fixed sensors");
        let masked = mounted("pixel, views through fixed sensors, pose masks, fixed baseline");
        let angular = mounted("angular, views through fixed sensors");
        with_losses(&[
            Problem {
                name: "pixel, free sensors",
                free_sensors: &REFERENCED_FREE_SENSORS,
                ..pixel
            },
            Problem {
                name: "pixel, free sensors, pose masks, fixed baseline",
                free_sensors: &REFERENCED_FREE_SENSORS,
                ..masked
            },
            Problem {
                name: "angular, free sensors",
                free_sensors: &REFERENCED_FREE_SENSORS,
                ..angular
            },
            Problem {
                name: "pixel, every sensor free but the identity, pose masks",
                free_sensors: &[false, true, true, true, true, true],
                ..masked
            },
        ])
    }

    /// The grouped problem of views through sensors with the referenced sensors free, on pose
    /// masks and on uniform charts, with a fixed baseline.
    fn self_calibrating_free_sensor_problems(&self) -> Vec<Problem<'_>> {
        let mounted = *self
            .radial_problems()
            .iter()
            .find(|problem| {
                problem.name == "grouped, views through fixed sensors, pose masks, fixed baseline"
                    && problem.loss == Loss::L2
            })
            .expect("listed");
        with_losses(&[
            Problem {
                name: "grouped, free sensors, pose masks, fixed baseline",
                free_sensors: &REFERENCED_FREE_SENSORS,
                ..mounted
            },
            Problem {
                name: "grouped, free sensors, fixed baseline",
                poses: Poses::Uniform(CameraPoseVariables::RotationAndTranslation),
                free_sensors: &REFERENCED_FREE_SENSORS,
                ..mounted
            },
        ])
    }

    /// Grouped radial problems over gauges, fixed blocks, priors, per-observation noise,
    /// partially free intrinsics, structure only, a group seen through a fixed camera, and pose
    /// masks.
    fn radial_problems(&self) -> Vec<Problem<'_>> {
        let measurements = SelfCalibratingMeasurements::new(&self.centered, &self.offsets);
        let mixed = SelfCalibratingMeasurements::new(&self.mixed, &self.offsets)
            .with_fixed_lenses(&self.lenses);
        let grouped = Self::problem(
            "grouped",
            Measurements::Radial(measurements, &CAMERA_TO_GROUP),
        );
        let views = SelfCalibratingMeasurements::new(&self.view_rows, &self.offsets)
            .with_view_poses(&VIEW_POSES);
        let mounted = SelfCalibratingMeasurements::new(&self.sensor_rows, &self.offsets)
            .with_view_poses(&VIEW_POSES)
            .with_view_sensors(&self.view_sensors);
        let baseline = ScaleGauge::FixedBaseline { camera: 2 };
        with_losses(&[
            grouped,
            Problem {
                name: "grouped, fixed baseline",
                gauge: baseline,
                ..grouped
            },
            Problem {
                name: "grouped, fixed blocks, priors, per-observation noise, fixed baseline",
                gauge: baseline,
                fixed: FixedVariableBlocks {
                    camera_poses: &self.fixed_cameras,
                    points: &self.fixed_points,
                    intrinsics: &self.fixed_intrinsics,
                    intrinsic_dimensions: &[],
                },
                priors: self.priors(true),
                noise: NoiseModel::PerObservation {
                    standard_deviations: &self.pixel_sigmas,
                },
                ..grouped
            },
            Problem {
                name: "grouped, partially free intrinsics, priors",
                fixed: FixedVariableBlocks {
                    intrinsic_dimensions: &[1, 2, 3],
                    ..FixedVariableBlocks::NONE
                },
                priors: self.priors(true),
                ..grouped
            },
            Problem {
                name: "grouped, structure only",
                fixed: FixedVariableBlocks {
                    camera_poses: &self.all_cameras,
                    intrinsics: &self.all_intrinsics,
                    ..FixedVariableBlocks::NONE
                },
                ..grouped
            },
            Problem {
                name: "grouped, mixed lenses, priors, per-observation noise, fixed baseline",
                measurements: Measurements::Radial(mixed, &CAMERA_TO_GROUP),
                gauge: baseline,
                fixed: FixedVariableBlocks {
                    intrinsics: &self.fixed_intrinsics,
                    ..FixedVariableBlocks::NONE
                },
                priors: self.priors(true),
                noise: NoiseModel::PerObservation {
                    standard_deviations: &self.pixel_sigmas,
                },
                ..grouped
            },
            Problem {
                name: "grouped, pose masks, fixed points, priors",
                poses: Poses::Masks(&self.masks),
                fixed: FixedVariableBlocks {
                    points: &self.fixed_points,
                    ..FixedVariableBlocks::NONE
                },
                priors: self.priors(true),
                ..grouped
            },
            Problem {
                name: "grouped, pose masks, partially free intrinsics, fixed baseline on a translation-only camera",
                poses: Poses::Masks(&self.masks),
                gauge: ScaleGauge::FixedBaseline { camera: 3 },
                fixed: FixedVariableBlocks {
                    intrinsic_dimensions: &[1, 2, 3],
                    ..FixedVariableBlocks::NONE
                },
                ..grouped
            },
            Problem {
                name: "grouped, views that share cameras, fixed blocks, fixed baseline",
                measurements: Measurements::Radial(views, &VIEW_GROUPS),
                gauge: baseline,
                fixed: FixedVariableBlocks {
                    camera_poses: &self.fixed_cameras,
                    points: &self.fixed_points,
                    ..FixedVariableBlocks::NONE
                },
                ..grouped
            },
            Problem {
                name: "grouped, views that share cameras, pose masks, partially free intrinsics",
                measurements: Measurements::Radial(views, &VIEW_GROUPS),
                poses: Poses::Masks(&self.masks),
                fixed: FixedVariableBlocks {
                    intrinsic_dimensions: &[1, 2, 3],
                    ..FixedVariableBlocks::NONE
                },
                ..grouped
            },
            Problem {
                name: "grouped, views through fixed sensors, pose masks, fixed baseline",
                measurements: Measurements::Radial(mounted, &VIEW_GROUPS),
                poses: Poses::Masks(&self.masks),
                gauge: baseline,
                ..grouped
            },
            Problem {
                name: "grouped, translation masks, fixed points",
                poses: Poses::Masks(&self.translation_masks),
                fixed: FixedVariableBlocks {
                    points: &self.fixed_points,
                    ..FixedVariableBlocks::NONE
                },
                ..grouped
            },
        ])
    }
}

fn with_losses<'a>(problems: &[Problem<'a>]) -> Vec<Problem<'a>> {
    let losses = [Loss::L2, Loss::Cauchy { scale: 1.0 }];
    let problems = problems
        .iter()
        .flat_map(|&problem| losses.map(|loss| Problem { loss, ..problem }));
    problems.collect()
}

/// A sparse camera solve. Retained PCG runs to a relative residual of 1e-13 without a direct
/// fallback, so the step is the PCG step and agrees with the exact one.
#[derive(Clone, Copy, Debug)]
enum Solve {
    Direct(DirectSchurAssembly),
    /// Calibrated only.
    DirectRecomputingPoints,
    Iterative(RetainedSchurMatvec),
    /// Retained PCG stopped after one iteration short of its 1e-14 residual, so the step is the
    /// exact fallback's, from the system the operator materializes.
    IterativeFallback(RetainedSchurMatvec),
    /// [`Self::IterativeFallback`] without the exact rank certificate, so the workspace builds
    /// its direct storage at the fallback, not at construction.
    LazyFallback(RetainedSchurMatvec),
}

/// One iteration of the problem's sparse driver from `initial`.
fn first_iteration(
    problem: Problem<'_>,
    initial: &State,
    solve: Solve,
) -> (State, SparseBundleAdjustmentReport) {
    // PCG must reach its 1e-13 residual within its iteration bound, which the self-calibrating
    // scene misses from the default damping, so the iterative solves start better conditioned;
    // the oracle reads the damping from the report.
    first_iteration_with_iterative_damping(problem, initial, solve, 1e-1)
}

/// [`first_iteration`], with iterative solves starting from `iterative_damping`.
fn first_iteration_with_iterative_damping(
    problem: Problem<'_>,
    initial: &State,
    solve: Solve,
    iterative_damping: f64,
) -> (State, SparseBundleAdjustmentReport) {
    let options = Options {
        loss: problem.loss,
        ..Options::l2(1)
    };
    let pcg = |matvec| {
        let options = IterativeSchurOptions::new().with_matvec(matvec);
        match solve {
            Solve::IterativeFallback(_) => options
                .with_maximum_iterations(1)
                .with_relative_tolerance(1e-14),
            Solve::LazyFallback(_) => options
                .with_maximum_iterations(1)
                .with_relative_tolerance(1e-14)
                .with_exact_camera_rank_diagnostics(false),
            _ => options
                .with_relative_tolerance(1e-13)
                .with_direct_fallback(false),
        }
    };
    let damped = |workspace: SparseWorkspace| match solve {
        Solve::Iterative(_) => workspace.with_initial_damping(iterative_damping),
        Solve::Direct(_)
        | Solve::DirectRecomputingPoints
        | Solve::IterativeFallback(_)
        | Solve::LazyFallback(_) => workspace,
    };
    let Problem {
        gauge,
        fixed,
        priors,
        noise,
        ..
    } = problem;
    let (cameras, groups) = (initial.poses.len(), initial.intrinsics.len());
    let mut refined = initial.clone();
    let State {
        poses,
        points,
        intrinsics,
        sensors,
    } = &mut refined;
    let report = match problem.measurements {
        Measurements::Calibrated(measurements) => {
            let workspace_options = match solve {
                Solve::Direct(assembly) => SparseWorkspaceOptions::direct_with_assembly(
                    SparsePointBackSubstitution::Cached,
                    assembly,
                ),
                Solve::DirectRecomputingPoints => SparseWorkspaceOptions::direct_with_assembly(
                    SparsePointBackSubstitution::Recompute,
                    DirectSchurAssembly::Serial,
                ),
                Solve::Iterative(matvec)
                | Solve::IterativeFallback(matvec)
                | Solve::LazyFallback(matvec) => {
                    SparseWorkspaceOptions::iterative_schur(pcg(matvec))
                }
            };
            let mut workspace = match problem.poses {
                Poses::Uniform(variables) => SparseWorkspace::try_new(
                    SparseTopology::calibrated_with_pose_variables(
                        cameras,
                        measurements,
                        gauge,
                        variables,
                    )
                    .with_fixed_blocks(fixed)
                    .with_free_sensors(problem.free_sensors),
                    workspace_options,
                ),
                Poses::Masks(masks) => SparseWorkspace::try_new(
                    SparseTopology::calibrated_with_pose_masks(cameras, measurements, gauge, masks)
                        .with_fixed_blocks(fixed)
                        .with_free_sensors(problem.free_sensors),
                    workspace_options,
                ),
            }
            .map(damped)
            .expect("the scene topology is valid");
            refine_ba_multi_view_sparse_with_factors(
                poses,
                points,
                sensors,
                measurements,
                gauge,
                fixed,
                priors,
                &mut workspace,
                options,
                noise,
            )
        }
        Measurements::Radial(measurements, camera_to_group) => {
            let workspace_options = match solve {
                Solve::Direct(assembly) => SparseWorkspaceOptions::direct_with_assembly(
                    SparsePointBackSubstitution::Cached,
                    assembly,
                ),
                Solve::DirectRecomputingPoints => unreachable!("calibrated only"),
                Solve::Iterative(matvec)
                | Solve::IterativeFallback(matvec)
                | Solve::LazyFallback(matvec) => {
                    SparseWorkspaceOptions::iterative_schur(pcg(matvec))
                }
            };
            let topology = match problem.poses {
                Poses::Uniform(_) => {
                    SparseTopology::grouped(cameras, groups, camera_to_group, measurements, gauge)
                }
                Poses::Masks(masks) => SparseTopology::grouped_with_pose_masks(
                    cameras,
                    groups,
                    camera_to_group,
                    measurements,
                    gauge,
                    masks,
                ),
            };
            let mut workspace = SparseWorkspace::try_new(
                topology
                    .with_fixed_blocks(fixed)
                    .with_free_sensors(problem.free_sensors),
                workspace_options,
            )
            .map(damped)
            .expect("the scene topology is valid");
            refine_ba_multi_view_self_calibrating_grouped_sparse_with_factors(
                poses,
                points,
                sensors,
                intrinsics,
                camera_to_group,
                measurements,
                gauge,
                fixed,
                priors,
                &mut workspace,
                options,
                noise,
            )
        }
    }
    .expect("the scene is a valid problem");
    let retained = usize::from(matches!(solve, Solve::Iterative(_)));
    assert_eq!(report.retained_camera_steps, retained, "{report:#?}");
    let fallback = usize::from(matches!(
        solve,
        Solve::IterativeFallback(_) | Solve::LazyFallback(_)
    ));
    assert_eq!(report.direct_fallback_steps, fallback, "{report:#?}");
    (refined, report)
}

/// Check the first iteration of every problem under every solve; return the largest difference.
/// A problem without free camera coordinates has no PCG solve.
fn assert_first_steps_agree(problems: &[Problem<'_>], initial: &State, solves: &[Solve]) -> f64 {
    let mut largest = 0.0_f64;
    for &problem in problems {
        let columns = problem.columns(initial);
        let camera_free = columns
            .poses
            .iter()
            .chain(&columns.intrinsics)
            .chain(&columns.sensors)
            .any(Option::is_some);
        for &solve in solves {
            if !camera_free
                && matches!(
                    solve,
                    Solve::Iterative(_) | Solve::IterativeFallback(_) | Solve::LazyFallback(_)
                )
            {
                continue;
            }
            let (refined, report) = first_iteration(problem, initial, solve);
            assert_held_coordinates(problem, initial, &refined);
            let agreement = agreement(problem, initial, &refined, &report);
            let (name, loss) = (problem.name, problem.loss);
            assert!(
                agreement.largest() <= TOLERANCE,
                "{name}, {loss:?}, {solve:?}: {agreement:?}"
            );
            largest = largest.max(agreement.largest());
        }
    }
    largest
}

const ITERATIVE: [Solve; 4] = [
    Solve::Iterative(RetainedSchurMatvec::Fused),
    Solve::Iterative(RetainedSchurMatvec::Recomputed),
    Solve::Iterative(RetainedSchurMatvec::RecomputedParallel { threads: 3 }),
    Solve::Iterative(RetainedSchurMatvec::PointMajorParallel { threads: 3 }),
];

/// Direct solves of either kind, and the retained operators self-calibration supports.
const RADIAL_SOLVES: [Solve; 5] = [
    Solve::Direct(DirectSchurAssembly::Serial),
    Solve::Direct(DirectSchurAssembly::Parallel { threads: 3 }),
    ITERATIVE[0],
    ITERATIVE[1],
    ITERATIVE[3],
];

/// The chart Jacobian is the derivative of the residuals along the chart, and its gradient that
/// of the cost.
#[test]
fn oracle_jacobian_matches_finite_differences_of_the_chart() {
    let scene = scene();
    let calibrated = scene.calibrated_initial();
    let problems = scene
        .calibrated_problems()
        .into_iter()
        .chain(scene.free_sensor_problems())
        .map(|problem| (problem, &calibrated));
    let radial = scene
        .radial_problems()
        .into_iter()
        .chain(scene.self_calibrating_free_sensor_problems())
        .map(|problem| (problem, &scene.initial));
    for (problem, state) in problems.chain(radial) {
        let (residual, _, jacobian) = evaluate(problem, state, true);
        let jacobian = jacobian.expect("requested");
        let direction = DVector::from_fn(jacobian.ncols(), |index, _| {
            1e-3 * (0.37 * index as f64 + 0.1).sin()
        });
        let step = 1e-4;
        let at = |sign: f64| {
            let moved = problem.retract(state, (sign * step * &direction).as_slice());
            evaluate(problem, &moved, false)
        };
        let ((forward, forward_cost, _), (backward, backward_cost, _)) = (at(1.0), at(-1.0));
        let slope = (forward_cost - backward_cost) / (2.0 * step);
        let gradient = (jacobian.transpose() * &residual).dot(&direction);
        let name = problem.name;
        assert!(
            relative(slope, gradient) < 1e-6,
            "{name}: {slope} vs {gradient}"
        );
        if problem.loss == Loss::L2 {
            // Constant weights: the residuals themselves are linearized.
            let linear = &jacobian * &direction;
            let error = ((forward - backward) / (2.0 * step) - &linear).norm() / linear.norm();
            assert!(error < 1e-6, "{name}: {error:e}");
        }
    }
}

#[test]
fn calibrated_direct_first_step_matches_the_oracle() {
    let scene = scene();
    let solves = [
        Solve::Direct(DirectSchurAssembly::Serial),
        Solve::Direct(DirectSchurAssembly::Parallel { threads: 3 }),
        Solve::DirectRecomputingPoints,
    ];
    let problems = scene.calibrated_problems();
    let largest = assert_first_steps_agree(&problems, &scene.calibrated_initial(), &solves);
    eprintln!("calibrated direct: largest relative difference {largest:e}");
}

/// Free sensors on the direct solves: the sensor blocks, their third run per observation and
/// their retraction take the oracle's first step.
#[test]
fn free_sensor_first_step_matches_the_oracle() {
    let scene = scene();
    let solves = [
        Solve::Direct(DirectSchurAssembly::Serial),
        Solve::Direct(DirectSchurAssembly::Parallel { threads: 3 }),
        Solve::DirectRecomputingPoints,
    ];
    let problems = scene.free_sensor_problems();
    let largest = assert_first_steps_agree(&problems, &scene.calibrated_initial(), &solves);
    eprintln!("free sensors: largest relative difference {largest:e}");
}

/// Free sensors on the retained solves: the sensor blocks and edges of the operator, its block
/// Jacobi and coarse space, on every matvec, take the oracle's first step.
#[test]
fn free_sensor_iterative_first_step_matches_the_oracle() {
    let scene = scene();
    let problems = scene.free_sensor_problems();
    let largest = assert_first_steps_agree(&problems, &scene.calibrated_initial(), &ITERATIVE);
    eprintln!("free sensors iterative: largest relative difference {largest:e}");
}

/// Free sensors on the exact fallback of the retained solves: the system each operator
/// materializes, with its sensor blocks and edges, takes the oracle's first step.
#[test]
fn free_sensor_fallback_first_step_matches_the_oracle() {
    let scene = scene();
    let problems = scene.free_sensor_problems();
    let solves = ITERATIVE.map(|solve| match solve {
        Solve::Iterative(matvec) => Solve::IterativeFallback(matvec),
        other => other,
    });
    let largest = assert_first_steps_agree(&problems, &scene.calibrated_initial(), &solves);
    eprintln!("free sensors fallback: largest relative difference {largest:e}");
}

/// Free sensors on the exact fallback of retained solves without the rank certificate: the
/// direct storage the fallback builds holds the sensor blocks, for calibrated and
/// self-calibrating rigs alike.
#[test]
fn free_sensor_lazy_fallback_first_step_matches_the_oracle() {
    let scene = scene();
    let solves = ITERATIVE.map(|solve| match solve {
        Solve::Iterative(matvec) => Solve::LazyFallback(matvec),
        other => other,
    });
    let calibrated = assert_first_steps_agree(
        &scene.free_sensor_problems(),
        &scene.calibrated_initial(),
        &solves,
    );
    let self_calibrating = assert_first_steps_agree(
        &scene.self_calibrating_free_sensor_problems(),
        &scene.initial,
        &[solves[0], solves[1], solves[3]],
    );
    eprintln!(
        "free sensors lazy fallback: largest relative difference {:e}",
        calibrated.max(self_calibrating)
    );
}

#[test]
fn calibrated_iterative_first_step_matches_the_oracle() {
    let scene = scene();
    let problems = scene.calibrated_problems();
    let largest = assert_first_steps_agree(&problems, &scene.calibrated_initial(), &ITERATIVE);
    eprintln!("calibrated iterative: largest relative difference {largest:e}");
}

#[test]
fn self_calibrating_first_step_matches_the_oracle() {
    let scene = scene();
    let largest =
        assert_first_steps_agree(&scene.radial_problems(), &scene.initial, &RADIAL_SOLVES);
    eprintln!("self-calibrating: largest relative difference {largest:e}");
}

/// Self-calibration through free sensors: the sensor and intrinsic blocks of one observation,
/// with its pose, on the direct and retained solves, take the oracle's first step.
#[test]
fn self_calibrating_free_sensor_first_step_matches_the_oracle() {
    let scene = scene();
    let largest = assert_first_steps_agree(
        &scene.self_calibrating_free_sensor_problems(),
        &scene.initial,
        &RADIAL_SOLVES,
    );
    eprintln!("self-calibrating free sensors: largest relative difference {largest:e}");
}

/// From a far start, where camera 4 sits 4 off along x at a depth of about 4, the camera step
/// bound shrinks the first step of both kinds under a Cauchy loss, and of a calibrated
/// fixed-baseline solve under L2; the shrunk step, the point steps that follow it, its prediction
/// and its cost still match the oracle's.
#[test]
fn a_bounded_first_step_matches_the_oracle() {
    let scene = scene();
    let far = |state: &State| {
        let mut state = state.clone();
        state.poses[4].translation[0] += 4.0;
        state
    };
    let (calibrated, radial) = (far(&scene.calibrated_initial()), far(&scene.initial));
    let calibrated_problems = &scene.calibrated_problems()[1..4];
    let radial_problems = scene.radial_problems();
    let radial_problems = [radial_problems[1], radial_problems[3]];
    for (problems, initial) in [
        (calibrated_problems, &calibrated),
        (&radial_problems, &radial),
    ] {
        for &problem in problems {
            let step = lm_step(problem, initial, 1e-4, PointRoles::default());
            assert!(
                step.step_factor < 0.9,
                "{}: {}",
                problem.name,
                step.step_factor
            );
        }
    }
    let mut calibrated_solves = vec![Solve::Direct(DirectSchurAssembly::Serial)];
    calibrated_solves.extend(ITERATIVE);
    let largest =
        assert_first_steps_agree(calibrated_problems, &calibrated, &calibrated_solves).max(
            assert_first_steps_agree(&radial_problems, &radial, &RADIAL_SOLVES),
        );
    eprintln!("bounded first steps: largest relative difference {largest:e}");
}

/// A fixed baseline keeps the length it starts with: every retraction puts the baseline camera at
/// that distance again, so more than 100 iterations end within one ulp of it, where a length read
/// from each iterate would accumulate rounding.
#[test]
fn a_fixed_baseline_keeps_its_start_length_through_a_long_solve() {
    let scene = scene();
    let problem = scene.calibrated_problems()[2];
    let Measurements::Calibrated(measurements) = problem.measurements else {
        unreachable!("a calibrated problem");
    };
    let camera = problem.baseline_camera().expect("a fixed baseline");
    let initial = scene.calibrated_initial();
    let (mut poses, mut points) = (initial.poses.clone(), initial.points);
    let mut workspace = SparseWorkspace::try_new(
        SparseTopology::calibrated(poses.len(), measurements, problem.gauge),
        SparseWorkspaceOptions::default(),
    )
    .expect("the scene topology is valid");
    let rho0 = norm(&poses[camera].translation);
    let report = refine_ba_multi_view_sparse(
        &mut poses,
        &mut points,
        measurements,
        problem.gauge,
        &mut workspace,
        Options::l2(200),
        NoiseModel::Unit,
    )
    .expect("the scene is a valid problem");
    assert!(report.iteration_count > 100, "{report:#?}");
    let drift = (norm(&poses[camera].translation) - rho0).abs();
    assert!(drift <= rho0 * f64::EPSILON, "{drift:e}");
}

/// The scene with one more point, seen by cameras 1 and 2, whose camera-2 observation sits where
/// a point at a third of its depth along camera 1's ray projects. Its Gauss-Newton step overshoots
/// behind both cameras, so the candidate rule holds it in place.
struct HeldPointScene {
    /// With the scene's radial intrinsics; a calibrated problem ignores them.
    initial: State,
    pixels: Vec<PixelObservation>,
    centered: Vec<PixelObservation>,
    offsets: Vec<usize>,
    cameras: Vec<openmvg_core::camera::Camera>,
    held: usize,
}

fn held_point_scene() -> HeldPointScene {
    let scene = scene();
    let mut initial = scene.initial.clone();
    let (mut pixels, mut centered) = (scene.pixels.clone(), scene.centered.clone());
    let mut offsets = scene.offsets.clone();
    let held = initial.points.len();
    let point = [0.12, -0.05, 4.0];
    let pose = initial.poses[1];
    let center: [f64; 3] = std::array::from_fn(|axis| {
        -(0..3)
            .map(|row| pose.rotation[row][axis] * pose.translation[row])
            .sum::<f64>()
    });
    let closer: [f64; 3] =
        std::array::from_fn(|axis| center[axis] + (point[axis] - center[axis]) / 3.0);
    for (camera, world) in [(1, point), (2, closer)] {
        let seen = transform(&initial.poses[camera], &world);
        let normalized = [seen[0] / seen[2], seen[1] / seen[2]];
        pixels.push(PixelObservation::new(
            camera,
            [
                FOCAL[0] * normalized[0] + PRINCIPAL[0],
                FOCAL[1] * normalized[1] + PRINCIPAL[1],
            ],
        ));
        let radial = initial.intrinsics[CAMERA_TO_GROUP[camera]];
        let squared = normalized[0] * normalized[0] + normalized[1] * normalized[1];
        let distortion = 1.0 + radial.k1 * squared + radial.k2 * squared * squared;
        centered.push(PixelObservation::new(
            camera,
            normalized.map(|value| radial.focal * distortion * value),
        ));
    }
    offsets.push(pixels.len());
    initial.points.push(point);
    HeldPointScene {
        initial,
        pixels,
        centered,
        offsets,
        cameras: scene.cameras,
        held,
    }
}

impl HeldPointScene {
    fn calibrated(&self) -> (Problem<'_>, State) {
        let problem = Scene::problem(
            "pixel, one held point",
            Measurements::Calibrated(MultiViewMeasurements::FixedPerspective {
                observations: &self.pixels,
                point_offsets: &self.offsets,
                cameras: &self.cameras,
            }),
        );
        let initial = State {
            intrinsics: Vec::new(),
            ..self.initial.clone()
        };
        (problem, initial)
    }

    fn radial(&self) -> (Problem<'_>, State) {
        let measurements = SelfCalibratingMeasurements::new(&self.centered, &self.offsets);
        let problem = Scene::problem(
            "grouped, one held point",
            Measurements::Radial(measurements, &CAMERA_TO_GROUP),
        );
        (problem, self.initial.clone())
    }
}

/// A step that holds a point predicts the reduction of the step it applies: the oracle solves
/// the whole problem, then leaves the held point in place.
#[test]
fn a_held_point_step_matches_the_oracle() {
    let scene = held_point_scene();
    let roles = PointRoles {
        held: &[scene.held],
        ..PointRoles::default()
    };
    let calibrated_solves = [
        Solve::Direct(DirectSchurAssembly::Serial),
        Solve::Direct(DirectSchurAssembly::Parallel { threads: 3 }),
        Solve::DirectRecomputingPoints,
        ITERATIVE[0],
        ITERATIVE[1],
        ITERATIVE[2],
        ITERATIVE[3],
    ];
    // PCG starts from the default damping, so its step overshoots too. Radial PCG reaches the
    // oracle's tolerance only from a larger damping, whose step does not hold the point, so the
    // radial problem runs the direct solves only.
    let cases = [
        (scene.calibrated(), &calibrated_solves[..]),
        (scene.radial(), &RADIAL_SOLVES[..2]),
    ];
    let mut largest = 0.0_f64;
    for ((problem, initial), solves) in cases {
        let name = problem.name;
        for &solve in solves {
            let (refined, report) =
                first_iteration_with_iterative_damping(problem, &initial, solve, 1e-4);
            assert_eq!(
                refined.points[scene.held], initial.points[scene.held],
                "{name}, {solve:?}: the candidate rule holds the point"
            );
            let agreement = agreement_with_roles(problem, &initial, &refined, &report, roles);
            assert!(
                agreement.largest() <= TOLERANCE,
                "{name}, {solve:?}: {agreement:?}"
            );
            largest = largest.max(agreement.largest());
            // Without the held correction the prediction is that of the step moving every point.
            let oracle = lm_step(problem, &initial, report.initial_damping, roles);
            assert!(
                relative(
                    oracle.moving_predicted_reduction,
                    oracle.predicted_reduction
                ) > 1e-3,
                "{name}, {solve:?}: the held point must matter"
            );
        }
    }
    eprintln!("held point: largest relative difference {largest:e}");
}

/// The prediction of a step that holds a point is the Gauss-Newton model reduction of the applied
/// step, measured by finite differences of the residuals and the cost along it.
#[test]
fn a_held_point_prediction_matches_finite_differences() {
    let scene = held_point_scene();
    let (problem, initial) = scene.calibrated();
    let (refined, report) = first_iteration(
        problem,
        &initial,
        Solve::Direct(DirectSchurAssembly::Serial),
    );
    assert_eq!(refined.points[scene.held], initial.points[scene.held]);
    let gain = report
        .last_gain_ratio
        .expect("an accepted step has a gain ratio");
    let roles = PointRoles {
        held: &[scene.held],
        ..PointRoles::default()
    };
    let oracle = lm_step(problem, &initial, report.initial_damping, roles);
    // The gain ratio compares with the prediction plus the held energy.
    let predicted = (report.initial_cost - report.final_cost) / gain - oracle.held_energy;
    let step = oracle.step;
    let along = 1e-5;
    let at = |sign: f64| {
        let moved = problem.retract(&initial, (sign * along * &step).as_slice());
        evaluate(problem, &moved, false)
    };
    let ((forward, forward_cost, _), (backward, backward_cost, _)) = (at(1.0), at(-1.0));
    // gᵀΔ and ‖JΔ‖² from central differences of the cost and the residuals.
    let slope = (forward_cost - backward_cost) / (2.0 * along);
    let curvature = ((forward - backward) / (2.0 * along)).norm_squared();
    let finite_difference = -(slope + 0.5 * curvature);
    eprintln!(
        "held point: prediction {predicted:e}, finite differences {finite_difference:e}, \
         relative difference {:e}",
        relative(predicted, finite_difference)
    );
    assert!(
        relative(predicted, finite_difference) < 1e-6,
        "{predicted:e} vs {finite_difference:e}"
    );
    // The step test's Gauss-Newton energy ΔᵀHΔ, reported relative to twice the cost, is that of
    // the applied step too.
    let energy = report.step_norm * report.step_norm * 2.0 * report.initial_cost;
    assert!(
        relative(energy, curvature) < 1e-6,
        "{energy:e} vs {curvature:e}"
    );
}

/// The scene with one more point a hair in front of camera 4, on its optical axis, also seen by
/// camera 6. Correcting camera 4's perturbed translation lowers its depth coordinate by about
/// 1e-2, so the candidate puts the point behind camera 4 and the candidate rule vetoes every
/// step while the point is active. Its block is weak: camera 4 sees it from 1e-6.
fn vetoing_point_scene() -> HeldPointScene {
    let scene = scene();
    let mut initial = scene.initial.clone();
    let (mut pixels, mut centered) = (scene.pixels.clone(), scene.centered.clone());
    let mut offsets = scene.offsets.clone();
    let held = initial.points.len();
    let pose = initial.poses[4];
    // X = Rᵀ (x − t) for the camera point x = (0, 0, 1e-6).
    let point: [f64; 3] = std::array::from_fn(|axis| {
        (0..3)
            .map(|row| {
                let camera_point = if row == 2 { 1e-6 } else { 0.0 };
                pose.rotation[row][axis] * (camera_point - pose.translation[row])
            })
            .sum::<f64>()
    });
    for camera in [4, 6] {
        let seen = transform(&initial.poses[camera], &point);
        assert!(seen[2] > 0.0, "camera {camera} sees the point in front");
        let normalized = [seen[0] / seen[2], seen[1] / seen[2]];
        pixels.push(PixelObservation::new(
            camera,
            [
                FOCAL[0] * normalized[0] + PRINCIPAL[0],
                FOCAL[1] * normalized[1] + PRINCIPAL[1],
            ],
        ));
        centered.push(PixelObservation::new(camera, normalized));
    }
    offsets.push(pixels.len());
    initial.points.push(point);
    HeldPointScene {
        initial,
        pixels,
        centered,
        offsets,
        cameras: scene.cameras,
        held,
    }
}

/// In-solve deactivation, without or with the reactivation at the end of the solve.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Deactivation {
    Off,
    On,
    Reactivating,
}

/// Two iterations of the calibrated driver under `solve`, with in-solve `deactivation`.
fn two_iterations(
    problem: Problem<'_>,
    initial: &State,
    solve: Solve,
    deactivation: Deactivation,
) -> (State, SparseBundleAdjustmentReport, Vec<usize>) {
    let Measurements::Calibrated(measurements) = problem.measurements else {
        unreachable!("calibrated only");
    };
    let options = match solve {
        Solve::Direct(assembly) => SparseWorkspaceOptions::direct_with_assembly(
            SparsePointBackSubstitution::Cached,
            assembly,
        ),
        Solve::DirectRecomputingPoints => SparseWorkspaceOptions::direct_with_assembly(
            SparsePointBackSubstitution::Recompute,
            DirectSchurAssembly::Serial,
        ),
        Solve::Iterative(matvec) => SparseWorkspaceOptions::iterative_schur(
            IterativeSchurOptions::new()
                .with_matvec(matvec)
                .with_relative_tolerance(1e-13)
                .with_direct_fallback(false),
        ),
        Solve::IterativeFallback(_) | Solve::LazyFallback(_) => {
            unreachable!("not a two-iteration solve")
        }
    };
    let mut workspace = SparseWorkspace::try_new(
        SparseTopology::calibrated_with_pose_variables(
            initial.poses.len(),
            measurements,
            problem.gauge,
            CameraPoseVariables::RotationAndTranslation,
        ),
        options,
    )
    .expect("the scene topology is valid");
    workspace = match deactivation {
        Deactivation::Off => workspace,
        Deactivation::On => workspace.with_point_deactivation(),
        Deactivation::Reactivating => workspace.with_point_reactivation(),
    };
    // PCG reaches its 1e-13 residual within its bound from the larger damping 1e-1.
    if matches!(solve, Solve::Iterative(_)) {
        workspace = workspace.with_initial_damping(1e-1);
    }
    let mut refined = initial.clone();
    let report = refine_ba_multi_view_sparse_with_factors(
        &mut refined.poses,
        &mut refined.points,
        &mut [],
        measurements,
        problem.gauge,
        problem.fixed,
        problem.priors,
        &mut workspace,
        Options::l2(2),
        problem.noise,
    )
    .expect("the scene is a valid problem");
    let deactivated = workspace.deactivated_points().to_vec();
    (refined, report, deactivated)
}

/// A weak point that vetoes the step leaves the objective without a rejection: the next
/// iteration re-linearizes at the same state and damping, and its step is the oracle's step of
/// the problem without the point's observations.
#[test]
fn a_weak_vetoing_point_leaves_the_objective() {
    let scene = vetoing_point_scene();
    let (problem, initial) = scene.calibrated();
    let solves = [
        Solve::Direct(DirectSchurAssembly::Serial),
        Solve::Direct(DirectSchurAssembly::Parallel { threads: 3 }),
        Solve::DirectRecomputingPoints,
        ITERATIVE[0],
        ITERATIVE[1],
        ITERATIVE[2],
        ITERATIVE[3],
    ];
    let mut largest = 0.0_f64;
    for solve in solves {
        let (_, report, _) = two_iterations(problem, &initial, solve, Deactivation::Off);
        assert!(
            report.step_rejections.candidate > 0,
            "{solve:?}: {report:#?}"
        );

        let (refined, report, deactivated) =
            two_iterations(problem, &initial, solve, Deactivation::On);
        assert_eq!(deactivated, [scene.held], "{solve:?}");
        assert_eq!(
            report.step_rejections.candidate, 0,
            "{solve:?}: {report:#?}"
        );
        assert_eq!(
            (report.iteration_count, report.accepted_step_count),
            (2, 1),
            "{solve:?}: {report:#?}"
        );
        assert_eq!(refined.points[scene.held], initial.points[scene.held]);
        // The deactivation keeps the damping, so the accepted step is the oracle's at the
        // initial one.
        let roles = PointRoles {
            inactive: &[scene.held],
            ..PointRoles::default()
        };
        let oracle = lm_step(problem, &initial, report.initial_damping, roles);
        let (camera_error, point_error) = chart_difference(&refined, &oracle.candidate);
        let (camera_step, point_step) = chart_difference(&oracle.candidate, &initial);
        let gain = report
            .last_gain_ratio
            .expect("an accepted step has a gain ratio");
        // The step's cost reduction is over the active points, from the oracle's cost without
        // the deactivated one; the report's initial cost has every point.
        let predicted = (oracle.cost - report.final_cost) / gain;
        let differences = [
            norm(&camera_error) / norm(&camera_step),
            norm(&point_error) / norm(&point_step),
            relative(predicted, oracle.predicted_reduction),
            relative(report.final_cost, oracle.candidate_cost),
        ];
        assert!(
            differences
                .iter()
                .all(|&difference| difference <= TOLERANCE),
            "{solve:?}: {differences:?}"
        );
        largest = differences.iter().copied().fold(largest, f64::max);
    }
    eprintln!("deactivated point: largest relative difference {largest:e}");
}

/// `iterations` iterations of the calibrated driver with point deactivation and the `options`
/// workspace, from a damping of 1e-1; returns the points that left too.
fn deactivating_solve(
    problem: Problem<'_>,
    initial: &State,
    options: SparseWorkspaceOptions,
    iterations: usize,
) -> (State, SparseBundleAdjustmentReport, Vec<usize>) {
    let Measurements::Calibrated(measurements) = problem.measurements else {
        unreachable!("calibrated only");
    };
    let mut workspace = SparseWorkspace::try_new(
        SparseTopology::calibrated_with_pose_variables(
            initial.poses.len(),
            measurements,
            problem.gauge,
            CameraPoseVariables::RotationAndTranslation,
        ),
        options,
    )
    .expect("the scene topology is valid")
    .with_point_deactivation()
    .with_initial_damping(1e-1);
    let mut refined = initial.clone();
    let report = refine_ba_multi_view_sparse_with_factors(
        &mut refined.poses,
        &mut refined.points,
        &mut [],
        measurements,
        problem.gauge,
        problem.fixed,
        problem.priors,
        &mut workspace,
        Options::l2(iterations),
        problem.noise,
    )
    .expect("the scene is a valid problem");
    let deactivated = workspace.deactivated_points().to_vec();
    (refined, report, deactivated)
}

/// A retained workspace whose PCG attempts all miss their tolerance takes the exact fallback step
/// in the first iteration; the weak point vetoes it and leaves, and the second iteration, at the
/// same damping, retries with a direct step from the retained state rather than with another PCG
/// attempt and its fallback. The solve ends where the direct solve without the point ends.
#[test]
fn a_fallback_step_a_weak_point_vetoes_is_retried_from_the_retained_state() {
    let scene = vetoing_point_scene();
    let (problem, initial) = scene.calibrated();
    let (direct, direct_report, deactivated) = deactivating_solve(
        problem,
        &initial,
        SparseWorkspaceOptions::direct_with_assembly(
            SparsePointBackSubstitution::Cached,
            DirectSchurAssembly::Serial,
        ),
        2,
    );
    assert_eq!(deactivated, [scene.held]);
    assert_eq!(
        (
            direct_report.iteration_count,
            direct_report.accepted_step_count
        ),
        (2, 1),
        "{direct_report:#?}"
    );
    let (camera_step, point_step) = chart_difference(&direct, &initial);
    for solve in ITERATIVE {
        let Solve::Iterative(matvec) = solve else {
            unreachable!("iterative solves");
        };
        let options = IterativeSchurOptions::new()
            .with_matvec(matvec)
            .with_maximum_iterations(1)
            .with_relative_tolerance(1e-14);
        let (refined, report, deactivated) = deactivating_solve(
            problem,
            &initial,
            SparseWorkspaceOptions::iterative_schur(options),
            2,
        );
        assert_eq!(deactivated, [scene.held], "{matvec:?}");
        // One fallback step, vetoed, then the retry, accepted: no second fallback.
        assert_eq!(
            (
                report.iteration_count,
                report.accepted_step_count,
                report.direct_fallback_steps,
                report.retained_camera_steps,
            ),
            (2, 1, 1, 0),
            "{matvec:?}: {report:#?}"
        );
        let (camera_error, point_error) = chart_difference(&refined, &direct);
        let differences = [
            norm(&camera_error) / norm(&camera_step),
            norm(&point_error) / norm(&point_step),
        ];
        assert!(
            differences
                .iter()
                .all(|&difference| difference <= TOLERANCE),
            "{matvec:?}: {differences:?}"
        );
    }
}

/// Once a step is accepted, the next iteration attempts PCG again although its damping is below
/// that of the failed attempt: in the third iteration of the vetoed fallback's solve, the forced
/// PCG attempt fails and falls back again rather than keeping to direct steps from the retained
/// state for the rest of the stage. Each step is the direct solve's.
#[test]
fn an_accepted_step_lets_the_next_iteration_attempt_pcg_again() {
    let scene = vetoing_point_scene();
    let (problem, initial) = scene.calibrated();
    let (direct, direct_report, _) = deactivating_solve(
        problem,
        &initial,
        SparseWorkspaceOptions::direct_with_assembly(
            SparsePointBackSubstitution::Cached,
            DirectSchurAssembly::Serial,
        ),
        3,
    );
    assert_eq!(
        (
            direct_report.iteration_count,
            direct_report.accepted_step_count
        ),
        (3, 2),
        "{direct_report:#?}"
    );
    let (camera_step, point_step) = chart_difference(&direct, &initial);
    for solve in ITERATIVE {
        let Solve::Iterative(matvec) = solve else {
            unreachable!("iterative solves");
        };
        let options = IterativeSchurOptions::new()
            .with_matvec(matvec)
            .with_maximum_iterations(1)
            .with_relative_tolerance(1e-14);
        let (refined, report, _) = deactivating_solve(
            problem,
            &initial,
            SparseWorkspaceOptions::iterative_schur(options),
            3,
        );
        assert_eq!(
            (
                report.iteration_count,
                report.accepted_step_count,
                report.direct_fallback_steps,
            ),
            (3, 2, 2),
            "{matvec:?}: {report:#?}"
        );
        let (camera_error, point_error) = chart_difference(&refined, &direct);
        let differences = [
            norm(&camera_error) / norm(&camera_step),
            norm(&point_error) / norm(&point_step),
        ];
        assert!(
            differences
                .iter()
                .all(|&difference| difference <= TOLERANCE),
            "{matvec:?}: {differences:?}"
        );
    }
}

/// With reactivation, the weak vetoing point that left in the first iteration is re-triangulated
/// at the final cameras, but it still sits next to camera 4, where point-only Gauss-Newton steps
/// do not reach its conditional minimum: it is not placed, so it stays out and no warm round runs.
#[test]
fn a_deactivated_point_the_final_cameras_cannot_place_stays_out() {
    let scene = vetoing_point_scene();
    let (problem, initial) = scene.calibrated();
    for solve in [
        Solve::Direct(DirectSchurAssembly::Serial),
        Solve::DirectRecomputingPoints,
        ITERATIVE[0],
    ] {
        let (deactivating, report, _) = two_iterations(problem, &initial, solve, Deactivation::On);
        let (refined, reactivating, deactivated) =
            two_iterations(problem, &initial, solve, Deactivation::Reactivating);
        assert_eq!(deactivated, [scene.held], "{solve:?}");
        assert_eq!(
            reactivating.iteration_count, report.iteration_count,
            "{solve:?}"
        );
        assert_eq!(refined.poses, deactivating.poses, "{solve:?}");
        assert_eq!(refined.points, deactivating.points, "{solve:?}");
    }
}

/// A point out of the objective from the first iteration is re-triangulated at the converged
/// cameras of exact data and comes back: the warm round then ends at the minimum of the whole
/// problem, where the solve that kept the point from the start ends. Point-only Gauss-Newton
/// steps bring it to its conditional minimum from a start 0.3 off, twice as far along camera 0's
/// ray, or 1000 times as far, which takes the most steps; the point is not weak at its minimum,
/// so none of these starts may leave it out.
#[test]
fn a_deactivated_point_the_final_cameras_place_comes_back() {
    let fixture = fixture(8, 64, 4);
    let measurements = MultiViewMeasurements::FixedPerspective {
        observations: &fixture.observations,
        point_offsets: &fixture.offsets,
        cameras: &fixture.cameras,
    };
    // The fixed baseline leaves no gauge freedom, so the two solves end at the same state.
    let gauge = ScaleGauge::FixedBaseline { camera: 1 };
    let point = 7;
    let solve = |start: &[[f64; 3]], seeded: &[usize]| {
        let mut workspace = SparseWorkspace::try_new(
            SparseTopology::calibrated(fixture.poses.len(), measurements, gauge),
            SparseWorkspaceOptions::default(),
        )
        .expect("the fixture topology is valid")
        .with_point_reactivation()
        .with_points_deactivated_for_test(seeded);
        let (mut poses, mut points) = (fixture.poses.clone(), start.to_vec());
        let report = refine_ba_multi_view_sparse_with_factors(
            &mut poses,
            &mut points,
            &mut [],
            measurements,
            gauge,
            FixedVariableBlocks::NONE,
            BundleAdjustmentPriors::NONE,
            &mut workspace,
            Options::l2(100),
            NoiseModel::Unit,
        )
        .expect("the fixture is a valid problem");
        (points, report, workspace.deactivated_points().to_vec())
    };
    let (kept, kept_report, _) = solve(&fixture.points, &[]);
    // Camera 0 is the world frame, so scaling the point moves it along that camera's ray.
    let input = fixture.points[point];
    let starts = [
        ("0.3 off", [input[0] + 0.3, input[1], input[2]]),
        ("twice as far", input.map(|value| 2.0 * value)),
        ("1000 times as far", input.map(|value| 1000.0 * value)),
    ];
    for (name, position) in starts {
        let mut start = fixture.points.clone();
        start[point] = position;
        let (points, report, deactivated) = solve(&start, &[point]);
        assert!(deactivated.is_empty(), "{name}: {deactivated:?}");
        assert!(
            matches!(
                (kept_report.status, report.status),
                (
                    crate::numerics::refine::RefinementStatus::Converged(_),
                    crate::numerics::refine::RefinementStatus::Converged(_)
                )
            ),
            "{name}: {kept_report:#?} {report:#?}"
        );
        let error = norm(&std::array::from_fn::<f64, 3, _>(|axis| {
            points[point][axis] - kept[point][axis]
        }));
        assert!(error <= 1e-6 * norm(&kept[point]), "{name}: {error:e}");
    }
}

/// The final cost and RMSE measure the observations of the points still in the objective: a
/// point out at the end leaves both the sum and the count of the RMSE, whose four observations,
/// 40 px off, would otherwise dominate it. The residuals of the other points carry
/// deterministic noise up to 0.1 px, so the RMSE is not zero and dividing by the 256
/// observations instead of the 252 active would show.
#[test]
fn the_final_metrics_measure_the_points_still_active() {
    let mut fixture = fixture(8, 64, 4);
    let point = 7;
    let out = fixture.offsets[point]..fixture.offsets[point + 1];
    for (index, observation) in fixture.observations.iter_mut().enumerate() {
        let shift = if out.contains(&index) { 40.0 } else { 0.1 };
        observation.point[0] += shift * (0.37 * index as f64).sin();
        observation.point[1] += shift * (0.41 * index as f64).cos();
    }
    let measurements = MultiViewMeasurements::FixedPerspective {
        observations: &fixture.observations,
        point_offsets: &fixture.offsets,
        cameras: &fixture.cameras,
    };
    let gauge = ScaleGauge::FixedBaseline { camera: 1 };
    let mut workspace = SparseWorkspace::try_new(
        SparseTopology::calibrated(fixture.poses.len(), measurements, gauge),
        SparseWorkspaceOptions::default(),
    )
    .expect("the fixture topology is valid")
    .with_point_deactivation()
    .with_points_deactivated_for_test(&[point]);
    let (mut poses, mut points) = (fixture.poses.clone(), fixture.points.clone());
    let report = refine_ba_multi_view_sparse_with_factors(
        &mut poses,
        &mut points,
        &mut [],
        measurements,
        gauge,
        FixedVariableBlocks::NONE,
        BundleAdjustmentPriors::NONE,
        &mut workspace,
        Options::l2(100),
        NoiseModel::Unit,
    )
    .expect("the fixture is a valid problem");
    assert_eq!(workspace.deactivated_points(), [point], "{report:#?}");
    let (mut squared, mut count) = (0.0, 0usize);
    for (index, observation) in fixture.observations.iter().enumerate() {
        if out.contains(&index) {
            continue;
        }
        let track = fixture.offsets.partition_point(|&start| start <= index) - 1;
        let seen = transform(&poses[observation.camera], &points[track]);
        let pixel = [
            FOCAL[0] * seen[0] / seen[2] + PRINCIPAL[0],
            FOCAL[1] * seen[1] / seen[2] + PRINCIPAL[1],
        ];
        squared +=
            (pixel[0] - observation.point[0]).powi(2) + (pixel[1] - observation.point[1]).powi(2);
        count += 1;
    }
    assert_eq!(count, 252);
    let rmse = (squared / (2 * count) as f64).sqrt();
    assert!(
        (report.final_rmse - rmse).abs() <= 1e-9 * rmse,
        "{} != {rmse}",
        report.final_rmse
    );
    assert!(
        (report.final_cost - 0.5 * squared).abs() <= 1e-9 * squared,
        "{} != {}",
        report.final_cost,
        0.5 * squared
    );
    // The fallback of an invalid final assembly measures the same domain.
    let mut inactive = vec![false; points.len()];
    inactive[point] = true;
    let (cost, fallback_rmse) = crate::kernel::multi_view::schur::metrics(
        ObservationModel::from(measurements),
        &poses,
        &points,
        Loss::L2,
        NoiseModel::Unit,
        &inactive,
    );
    assert!((fallback_rmse - rmse).abs() <= 1e-9 * rmse);
    assert!((cost - 0.5 * squared).abs() <= 1e-9 * squared);
}

/// A solve never returns a state that costs more than its input in its own loss. The L2 warm-up
/// before the Cauchy stage pulls the cameras towards the outliers, and descent bounds nothing
/// across stages: warm-started at the Cauchy minimum (256.00) of a scene with outliers on every
/// fifth observation, a solve of 8 iterations, 2 of L2 and 6 of Cauchy, ends above its input,
/// with or without point deactivation, so it returns its input. With one point out from the
/// start, its end and the state where its final stage started, after the warm-up, cost more than
/// the input without that point, so it returns its input too, with the point back. From the cold
/// start the warm-up helps: the solve reaches that minimum. A re-solve that resumes the final
/// stage runs no warm-up and converges where it starts.
#[test]
fn a_solve_that_ends_above_its_input_returns_its_input() {
    let mut fixture = fixture(8, 64, 4);
    for (index, observation) in fixture.observations.iter_mut().enumerate() {
        if index % 5 == 3 {
            observation.point[0] += 40.0;
            observation.point[1] -= 30.0;
        }
    }
    let measurements = MultiViewMeasurements::FixedPerspective {
        observations: &fixture.observations,
        point_offsets: &fixture.offsets,
        cameras: &fixture.cameras,
    };
    let gauge = ScaleGauge::FixedBaseline { camera: 1 };
    // `seeded`: with point deactivation, which first takes these points out.
    let solve = |poses: &[RelativePose],
                 points: &[[f64; 3]],
                 seeded: Option<&[usize]>,
                 iterations,
                 resumes| {
        let mut workspace = SparseWorkspace::try_new(
            SparseTopology::calibrated(poses.len(), measurements, gauge),
            SparseWorkspaceOptions::default(),
        )
        .expect("the fixture topology is valid")
        .resuming(resumes);
        if let Some(seeded) = seeded {
            workspace = workspace
                .with_point_deactivation()
                .with_points_deactivated_for_test(seeded);
        }
        let (mut poses, mut points) = (poses.to_vec(), points.to_vec());
        let report = refine_ba_multi_view_sparse_with_factors(
            &mut poses,
            &mut points,
            &mut [],
            measurements,
            gauge,
            FixedVariableBlocks::NONE,
            BundleAdjustmentPriors::NONE,
            &mut workspace,
            Options::cauchy(2.0, iterations),
            NoiseModel::Unit,
        )
        .expect("the fixture is a valid problem");
        let deactivated = workspace.deactivated_points().to_vec();
        (poses, points, report, deactivated)
    };
    let (start_poses, start_points, minimum, _) =
        solve(&fixture.poses, &fixture.points, None, 200, false);
    assert!(
        matches!(
            minimum.status,
            crate::numerics::refine::RefinementStatus::Converged(_)
        ),
        "{minimum:#?}"
    );
    assert!((minimum.final_cost - 256.00).abs() < 0.01, "{minimum:#?}");
    for seeded in [None, Some(&[][..]), Some(&[7][..])] {
        let (poses, points, report, deactivated) =
            solve(&start_poses, &start_points, seeded, 8, false);
        assert!(
            poses == start_poses && points == start_points && deactivated.is_empty(),
            "{seeded:?}: {report:#?}"
        );
        assert!(
            !matches!(
                report.status,
                crate::numerics::refine::RefinementStatus::Converged(_)
            ),
            "{report:#?}"
        );
    }
    let (_, _, resumed, _) = solve(&start_poses, &start_points, None, 8, true);
    assert!(
        matches!(
            resumed.status,
            crate::numerics::refine::RefinementStatus::Converged(_)
        ) && resumed.final_cost <= resumed.initial_cost,
        "{resumed:#?}"
    );
}

/// The scene with one more point, 1e4 away and seen by cameras 1 and 2, whose camera-2
/// observation is 5 px off, so that the candidate rule holds it in place. Its block is weak. From
/// a damping of 1e-6 the first step raises the cost, so the gain test rejects it, while the first
/// step of the problem without the point lowers it.
fn far_held_point_scene() -> HeldPointScene {
    let scene = scene();
    let mut initial = scene.initial.clone();
    let (mut pixels, mut centered) = (scene.pixels.clone(), scene.centered.clone());
    let mut offsets = scene.offsets.clone();
    let held = initial.points.len();
    let point = [30.0, -10.0, 1e4];
    for (camera, shift) in [(1, 0.0), (2, 5.0)] {
        let seen = transform(&initial.poses[camera], &point);
        let normalized = [seen[0] / seen[2], seen[1] / seen[2]];
        pixels.push(PixelObservation::new(
            camera,
            [
                FOCAL[0] * normalized[0] + PRINCIPAL[0] + shift,
                FOCAL[1] * normalized[1] + PRINCIPAL[1],
            ],
        ));
        centered.push(PixelObservation::new(camera, normalized));
    }
    offsets.push(pixels.len());
    initial.points.push(point);
    HeldPointScene {
        initial,
        pixels,
        centered,
        offsets,
        cameras: scene.cameras,
        held,
    }
}

/// The initial damping from which the far held point makes the first step raise the cost.
const FAR_HELD_POINT_DAMPING: f64 = 1e-6;

/// `iterations` iterations of the calibrated direct driver from [`FAR_HELD_POINT_DAMPING`], with
/// point deactivation when `deactivation` is on, which first takes the `seeded` points out.
fn far_held_point_solve(
    problem: Problem<'_>,
    initial: &State,
    iterations: usize,
    deactivation: bool,
    seeded: &[usize],
) -> (State, SparseBundleAdjustmentReport, Vec<usize>) {
    let Measurements::Calibrated(measurements) = problem.measurements else {
        unreachable!("calibrated only");
    };
    let mut workspace = SparseWorkspace::try_new(
        SparseTopology::calibrated_with_pose_variables(
            initial.poses.len(),
            measurements,
            problem.gauge,
            CameraPoseVariables::RotationAndTranslation,
        ),
        SparseWorkspaceOptions::default(),
    )
    .expect("the scene topology is valid")
    .with_initial_damping(FAR_HELD_POINT_DAMPING);
    if deactivation {
        workspace = workspace
            .with_point_deactivation()
            .with_points_deactivated_for_test(seeded);
    }
    let mut refined = initial.clone();
    let report = refine_ba_multi_view_sparse_with_factors(
        &mut refined.poses,
        &mut refined.points,
        &mut [],
        measurements,
        problem.gauge,
        problem.fixed,
        problem.priors,
        &mut workspace,
        Options::l2(iterations),
        problem.noise,
    )
    .expect("the scene is a valid problem");
    let deactivated = workspace.deactivated_points().to_vec();
    (refined, report, deactivated)
}

/// A weak point that a rejected step held in place leaves the objective instead of the step
/// counting as a rejection: the next iteration re-linearizes at the same state and damping, and
/// its step is the oracle's step of the problem without the point.
#[test]
fn a_weak_point_a_rejected_step_held_leaves_the_objective() {
    let scene = far_held_point_scene();
    let (problem, initial) = scene.calibrated();
    let (_, report, _) = far_held_point_solve(problem, &initial, 1, false, &[]);
    assert_eq!(
        (
            report.accepted_step_count,
            report.step_rejections.insufficient_reduction
        ),
        (0, 1),
        "{report:#?}"
    );

    // The candidate was formed, so the point left as one the rejected step held, not as a veto.
    let (_, report, deactivated) = far_held_point_solve(problem, &initial, 1, true, &[]);
    assert_eq!(deactivated, [scene.held]);
    assert_eq!(report.rejected_step_count, 0, "{report:#?}");
    assert_eq!(report.accepted_step_count, 0, "{report:#?}");

    // The deactivation kept the damping, so the second iteration takes the oracle's step of the
    // problem without the point at the initial damping.
    let (refined, report, deactivated) = far_held_point_solve(problem, &initial, 2, true, &[]);
    assert_eq!(deactivated, [scene.held]);
    assert_eq!(
        (
            report.iteration_count,
            report.accepted_step_count,
            report.rejected_step_count
        ),
        (2, 1, 0),
        "{report:#?}"
    );
    let roles = PointRoles {
        inactive: &[scene.held],
        ..PointRoles::default()
    };
    let oracle = lm_step(problem, &initial, FAR_HELD_POINT_DAMPING, roles);
    let (camera_error, point_error) = chart_difference(&refined, &oracle.candidate);
    let (camera_step, point_step) = chart_difference(&oracle.candidate, &initial);
    let differences = [
        norm(&camera_error) / norm(&camera_step),
        norm(&point_error) / norm(&point_step),
        relative(report.final_cost, oracle.candidate_cost),
    ];
    assert!(
        differences
            .iter()
            .all(|&difference| difference <= TOLERANCE),
        "{differences:?}"
    );
}

/// The far held point scene in which camera 2 sees only the far point and the first `kept` other
/// points it saw, and those points, in index order; every point keeps three observations.
fn far_held_point_scene_with_camera_2_seeing(kept: usize) -> (HeldPointScene, Vec<usize>) {
    let mut scene = far_held_point_scene();
    let (mut pixels, mut centered, mut offsets) = (Vec::new(), Vec::new(), vec![0]);
    let mut seen = Vec::new();
    for point in 0..scene.initial.points.len() {
        for observation in scene.offsets[point]..scene.offsets[point + 1] {
            if scene.pixels[observation].camera == 2 && point != scene.held {
                if seen.len() == kept {
                    continue;
                }
                seen.push(point);
            }
            pixels.push(scene.pixels[observation]);
            centered.push(scene.centered[observation]);
        }
        offsets.push(pixels.len());
    }
    (scene.pixels, scene.centered, scene.offsets) = (pixels, centered, offsets);
    (scene, seen)
}

/// A weak offender stays when its removal would leave a free camera it sees with fewer than three
/// active points. Camera 2 sees the far point and five others: the far point leaves on its own,
/// but once three of the others are out, a fourth one stays, and so does the far point, so its
/// rejected step is a rejection again.
#[test]
fn a_point_stays_when_a_camera_it_sees_would_keep_fewer_than_three_active_points() {
    let (scene, seen) = far_held_point_scene_with_camera_2_seeing(5);
    let (problem, initial) = scene.calibrated();
    assert_eq!(seen.len(), 5, "{seen:?}");
    let (_, report, deactivated) = far_held_point_solve(problem, &initial, 1, true, &[]);
    assert_eq!(deactivated, [scene.held]);
    assert_eq!(report.rejected_step_count, 0, "{report:#?}");

    // Seeded in index order, the first three leave and camera 2 keeps three active points.
    let (_, report, deactivated) = far_held_point_solve(problem, &initial, 1, true, &seen[..4]);
    assert_eq!(deactivated, seen[..3]);
    assert_eq!(
        (
            report.accepted_step_count,
            report.step_rejections.insufficient_reduction
        ),
        (0, 1),
        "{report:#?}"
    );
}

/// At most max(16, free points / 1000) points leave per solve: once 16 points of this scene have
/// left, the far point's rejected step is a rejection again, while after 15 it leaves too.
#[test]
fn a_point_stays_once_the_solve_spent_its_deactivation_budget() {
    let scene = far_held_point_scene();
    let (problem, initial) = scene.calibrated();
    // Points that cameras 1 and 2 do not see, so that both keep their support.
    let elsewhere: Vec<usize> = (0..scene.held)
        .filter(|&point| {
            (scene.offsets[point]..scene.offsets[point + 1])
                .all(|observation| !matches!(scene.pixels[observation].camera, 1 | 2))
        })
        .collect();
    assert!(elsewhere.len() >= 16, "{elsewhere:?}");
    let (_, report, deactivated) =
        far_held_point_solve(problem, &initial, 1, true, &elsewhere[..15]);
    let mut expected = elsewhere[..15].to_vec();
    expected.push(scene.held);
    assert_eq!(deactivated, expected);
    assert_eq!(report.rejected_step_count, 0, "{report:#?}");

    let (_, report, deactivated) =
        far_held_point_solve(problem, &initial, 1, true, &elsewhere[..16]);
    assert_eq!(deactivated, elsewhere[..16]);
    assert_eq!(
        (
            report.accepted_step_count,
            report.step_rejections.insufficient_reduction
        ),
        (0, 1),
        "{report:#?}"
    );
}

/// The inverse of the oracle's information `JᵀJ + damping · diag(JᵀJ)` at `state`, in the units of
/// the uncertainty the covariance queries report: weights normalized to one at a zero residual.
fn dense_covariance(problem: Problem<'_>, state: &State, damping: f64) -> DMatrix<f64> {
    let (_, _, jacobian) = evaluate(problem, state, true);
    let jacobian = jacobian.expect("requested");
    let information = jacobian.transpose() * &jacobian;
    let damped = &information + DMatrix::from_diagonal(&(damping * information.diagonal()));
    let zero_weight = problem.loss.sqrt_weight(0.0);
    damped
        .cholesky()
        .expect("the fixture's information is positive definite")
        .inverse()
        * (zero_weight * zero_weight)
}

/// Every entry of the `dimension`-square `sparse` block within `tolerance` of the dense block at
/// `column`, relative to the geometric mean of the two variances it couples.
fn assert_block_matches<const N: usize>(
    sparse: &[[f64; N]; N],
    dense: &DMatrix<f64>,
    column: usize,
    dimension: usize,
    tolerance: f64,
    what: &str,
) {
    for row in 0..dimension {
        for entry in 0..dimension {
            let expected = dense[(column + row, column + entry)];
            let scale = (dense[(column + row, column + row)]
                * dense[(column + entry, column + entry)])
                .sqrt();
            let difference = (sparse[row][entry] - expected).abs();
            assert!(
                difference <= tolerance * scale,
                "{what} ({row}, {entry}): {} vs {expected}",
                sparse[row][entry]
            );
        }
    }
}

/// Under explicit pose masks, with rotation-only and translation-only cameras, the anchor held by
/// its mask and no implicit camera 0, the intrinsic marginals certification reads are the
/// intrinsic blocks of the inverse of the full damped information, free sensors included, from
/// direct and retained workspaces alike.
#[test]
fn masked_intrinsic_marginals_match_the_dense_information() {
    let scene = scene();
    let problems = scene.radial_problems();
    let free_sensor_problems = scene.self_calibrating_free_sensor_problems();
    let masked = problems
        .iter()
        .chain(&free_sensor_problems)
        .filter(|problem| matches!(problem.poses, Poses::Masks(_)))
        .map(|&problem| Problem {
            priors: BundleAdjustmentPriors::NONE,
            ..problem
        });
    let state = &scene.initial;
    let mut compared = 0;
    for problem in masked {
        let Poses::Masks(masks) = problem.poses else {
            unreachable!("filtered")
        };
        let Measurements::Radial(measurements, camera_to_group) = problem.measurements else {
            unreachable!("a self-calibrating problem")
        };
        let dense = dense_covariance(problem, state, 1e-12);
        let columns = problem.columns(state);
        let options = [
            SparseWorkspaceOptions::direct(),
            SparseWorkspaceOptions::iterative_schur(IterativeSchurOptions::new()),
        ];
        for options in options {
            let mut workspace = SparseWorkspace::try_new(
                SparseTopology::grouped_with_pose_masks(
                    state.poses.len(),
                    state.intrinsics.len(),
                    camera_to_group,
                    measurements,
                    problem.gauge,
                    masks,
                )
                .with_fixed_blocks(problem.fixed)
                .with_free_sensors(problem.free_sensors),
                options,
            )
            .expect("the scene topology is valid");
            let marginals = intrinsic_marginal_covariances_self_calibrating_grouped_sparse(
                &state.poses,
                &state.points,
                &state.sensors,
                &state.intrinsics,
                &[true; 3],
                camera_to_group,
                measurements,
                problem.gauge,
                problem.fixed,
                &mut workspace,
                problem.loss,
                problem.noise,
            )
            .expect("the masked information factors");
            assert_eq!(marginals.len(), 3);
            for marginal in &marginals {
                let column = columns.intrinsics[marginal.group].expect("every group is free");
                assert_eq!(
                    marginal.dimension,
                    problem.fixed.intrinsic_dimension(marginal.group)
                );
                let what = format!(
                    "{}, {:?}, group {}",
                    problem.name, problem.loss, marginal.group
                );
                assert_block_matches(
                    &marginal.matrix,
                    &dense,
                    column,
                    marginal.dimension,
                    1e-7,
                    &what,
                );
                compared += 1;
            }
        }
    }
    assert_eq!(compared, 6 * 2 * 2 * 3);
}

/// Selected covariance with free sensors: the camera and point marginals of the referenced rigs,
/// on uniform charts and on pose masks, with a fixed baseline, match the inverse of the full
/// information, sensors included, from direct and retained workspaces.
#[test]
fn free_sensor_selected_covariance_matches_the_dense_information() {
    let scene = scene();
    let calibrated = scene.calibrated_initial();
    let problems = scene
        .free_sensor_problems()
        .into_iter()
        .filter(|problem| problem.free_sensors == REFERENCED_FREE_SENSORS)
        // The covariance needs the scale fixed.
        .map(|problem| Problem {
            gauge: ScaleGauge::FixedBaseline { camera: 2 },
            ..problem
        })
        .collect::<Vec<_>>();
    let (cameras, points) = ([6, 4], [7, 13, 2]);
    let mut compared = 0;
    for problem in problems {
        let Measurements::Calibrated(measurements) = problem.measurements else {
            unreachable!("free-sensor problems are calibrated")
        };
        let dense = dense_covariance(problem, &calibrated, 0.0);
        let columns = problem.columns(&calibrated);
        for options in [
            SparseWorkspaceOptions::default(),
            SparseWorkspaceOptions::iterative_schur(IterativeSchurOptions::new()),
        ] {
            let topology = match problem.poses {
                Poses::Uniform(variables) => SparseTopology::calibrated_with_pose_variables(
                    calibrated.poses.len(),
                    measurements,
                    problem.gauge,
                    variables,
                ),
                Poses::Masks(masks) => SparseTopology::calibrated_with_pose_masks(
                    calibrated.poses.len(),
                    measurements,
                    problem.gauge,
                    masks,
                ),
            };
            let mut workspace = SparseWorkspace::try_new(
                topology
                    .with_fixed_blocks(problem.fixed)
                    .with_free_sensors(problem.free_sensors),
                options,
            )
            .expect("the scene topology is valid");
            let covariance = selected_marginal_covariances_ba_multi_view_sparse_with_factors(
                &calibrated.poses,
                &calibrated.points,
                &calibrated.sensors,
                measurements,
                problem.gauge,
                problem.fixed,
                problem.priors,
                &cameras,
                &points,
                &mut workspace,
                problem.loss,
                problem.noise,
            )
            .expect("the referenced rigs' information factors");
            let (name, loss) = (problem.name, problem.loss);
            for marginal in &covariance.cameras {
                let column = columns.poses[marginal.camera].expect("a free camera");
                let what = format!("{name}, {loss:?}, camera {}", marginal.camera);
                assert_block_matches(&marginal.matrix, &dense, column, 6, 1e-7, &what);
            }
            for marginal in &covariance.points {
                let column = columns.points[marginal.point].expect("a free point");
                let what = format!("{name}, {loss:?}, point {}", marginal.point);
                assert_block_matches(&marginal.matrix, &dense, column, 3, 1e-7, &what);
            }
            compared += covariance.cameras.len() + covariance.points.len();
        }
    }
    assert!(compared > 0);
}

/// The state of the shared sparse fixture, which has no intrinsic block and no sensor.
fn fixture_state(fixture: &super::fixture::Fixture) -> State {
    State {
        poses: fixture.poses.clone(),
        points: fixture.points.clone(),
        intrinsics: Vec::new(),
        sensors: Vec::new(),
    }
}

/// Selected covariance on the uniform chart with a fixed baseline and a Cauchy loss: the camera and
/// point marginals, returned in the caller's selection order, match the inverse of the full
/// information.
#[test]
fn uniform_selected_covariance_matches_the_dense_information() {
    let fixture = fixture(4, 24, 4);
    let measurements = MultiViewMeasurements::FixedPerspective {
        observations: &fixture.observations,
        point_offsets: &fixture.offsets,
        cameras: &fixture.cameras,
    };
    let problem = Problem {
        gauge: ScaleGauge::FixedBaseline { camera: 1 },
        loss: Loss::Cauchy { scale: 2.0 },
        ..Scene::problem(
            "pixel, fixed baseline, Cauchy",
            Measurements::Calibrated(measurements),
        )
    };
    let state = fixture_state(&fixture);
    let mut workspace = SparseWorkspace::try_new(
        SparseTopology::calibrated(state.poses.len(), measurements, problem.gauge),
        SparseWorkspaceOptions::default(),
    )
    .expect("the fixture topology is valid");

    let selected = selected_marginal_covariances_ba_multi_view_sparse(
        &state.poses,
        &state.points,
        measurements,
        problem.gauge,
        &[3, 2],
        &[7, 0, 13],
        &mut workspace,
        problem.loss,
        problem.noise,
    )
    .expect("the fixture's information is full rank");

    let cameras: Vec<_> = selected.cameras.iter().map(|entry| entry.camera).collect();
    let points: Vec<_> = selected.points.iter().map(|entry| entry.point).collect();
    assert_eq!((cameras, points), (vec![3, 2], vec![7, 0, 13]));
    assert_eq!(
        selected.uncertainty_model,
        crate::numerics::refine::UncertaintyModel::RobustFixedWeightLinearized
    );
    assert!(selected.observation_noise_whitened);
    let dense = dense_covariance(problem, &state, 0.0);
    let columns = problem.columns(&state);
    // The Cauchy weights of this short-baseline fixture leave variances up to about 10², whose
    // conditioning lets the two inverses differ by a few 1e-7.
    for marginal in &selected.cameras {
        let column = columns.poses[marginal.camera].expect("a free camera");
        let what = format!("camera {}", marginal.camera);
        assert_block_matches(&marginal.matrix, &dense, column, 6, 5e-7, &what);
    }
    for marginal in &selected.points {
        let column = columns.points[marginal.point].expect("a free point");
        let what = format!("point {}", marginal.point);
        assert_block_matches(&marginal.matrix, &dense, column, 3, 5e-7, &what);
    }
}

/// Under a free gauge, a pose prior on camera 1 fixes the scale: the selected covariance is
/// returned, and its camera and point marginals match the inverse of the full information.
#[test]
fn pose_prior_anchors_free_scale_and_matches_the_dense_information() {
    let fixture = fixture(4, 24, 4);
    let measurements = MultiViewMeasurements::FixedPerspective {
        observations: &fixture.observations,
        point_offsets: &fixture.offsets,
        cameras: &fixture.cameras,
    };
    let sqrt_information = std::array::from_fn(|row| {
        std::array::from_fn(|column| if row == column { 1.0 } else { 0.0 })
    });
    let pose_priors = [PosePrior {
        camera: 1,
        mean: fixture.poses[1],
        sqrt_information,
    }];
    let problem = Problem {
        priors: BundleAdjustmentPriors {
            poses: &pose_priors,
            points: &[],
            intrinsics: &[],
        },
        ..Scene::problem(
            "pixel, free gauge, pose prior",
            Measurements::Calibrated(measurements),
        )
    };
    let state = fixture_state(&fixture);
    let mut workspace = SparseWorkspace::try_new(
        SparseTopology::calibrated(state.poses.len(), measurements, problem.gauge),
        SparseWorkspaceOptions::default(),
    )
    .expect("the free-gauge fixture topology is valid");

    let selected = selected_marginal_covariances_ba_multi_view_sparse_with_factors(
        &state.poses,
        &state.points,
        &[],
        measurements,
        problem.gauge,
        problem.fixed,
        problem.priors,
        &[2],
        &[4],
        &mut workspace,
        problem.loss,
        problem.noise,
    )
    .expect("the exact sparse information recognizes the prior anchor");

    let dense = dense_covariance(problem, &state, 0.0);
    let columns = problem.columns(&state);
    let camera = columns.poses[2].expect("a free camera");
    assert_block_matches(
        &selected.cameras[0].matrix,
        &dense,
        camera,
        6,
        1e-7,
        "camera 2",
    );
    let point = columns.points[4].expect("a free point");
    assert_block_matches(
        &selected.points[0].matrix,
        &dense,
        point,
        3,
        1e-7,
        "point 4",
    );
}

/// Selected covariance on explicit pose masks: the six-coordinate marginal of a camera whose mask
/// frees its whole pose and the marginal of a point, with priors, match the inverse of the full
/// information; a camera that frees only part of its pose has no such marginal, and a pose prior
/// may target only a camera that frees its whole pose, as in the solve.
#[test]
fn masked_selected_covariance_matches_the_dense_information() {
    let scene = scene();
    let calibrated = scene.calibrated_initial();
    let measurements = MultiViewMeasurements::FixedPerspective {
        observations: &scene.pixels,
        point_offsets: &scene.offsets,
        cameras: &scene.cameras,
    };
    let masked = scene
        .calibrated_problems()
        .into_iter()
        .filter(|problem| {
            matches!(problem.poses, Poses::Masks(masks) if masks[1] == PoseVariables::FREE)
        })
        .collect::<Vec<_>>();
    assert_eq!(masked.len(), 8);
    let free_cameras = [6, 1, 4];
    let points = [7, 13, 2];
    for problem in masked {
        let Poses::Masks(masks) = problem.poses else {
            unreachable!("filtered")
        };
        // Each problem's own pixels: the scene's pinhole pixels, its fisheye and spherical ones,
        // or those of its views through fixed sensors.
        let Measurements::Calibrated(measurements) = problem.measurements else {
            unreachable!("masked problems are calibrated")
        };
        let mut workspace = SparseWorkspace::try_new(
            SparseTopology::calibrated_with_pose_masks(
                calibrated.poses.len(),
                measurements,
                problem.gauge,
                masks,
            )
            .with_fixed_blocks(problem.fixed),
            SparseWorkspaceOptions::default(),
        )
        .expect("the scene topology is valid");
        let selected = |cameras: &[usize], workspace: &mut SparseWorkspace| {
            selected_marginal_covariances_ba_multi_view_sparse_with_factors(
                &calibrated.poses,
                &calibrated.points,
                &calibrated.sensors,
                measurements,
                problem.gauge,
                problem.fixed,
                problem.priors,
                cameras,
                &points,
                workspace,
                problem.loss,
                problem.noise,
            )
        };
        let covariance =
            selected(&free_cameras, &mut workspace).expect("the masked information factors");
        let dense = dense_covariance(problem, &calibrated, 0.0);
        let columns = problem.columns(&calibrated);
        let (name, loss) = (problem.name, problem.loss);
        for marginal in &covariance.cameras {
            let column = columns.poses[marginal.camera].expect("a free camera");
            let what = format!("{name}, {loss:?}, camera {}", marginal.camera);
            assert_block_matches(&marginal.matrix, &dense, column, 6, 1e-7, &what);
        }
        for marginal in &covariance.points {
            let column = columns.points[marginal.point].expect("a free point");
            let what = format!("{name}, {loss:?}, point {}", marginal.point);
            assert_block_matches(&marginal.matrix, &dense, column, 3, 1e-7, &what);
        }
        // Camera 2 frees only its rotation, camera 3 only its translation, camera 0 nothing.
        for (camera, expected) in [
            (
                2,
                SparseBundleAdjustmentCovarianceError::UnsupportedPoseMasks,
            ),
            (
                3,
                SparseBundleAdjustmentCovarianceError::UnsupportedPoseMasks,
            ),
            (
                0,
                SparseBundleAdjustmentCovarianceError::SelectedCameraFixed { camera: 0 },
            ),
        ] {
            assert_eq!(selected(&[camera], &mut workspace), Err(expected));
        }
    }
    // A prior on the rotation-only camera 2 has no chart to act in.
    let problem = scene
        .calibrated_problems()
        .into_iter()
        .find(|problem| problem.name == "pixel, pose masks, fixed points, priors")
        .expect("listed");
    let Poses::Masks(masks) = problem.poses else {
        unreachable!("a masked problem")
    };
    let mut workspace = SparseWorkspace::try_new(
        SparseTopology::calibrated_with_pose_masks(
            calibrated.poses.len(),
            measurements,
            problem.gauge,
            masks,
        )
        .with_fixed_blocks(problem.fixed),
        SparseWorkspaceOptions::default(),
    )
    .expect("the scene topology is valid");
    let prior = [PosePrior {
        camera: 2,
        ..scene.pose_priors[0]
    }];
    assert_eq!(
        selected_marginal_covariances_ba_multi_view_sparse_with_factors(
            &calibrated.poses,
            &calibrated.points,
            &[],
            measurements,
            problem.gauge,
            problem.fixed,
            BundleAdjustmentPriors {
                poses: &prior,
                ..BundleAdjustmentPriors::NONE
            },
            &[1],
            &[],
            &mut workspace,
            problem.loss,
            problem.noise,
        ),
        Err(SparseBundleAdjustmentCovarianceError::Problem(
            MultiViewBundleAdjustmentError::InvalidPriorTarget {
                block: BundleAdjustmentBlock::WorldToCameraPose,
                index: 2,
            }
        ))
    );
}

/// A masked self-calibrating solve certifies its rank from its chart: its expected nullity is
/// zero. With the anchor held by its mask, a baseline or the held centers of the rotation-only
/// cameras set the scale and the solve certifies full rank; masks that hold no center but the
/// anchor's leave the scale free, a null direction the certificate reports.
#[test]
fn masked_self_calibration_certifies_its_rank_from_the_chart() {
    let scene = scene();
    let measurements = SelfCalibratingMeasurements::new(&scene.centered, &scene.offsets);
    let no_held_center: Vec<_> = scene
        .masks
        .iter()
        .map(|&mask| {
            if mask.rotation() {
                PoseVariables::FREE
            } else {
                mask
            }
        })
        .collect();
    for (masks, gauge, expected) in [
        (
            &scene.masks,
            ScaleGauge::FixedBaseline { camera: 3 },
            SparseCameraRankAssessment::FullRank,
        ),
        (
            &scene.masks,
            ScaleGauge::Free,
            SparseCameraRankAssessment::FullRank,
        ),
        (
            &no_held_center,
            ScaleGauge::Free,
            SparseCameraRankAssessment::RankDeficientOrIndefinite,
        ),
    ] {
        let mut state = scene.initial.clone();
        let mut workspace = SparseWorkspace::try_new(
            SparseTopology::grouped_with_pose_masks(
                state.poses.len(),
                state.intrinsics.len(),
                &CAMERA_TO_GROUP,
                measurements,
                gauge,
                masks,
            ),
            SparseWorkspaceOptions::direct(),
        )
        .expect("the scene topology is valid");
        let report = refine_ba_multi_view_self_calibrating_grouped_sparse_with_factors(
            &mut state.poses,
            &mut state.points,
            &mut [],
            &mut state.intrinsics,
            &CAMERA_TO_GROUP,
            measurements,
            gauge,
            FixedVariableBlocks::NONE,
            BundleAdjustmentPriors::NONE,
            &mut workspace,
            Options::l2(30),
            NoiseModel::Unit,
        )
        .expect("the scene is a valid problem");
        assert!(report.final_cost < 0.5 * report.initial_cost, "{report:#?}");
        assert_eq!(
            report.diagnostics.pose_rank, expected,
            "{gauge:?}, {masks:?}"
        );
        // Held coordinates stay: the anchor and the rotations of the translation-only cameras
        // keep their bits, the centers of the rotation-only ones their place.
        let center = |pose: &RelativePose| {
            let rotation = transpose(&pose.rotation);
            rotate(&rotation, &pose.translation)
        };
        assert_eq!(state.poses[0], scene.initial.poses[0]);
        for (camera, mask) in masks.iter().enumerate() {
            if !mask.rotation() {
                assert_eq!(
                    state.poses[camera].rotation,
                    scene.initial.poses[camera].rotation
                );
            }
            if !mask.translation() && mask.rotation() {
                let (moved, start) = (
                    center(&state.poses[camera]),
                    center(&scene.initial.poses[camera]),
                );
                for axis in 0..3 {
                    assert!((moved[axis] - start[axis]).abs() <= 1e-12 * (1.0 + start[axis].abs()));
                }
            }
        }
    }
}

/// The marginal covariance of each free sensor, read from the rank certificate's factor of the
/// shifted system and refined against the unshifted one, is the sensor's block of the inverse of
/// the oracle's whole information `JᵀJ` (poses, sensors and points, no elimination) at the state
/// the solve returns; a solve whose certificate fails reports none.
#[test]
fn free_sensor_marginals_match_the_inverse_of_the_oracle_information() {
    let scene = scene();
    let mut largest = 0.0_f64;
    let mut checked = 0;
    for problem in scene.free_sensor_problems() {
        let (Measurements::Calibrated(measurements), Poses::Masks(masks)) =
            (problem.measurements, problem.poses)
        else {
            continue;
        };
        let mut state = scene.calibrated_initial();
        let mut workspace = SparseWorkspace::try_new(
            SparseTopology::calibrated_with_pose_masks(
                state.poses.len(),
                measurements,
                problem.gauge,
                masks,
            )
            .with_fixed_blocks(problem.fixed)
            .with_free_sensors(problem.free_sensors),
            SparseWorkspaceOptions::direct_with_assembly(
                SparsePointBackSubstitution::Cached,
                DirectSchurAssembly::Serial,
            ),
        )
        .expect("the scene topology is valid");
        let report = refine_ba_multi_view_sparse_with_factors(
            &mut state.poses,
            &mut state.points,
            &mut state.sensors,
            measurements,
            problem.gauge,
            problem.fixed,
            problem.priors,
            &mut workspace,
            Options {
                loss: problem.loss,
                ..Options::l2(20)
            },
            problem.noise,
        )
        .expect("the scene is a valid problem");
        // A rig whose views all see through free sensors keeps its body motion free: the
        // certificate fails and no covariance is reported.
        if report.diagnostics.pose_rank != SparseCameraRankAssessment::FullRank {
            assert!(
                workspace.sensor_covariances().is_empty(),
                "{}",
                problem.name
            );
            continue;
        }
        let (_, _, jacobian) = evaluate(problem, &state, true);
        let jacobian = jacobian.expect("requested");
        let covariance = (jacobian.transpose() * &jacobian)
            .cholesky()
            .expect("the information is positive definite")
            .inverse();
        let columns = problem.columns(&state);
        let free: Vec<usize> = columns.sensors.iter().flatten().copied().collect();
        let blocks = workspace.sensor_covariances();
        assert_eq!(blocks.len(), free.len(), "{}", problem.name);
        for (block, &column) in blocks.iter().zip(&free) {
            let oracle = covariance.view((column, column), (6, 6));
            let scale = oracle.amax();
            for row in 0..6 {
                for other in 0..6 {
                    let difference = (block[6 * row + other] - oracle[(row, other)]).abs() / scale;
                    largest = largest.max(difference);
                }
            }
        }
        checked += free.len();
    }
    assert!(checked > 0);
    assert!(largest <= 1e-9, "largest relative difference {largest:e}");
    eprintln!("free-sensor marginals: largest relative difference {largest:e}");
}
