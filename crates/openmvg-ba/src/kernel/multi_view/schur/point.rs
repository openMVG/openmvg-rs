// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Per-point linearization, cross rows, and point steps.

use super::assembly::{HessianAccumulator, IgnoredHessian, PointLinearization, ReducedBuffers};
#[cfg(feature = "faer")]
use super::dot3;
use super::layout::{ActiveParameterTracker, GaugeState, VariableLayout};
#[cfg(feature = "faer")]
use super::priors::accumulate_point_prior;
use super::{
    MAX_CAMERA_BLOCK_DIMENSION, MAX_POSE_DIMENSION, MAX_RIG_BLOCK_DIMENSION, POINT_DIMENSION, norm,
    scaled,
};
use crate::kernel::RelativePose;
#[cfg(feature = "faer")]
use crate::kernel::multi_view::PointPrior;
use crate::kernel::multi_view::model::{ObservationModel, rotate};
#[cfg(feature = "faer")]
use crate::kernel::multi_view::model::{SensorState, transform};
#[cfg(feature = "faer")]
use crate::kernel::point_block::PointBlockFactor;
#[cfg(feature = "faer")]
use crate::kernel::point_geometry::{
    Admission, Iterate, PointCandidate, TrackGeometry, candidate_rule,
};
use crate::kernel::projection::{Projection, ReprojectionLinearization};
use crate::numerics::refine::{Loss, NoiseModel};

#[allow(clippy::too_many_arguments)]
#[cfg(any(test, feature = "unstable-internals"))]
pub(in crate::kernel::multi_view) fn linearize_point(
    model: ObservationModel<'_>,
    poses: &[RelativePose],
    point: &[f64; 3],
    point_index: usize,
    gauge: GaugeState,
    loss: Loss,
    noise: NoiseModel<'_>,
    layout: VariableLayout<'_>,
    cross: &mut [f64],
) -> Option<PointLinearization> {
    linearize_point_with_hessian::<true, false, IgnoredHessian>(
        model,
        poses,
        point,
        point_index,
        gauge,
        loss,
        noise,
        layout,
        cross,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
#[cfg(feature = "faer")]
pub(in crate::kernel::multi_view) fn recompute_point_cross_rows(
    model: ObservationModel<'_>,
    poses: &[RelativePose],
    point: &[f64; 3],
    point_index: usize,
    gauge: GaugeState,
    loss: Loss,
    noise: NoiseModel<'_>,
    layout: VariableLayout<'_>,
    cross: &mut [f64],
    active_parameters: &mut [usize],
    parameter_marks: &mut [bool],
) -> Option<usize> {
    recompute_point_cross_rows_impl::<false>(
        model,
        poses,
        point,
        point_index,
        gauge,
        loss,
        noise,
        layout,
        cross,
        active_parameters,
        parameter_marks,
    )
}

#[allow(clippy::too_many_arguments)]
#[cfg(feature = "faer")]
pub(in crate::kernel::multi_view) fn recompute_point_cross_rows_translation_only(
    model: ObservationModel<'_>,
    poses: &[RelativePose],
    point: &[f64; 3],
    point_index: usize,
    gauge: GaugeState,
    loss: Loss,
    noise: NoiseModel<'_>,
    layout: VariableLayout<'_>,
    cross: &mut [f64],
    active_parameters: &mut [usize],
    parameter_marks: &mut [bool],
) -> Option<usize> {
    recompute_point_cross_rows_impl::<true>(
        model,
        poses,
        point,
        point_index,
        gauge,
        loss,
        noise,
        layout,
        cross,
        active_parameters,
        parameter_marks,
    )
}

#[allow(clippy::too_many_arguments)]
#[cfg(feature = "faer")]
fn recompute_point_cross_rows_impl<const TRANSLATION_ONLY: bool>(
    model: ObservationModel<'_>,
    poses: &[RelativePose],
    point: &[f64; 3],
    point_index: usize,
    gauge: GaugeState,
    loss: Loss,
    noise: NoiseModel<'_>,
    layout: VariableLayout<'_>,
    cross: &mut [f64],
    active_parameters: &mut [usize],
    parameter_marks: &mut [bool],
) -> Option<usize> {
    linearize_point_with_hessian_and_active::<false, TRANSLATION_ONLY, IgnoredHessian>(
        model,
        poses,
        point,
        point_index,
        gauge,
        loss,
        noise,
        layout,
        cross,
        None,
        Some(ActiveParameterTracker::new(
            active_parameters,
            parameter_marks,
        )),
    )
    .map(|(_, active_count)| active_count)
}

#[allow(clippy::too_many_arguments)]
#[cfg(any(test, feature = "unstable-internals"))]
pub(super) fn linearize_point_with_hessian<
    const POINT_TERMS: bool,
    const TRANSLATION_ONLY: bool,
    H: HessianAccumulator,
>(
    model: ObservationModel<'_>,
    poses: &[RelativePose],
    point: &[f64; 3],
    point_index: usize,
    gauge: GaugeState,
    loss: Loss,
    noise: NoiseModel<'_>,
    layout: VariableLayout<'_>,
    cross: &mut [f64],
    reduced: Option<ReducedBuffers<'_, H>>,
) -> Option<PointLinearization> {
    linearize_point_with_hessian_and_active::<POINT_TERMS, TRANSLATION_ONLY, H>(
        model,
        poses,
        point,
        point_index,
        gauge,
        loss,
        noise,
        layout,
        cross,
        reduced,
        None,
    )
    .map(|(local, _)| local)
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(super) fn linearize_point_with_hessian_and_active<
    const POINT_TERMS: bool,
    const TRANSLATION_ONLY: bool,
    H: HessianAccumulator,
>(
    model: ObservationModel<'_>,
    poses: &[RelativePose],
    point: &[f64; 3],
    point_index: usize,
    gauge: GaugeState,
    loss: Loss,
    noise: NoiseModel<'_>,
    layout: VariableLayout<'_>,
    cross: &mut [f64],
    reduced: Option<ReducedBuffers<'_, H>>,
    active: Option<ActiveParameterTracker<'_>>,
) -> Option<(PointLinearization, usize)> {
    // One branch per point, so the per-observation loop of a problem without sensors does no
    // sensor work.
    if model.has_sensors() {
        linearize_track::<POINT_TERMS, TRANSLATION_ONLY, true, MAX_RIG_BLOCK_DIMENSION, 3, H>(
            model,
            poses,
            point,
            point_index,
            gauge,
            loss,
            noise,
            layout,
            cross,
            reduced,
            active,
        )
    } else {
        linearize_track::<POINT_TERMS, TRANSLATION_ONLY, false, MAX_CAMERA_BLOCK_DIMENSION, 2, H>(
            model,
            poses,
            point,
            point_index,
            gauge,
            loss,
            noise,
            layout,
            cross,
            reduced,
            active,
        )
    }
}

/// [`linearize_point_with_hessian_and_active`] for a model with view sensors (`SENSORS`) or
/// without, whose observations have at most `WIDTH` camera coordinates in `RUNS` runs: the pose,
/// through a sensor the sensor, and the intrinsic group.
#[allow(clippy::too_many_arguments)]
fn linearize_track<
    const POINT_TERMS: bool,
    const TRANSLATION_ONLY: bool,
    const SENSORS: bool,
    const WIDTH: usize,
    const RUNS: usize,
    H: HessianAccumulator,
>(
    model: ObservationModel<'_>,
    poses: &[RelativePose],
    point: &[f64; 3],
    point_index: usize,
    gauge: GaugeState,
    loss: Loss,
    noise: NoiseModel<'_>,
    layout: VariableLayout<'_>,
    cross: &mut [f64],
    mut reduced: Option<ReducedBuffers<'_, H>>,
    mut active: Option<ActiveParameterTracker<'_>>,
) -> Option<(PointLinearization, usize)> {
    let mut local = PointLinearization {
        hessian: [[0.0; POINT_DIMENSION]; POINT_DIMENSION],
        gradient: [0.0; POINT_DIMENSION],
        cost: 0.0,
        squared_residual: 0.0,
    };
    let track = model.offsets()[point_index]..model.offsets()[point_index + 1];
    for observation in track {
        let camera = model.camera(observation);
        let rotated = rotate(&poses[camera], point);
        let body_point = [
            rotated[0] + poses[camera].translation[0],
            rotated[1] + poses[camera].translation[1],
            rotated[2] + poses[camera].translation[2],
        ];
        let (projection, intrinsic_jacobian, free_sensor) = if SENSORS {
            // Through a sensor, the camera sees the body point from its mounting. The chain rule
            // through the mounting: the residual moves with the body point as `J R_s`, so the
            // pose and point Jacobians are those of a camera at the body pose seeing the body
            // point through that derivative. A free sensor moves the camera point
            // `X = R_s B + t_s` as `exp(w) R_s B + t_s + d`: its columns are `J (e_k x R_s B)`
            // for the rotation and `J` for the translation.
            let sensor = model.view_sensor(observation);
            let mounted = rotate(sensor, &body_point);
            let camera_point = std::array::from_fn(|axis| mounted[axis] + sensor.translation[axis]);
            let (mut projection, intrinsic_jacobian) =
                model.linearize(observation, &camera_point)?;
            let free_sensor = model
                .sensor_index(observation)
                .and_then(|index| layout.sensor(index))
                .map(|(offset, _)| (offset, sensor_columns(&projection.jacobian, &mounted)));
            projection.jacobian = multiply_2x3_3x3(&projection.jacobian, &sensor.rotation);
            (projection, intrinsic_jacobian, free_sensor)
        } else {
            let (projection, intrinsic_jacobian) = model.linearize(observation, &body_point)?;
            (projection, intrinsic_jacobian, None)
        };
        accumulate_observation::<POINT_TERMS, TRANSLATION_ONLY, SENSORS, WIDTH, RUNS, H>(
            model,
            poses,
            observation,
            camera,
            rotated,
            body_point,
            projection,
            intrinsic_jacobian,
            free_sensor
                .as_ref()
                .map(|(offset, columns)| (*offset, columns)),
            gauge,
            loss,
            noise,
            layout,
            cross,
            &mut local,
            reduced.as_mut(),
            active.as_mut(),
        )?;
    }
    let active_count = active.as_ref().map_or(0, |active| active.count);
    Some((local, active_count))
}

// Inlined into each `linearize_track` instance, so the instance without sensors carries no
// sensor code. Each run-dependent call has a single call site: a second one per `SENSORS` branch
// adds instructions to this loop in the instance without sensors.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn accumulate_observation<
    const POINT_TERMS: bool,
    const TRANSLATION_ONLY: bool,
    const SENSORS: bool,
    const WIDTH: usize,
    const RUNS: usize,
    H: HessianAccumulator,
>(
    model: ObservationModel<'_>,
    poses: &[RelativePose],
    observation: usize,
    camera: usize,
    rotated: [f64; 3],
    camera_point: [f64; 3],
    projection: Projection,
    intrinsic_jacobian: Option<[[f64; 3]; 2]>,
    sensor: Option<(usize, &[[f64; MAX_POSE_DIMENSION]; 2])>,
    gauge: GaugeState,
    loss: Loss,
    noise: NoiseModel<'_>,
    layout: VariableLayout<'_>,
    cross: &mut [f64],
    local: &mut PointLinearization,
    reduced: Option<&mut ReducedBuffers<'_, H>>,
    active: Option<&mut ActiveParameterTracker<'_>>,
) -> Option<()> {
    let inverse_sigma = noise.inverse_standard_deviation(observation);
    let residual_norm = norm(&projection.residual);
    let sqrt_weight = inverse_sigma * loss.sqrt_weight(residual_norm * inverse_sigma);
    let point_jacobian = multiply_2x3_3x3(&projection.jacobian, &poses[camera].rotation);
    let mut factor = ReprojectionLinearization::new(projection, [[0.0; WIDTH]; 2], point_jacobian);
    if POINT_TERMS {
        local.cost += loss.cost(residual_norm * inverse_sigma);
        local.squared_residual += residual_norm * residual_norm;
        accumulate_point(local, &factor.point_jacobian, &factor.residual, sqrt_weight);
    }

    let pose_dimension = layout.pose_dimensions[camera];
    let intrinsic = model
        .observation_group(observation)
        .and_then(|group| layout.intrinsic(group));
    let sensor_dimension = if SENSORS {
        sensor.map_or(0, |_| MAX_POSE_DIMENSION)
    } else {
        0
    };
    if pose_dimension == 0 && intrinsic.is_none() && sensor_dimension == 0 {
        return Some(());
    }
    let camera_jacobian = &mut factor.camera_jacobian;
    let mut parameter_indices = [0usize; WIDTH];
    if pose_dimension > 0 {
        let mask = layout.pose_mask(camera);
        if TRANSLATION_ONLY || !mask.rotation() {
            let translation_motion = translation_motion(camera, gauge);
            let translation_jacobian =
                multiply_translation(&projection.jacobian, &translation_motion);
            for row in 0..2 {
                camera_jacobian[row][..pose_dimension]
                    .copy_from_slice(&translation_jacobian[row][..pose_dimension]);
            }
        } else {
            // The product chart changes R and holds t. A rotation-only camera holds
            // C = -Rᵀ t instead, so the whole camera point rotates and its derivative is
            // -[RX + t]ₓ.
            let rotation_point = if mask.translation() {
                &rotated
            } else {
                &camera_point
            };
            let pose_motion = pose_motion(rotation_point, camera, gauge);
            let pose_jacobian = multiply_pose(&projection.jacobian, &pose_motion);
            for row in 0..2 {
                camera_jacobian[row][..pose_dimension]
                    .copy_from_slice(&pose_jacobian[row][..pose_dimension]);
            }
        }
        for (local_index, parameter) in parameter_indices[..pose_dimension].iter_mut().enumerate() {
            *parameter = layout.offsets[camera] + local_index;
        }
    }
    if SENSORS && let Some((sensor_offset, sensor_jacobian)) = sensor {
        for row in 0..2 {
            camera_jacobian[row][pose_dimension..pose_dimension + MAX_POSE_DIMENSION]
                .copy_from_slice(&sensor_jacobian[row]);
        }
        for (local_index, parameter) in parameter_indices
            [pose_dimension..pose_dimension + MAX_POSE_DIMENSION]
            .iter_mut()
            .enumerate()
        {
            *parameter = sensor_offset + local_index;
        }
    }
    let intrinsic_start = pose_dimension + sensor_dimension;
    let free_intrinsic_dimension = intrinsic.map_or(0, |(_, dimension)| dimension);
    if let Some((intrinsic_offset, free_intrinsic_dimension)) = intrinsic {
        // A free intrinsic block belongs to a radial lens, whose linearization carries it.
        let intrinsic_jacobian = intrinsic_jacobian?;
        for row in 0..2 {
            camera_jacobian[row][intrinsic_start..intrinsic_start + free_intrinsic_dimension]
                .copy_from_slice(&intrinsic_jacobian[row][..free_intrinsic_dimension]);
        }
        for (local_index, parameter) in parameter_indices
            [intrinsic_start..intrinsic_start + free_intrinsic_dimension]
            .iter_mut()
            .enumerate()
        {
            *parameter = intrinsic_offset + local_index;
        }
    }
    let camera_dimension = intrinsic_start + free_intrinsic_dimension;
    // The runs are the pose's, the sensor's through one, and the intrinsic group's, the last.
    if let Some(active) = active {
        let pose_start = layout.offsets[camera];
        let pose_run = pose_start..pose_start + pose_dimension;
        let sensor_run = sensor.map_or(0..0, |(offset, _)| offset..offset + MAX_POSE_DIMENSION);
        let intrinsic_run =
            intrinsic.map_or(0..0, |(offset, dimension)| offset..offset + dimension);
        let runs: [std::ops::Range<usize>; RUNS] = std::array::from_fn(|index| match index {
            0 => pose_run.clone(),
            _ if index + 1 == RUNS => intrinsic_run.clone(),
            _ => sensor_run.clone(),
        });
        active.register(runs, cross);
    }
    let starts = std::array::from_fn(|index| match index {
        0 => 0,
        _ if index + 1 == RUNS => intrinsic_start,
        _ => pose_dimension,
    });
    accumulate_camera::<WIDTH, RUNS, H>(
        reduced,
        cross,
        &parameter_indices[..camera_dimension],
        starts,
        &factor,
        sqrt_weight,
    );
    Some(())
}

/// A free sensor's columns at the camera point `mounted + t_s`, where `jacobian` is the
/// projection's derivative in the camera point: `J (e_k x mounted)` for each rotation coordinate,
/// then `J e_k` for each translation coordinate.
fn sensor_columns(jacobian: &[[f64; 3]; 2], mounted: &[f64; 3]) -> [[f64; MAX_POSE_DIMENSION]; 2] {
    std::array::from_fn(|row| {
        let mut columns = [0.0; MAX_POSE_DIMENSION];
        for axis in 0..3 {
            let turned = cross_unit(axis, mounted);
            columns[axis] = (0..3).map(|k| jacobian[row][k] * turned[k]).sum();
            columns[3 + axis] = jacobian[row][axis];
        }
        columns
    })
}

/// `e_axis x vector`.
#[inline(always)]
fn cross_unit(axis: usize, vector: &[f64; 3]) -> [f64; 3] {
    match axis {
        0 => [0.0, -vector[2], vector[1]],
        1 => [vector[2], 0.0, -vector[0]],
        _ => [-vector[1], vector[0], 0.0],
    }
}

/// Add one observation's terms, its point Jacobian rows and residual, to its point's.
fn accumulate_point(
    local: &mut PointLinearization,
    point_jacobian: &[[f64; POINT_DIMENSION]; 2],
    residuals: &[f64; 2],
    sqrt_weight: f64,
) {
    for (residual, jacobian_row) in point_jacobian.iter().enumerate() {
        let weighted_residual = sqrt_weight * residuals[residual];
        let weighted_point = jacobian_row.map(|value| sqrt_weight * value);
        for row in 0..POINT_DIMENSION {
            local.gradient[row] += weighted_point[row] * weighted_residual;
            for column in 0..POINT_DIMENSION {
                local.hessian[row][column] += weighted_point[row] * weighted_point[column];
            }
        }
    }
}

/// Accumulate one observation's camera terms.
///
/// `parameters` holds the observation's runs, which start at the local indices `starts`: the pose
/// run at 0, then, through a sensor, the sensor run, then the intrinsic run. Each run is
/// consecutive and is one variable block, so every buffer is updated through contiguous slices
/// and the Hessian through one dense block per run pair.
fn accumulate_camera<const WIDTH: usize, const RUNS: usize, H: HessianAccumulator>(
    reduced: Option<&mut ReducedBuffers<'_, H>>,
    cross: &mut [f64],
    parameters: &[usize],
    starts: [usize; RUNS],
    factor: &ReprojectionLinearization<WIDTH, POINT_DIMENSION>,
    sqrt_weight: f64,
) {
    // Both residual rows are applied in one pass over distinct parameters.
    // Every entry still adds the first row's term before the second's, so
    // the sums match two sequential rank-one passes bit for bit.
    let [first, second] = factor
        .camera_jacobian
        .each_ref()
        .map(|row| scaled(row, sqrt_weight));
    let [point_first, point_second] = factor
        .point_jacobian
        .each_ref()
        .map(|row| scaled(row, sqrt_weight));
    // Slicing every buffer by the same range lets the compiler prove the
    // per-entry indices in bounds.
    // The pose run always starts the observation's parameters.
    let runs: [std::ops::Range<usize>; RUNS] = std::array::from_fn(|index| {
        let start = if index == 0 { 0 } else { starts[index] };
        start..starts.get(index + 1).copied().unwrap_or(parameters.len())
    });
    let (cross_rows, _) = cross.as_chunks_mut::<POINT_DIMENSION>();
    for run in runs.iter().filter(|run| !run.is_empty()) {
        let start = parameters[run.start];
        for ((target, &first), &second) in cross_rows[start..start + run.len()]
            .iter_mut()
            .zip(&first[run.clone()])
            .zip(&second[run.clone()])
        {
            add_scaled_pair(target, &point_first, first, &point_second, second);
        }
    }
    let Some(buffers) = reduced else {
        return;
    };
    let residual = factor.residual.map(|value| sqrt_weight * value);
    for run in runs.iter().filter(|run| !run.is_empty()) {
        let start = parameters[run.start];
        let terms = [&first[run.clone()], &second[run.clone()]];
        // A fixed run length unrolls the updates into straight-line code.
        match run.len() {
            1 => buffers.add_run::<1>(start, terms, residual),
            2 => buffers.add_run::<2>(start, terms, residual),
            3 => buffers.add_run::<3>(start, terms, residual),
            4 => buffers.add_run::<4>(start, terms, residual),
            5 => buffers.add_run::<5>(start, terms, residual),
            6 => buffers.add_run::<6>(start, terms, residual),
            len => buffers.add_run_terms(start..start + len, terms, residual),
        }
    }
    for (index, row_run) in runs.iter().enumerate() {
        if row_run.is_empty() {
            continue;
        }
        let rows = &parameters[row_run.clone()];
        let row_terms = [&first[row_run.clone()], &second[row_run.clone()]];
        for column_run in runs[..index].iter().filter(|run| !run.is_empty()) {
            let columns = &parameters[column_run.clone()];
            let column_terms = [&first[column_run.clone()], &second[column_run.clone()]];
            buffers
                .hessian
                .add_gram(rows, columns, false, row_terms, column_terms);
        }
        buffers
            .hessian
            .add_gram(rows, rows, true, row_terms, row_terms);
    }
}

/// Add `left[k] * left_scale`, then `right[k] * right_scale`, to `target[k]`.
#[inline(always)]
pub(in crate::kernel::multi_view) fn add_scaled_pair(
    target: &mut [f64],
    left: &[f64],
    left_scale: f64,
    right: &[f64],
    right_scale: f64,
) {
    for ((target, left), right) in target.iter_mut().zip(left).zip(right) {
        *target += left * left_scale;
        *target += right * right_scale;
    }
}

#[allow(clippy::too_many_arguments)]
#[cfg(feature = "faer")]
pub(in crate::kernel::multi_view) fn point_step_with_prior_and_damping_norm(
    model: ObservationModel<'_>,
    poses: &[RelativePose],
    point: &[f64; 3],
    point_index: usize,
    gauge: GaugeState,
    loss: Loss,
    noise: NoiseModel<'_>,
    damping: f64,
    camera_step: &[f64],
    layout: VariableLayout<'_>,
    cross: &mut [f64],
    active_parameters: &mut [usize],
    parameter_marks: &mut [bool],
    prior: Option<&PointPrior>,
) -> Option<([f64; 3], f64)> {
    point_step_with_prior_and_damping_norm_impl::<false>(
        model,
        poses,
        point,
        point_index,
        gauge,
        loss,
        noise,
        damping,
        camera_step,
        layout,
        cross,
        active_parameters,
        parameter_marks,
        prior,
    )
    .map(|point_step| (point_step.step, point_step.damping_norm))
}

#[allow(clippy::too_many_arguments)]
#[cfg(feature = "faer")]
pub(in crate::kernel::multi_view) fn point_step_with_prior_and_damping_norm_translation_only(
    model: ObservationModel<'_>,
    poses: &[RelativePose],
    point: &[f64; 3],
    point_index: usize,
    gauge: GaugeState,
    loss: Loss,
    noise: NoiseModel<'_>,
    damping: f64,
    camera_step: &[f64],
    layout: VariableLayout<'_>,
    cross: &mut [f64],
    active_parameters: &mut [usize],
    parameter_marks: &mut [bool],
    prior: Option<&PointPrior>,
) -> Option<([f64; 3], f64)> {
    point_step_with_prior_and_damping_norm_impl::<true>(
        model,
        poses,
        point,
        point_index,
        gauge,
        loss,
        noise,
        damping,
        camera_step,
        layout,
        cross,
        active_parameters,
        parameter_marks,
        prior,
    )
    .map(|point_step| (point_step.step, point_step.damping_norm))
}

/// The held-point terms of free point `point_index` for `camera_step`: `½ δpᵀ V̂ δp` and
/// `gᵀ δp`, with `δp = −V̂⁻¹ (g + Wᵀ δc)` its conditional step, `V̂` its damped block and `g` its
/// gradient, priors included, linearized at the current state as the assembly linearizes it.
///
/// The reduced model credits every point with its conditional step. A candidate that keeps the
/// point in place loses `½ δpᵀ (V + 2λD) δp` of model reduction, of which the damping norms of
/// the moved points already leave out `½ λ δpᵀ D δp`, and `−gᵀΔ` loses `−gᵀ δp`.
#[allow(clippy::too_many_arguments)]
#[cfg(feature = "faer")]
pub(in crate::kernel::multi_view) fn held_point_terms(
    model: ObservationModel<'_>,
    poses: &[RelativePose],
    point: &[f64; 3],
    point_index: usize,
    gauge: GaugeState,
    loss: Loss,
    noise: NoiseModel<'_>,
    damping: f64,
    camera_step: &[f64],
    layout: VariableLayout<'_>,
    cross: &mut [f64],
    active_parameters: &mut [usize],
    parameter_marks: &mut [bool],
    prior: Option<&PointPrior>,
) -> Option<(f64, f64)> {
    let point_step = match layout.pose_variables {
        super::super::CameraPoseVariables::RotationAndTranslation => {
            point_step_with_prior_and_damping_norm_impl::<false>
        }
        super::super::CameraPoseVariables::TranslationOnly => {
            point_step_with_prior_and_damping_norm_impl::<true>
        }
    };
    point_step(
        model,
        poses,
        point,
        point_index,
        gauge,
        loss,
        noise,
        damping,
        camera_step,
        layout,
        cross,
        active_parameters,
        parameter_marks,
        prior,
    )
    .map(|point_step| (point_step.held_energy, point_step.gradient_step))
}

/// Whether point `point_index` is weak at `point` with the cameras `poses`: its block, weighted
/// as the assembly weighs it and without priors, has an eigenvalue ratio at most
/// [`POINT_BLOCK_QUARANTINE_RCOND`](crate::kernel::POINT_BLOCK_QUARANTINE_RCOND), the public
/// weak-point rule, or an observing camera does not project it.
#[cfg(feature = "faer")]
pub(in crate::kernel::multi_view) fn point_is_weak(
    model: ObservationModel<'_>,
    poses: &[RelativePose],
    point: &[f64; 3],
    point_index: usize,
    loss: Loss,
    noise: NoiseModel<'_>,
) -> bool {
    evaluate_track(
        model,
        poses,
        point,
        point_index,
        loss,
        noise,
        0.0,
        true,
        None,
    )
    .is_none_or(|track| {
        crate::kernel::point_block_eigenvalue_ratio(&track.information)
            <= crate::kernel::POINT_BLOCK_QUARANTINE_RCOND
    })
}

/// The Gauss-Newton step of free point `point_index` alone, its cameras held: `δp = -(V + μD)⁻¹ g`
/// with `V` and `g` its normal block and gradient linearized as the assembly linearizes them,
/// without priors, and `μ = 1e-6` of Marquardt damping, which only keeps a nearly singular block
/// factorable; and the cost reduction its model predicts, `-½ gᵀ δp`. `None` when an observing
/// camera does not project the point or its block does not factor.
#[allow(clippy::too_many_arguments)]
#[cfg(feature = "faer")]
pub(in crate::kernel::multi_view) fn point_gauss_newton_step(
    model: ObservationModel<'_>,
    poses: &[RelativePose],
    point: &[f64; 3],
    point_index: usize,
    gauge: GaugeState,
    loss: Loss,
    noise: NoiseModel<'_>,
    layout: VariableLayout<'_>,
    cross: &mut [f64],
    active_parameters: &mut [usize],
    parameter_marks: &mut [bool],
) -> Option<([f64; 3], f64)> {
    const POINT_ONLY_DAMPING: f64 = 1e-6;
    let linearize = match layout.pose_variables {
        super::super::CameraPoseVariables::RotationAndTranslation => {
            linearize_point_with_hessian_and_active::<true, false, IgnoredHessian>
        }
        super::super::CameraPoseVariables::TranslationOnly => {
            linearize_point_with_hessian_and_active::<true, true, IgnoredHessian>
        }
    };
    let (local, _) = linearize(
        model,
        poses,
        point,
        point_index,
        gauge,
        loss,
        noise,
        layout,
        cross,
        None,
        Some(ActiveParameterTracker::new(
            active_parameters,
            parameter_marks,
        )),
    )?;
    let factor = PointBlockFactor::new(&local.hessian, POINT_ONLY_DAMPING)?;
    let step = factor.solve(&local.gradient).map(|value| -value);
    let reduction = -0.5 * dot3(&local.gradient, &step);
    (step.iter().all(|value| value.is_finite()) && reduction.is_finite())
        .then_some((step, reduction))
}

/// Robust cost of free point `point_index`'s track at `point`, or `None` when an observing camera
/// does not project it or sits on it against `scene_length`.
#[cfg(feature = "faer")]
pub(in crate::kernel::multi_view) fn admissible_point_cost(
    model: ObservationModel<'_>,
    poses: &[RelativePose],
    point: &[f64; 3],
    point_index: usize,
    loss: Loss,
    noise: NoiseModel<'_>,
    scene_length: f64,
) -> Option<f64> {
    admitted_point_cost(
        model,
        poses,
        point,
        point_index,
        loss,
        noise,
        scene_length,
        Admission::Collapse,
        None,
    )
}

/// One free point's conditional step and the terms of the prediction it enters.
#[derive(Clone, Copy)]
#[cfg(feature = "faer")]
struct ConditionalPointStep {
    /// `δp = −V̂⁻¹ b`, with `b = g + Wᵀ δc`.
    step: [f64; 3],
    /// `δpᵀ D δp`.
    damping_norm: f64,
    /// `½ δpᵀ V̂ δp = ½ bᵀ V̂⁻¹ b`.
    held_energy: f64,
    /// `gᵀ δp`.
    gradient_step: f64,
}

#[allow(clippy::too_many_arguments)]
#[cfg(feature = "faer")]
fn point_step_with_prior_and_damping_norm_impl<const TRANSLATION_ONLY: bool>(
    model: ObservationModel<'_>,
    poses: &[RelativePose],
    point: &[f64; 3],
    point_index: usize,
    gauge: GaugeState,
    loss: Loss,
    noise: NoiseModel<'_>,
    damping: f64,
    camera_step: &[f64],
    layout: VariableLayout<'_>,
    cross: &mut [f64],
    active_parameters: &mut [usize],
    parameter_marks: &mut [bool],
    prior: Option<&PointPrior>,
) -> Option<ConditionalPointStep> {
    let (mut local, active_count) =
        linearize_point_with_hessian_and_active::<true, TRANSLATION_ONLY, IgnoredHessian>(
            model,
            poses,
            point,
            point_index,
            gauge,
            loss,
            noise,
            layout,
            cross,
            None,
            Some(ActiveParameterTracker::new(
                active_parameters,
                parameter_marks,
            )),
        )?;
    if let Some(prior) = prior {
        accumulate_point_prior(&mut local, point, prior, 1.0);
    }
    let factor = PointBlockFactor::new(&local.hessian, damping)?;
    let mut right = local.gradient;
    for &parameter in &active_parameters[..active_count] {
        for coordinate in 0..POINT_DIMENSION {
            right[coordinate] +=
                cross[parameter * POINT_DIMENSION + coordinate] * camera_step[parameter];
        }
    }
    let step = factor.solve(&right).map(|value| -value);
    let diagonal_scale = local
        .hessian
        .iter()
        .enumerate()
        .map(|(coordinate, row)| row[coordinate])
        .fold(0.0, f64::max);
    let floor = 64.0 * f64::EPSILON * diagonal_scale;
    let damping_norm = local
        .hessian
        .iter()
        .enumerate()
        .map(|(coordinate, row)| row[coordinate].max(floor) * step[coordinate] * step[coordinate])
        .sum();
    Some(ConditionalPointStep {
        step,
        damping_norm,
        held_energy: -0.5 * dot3(&right, &step),
        gradient_step: dot3(&local.gradient, &step),
    })
}

/// A held control has no estimated depth, so parallax is not an acceptance gate.
#[cfg(feature = "faer")]
pub(in crate::kernel::multi_view) fn fixed_point_cost(
    model: ObservationModel<'_>,
    poses: &[RelativePose],
    point: &[f64; 3],
    point_index: usize,
    loss: Loss,
    noise: NoiseModel<'_>,
) -> Option<f64> {
    admitted_point_cost(
        model,
        poses,
        point,
        point_index,
        loss,
        noise,
        0.0,
        Admission::Projection,
        None,
    )
}

/// One free point of a Levenberg-Marquardt candidate.
#[cfg(feature = "faer")]
#[derive(Clone, Copy, Debug)]
pub(in crate::kernel::multi_view) struct CandidatePoint {
    /// The stepped point, or the previous point when the step was not taken.
    pub(in crate::kernel::multi_view) position: [f64; 3],
    pub(in crate::kernel::multi_view) cost: f64,
    pub(in crate::kernel::multi_view) moved: bool,
}

/// Evaluate one free point of a candidate step, with its prior if it has one.
///
/// A point whose step would leave it behind a camera, collapsed onto one, or with its block, its
/// prior included, below the candidate rule's eigenvalue ratio keeps its previous position, so one
/// point running to infinity does not veto the step of every camera and point. The step is
/// rejected only when the camera step puts the previous position behind a camera or collapses a
/// camera onto it against the scene; a previous position that already was so is held as is.
#[allow(clippy::too_many_arguments)]
#[cfg(feature = "faer")]
pub(in crate::kernel::multi_view) fn candidate_point(
    current_sensors: Option<&SensorState<'_>>,
    model: ObservationModel<'_>,
    poses: &[RelativePose],
    candidate_poses: &[RelativePose],
    previous: &[f64; 3],
    stepped: [f64; 3],
    point_index: usize,
    loss: Loss,
    noise: NoiseModel<'_>,
    scene_length: f64,
    prior: Option<&PointPrior>,
) -> Option<CandidatePoint> {
    let decision = candidate_rule(|cameras, point, admission| {
        let point = match point {
            Iterate::Current => previous,
            Iterate::Candidate => &stepped,
        };
        // A rig's current cameras are the view poses of the current state.
        if let (Iterate::Current, Some(current_sensors)) = (cameras, current_sensors) {
            return admitted_point_cost(
                model.with_sensors(current_sensors),
                poses,
                point,
                point_index,
                loss,
                noise,
                scene_length,
                admission,
                prior,
            );
        }
        let poses = match cameras {
            Iterate::Current => poses,
            Iterate::Candidate => candidate_poses,
        };
        admitted_point_cost(
            model,
            poses,
            point,
            point_index,
            loss,
            noise,
            scene_length,
            admission,
            prior,
        )
    })?;
    Some(match decision {
        PointCandidate::Moved(cost) => CandidatePoint {
            position: stepped,
            cost,
            moved: true,
        },
        PointCandidate::Held(cost) => CandidatePoint {
            position: *previous,
            cost,
            moved: false,
        },
    })
}

/// Robust cost of a point's track, or `None` when it fails `admission` against `scene_length`;
/// [`Admission::Conditioned`] judges its block with `prior`'s information.
#[allow(clippy::too_many_arguments)]
#[cfg(feature = "faer")]
fn admitted_point_cost(
    model: ObservationModel<'_>,
    poses: &[RelativePose],
    point: &[f64; 3],
    point_index: usize,
    loss: Loss,
    noise: NoiseModel<'_>,
    scene_length: f64,
    admission: Admission,
    prior: Option<&PointPrior>,
) -> Option<f64> {
    let conditioned = admission == Admission::Conditioned;
    let track = evaluate_track(
        model,
        poses,
        point,
        point_index,
        loss,
        noise,
        scene_length,
        conditioned,
        prior.filter(|_| conditioned),
    )?;
    admission
        .admits(&track.geometry, &track.information)
        .then_some(track.cost)
}

/// A point's track evaluated at one state.
#[cfg(feature = "faer")]
struct TrackEvaluation {
    /// Robust cost of its observations.
    cost: f64,
    geometry: TrackGeometry,
    /// Its block `sum w Jᵀ J` over the observations, weighted as the assembly weighs them, plus
    /// the prior's information; zero unless asked for.
    information: [[f64; 3]; 3],
}

/// Evaluate point `point_index`'s track at `point`, its block when `information` is set; `None`
/// when an observing camera does not project it.
#[allow(clippy::too_many_arguments)]
#[cfg(feature = "faer")]
fn evaluate_track(
    model: ObservationModel<'_>,
    poses: &[RelativePose],
    point: &[f64; 3],
    point_index: usize,
    loss: Loss,
    noise: NoiseModel<'_>,
    scene_length: f64,
    information: bool,
    prior: Option<&PointPrior>,
) -> Option<TrackEvaluation> {
    let mut track = if model.has_sensors() {
        evaluate_track_with::<true>(
            model,
            poses,
            point,
            point_index,
            loss,
            noise,
            scene_length,
            information,
        )
    } else {
        evaluate_track_with::<false>(
            model,
            poses,
            point,
            point_index,
            loss,
            noise,
            scene_length,
            information,
        )
    }?;
    if let Some(prior) = prior {
        let mut local = PointLinearization {
            hessian: track.information,
            gradient: [0.0; POINT_DIMENSION],
            cost: 0.0,
            squared_residual: 0.0,
        };
        accumulate_point_prior(&mut local, point, prior, 1.0);
        track.information = local.hessian;
    }
    Some(track)
}

/// [`evaluate_track`] for a model with view sensors (`SENSORS`) or without, before the prior.
#[allow(clippy::too_many_arguments)]
#[cfg(feature = "faer")]
fn evaluate_track_with<const SENSORS: bool>(
    model: ObservationModel<'_>,
    poses: &[RelativePose],
    point: &[f64; 3],
    point_index: usize,
    loss: Loss,
    noise: NoiseModel<'_>,
    scene_length: f64,
    information: bool,
) -> Option<TrackEvaluation> {
    let mut track = TrackEvaluation {
        cost: 0.0,
        geometry: TrackGeometry::with_scene_length(scene_length),
        information: [[0.0; POINT_DIMENSION]; POINT_DIMENSION],
    };
    let observations = model.offsets()[point_index]..model.offsets()[point_index + 1];
    for observation in observations {
        // Through a sensor, the camera is the view's composed pose.
        let pose = if SENSORS {
            model.view_camera(observation)
        } else {
            &poses[model.camera(observation)]
        };
        let camera_point = transform(pose, point);
        // The camera point's ray from the camera center, in world axes.
        let ray = rotate_transposed(&pose.rotation, &camera_point);
        let projection = model.project(observation, &camera_point)?;
        track.geometry.push(ray);
        let inverse_sigma = noise.inverse_standard_deviation(observation);
        let residual_norm = norm(&projection.residual);
        track.cost += loss.cost(residual_norm * inverse_sigma);
        if information {
            let sqrt_weight = inverse_sigma * loss.sqrt_weight(residual_norm * inverse_sigma);
            let point_jacobian = multiply_2x3_3x3(&projection.jacobian, &pose.rotation);
            for jacobian_row in &point_jacobian {
                let weighted = jacobian_row.map(|value| sqrt_weight * value);
                for row in 0..POINT_DIMENSION {
                    for column in 0..POINT_DIMENSION {
                        track.information[row][column] += weighted[row] * weighted[column];
                    }
                }
            }
        }
    }
    Some(track)
}

pub(super) fn pose_motion(
    rotated: &[f64; 3],
    camera: usize,
    gauge: GaugeState,
) -> [[f64; MAX_POSE_DIMENSION]; 3] {
    let mut motion = [
        [0.0, rotated[2], -rotated[1], 0.0, 0.0, 0.0],
        [-rotated[2], 0.0, rotated[0], 0.0, 0.0, 0.0],
        [rotated[1], -rotated[0], 0.0, 0.0, 0.0, 0.0],
    ];
    if gauge.fixed_camera == Some(camera) {
        for (coordinate, row) in motion.iter_mut().enumerate() {
            row[3] = gauge.baseline * gauge.basis[0][coordinate];
            row[4] = gauge.baseline * gauge.basis[1][coordinate];
        }
    } else {
        for (coordinate, row) in motion.iter_mut().enumerate() {
            row[3 + coordinate] = 1.0;
        }
    }
    motion
}

fn translation_motion(camera: usize, gauge: GaugeState) -> [[f64; 3]; 3] {
    let mut motion = [[0.0; 3]; 3];
    if gauge.fixed_camera == Some(camera) {
        for (coordinate, row) in motion.iter_mut().enumerate() {
            row[0] = gauge.baseline * gauge.basis[0][coordinate];
            row[1] = gauge.baseline * gauge.basis[1][coordinate];
        }
    } else {
        for (coordinate, row) in motion.iter_mut().enumerate() {
            row[coordinate] = 1.0;
        }
    }
    motion
}

pub(super) fn multiply_pose(
    left: &[[f64; 3]; 2],
    right: &[[f64; MAX_POSE_DIMENSION]; 3],
) -> [[f64; MAX_POSE_DIMENSION]; 2] {
    std::array::from_fn(|row| {
        std::array::from_fn(|column| {
            (0..3)
                .map(|inner| left[row][inner] * right[inner][column])
                .sum()
        })
    })
}

fn multiply_translation(left: &[[f64; 3]; 2], right: &[[f64; 3]; 3]) -> [[f64; 3]; 2] {
    std::array::from_fn(|row| {
        std::array::from_fn(|column| {
            (0..3)
                .map(|inner| left[row][inner] * right[inner][column])
                .sum()
        })
    })
}

pub(super) fn multiply_2x3_3x3(left: &[[f64; 3]; 2], right: &[[f64; 3]; 3]) -> [[f64; 3]; 2] {
    std::array::from_fn(|row| {
        std::array::from_fn(|column| {
            (0..3)
                .map(|inner| left[row][inner] * right[inner][column])
                .sum()
        })
    })
}

#[inline(always)]
pub(in crate::kernel::multi_view) fn cross_row(cross: &[f64], row: usize) -> [f64; 3] {
    cross.as_chunks::<POINT_DIMENSION>().0[row]
}

/// `rotation^T * vector`: a camera-frame vector expressed in world axes.
#[cfg(feature = "faer")]
#[inline]
fn rotate_transposed(rotation: &[[f64; 3]; 3], vector: &[f64; 3]) -> [f64; 3] {
    std::array::from_fn(|axis| {
        rotation[0][axis] * vector[0]
            + rotation[1][axis] * vector[1]
            + rotation[2][axis] * vector[2]
    })
}
