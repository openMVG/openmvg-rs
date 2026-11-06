// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Variable layout, gauge state, and active-parameter tracking.

use super::{POINT_DIMENSION, norm};
use crate::kernel::RelativePose;
#[cfg(feature = "faer")]
use crate::kernel::multi_view::CameraPoseVariables;
#[cfg(any(test, feature = "unstable-internals"))]
use crate::kernel::multi_view::FixedVariableBlocks;
use crate::kernel::multi_view::ScaleGauge;
#[cfg(any(test, feature = "unstable-internals"))]
use crate::kernel::multi_view::dense::DenseBundleAdjustmentWorkspace;
use crate::numerics::manifold;

#[derive(Clone, Copy)]
pub(in crate::kernel::multi_view) struct VariableLayout<'a> {
    pub offsets: &'a [usize],
    pub pose_dimensions: &'a [usize],
    pub intrinsic_offsets: &'a [usize],
    pub intrinsic_dimensions: &'a [usize],
    /// Each sensor's first coordinate and coordinate count: six for a free sensor, its rotation
    /// then its translation, none for a fixed one; empty without free sensors.
    pub sensor_offsets: &'a [usize],
    pub sensor_dimensions: &'a [usize],
    pub pose_masks: &'a [crate::PoseVariables],
    #[cfg(feature = "faer")]
    pub pose_variables: CameraPoseVariables,
}

impl<'a> VariableLayout<'a> {
    #[cfg(test)]
    pub const fn calibrated(offsets: &'a [usize], dimensions: &'a [usize]) -> Self {
        Self {
            offsets,
            pose_dimensions: dimensions,
            intrinsic_offsets: &[],
            intrinsic_dimensions: &[],
            sensor_offsets: &[],
            sensor_dimensions: &[],
            pose_masks: &[],
            #[cfg(feature = "faer")]
            pose_variables: CameraPoseVariables::RotationAndTranslation,
        }
    }

    #[cfg(all(feature = "faer", test))]
    pub const fn with_pose_masks(mut self, masks: &'a [crate::PoseVariables]) -> Self {
        self.pose_masks = masks;
        self
    }

    #[inline]
    pub(in crate::kernel::multi_view) fn pose_mask(self, camera: usize) -> crate::PoseVariables {
        self.pose_masks
            .get(camera)
            .copied()
            .unwrap_or(crate::PoseVariables::FREE)
    }

    #[inline]
    pub(in crate::kernel::multi_view) fn intrinsic(self, group: usize) -> Option<(usize, usize)> {
        let dimension = self.intrinsic_dimensions.get(group).copied().unwrap_or(0);
        (dimension > 0).then(|| (self.intrinsic_offsets[group], dimension))
    }

    /// The first coordinate and coordinate count of sensor `sensor`, `None` when it is fixed.
    #[inline]
    pub(in crate::kernel::multi_view) fn sensor(self, sensor: usize) -> Option<(usize, usize)> {
        let dimension = self.sensor_dimensions.get(sensor).copied().unwrap_or(0);
        (dimension > 0).then(|| (self.sensor_offsets[sensor], dimension))
    }
}

#[derive(Clone, Copy)]
pub(in crate::kernel::multi_view) struct GaugeState {
    pub fixed_camera: Option<usize>,
    /// The fixed-baseline camera's distance `rho0` from the anchor, the radius of the sphere its
    /// translation moves on: its sphere columns and its retraction read it.
    pub baseline: f64,
    /// The length a camera must not collapse onto in the candidate rule: zero, no length, unless
    /// set by [`Self::with_scene_length`], which the solves do with
    /// [`ObservationModel::scene_length`](super::super::model::ObservationModel::scene_length).
    #[cfg_attr(not(feature = "faer"), allow(dead_code))]
    pub scene_length: f64,
    #[cfg_attr(not(feature = "faer"), allow(dead_code))]
    pub direction: [f64; 3],
    pub basis: [[f64; 3]; 2],
}

impl GaugeState {
    pub fn new(gauge: ScaleGauge, poses: &[RelativePose]) -> Self {
        match gauge {
            ScaleGauge::Free => Self {
                fixed_camera: None,
                baseline: 0.0,
                scene_length: 0.0,
                direction: [0.0; 3],
                basis: [[0.0; 3]; 2],
            },
            ScaleGauge::FixedBaseline { camera } => {
                let baseline = norm(&poses[camera].translation);
                let direction = poses[camera].translation.map(|value| value / baseline);
                Self {
                    fixed_camera: Some(camera),
                    baseline,
                    scene_length: 0.0,
                    direction,
                    basis: manifold::s2_tangent_basis(&direction),
                }
            }
        }
    }

    #[cfg(feature = "faer")]
    pub fn with_scene_length(mut self, scene_length: f64) -> Self {
        self.scene_length = scene_length;
        self
    }

    /// The state with the baseline `rho0` in place of the current distance, which a solve reads
    /// once at its start: each retraction puts the camera at that distance again, so rounding
    /// cannot drift the baseline from one iteration to the next. The direction and its tangent
    /// basis still follow the current pose.
    #[cfg(feature = "faer")]
    pub fn with_baseline(mut self, rho0: f64) -> Self {
        if self.fixed_camera.is_some() {
            self.baseline = rho0;
        }
        self
    }
}

#[cfg(test)]
pub(in crate::kernel::multi_view) fn configure_layout(
    workspace: &mut DenseBundleAdjustmentWorkspace,
    camera_count: usize,
    gauge: ScaleGauge,
    intrinsic_dimension: usize,
) -> usize {
    configure_layout_with_fixed(
        workspace,
        camera_count,
        gauge,
        intrinsic_dimension,
        FixedVariableBlocks::NONE,
    )
}

#[cfg(any(test, feature = "unstable-internals"))]
pub(in crate::kernel::multi_view) fn configure_layout_with_fixed(
    workspace: &mut DenseBundleAdjustmentWorkspace,
    camera_count: usize,
    gauge: ScaleGauge,
    intrinsic_dimension: usize,
    fixed: FixedVariableBlocks<'_>,
) -> usize {
    let mut offset = 0;
    for camera in 0..camera_count {
        let pose_dimension = if camera == 0 || is_fixed(fixed.camera_poses, camera) {
            0
        } else if gauge_camera(gauge) == Some(camera) {
            5
        } else {
            6
        };
        let free_intrinsic_dimension = if intrinsic_dimension == 0 {
            0
        } else {
            fixed.intrinsic_dimension(camera)
        };
        let dimension = pose_dimension + free_intrinsic_dimension;
        workspace.camera_offsets[camera] = offset;
        workspace.camera_dimensions[camera] = dimension;
        workspace.camera_pose_dimensions[camera] = pose_dimension;
        workspace.intrinsic_offsets[camera] = offset + pose_dimension;
        workspace.intrinsic_dimensions[camera] = free_intrinsic_dimension;
        offset += dimension;
    }
    offset
}

#[cfg(feature = "unstable-internals")]
pub(in crate::kernel::multi_view) fn configure_grouped_layout_with_fixed(
    workspace: &mut DenseBundleAdjustmentWorkspace,
    camera_count: usize,
    gauge: ScaleGauge,
    intrinsic_group_count: usize,
    fixed: FixedVariableBlocks<'_>,
) -> usize {
    let mut offset = 0;
    for camera in 0..camera_count {
        let dimension = if camera == 0 || is_fixed(fixed.camera_poses, camera) {
            0
        } else if gauge_camera(gauge) == Some(camera) {
            5
        } else {
            6
        };
        workspace.camera_offsets[camera] = offset;
        workspace.camera_dimensions[camera] = dimension;
        workspace.camera_pose_dimensions[camera] = dimension;
        offset += dimension;
    }
    for group in 0..intrinsic_group_count {
        let dimension = fixed.intrinsic_dimension(group);
        workspace.intrinsic_offsets[group] = offset;
        workspace.intrinsic_dimensions[group] = dimension;
        offset += dimension;
    }
    offset
}

#[cfg(any(test, feature = "unstable-internals"))]
const fn gauge_camera(gauge: ScaleGauge) -> Option<usize> {
    match gauge {
        ScaleGauge::Free => None,
        ScaleGauge::FixedBaseline { camera } => Some(camera),
    }
}

#[inline]
pub(super) const fn is_fixed(mask: &[bool], index: usize) -> bool {
    !mask.is_empty() && mask[index]
}

/// Whether point `point` is out of the objective under the `inactive` mask, which is empty when
/// every point is in it.
#[inline]
pub(super) const fn is_inactive(inactive: &[bool], point: usize) -> bool {
    !inactive.is_empty() && inactive[point]
}

pub(super) struct ActiveParameterTracker<'a> {
    active_parameters: &'a mut [usize],
    parameter_marks: &'a mut [bool],
    pub(super) count: usize,
}

impl<'a> ActiveParameterTracker<'a> {
    pub(super) fn new(active_parameters: &'a mut [usize], parameter_marks: &'a mut [bool]) -> Self {
        Self {
            active_parameters,
            parameter_marks,
            count: 0,
        }
    }

    /// Register the parameter runs of an observation, each a whole variable
    /// block, and zero the cross rows of the new ones.
    pub(super) fn register<const N: usize>(
        &mut self,
        runs: [std::ops::Range<usize>; N],
        cross: &mut [f64],
    ) {
        let (cross_rows, _) = cross.as_chunks_mut::<POINT_DIMENSION>();
        for run in runs.into_iter().filter(|run| !run.is_empty()) {
            // A block is new exactly when its first parameter is, so only that
            // parameter is marked.
            if std::mem::replace(&mut self.parameter_marks[run.start], true) {
                continue;
            }
            let count = self.count + run.len();
            for (slot, parameter) in self.active_parameters[self.count..count]
                .iter_mut()
                .zip(run.clone())
            {
                *slot = parameter;
            }
            self.count = count;
            zero_rows(&mut cross_rows[run]);
        }
    }
}

/// Zero `rows`, a run of one variable block: a fixed-size store for every block width, which
/// stays inline in every caller instead of becoming a `memset` call.
#[inline(always)]
fn zero_rows(rows: &mut [[f64; POINT_DIMENSION]]) {
    fn fixed<const N: usize>(rows: &mut [[f64; POINT_DIMENSION]]) -> bool {
        match <&mut [[f64; POINT_DIMENSION]; N]>::try_from(rows) {
            Ok(rows) => {
                *rows = [[0.0; POINT_DIMENSION]; N];
                true
            }
            Err(_) => false,
        }
    }
    let zeroed = match rows.len() {
        1 => fixed::<1>(rows),
        2 => fixed::<2>(rows),
        3 => fixed::<3>(rows),
        4 => fixed::<4>(rows),
        5 => fixed::<5>(rows),
        6 => fixed::<6>(rows),
        _ => false,
    };
    if !zeroed {
        rows.fill([0.0; POINT_DIMENSION]);
    }
}

impl Drop for ActiveParameterTracker<'_> {
    fn drop(&mut self) {
        for &parameter in &self.active_parameters[..self.count] {
            self.parameter_marks[parameter] = false;
        }
    }
}
