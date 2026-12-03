// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The frame, order and calibration tables in which the native multi-view kernels solve a
//! checked problem.

use super::gauge::{CalibratedGaugePlan, observed_cameras};
use super::world_rebase::WorldRebase;
use crate::kernel::RelativePose;
use crate::kernel::multi_view::self_calibration::RadialCamera;
use crate::kernel::multi_view::{
    CameraPoseVariables, FixedVariableBlocks, PixelObservation, ScaleGauge,
};
use crate::{BundleObservation, BundleProblem, PoseVariables, SolveError};
use openmvg_core::camera::Camera;

/// A checked [`BundleProblem`] as the native multi-view kernels take it: in the anchor's frame at
/// the requested scale, the anchor camera first, the observations grouped by point, and the
/// calibration each observation needs.
///
/// The kernel cameras are the poses, each seen through the one intrinsic block of its observed
/// views, or, when some observed pose is seen through two or more intrinsic blocks or some view
/// through a sensor, the problem's views, each taken from the lowered camera of its pose
/// (`view_poses`) through its fixed sensor (`view_sensors`).
///
/// `O` is what an observation measures: a pixel, or a bearing for angular residuals. The
/// calibration is either a table of fixed cameras, for pixels with fixed intrinsics, or a table of
/// radial intrinsic groups, when the solve refines them, with the fixed cameras of the groups the
/// radial model cannot represent; the other table stays empty, and so do both for bearings, which
/// carry their calibration.
pub(super) struct Lowered<O = PixelObservation> {
    /// The anchor frame and the requested physical scale.
    pub(super) rebase: WorldRebase,
    /// The problem index of each lowered camera: the anchor, then the others in problem order.
    pub(super) camera_source_order: Vec<usize>,
    pub(super) poses: Vec<RelativePose>,
    pub(super) points: Vec<[f64; 3]>,
    /// Point `j`'s observations are `observations[point_offsets[j]..point_offsets[j + 1]]`, in
    /// problem order. Each observation names its lowered camera, or its problem view when
    /// `view_poses` is not empty.
    pub(super) observations: Vec<O>,
    pub(super) point_offsets: Vec<usize>,
    /// The problem index of each observation, for tests.
    #[cfg(test)]
    pub(super) observation_source_order: Vec<usize>,
    /// The gauge plan's pose masks in lowered camera order: the input masks, with the anchor held
    /// whole when nothing else fixes the frame.
    pub(super) pose_masks: Vec<PoseVariables>,
    pub(super) fixed_poses: Vec<bool>,
    pub(super) fixed_points: Vec<bool>,
    pub(super) gauge: ScaleGauge,
    /// Fixed intrinsics: one camera per lowered camera, or one per problem view when
    /// `view_poses` is not empty.
    pub(super) cameras: Vec<Camera>,
    /// The lowered camera of each problem view's pose, when the observations name views; empty
    /// when they name lowered cameras.
    pub(super) view_poses: Vec<usize>,
    /// Each problem view's sensor, an index into `sensors`, when some observation is seen through
    /// a sensor; empty otherwise.
    pub(super) view_sensors: Vec<usize>,
    /// The problem's sensors in the native frame, then the identity when some view is seen
    /// without a sensor; empty without sensors.
    pub(super) sensors: Vec<RelativePose>,
    /// Whether each of `sensors` is refined, by the gauge plan's sensor masks, when one is;
    /// empty otherwise.
    pub(super) free_sensors: Vec<bool>,
    /// Free intrinsics: the problem index of each lowered intrinsic block, the blocks some
    /// observation uses, in problem order. A block no observation uses stays out of the tables
    /// and keeps its input values.
    pub(super) intrinsic_source_order: Vec<usize>,
    /// Free intrinsics: the radial camera of each lowered block.
    pub(super) intrinsics: Vec<RadialCamera>,
    /// Free intrinsics: the lowered block of each lowered camera, or of each problem view when
    /// the observations name views.
    pub(super) camera_to_intrinsic: Vec<usize>,
    /// Free intrinsics: whether each lowered block is fixed.
    pub(super) fixed_intrinsics: Vec<bool>,
    /// Free intrinsics: the length of each lowered block's free `(log f, k1, k2)` prefix.
    pub(super) intrinsic_dimensions: Vec<usize>,
    /// The fixed lens of each lowered intrinsic block, or empty when every block is radial: `Some`
    /// for a fixed block the radial model cannot represent (a fisheye or spherical camera, or a
    /// pinhole or Brown-Conrady camera with unequal focal lengths, `k3` or tangential distortion),
    /// whose radial entry is then a placeholder and whose observations stay raw pixels.
    pub(super) fixed_lenses: Vec<Option<Camera>>,
}

impl<O> Lowered<O> {
    /// Lower `problem` into the frame and camera order of `plan`. `observation` lowers one
    /// observation, given the index it names: its view's when `by_view`, which also fills
    /// `view_poses`, else the lowered index of its view's pose. The calibration tables start
    /// empty.
    ///
    /// The poses and the fixed points that no observation sees enter as placeholders, which
    /// nothing reads: the kernels take their gauge from the plan's masks, not from the fixed
    /// blocks, and the raise leaves every pose no observation sees, and every fixed point, at its
    /// input.
    pub(super) fn try_new(
        problem: &BundleProblem,
        plan: CalibratedGaugePlan,
        by_view: bool,
        observation: impl Fn(&BundleObservation, usize) -> Result<O, SolveError>,
    ) -> Result<Self, SolveError> {
        let rebase = WorldRebase::try_new(problem.poses()[plan.anchor].pose(), plan.scale)?;
        let camera_source_order = std::iter::once(plan.anchor)
            .chain((0..problem.poses().len()).filter(|index| *index != plan.anchor))
            .collect::<Vec<_>>();
        let mut camera_destination = vec![0; problem.poses().len()];
        for (destination, source) in camera_source_order.iter().copied().enumerate() {
            camera_destination[source] = destination;
        }
        let observed = observed_cameras(problem);
        let poses = camera_source_order
            .iter()
            .map(|&source| {
                if !observed[source] {
                    Ok(RelativePose::new(
                        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                        [0.0; 3],
                    ))
                } else {
                    rebase.pose_to_native(problem.poses()[source].pose())
                }
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut observed_points = vec![false; problem.points().len()];
        for row in problem.observations() {
            observed_points[row.point()] = true;
        }
        let points = problem
            .points()
            .iter()
            .zip(&observed_points)
            .map(|(block, &observed)| {
                if block.is_fixed() && !observed {
                    Ok([0.0; 3])
                } else {
                    rebase.point_to_native(block.position())
                }
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut observation_source_order = (0..problem.observations().len()).collect::<Vec<_>>();
        observation_source_order
            .sort_by_key(|&source| (problem.observations()[source].point(), source));
        let observations = observation_source_order
            .iter()
            .map(|&source| {
                let row = &problem.observations()[source];
                let camera = if by_view {
                    row.view()
                } else {
                    camera_destination[problem.view_of(row).pose()]
                };
                observation(row, camera)
            })
            .collect::<Result<Vec<_>, _>>()?;
        // A rig's sensors in the native frame, then the identity, the sensor of the views seen
        // without one, when some view is.
        let free = |sensor: usize| {
            plan.sensor_masks
                .get(sensor)
                .is_some_and(|mask| !mask.is_fixed())
        };
        let (sensors, view_sensors) = if by_view && problem.has_observed_sensors() {
            let mut sensors = (problem.sensors().iter())
                .map(|sensor| {
                    // A lever arm free in the problem, refined or held for its rig's body frame,
                    // starts at the requested scale; the plan refuses a rescale with a fixed one.
                    let scale = if sensor.variables().is_fixed() {
                        1.0
                    } else {
                        plan.scale
                    };
                    WorldRebase::sensor_to_native(sensor.body_to_sensor(), scale)
                })
                .collect::<Result<Vec<_>, _>>()?;
            let identity = sensors.len();
            let view_sensors: Vec<usize> = problem
                .views()
                .iter()
                .map(|view| view.sensor().unwrap_or(identity))
                .collect();
            if view_sensors.contains(&identity) {
                sensors.push(RelativePose::new(
                    [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                    [0.0; 3],
                ));
            }
            (sensors, view_sensors)
        } else {
            (Vec::new(), Vec::new())
        };
        let free_sensors = if (0..plan.sensor_masks.len()).any(free) {
            (0..sensors.len()).map(free).collect()
        } else {
            Vec::new()
        };
        let mut point_offsets = vec![0; problem.points().len() + 1];
        for row in problem.observations() {
            point_offsets[row.point() + 1] += 1;
        }
        for point in 0..problem.points().len() {
            point_offsets[point + 1] += point_offsets[point];
        }
        let pose_masks = camera_source_order
            .iter()
            .map(|&source| plan.pose_masks[source])
            .collect::<Vec<_>>();
        Ok(Self {
            rebase,
            poses,
            points,
            observations,
            point_offsets,
            #[cfg(test)]
            observation_source_order,
            fixed_poses: pose_masks.iter().map(|mask| mask.is_fixed()).collect(),
            pose_masks,
            fixed_points: problem
                .points()
                .iter()
                .map(|point| point.is_fixed())
                .collect(),
            gauge: match plan.native {
                ScaleGauge::FixedBaseline { camera } => ScaleGauge::FixedBaseline {
                    camera: camera_destination[camera],
                },
                ScaleGauge::Free => ScaleGauge::Free,
            },
            camera_source_order,
            cameras: Vec::new(),
            view_poses: if by_view {
                problem
                    .views()
                    .iter()
                    .map(|view| camera_destination[view.pose()])
                    .collect()
            } else {
                Vec::new()
            },
            view_sensors,
            sensors,
            free_sensors,
            intrinsic_source_order: Vec::new(),
            intrinsics: Vec::new(),
            camera_to_intrinsic: Vec::new(),
            fixed_intrinsics: Vec::new(),
            intrinsic_dimensions: Vec::new(),
            fixed_lenses: Vec::new(),
        })
    }

    /// The pose variables of the free cameras: translation only when none of them rotates.
    pub(super) fn pose_variables(&self) -> CameraPoseVariables {
        if self
            .pose_masks
            .iter()
            .filter(|mask| !mask.is_fixed())
            .all(|mask| !mask.rotation())
        {
            CameraPoseVariables::TranslationOnly
        } else {
            CameraPoseVariables::RotationAndTranslation
        }
    }

    /// The lowered index of the problem's intrinsic block `source`, or `None` for a block outside
    /// the free-intrinsic tables: one no observation uses, or any block of a solve that refines
    /// none.
    pub(super) fn intrinsic_group(&self, source: usize) -> Option<usize> {
        self.intrinsic_source_order.binary_search(&source).ok()
    }

    /// Hold the problem's intrinsic blocks `sources` at their values; a block outside the tables
    /// keeps its input values already.
    pub(super) fn hold_intrinsics(&mut self, sources: &[usize]) {
        for &source in sources {
            if let Some(group) = self.intrinsic_group(source) {
                self.fixed_intrinsics[group] = true;
            }
        }
    }

    /// The fixed blocks; the intrinsic tables are empty unless the solve refines intrinsics.
    pub(super) fn fixed(&self) -> FixedVariableBlocks<'_> {
        FixedVariableBlocks {
            camera_poses: &self.fixed_poses,
            points: &self.fixed_points,
            intrinsics: &self.fixed_intrinsics,
            intrinsic_dimensions: &self.intrinsic_dimensions,
        }
    }
}
