// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The gauge plan of each round: what the solve holds so that the camera system it certifies is
//! determined.
//!
//! [`Gauge`] documents the policy for users; this module implements it on the problem a round
//! solves. The observations fix the scene up to a similarity of the world, seven directions, and,
//! for each rig whose views all see through free sensors, a rigid motion of its body frame, six
//! more. The plan holds exactly those directions:
//!
//! 1. The anchor ([`world_gauge_plan`]): the first observed fixed pose, else the first held center,
//!    else the first held rotation, else the first observed pose. The anchor is held whole when
//!    the other holds leave the rotation or the translation free; observed control points with no
//!    fixed pose fix the world alone.
//! 2. The scale: nothing more when held centers, control points or fixed lever arms already set
//!    it ([`scale_source`]); otherwise the distance from the anchor to the farthest free camera
//!    ([`farthest_camera`]). [`fixed_baseline_plan`] replaces both steps for
//!    [`Gauge::FixedBaseline`].
//! 3. The rigs ([`BodyFrames`]): the sensor holds that settle each free rig's body frame.
//!
//! Distances compare against [`scale_margin`]: a center or a point closer to the anchor than that
//! coincides with it.

use nalgebra::Point3;

use crate::kernel::multi_view::{CameraPoseVariables, ScaleGauge};
use crate::{BundleProblem, Gauge, PoseVariables, SolveError};

/// The pose variables shared by every free observed pose, which the preflight reads; refuse a pose
/// that frees its rotation but not its center, and a mix of masks.
pub(super) fn common_pose_variables(
    problem: &BundleProblem,
) -> Result<CameraPoseVariables, SolveError> {
    let mut selected = None;
    let observed = observed_cameras(problem);
    for variables in problem
        .poses()
        .iter()
        .zip(&observed)
        .filter(|(camera, observed)| **observed && !camera.variables().is_fixed())
        .map(|(camera, _)| camera.variables())
    {
        if !variables.translation() {
            return Err(SolveError::Unsupported(
                "the observability check requires every free pose to refine its center".to_owned(),
            ));
        }
        let candidate = if variables.rotation() {
            CameraPoseVariables::RotationAndTranslation
        } else {
            CameraPoseVariables::TranslationOnly
        };
        if selected.is_some_and(|current| current != candidate) {
            return Err(SolveError::Unsupported(
                "the observability check requires every free pose to refine the same variables"
                    .to_owned(),
            ));
        }
        selected = Some(candidate);
    }
    Ok(selected.unwrap_or(CameraPoseVariables::RotationAndTranslation))
}

/// Cameras seen by at least one observation.
///
/// An unobserved camera enters no residual, so it never anchors the gauge or sets its scale: one
/// whose observations were all rejected can sit arbitrarily far away.
pub(super) fn observed_cameras(problem: &BundleProblem) -> Vec<bool> {
    problem.observed_poses()
}

/// The free-scale gauge camera: the candidate farthest from the anchor, ties broken towards the
/// lower index, if its squared distance exceeds `margin` ([`scale_margin`]).
pub(super) fn farthest_camera(
    candidates: impl Iterator<Item = (usize, f64)>,
    margin: f64,
) -> Option<usize> {
    candidates
        .filter(|(_, squared)| squared.is_finite())
        .max_by(|left, right| {
            left.1
                .total_cmp(&right.1)
                .then_with(|| right.0.cmp(&left.0))
        })
        .filter(|(_, squared)| *squared > margin)
        .map(|(camera, _)| camera)
}

/// The squared distance from the anchor beyond which a pose or a point sets the scale, or a camera
/// can hold the free-scale baseline: `(2^-20 L)²`, with `L` the observations' geometric-mean
/// distance from camera to point ([`scene_length`](crate::kernel::scene_length)). Rounding moves a
/// center by about `2^-52 L`, so a shorter baseline would know its direction to worse than
/// `2^-32`, about `2e-10`.
pub(super) fn scale_margin(problem: &BundleProblem) -> f64 {
    // Distances run from each view's camera center, through its sensor when it has one. Without
    // a finite center for every view (the solve refuses it) no length is set.
    let Ok(view_poses) = problem.input_view_poses() else {
        return f64::INFINITY;
    };
    let length = crate::kernel::scene_length(problem.observations().iter().map(|row| {
        let center = view_poses[row.view()].center();
        (problem.points()[row.point()].position() - center).norm_squared()
    }));
    let margin = length * 2.0_f64.powi(-20);
    margin * margin
}

/// What else sets the scale, measured from `center`, the anchor's camera center: an observed held
/// center farther than `margin` from it, among the poses whose holds count for the `world`
/// ([`counts`]), an observed control point that far from it, or fixed sensors
/// ([`rig_sets_scale`]). `Some` names the source, the reason a fixed baseline on top of it is
/// refused; the free-gauge plan then holds no baseline.
fn scale_source(
    problem: &BundleProblem,
    center: &Point3<f64>,
    margin: f64,
    world: &[bool],
) -> Option<&'static str> {
    let distinct = |other: &Point3<f64>| (other - center).norm_squared() > margin;
    let observed = observed_cameras(problem);
    if (problem.poses().iter().zip(&observed).enumerate()).any(|(index, (pose, &observed))| {
        observed
            && counts(world, index)
            && !pose.variables().translation()
            && distinct(pose.pose().center())
    }) {
        return Some(
            "a fixed baseline cannot also take a scale that held camera centers already set",
        );
    }
    if problem.observations().iter().any(|observation| {
        let point = &problem.points()[observation.point()];
        point.is_fixed() && distinct(point.position())
    }) {
        return Some("a fixed baseline cannot also take a scale that control points already set");
    }
    rig_sets_scale(problem, margin).then_some(
        "a fixed baseline cannot also scale a rig whose cameras on one pose have different lever \
         arms: use the free gauge, or hold one pose and another pose's center where the cameras \
         share no point and the rig does not turn",
    )
}

/// Whether fixed sensors are taken to set the scale: some observed pose is seen through two views
/// whose lever arms (the body origin for a view without a sensor) lie farther apart than the
/// scale `margin`. A free sensor's lever arm is an unknown, not a known distance.
///
/// The test is structural: different lever arms are necessary, not sufficient. Their known
/// distance fixes the scale only through points both cameras see, or through a body that turns
/// while the lever arms are not parallel; otherwise the scale stays free and the rank certificate
/// reports it.
pub(super) fn rig_sets_scale(problem: &BundleProblem, margin: f64) -> bool {
    if !problem.has_observed_sensors() {
        return false;
    }
    // A free sensor's lever arm is an unknown: only fixed mountings carry a known distance.
    let mut lever_arms: Vec<Option<Point3<f64>>> = vec![None; problem.poses().len()];
    problem.observed_views().any(|view| {
        let lever_arm = match view.sensor() {
            None => Point3::origin(),
            Some(sensor) if problem.sensors()[sensor].variables().is_fixed() => {
                *problem.sensors()[sensor].body_to_sensor().center()
            }
            Some(_) => return false,
        };
        match lever_arms[view.pose()] {
            Some(first) => (lever_arm - first).norm_squared() > margin,
            None => {
                lever_arms[view.pose()] = Some(lever_arm);
                false
            }
        }
    })
}

/// Refuse observed control points under the free gauge without an observed fixed pose, a frame the
/// self-calibrating solve does not support.
pub(super) fn validate_anchor_policy(problem: &BundleProblem) -> Result<(), SolveError> {
    if !matches!(problem.gauge(), Gauge::Free)
        || !problem
            .observations()
            .iter()
            .any(|observation| problem.points()[observation.point()].is_fixed())
    {
        return Ok(());
    }
    let observed = observed_cameras(problem);
    if problem
        .poses()
        .iter()
        .enumerate()
        .any(|(index, pose)| observed[index] && pose.variables().is_fixed())
    {
        return Ok(());
    }
    Err(SolveError::Unsupported(
        "native BA with fixed world points requires an explicitly fixed observed pose or fixed-baseline anchor"
            .to_owned(),
    ))
}

/// What a round's solve holds, and the frame and scale it solves in.
pub(super) struct CalibratedGaugePlan {
    /// The pose whose camera frame the kernel solves in.
    pub(super) anchor: usize,
    /// The rescale that brings a fixed baseline to its requested distance; 1 otherwise.
    pub(super) scale: f64,
    /// The kernel's scale gauge, by problem pose index.
    pub(super) native: ScaleGauge,
    /// Each pose's variables in the solve: the input masks, with the anchor held whole when the
    /// other holds leave the frame free.
    pub(super) pose_masks: Vec<PoseVariables>,
    /// Each sensor's variables in the solve ([`BodyFrames`]); empty without sensors.
    pub(super) sensor_masks: Vec<PoseVariables>,
}

/// Whether the holds of pose `index` count for the world: every pose's when `world` is empty.
fn counts(world: &[bool], index: usize) -> bool {
    world.get(index).copied().unwrap_or(true)
}

/// The gauge plan of every solve: the world's anchor, scale and pose masks
/// ([`world_gauge_plan`]), and the sensor masks that hold each rig's body frame
/// ([`BodyFrames`]).
///
/// A rescale to a fixed baseline moves every lever arm with the scene: a free sensor starts at its
/// scaled lever arm, the one held for a rig's body frame included, since it is free in the
/// problem; a fixed one with a lever arm refuses the rescale.
pub(super) fn calibrated_gauge_plan(
    problem: &BundleProblem,
) -> Result<CalibratedGaugePlan, SolveError> {
    if problem.sensors().is_empty() {
        return world_gauge_plan(problem, &[]);
    }
    let frames = BodyFrames::new(problem);
    let mut plan = if frames.has_free_rig() {
        let (world, anchor_rig) = frames.world(problem)?;
        let mut plan = world_gauge_plan(problem, &world)?;
        plan.sensor_masks = frames.holds(problem, &plan, &world, anchor_rig)?;
        plan
    } else {
        let mut plan = world_gauge_plan(problem, &[])?;
        plan.sensor_masks = frames.masks;
        plan
    };
    if plan.scale != 1.0
        && problem
            .observed_views()
            .filter_map(|view| view.sensor())
            .any(|sensor| {
                let sensor = &problem.sensors()[sensor];
                sensor.variables().is_fixed()
                    && *sensor.body_to_sensor().center() != Point3::origin()
            })
    {
        return Err(SolveError::Unsupported(
            "fixed-baseline scaling would move fixed state".to_owned(),
        ));
    }
    plan.sensor_masks.shrink_to_fit();
    Ok(plan)
}

/// The rigs of a problem with sensors and what fixes their body frames; [`Gauge`] documents the
/// policy.
///
/// A rig is a group of poses and sensors linked by observed views. Moving every body of a rig by
/// one rigid motion `G`, and each of its sensors by `G⁻¹`, changes no camera: six free directions
/// per rig unless a fixed sensor, or a view seen without a sensor, fixes its body frame (a
/// *referenced* rig). A rig whose views all see through free sensors is *free*.
///
/// A held pose `T` of a free rig does not fix the world: `G = T W T⁻¹` absorbs any world
/// similarity `W`, scale included, so it only ties the rig's body frame to a world fixed
/// otherwise. Only control points, the holds of referenced rigs and known trajectories (two or
/// more whole held poses of one rig) fix the world, so [`world_gauge_plan`] reads those holds
/// only ([`BodyFrames::world`]). [`BodyFrames::holds`] then settles each free rig with the one
/// sensor hold that removes exactly its six directions, or refuses it where no whole sensor does.
/// A reference is structural: one with too few observations fixes only part of the body frame,
/// which the rank certificate reports; no round re-solves with a sensor held.
struct BodyFrames {
    /// Each sensor's variables, with a sensor no observed view is seen through held.
    masks: Vec<PoseVariables>,
    /// The rig of each pose, then of each sensor: the root of its group.
    rig: Vec<usize>,
    /// Whether each rig is free: observed, with no fixed sensor and no view seen without one.
    free: Vec<bool>,
    observed_poses: Vec<bool>,
}

impl BodyFrames {
    fn new(problem: &BundleProblem) -> Self {
        let pose_count = problem.poses().len();
        let mut masks: Vec<PoseVariables> = problem
            .sensors()
            .iter()
            .map(|sensor| sensor.variables())
            .collect();
        let mut observed = vec![false; masks.len()];
        for sensor in problem.observed_views().filter_map(|view| view.sensor()) {
            observed[sensor] = true;
        }
        for (mask, &observed) in masks.iter_mut().zip(&observed) {
            if !observed {
                *mask = PoseVariables::FIXED;
            }
        }
        // Union-find over the poses, then the sensors.
        let mut parent: Vec<usize> = (0..pose_count + masks.len()).collect();
        fn root(parent: &mut [usize], mut node: usize) -> usize {
            while parent[node] != node {
                parent[node] = parent[parent[node]];
                node = parent[node];
            }
            node
        }
        for view in problem.observed_views() {
            if let Some(sensor) = view.sensor() {
                let (pose, sensor) = (
                    root(&mut parent, view.pose()),
                    root(&mut parent, pose_count + sensor),
                );
                parent[pose] = sensor;
            }
        }
        let rig: Vec<usize> = (0..parent.len())
            .map(|node| root(&mut parent, node))
            .collect();
        let mut free = vec![false; rig.len()];
        for view in problem.observed_views() {
            free[rig[view.pose()]] = true;
        }
        for view in problem.observed_views() {
            if view.sensor().is_none_or(|sensor| masks[sensor].is_fixed()) {
                free[rig[view.pose()]] = false;
            }
        }
        Self {
            masks,
            rig,
            free,
            observed_poses: observed_cameras(problem),
        }
    }

    fn has_free_rig(&self) -> bool {
        self.free.contains(&true)
    }

    /// Whether pose `pose` is observed and holds a coordinate.
    fn held(&self, problem: &BundleProblem, pose: usize) -> bool {
        self.observed_poses[pose] && problem.poses()[pose].variables() != PoseVariables::FREE
    }

    /// The whole held poses of each rig.
    fn whole_holds(&self, problem: &BundleProblem) -> Vec<usize> {
        let mut whole = vec![0; self.rig.len()];
        for pose in 0..problem.poses().len() {
            if self.held(problem, pose) && problem.poses()[pose].variables().is_fixed() {
                whole[self.rig[pose]] += 1;
            }
        }
        whole
    }

    /// Which poses' holds count for the world, and the free rig the world's anchor lies in.
    ///
    /// The holds of a referenced rig and of a known trajectory count. Under the free gauge, when
    /// nothing else holds the world (no such hold and no observed control point), the free rig of
    /// the pose [`world_gauge_plan`] would pick as the anchor becomes the anchor rig: its holds
    /// count, and its sensor is held. That is exact only when the rig holds one pose; another hold
    /// in it would tie its body frame twice, so it is refused. Under a fixed baseline the anchor
    /// is `first`, and a free rig around it becomes the anchor rig on the same condition.
    fn world(&self, problem: &BundleProblem) -> Result<(Vec<bool>, Option<usize>), SolveError> {
        let pose_count = problem.poses().len();
        let whole = self.whole_holds(problem);
        let mut world: Vec<bool> = (0..pose_count)
            .map(|pose| !self.free[self.rig[pose]] || whole[self.rig[pose]] >= 2)
            .collect();
        let held_in = |rig: usize| {
            (0..pose_count).filter(move |&pose| self.rig[pose] == rig && self.held(problem, pose))
        };
        let anchor = match problem.gauge() {
            Gauge::FixedBaseline { first, .. } => Some(first),
            Gauge::Free => {
                let has_controls = problem
                    .observations()
                    .iter()
                    .any(|observation| problem.points()[observation.point()].is_fixed());
                let world_held =
                    (0..pose_count).any(|pose| world[pose] && self.held(problem, pose));
                if has_controls || world_held {
                    None
                } else {
                    let first = |holds: &dyn Fn(PoseVariables) -> bool| {
                        (0..pose_count).find(|&pose| {
                            self.held(problem, pose) && holds(problem.poses()[pose].variables())
                        })
                    };
                    first(&|variables| variables.is_fixed())
                        .or_else(|| first(&|variables| !variables.translation()))
                        .or_else(|| first(&|variables| !variables.rotation()))
                }
            }
        };
        let Some(anchor) = anchor.filter(|&pose| self.free[self.rig[pose]] && !world[pose]) else {
            return Ok((world, None));
        };
        let rig = self.rig[anchor];
        if let Some(other) = held_in(rig).find(|&pose| pose != anchor) {
            return Err(SolveError::Unsupported(format!(
                "pose {anchor} anchors the world in a rig whose views all see through free \
                 sensors, and pose {other} of that rig holds a coordinate too: with nothing else \
                 holding the world, a held sensor would fix that rig's body frame twice; fix a \
                 sensor of the rig, or free pose {other}"
            )));
        }
        for (counts, &pose_rig) in world.iter_mut().zip(&self.rig) {
            if pose_rig == rig {
                *counts = true;
            }
        }
        Ok((world, Some(rig)))
    }

    /// The sensor masks that settle each free rig, given the world `plan` made from the holds
    /// that count for the `world`, and the free `anchor_rig`, whose sensor is held.
    ///
    /// The world is fixed unless control points alone hold it (no counting whole pose) and do not
    /// fix it: fewer than three of them, or all on one line. A free rig that is not the anchor
    /// rig and not a known trajectory then holds its lowest-index observed sensor when it holds
    /// no pose, and holds nothing when it holds one whole pose and the world is fixed. It is
    /// refused when it holds only part of a pose, or one whole pose next to a world that is not
    /// fixed: the directions left are fewer than the six a held sensor removes.
    fn holds(
        mut self,
        problem: &BundleProblem,
        plan: &CalibratedGaugePlan,
        world: &[bool],
        anchor_rig: Option<usize>,
    ) -> Result<Vec<PoseVariables>, SolveError> {
        let pose_count = problem.poses().len();
        let whole = self.whole_holds(problem);
        let controls: Vec<&Point3<f64>> = problem
            .observations()
            .iter()
            .map(|observation| &problem.points()[observation.point()])
            .filter(|point| point.is_fixed())
            .map(|point| point.position())
            .collect();
        let world_fixed = controls.is_empty()
            || (0..pose_count).any(|pose| {
                world[pose] && self.observed_poses[pose] && plan.pose_masks[pose].is_fixed()
            })
            || controls.first().is_some_and(|&origin| {
                !points_on_one_line(controls.iter().copied(), origin, scale_margin(problem))
            });
        let mut settled = vec![false; self.rig.len()];
        for sensor in 0..self.masks.len() {
            let rig = self.rig[pose_count + sensor];
            if self.masks[sensor].is_fixed() || !self.free[rig] || settled[rig] {
                continue;
            }
            settled[rig] = true;
            if Some(rig) == anchor_rig {
                self.masks[sensor] = PoseVariables::FIXED;
                continue;
            }
            if whole[rig] >= 2 {
                continue;
            }
            let partial = (0..pose_count).find(|&pose| {
                self.rig[pose] == rig
                    && self.held(problem, pose)
                    && !problem.poses()[pose].variables().is_fixed()
            });
            if whole[rig] == 0 {
                if let Some(pose) = partial {
                    return Err(SolveError::Unsupported(format!(
                        "pose {pose} holds only its rotation or only its center in the rig of \
                         sensor {sensor}, whose views all see through free sensors: that fixes \
                         part of the rig's body frame, which no held sensor completes exactly; fix \
                         sensor {sensor}, or hold pose {pose} whole"
                    )));
                }
                self.masks[sensor] = PoseVariables::FIXED;
            } else if !world_fixed {
                let pose = (0..pose_count)
                    .find(|&pose| self.rig[pose] == rig && self.held(problem, pose))
                    .unwrap_or_default();
                return Err(SolveError::Unsupported(format!(
                    "pose {pose} is held in the rig of sensor {sensor}, whose views all see through \
                     free sensors, but the control points do not fix the world: a held pose of \
                     such a rig fixes only its body frame against the world; fix sensor {sensor}, \
                     or add control points off one line"
                )));
            }
        }
        Ok(self.masks)
    }
}

/// The world's gauge plan and its pose masks: the input masks, with the anchor held whole when
/// nothing else fixes the frame. Under a fixed baseline it is [`fixed_baseline_plan`]'s.
///
/// Only the holds of the poses that count for the `world` ([`counts`]) choose the anchor, decide
/// what the held centers and rotations fix, and set the scale.
fn world_gauge_plan(
    problem: &BundleProblem,
    world: &[bool],
) -> Result<CalibratedGaugePlan, SolveError> {
    if let Gauge::FixedBaseline {
        first,
        second,
        distance,
    } = problem.gauge()
    {
        return fixed_baseline_plan(problem, first, second, distance, world);
    }
    let observed = observed_cameras(problem);
    let mut pose_masks = problem
        .poses()
        .iter()
        .map(|pose| pose.variables())
        .collect::<Vec<_>>();

    let first_observed = observed
        .iter()
        .position(|&value| value)
        .ok_or_else(|| SolveError::Internal("checked bundle has no observed pose".to_owned()))?;
    let holds = |camera: usize| observed[camera] && counts(world, camera);
    let fixed_anchor = pose_masks
        .iter()
        .enumerate()
        .find_map(|(camera, mask)| (holds(camera) && mask.is_fixed()).then_some(camera));
    let has_controls = problem
        .observations()
        .iter()
        .any(|observation| problem.points()[observation.point()].is_fixed());

    // Observed control points fix the world: the plan adds no hold and no scale gauge, and the
    // first observed pose only sets the frame the kernel solves in.
    if has_controls && fixed_anchor.is_none() {
        return Ok(CalibratedGaugePlan {
            anchor: first_observed,
            scale: 1.0,
            native: ScaleGauge::Free,
            pose_masks,
            sensor_masks: Vec::new(),
        });
    }

    let held_centers = pose_masks
        .iter()
        .enumerate()
        .filter_map(|(camera, mask)| (holds(camera) && !mask.translation()).then_some(camera))
        .collect::<Vec<_>>();
    let known_rotation = pose_masks
        .iter()
        .enumerate()
        .find_map(|(camera, mask)| (holds(camera) && !mask.rotation()).then_some(camera));
    let anchor = fixed_anchor
        .or_else(|| held_centers.first().copied())
        .or(known_rotation)
        .unwrap_or(first_observed);
    let anchor_center = problem.poses()[anchor].pose().center();
    let margin = scale_margin(problem);
    let distinct_held_center = held_centers.iter().any(|&camera| {
        (problem.poses()[camera].pose().center() - anchor_center).norm_squared() > margin
    });

    // Distinct held centers fix the rotation only when they do not all lie on one line: rotation
    // about that line changes no residual, and no pose mask holds that one angle without holding
    // a whole rotation the observations determine.
    if known_rotation.is_none()
        && distinct_held_center
        && centers_on_one_line(problem, &held_centers, anchor_center, margin)
    {
        return Err(SolveError::Unsupported(
            "free-gauge BA leaves the rotation about the line through its held camera centers \
             free: hold a pose's rotation, or a center off that line"
                .to_owned(),
        ));
    }

    if !has_controls && held_centers.is_empty() {
        // Without a held center, translation is free: hold the anchor whole, which is the pose of
        // the known rotation when there is one, so no other rotation is held.
        pose_masks[anchor] = PoseVariables::FIXED;
    } else if !has_controls && known_rotation.is_none() && !distinct_held_center {
        // The held centers coincide, to the scale margin, so rotation about them is free.
        pose_masks[anchor] = PoseVariables::FIXED;
    }

    let native = if scale_source(problem, anchor_center, margin, world).is_some() {
        ScaleGauge::Free
    } else {
        let camera = farthest_camera(
            problem
                .poses()
                .iter()
                .enumerate()
                .filter(|(camera, _)| {
                    *camera != anchor && observed[*camera] && pose_masks[*camera].translation()
                })
                .map(|(camera, pose)| {
                    (
                        camera,
                        (pose.pose().center() - anchor_center).norm_squared(),
                    )
                }),
            margin,
        )
        .ok_or_else(|| {
            // On a rig, every free pose starting at the anchor's body origin is a body turning in
            // place: its camera centers move, but holding their distance needs a gauge on
            // composed centers, which the kernel does not have.
            SolveError::Unsupported(if problem.has_observed_sensors() {
                "free-scale BA has no usable active baseline: every free rig pose starts at the \
                 anchor's body origin, as a body turning in place does; give its cameras poses of \
                 their own"
                    .to_owned()
            } else {
                "free-scale BA has no usable active baseline".to_owned()
            })
        })?;
        ScaleGauge::FixedBaseline { camera }
    };
    Ok(CalibratedGaugePlan {
        anchor,
        scale: 1.0,
        native,
        pose_masks,
        sensor_masks: Vec::new(),
    })
}

/// Whether the centers of `cameras` all lie within the scale margin of the line through
/// `anchor_center` and the center farthest from it.
fn centers_on_one_line(
    problem: &BundleProblem,
    cameras: &[usize],
    anchor_center: &Point3<f64>,
    margin: f64,
) -> bool {
    points_on_one_line(
        cameras
            .iter()
            .map(|&camera| problem.poses()[camera].pose().center()),
        anchor_center,
        margin,
    )
}

/// Whether `points` all lie within the squared distance `margin` of the line through `origin`
/// and the point farthest from it; true when none is.
fn points_on_one_line<'a>(
    points: impl Iterator<Item = &'a Point3<f64>> + Clone,
    origin: &Point3<f64>,
    margin: f64,
) -> bool {
    let offsets = points.map(|point| point - origin);
    let Some(farthest) = offsets
        .clone()
        .max_by(|left, right| left.norm_squared().total_cmp(&right.norm_squared()))
    else {
        return true;
    };
    let Some(direction) = farthest.try_normalize(0.0) else {
        return true;
    };
    offsets
        .into_iter()
        .all(|offset| (offset - direction * offset.dot(&direction)).norm_squared() <= margin)
}

/// The gauge plan of a fixed baseline, whose scale also decides whether points can be held out:
/// the first camera held whole as the anchor, the scale that brings the current baseline to
/// `distance`, and, when the second camera's center is free, its distance from the anchor held as
/// the native scale gauge.
fn fixed_baseline_plan(
    problem: &BundleProblem,
    first: usize,
    second: usize,
    distance: f64,
    world: &[bool],
) -> Result<CalibratedGaugePlan, SolveError> {
    let current =
        (problem.poses()[second].pose().center() - problem.poses()[first].pose().center()).norm();
    if !current.is_finite() || current <= 0.0 {
        return Err(SolveError::Unsupported(
            "fixed-baseline cameras have no usable separation".to_owned(),
        ));
    }
    // A requested distance to a free center is a hard constraint: where something else already
    // sets the scale, it would bias the solution, even at the starting distance, so it is
    // refused. A held second center constrains nothing more.
    if problem.poses()[second].variables().translation() {
        let first_center = problem.poses()[first].pose().center();
        if let Some(source) = scale_source(problem, first_center, scale_margin(problem), world) {
            return Err(SolveError::Unsupported(source.to_owned()));
        }
    }
    let raw_scale = distance / current;
    let tolerance = 256.0 * f64::EPSILON * current.abs().max(distance.abs()).max(1.0);
    let scale = if (current - distance).abs() <= tolerance {
        1.0
    } else {
        raw_scale
    };
    if scale != 1.0
        && (problem
            .poses()
            .iter()
            .enumerate()
            .any(|(index, camera)| index != first && !camera.variables().translation())
            || problem.points().iter().any(|point| point.is_fixed()))
    {
        return Err(SolveError::Unsupported(
            "fixed-baseline scaling would move fixed state".to_owned(),
        ));
    }
    let native = if !problem.poses()[second].variables().translation() {
        ScaleGauge::Free
    } else {
        ScaleGauge::FixedBaseline { camera: second }
    };
    let mut pose_masks = problem
        .poses()
        .iter()
        .map(|pose| pose.variables())
        .collect::<Vec<_>>();
    pose_masks[first] = PoseVariables::FIXED;
    Ok(CalibratedGaugePlan {
        anchor: first,
        scale,
        native,
        pose_masks,
        sensor_masks: Vec::new(),
    })
}
