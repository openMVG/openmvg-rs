// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Pose-variable masks and the gauge anchor and scale choice.

use nalgebra::Point3;

use crate::kernel::multi_view::{CameraPoseVariables, ScaleGauge};
use crate::{BundleProblem, Gauge, PoseVariables, SolveError};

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
    let mut observed = vec![false; problem.poses().len()];
    for observation in problem.observations() {
        observed[observation.pose()] = true;
    }
    observed
}

/// The first fixed observed camera, else the first observed camera.
pub(super) fn free_scale_anchor(fixed: impl Iterator<Item = bool>, observed: &[bool]) -> usize {
    let mut first_observed = None;
    for (camera, (fixed, &observed)) in fixed.zip(observed).enumerate() {
        if observed && fixed {
            return camera;
        }
        if observed && first_observed.is_none() {
            first_observed = Some(camera);
        }
    }
    first_observed.unwrap_or(0)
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
    let length = crate::kernel::scene_length(problem.observations().iter().map(|row| {
        (problem.points()[row.point()].position() - problem.poses()[row.pose()].pose().center())
            .norm_squared()
    }));
    let margin = length * 2.0_f64.powi(-20);
    margin * margin
}

/// Reject a fixed-world frame that the camera-zero kernel cannot optimize without an explicit anchor.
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

pub(super) struct GaugePlan {
    pub(super) anchor: usize,
    /// The rescale that brings a fixed baseline to its requested distance; 1 otherwise.
    pub(super) scale: f64,
    /// The kernel's scale gauge, by problem pose index.
    pub(super) native: ScaleGauge,
}

impl GaugePlan {
    /// This plan over the problem's pose masks, with the anchor held whole.
    pub(super) fn holding_anchor(self, problem: &BundleProblem) -> CalibratedGaugePlan {
        let mut pose_masks = problem
            .poses()
            .iter()
            .map(|pose| pose.variables())
            .collect::<Vec<_>>();
        pose_masks[self.anchor] = PoseVariables::FIXED;
        CalibratedGaugePlan {
            anchor: self.anchor,
            scale: self.scale,
            native: self.native,
            pose_masks,
        }
    }
}

/// A fixed reference frame and the coordinates left after justified gauge choices.
pub(super) struct CalibratedGaugePlan {
    pub(super) anchor: usize,
    pub(super) scale: f64,
    pub(super) native: ScaleGauge,
    pub(super) pose_masks: Vec<PoseVariables>,
}

/// The gauge plan of every multi-view solve and its pose masks: the input masks, with the anchor
/// held whole when nothing else fixes the frame. Under a fixed baseline it is [`gauge_plan`]'s,
/// its anchor held whole.
pub(super) fn calibrated_gauge_plan(
    problem: &BundleProblem,
) -> Result<CalibratedGaugePlan, SolveError> {
    if matches!(problem.gauge(), Gauge::FixedBaseline { .. }) {
        return Ok(gauge_plan(problem)?.holding_anchor(problem));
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
    let fixed_anchor = pose_masks
        .iter()
        .enumerate()
        .find_map(|(camera, mask)| (observed[camera] && mask.is_fixed()).then_some(camera));
    let has_controls = problem
        .observations()
        .iter()
        .any(|observation| problem.points()[observation.point()].is_fixed());

    // Survey controls establish world coordinates through their measurements. A frame
    // conversion remains useful, but it must not additionally constrain camera zero.
    if has_controls && fixed_anchor.is_none() {
        return Ok(CalibratedGaugePlan {
            anchor: first_observed,
            scale: 1.0,
            native: ScaleGauge::Free,
            pose_masks,
        });
    }

    let held_centers = pose_masks
        .iter()
        .enumerate()
        .filter_map(|(camera, mask)| (observed[camera] && !mask.translation()).then_some(camera))
        .collect::<Vec<_>>();
    let known_rotation = pose_masks
        .iter()
        .enumerate()
        .find_map(|(camera, mask)| (observed[camera] && !mask.rotation()).then_some(camera));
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
        // Without held centers, translation is a symmetry. If a rotation is known,
        // use that pose as the translation reference without locking another rotation.
        // Otherwise the full reference pose removes the six rigid-frame freedoms.
        pose_masks[anchor] = PoseVariables::FIXED;
    } else if !has_controls && known_rotation.is_none() && !distinct_held_center {
        // All held centers coincide, to the scale margin, so global rotation about that
        // center is still a symmetry. Distinct centers or known orientations invalidate
        // this choice.
        pose_masks[anchor] = PoseVariables::FIXED;
    }

    let control_sets_scale = problem.observations().iter().any(|observation| {
        let point = &problem.points()[observation.point()];
        point.is_fixed() && (point.position() - anchor_center).norm_squared() > margin
    });
    let native = if distinct_held_center || control_sets_scale {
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
            SolveError::Unsupported("free-scale BA has no usable active baseline".to_owned())
        })?;
        ScaleGauge::FixedBaseline { camera }
    };
    Ok(CalibratedGaugePlan {
        anchor,
        scale: 1.0,
        native,
        pose_masks,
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
    let offset = |camera: usize| problem.poses()[camera].pose().center() - anchor_center;
    let Some(farthest) = cameras
        .iter()
        .map(|&camera| offset(camera))
        .max_by(|left, right| left.norm_squared().total_cmp(&right.norm_squared()))
    else {
        return true;
    };
    let Some(direction) = farthest.try_normalize(0.0) else {
        return true;
    };
    cameras.iter().all(|&camera| {
        let offset = offset(camera);
        (offset - direction * offset.dot(&direction)).norm_squared() <= margin
    })
}

/// The gauge plan of a two-view solve, and of every fixed baseline, whose scale also decides
/// whether points can be held out.
pub(super) fn gauge_plan(problem: &BundleProblem) -> Result<GaugePlan, SolveError> {
    validate_anchor_policy(problem)?;
    match problem.gauge() {
        Gauge::Free => {
            let observed = observed_cameras(problem);
            let anchor = free_scale_anchor(
                problem
                    .poses()
                    .iter()
                    .map(|camera| camera.variables().is_fixed()),
                &observed,
            );
            let anchor_center = problem.poses()[anchor].pose().center();
            let margin = scale_margin(problem);
            let fixed_pose_sets_scale =
                problem.poses().iter().enumerate().any(|(index, camera)| {
                    index != anchor
                        && observed[index]
                        && camera.variables().is_fixed()
                        && (camera.pose().center() - anchor_center).norm_squared() > margin
                });
            let fixed_point_sets_scale = problem.observations().iter().any(|observation| {
                let point = &problem.points()[observation.point()];
                point.is_fixed() && (point.position() - anchor_center).norm_squared() > margin
            });
            let native = if fixed_pose_sets_scale || fixed_point_sets_scale {
                ScaleGauge::Free
            } else {
                let camera = farthest_camera(
                    problem
                        .poses()
                        .iter()
                        .enumerate()
                        .filter(|(index, camera)| {
                            *index != anchor && observed[*index] && !camera.variables().is_fixed()
                        })
                        .map(|(index, camera)| {
                            (
                                index,
                                (camera.pose().center() - anchor_center).norm_squared(),
                            )
                        }),
                    margin,
                )
                .ok_or_else(|| {
                    SolveError::Unsupported(
                        "free-scale BA has no usable active baseline".to_owned(),
                    )
                })?;
                ScaleGauge::FixedBaseline { camera }
            };
            Ok(GaugePlan {
                anchor,
                scale: 1.0,
                native,
            })
        }
        Gauge::FixedBaseline {
            first,
            second,
            distance,
        } => {
            let current = (problem.poses()[second].pose().center()
                - problem.poses()[first].pose().center())
            .norm();
            if !current.is_finite() || current <= 0.0 {
                return Err(SolveError::Unsupported(
                    "fixed-baseline cameras have no usable separation".to_owned(),
                ));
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
            Ok(GaugePlan {
                anchor: first,
                scale,
                native,
            })
        }
    }
}
