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

/// What else sets the scale, measured from `center`, the camera center the gauge holds, with the
/// scale `margin`: an observed pose that holds its center away from it, an observed control point
/// away from it (one at it sets no scale), or fixed sensors ([`rig_sets_scale`]). `Some` names it,
/// as the reason a fixed baseline on top of it is refused; the calibrated plan then holds no
/// baseline.
fn scale_source(
    problem: &BundleProblem,
    center: &Point3<f64>,
    margin: f64,
) -> Option<&'static str> {
    let distinct = |other: &Point3<f64>| (other - center).norm_squared() > margin;
    let observed = observed_cameras(problem);
    if (problem.poses().iter().zip(&observed)).any(|(pose, &observed)| {
        observed && !pose.variables().translation() && distinct(pose.pose().center())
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
/// whose camera centers on the body, the sensors' lever arms (the body origin for a view without
/// a sensor), lie farther apart than the scale `margin`. A pose seen through one sensor only
/// absorbs any scale, since its own pose is free.
///
/// The test is structural: different lever arms are necessary, not sufficient. Their known
/// distance fixes the scale only through points both cameras see, or through a body that turns
/// while the lever arms are not parallel; otherwise the scale stays free and the rank certificate
/// reports it.
pub(super) fn rig_sets_scale(problem: &BundleProblem, margin: f64) -> bool {
    if !problem.has_observed_sensors() {
        return false;
    }
    let mut lever_arms: Vec<Option<Point3<f64>>> = vec![None; problem.poses().len()];
    problem.observed_views().any(|view| {
        let lever_arm = view.sensor().map_or_else(Point3::origin, |sensor| {
            *problem.sensors()[sensor].body_to_sensor().center()
        });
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
}

/// The gauge plan of every solve and its pose masks: the input masks, with the anchor held whole
/// when nothing else fixes the frame. Under a fixed baseline it is [`fixed_baseline_plan`]'s.
pub(super) fn calibrated_gauge_plan(
    problem: &BundleProblem,
) -> Result<CalibratedGaugePlan, SolveError> {
    if let Gauge::FixedBaseline {
        first,
        second,
        distance,
    } = problem.gauge()
    {
        return fixed_baseline_plan(problem, first, second, distance);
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

    let native = if scale_source(problem, anchor_center, margin).is_some() {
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

/// The gauge plan of a fixed baseline, whose scale also decides whether points can be held out:
/// the first camera held whole as the anchor, the scale that brings the current baseline to
/// `distance`, and, when the second camera's center is free, its distance from the anchor held as
/// the native scale gauge.
fn fixed_baseline_plan(
    problem: &BundleProblem,
    first: usize,
    second: usize,
    distance: f64,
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
        if let Some(source) = scale_source(problem, first_center, scale_margin(problem)) {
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
            || problem.points().iter().any(|point| point.is_fixed())
            || problem
                .observed_views()
                .filter_map(|view| view.sensor())
                .any(|sensor| {
                    *problem.sensors()[sensor].body_to_sensor().center() != Point3::origin()
                }))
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
    })
}
