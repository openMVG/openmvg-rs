// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Quarantine of the points the adjuster cannot adjust.
//!
//! A point seen fewer than twice, or that sits on an observing camera center, collapses onto its
//! cameras against the scene, or is seen along one ray, has no depth information and no bounded
//! Jacobian. Such points are nuisance parameters: they must neither be optimized nor veto the
//! cameras. The adjuster solves and certifies the problem without them, keeps them at their input
//! position, and reports them. The user-facing account is the crate root's "Weak and quarantined
//! points" section; this module holds the detection and the re-solve limits.
//!
//! During a solve:
//!
//! - A step that would make a point degenerate keeps that point at its previous position.
//! - A point that rejects the step anyway, because the camera step puts a camera on it or puts it
//!   behind a camera, or that a rejected step had to keep in place, holds every camera back. In a
//!   solve with fixed intrinsics, such a point that is weak at that state leaves the objective.
//! - At the end, each point that left is re-triangulated at the final cameras. It comes back when
//!   it reaches its own minimum there and is not weak at it; it is quarantined when it is weak at
//!   that minimum or reaches none within 50 steps.
//! - A solve that took points out keeps its end only when the points still in its objective fit
//!   no worse there than at its input and than before the first point left in its final loss
//!   stage. Otherwise it returns the state before that point left, with every point back but
//!   those that left during the warm-up of a Cauchy loss, or its input when that state fits worse.
//!
//! When a solve rejected such a trial state, took out a point that vetoed one, or could not form
//! or score any other, and weak points remain at the end, it is repeated without them, with its
//! full iteration budget.

use nalgebra::Point3;
use openmvg_core::model::WorldToCameraPose;

use crate::BundleProblem;
use crate::kernel::{TrackGeometry, scene_length};

/// Iteration budget of a warm-started re-solve after the removal of weak points, unless the solve
/// before it could not form or score a trial state: that re-solve keeps the full budget.
#[cfg(feature = "faer")]
pub(crate) const RESOLVE_ITERATIONS: usize = 8;

/// Most warm-started re-solves of one problem: a re-solve can expose points that the removed ones
/// kept anchored, but a few rounds either settle or show that the problem is not repairable.
///
/// A re-solve runs only when the solve fails its own certificate, which counts the points whose
/// block the solver cannot eliminate at all (`POINT_BLOCK_RCOND_THRESHOLD`, counted by
/// [`crate::SolveDiagnostics::weak_point_count`]), or could not form or score a trial state. It
/// then holds out every point [`crate::Solution::weak_points`] finds weak, whose block is too
/// poorly conditioned to trust (`POINT_BLOCK_QUARANTINE_RCOND`). The audit rejects only the
/// former, so a solution can keep points between the two thresholds: auditing at the public one
/// would discard such a solve, though its camera system is certified.
#[cfg(feature = "faer")]
pub(crate) const MAX_RESOLVES: usize = 6;

/// Free points of `problem` that its input cannot place, in ascending order: those seen fewer
/// than twice, which have no depth, and those that sit on an observing camera center, collapse
/// onto their cameras against the scene, or have no parallax.
#[cfg(feature = "faer")]
pub(crate) fn degenerate_input_points(
    problem: &BundleProblem,
    view_poses: &[WorldToCameraPose],
) -> Vec<usize> {
    let mut observation_counts = vec![0_usize; problem.points().len()];
    for observation in problem.observations() {
        observation_counts[observation.point()] += 1;
    }
    let mut weak: Vec<bool> = observation_counts.iter().map(|&count| count < 2).collect();
    let degenerate_points = degenerate(
        problem.points().len(),
        problem.observations().iter().map(|observation| {
            let center = view_poses[observation.view()].center();
            let point = problem.points()[observation.point()].position();
            (observation.point(), (point - center).into())
        }),
    );
    for point in degenerate_points {
        weak[point] = true;
    }
    (0..weak.len())
        .filter(|&point| weak[point] && !problem.points()[point].is_fixed())
        .collect()
}

/// Points that sit on an observing camera center, collapse onto their cameras against the scene, or
/// have no parallax at the state of `view_poses` and `points`, in ascending order. The scene is
/// measured on the observations of the points not `quarantined` (ascending), which keep their
/// input positions out of the solved system.
pub(crate) fn degenerate_points(
    problem: &BundleProblem,
    view_poses: &[WorldToCameraPose],
    points: &[Point3<f64>],
    quarantined: &[usize],
) -> Vec<usize> {
    degenerate(
        points.len(),
        problem
            .observations()
            .iter()
            .filter(|observation| quarantined.binary_search(&observation.point()).is_err())
            .map(|observation| {
                let center = view_poses[observation.view()].center();
                let offset = points[observation.point()] - center;
                (observation.point(), offset.into())
            }),
    )
}

/// The degenerate points among `point_count`, in ascending order, from `offsets`, which yields
/// `(point, vector from an observing camera center to the point)`. A point with fewer than two
/// observations has no parallax to judge.
fn degenerate(point_count: usize, offsets: impl Iterator<Item = (usize, [f64; 3])>) -> Vec<usize> {
    let offsets = offsets.collect::<Vec<_>>();
    let scene_length = scene_length(offsets.iter().map(|(_, [x, y, z])| x * x + y * y + z * z));
    let mut geometry = vec![TrackGeometry::with_scene_length(scene_length); point_count];
    for (point, offset) in offsets {
        geometry[point].push(offset);
    }
    geometry
        .iter()
        .enumerate()
        .filter(|(_, track)| track.is_degenerate())
        .map(|(point, _)| point)
        .collect()
}
