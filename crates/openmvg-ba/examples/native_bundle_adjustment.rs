// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Refine perturbed cameras and points with the native bundle adjuster.
//!
//! You will learn: how to build a `BundleProblem` from poses, an intrinsic, points and
//! observations, how one fixed pose and the free gauge fix the frame and the scale, and how to
//! check the result and read the solve report.
//! Data: four cameras on a line see a 5 × 5 grid of points through one fixed pinhole camera; the
//! last three poses and every point start a few centimeters off, against exact observations.
//! Run: cargo run --release -p openmvg-ba --example native_bundle_adjustment
//! Expected: the audit passes, the solve converges in a few iterations, and the reprojection
//! RMSE falls from several pixels to below 1e-6 px.
//! Next: the `robust_loss_and_gauge` example adds wrong matches and a robust loss.

use nalgebra::{Point2, Point3, Rotation3};
use openmvg_ba::{
    BundleAdjuster, BundleIntrinsic, BundleObservation, BundlePoint, BundlePose, BundleProblem,
    BundleView, IntrinsicVariables, NativeBundleAdjuster, PoseVariables, SolveConfig,
};
use openmvg_core::{
    camera::{Camera, CameraModel},
    model::{CameraIntrinsics, WorldToCameraPose},
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let camera = Camera::try_pinhole(800.0, 800.0, 320.0, 240.0)?;
    let intrinsic = CameraIntrinsics::try_new(camera.clone(), 640, 480)?.with_fixed(true);
    let poses = (0..4)
        .map(|index| {
            let center = Point3::new(0.4 * f64::from(index), 0.0, 0.0);
            WorldToCameraPose::from_rotation_center(Rotation3::identity(), center)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let points = (0..25)
        .map(|index| {
            let (row, column) = (f64::from(index / 5), f64::from(index % 5));
            Point3::new(column - 1.4, row - 2.0, 6.0 + 0.3 * (row - column))
        })
        .collect::<Vec<_>>();

    // One view per pose, all through the one intrinsic block; view `i` is taken from pose `i`.
    let views = (0..poses.len())
        .map(|pose_index| BundleView::new(pose_index, 0))
        .collect();
    let mut observations = Vec::new();
    for (view_index, pose) in poses.iter().enumerate() {
        for (point_index, point) in points.iter().enumerate() {
            let pixel: Point2<f64> = camera.project(&pose.project_to_camera(point).coords)?;
            observations.push(BundleObservation::try_new(view_index, point_index, pixel)?);
        }
    }

    let pose_blocks = poses
        .iter()
        .enumerate()
        .map(|(index, pose)| {
            // Pose 0 is fixed and fixes the frame. Nothing else sets the scale, so the free
            // gauge holds the start's distance from pose 0 to the farthest free camera: the
            // result has the scale of the start, and the exact observations still fit it.
            if index == 0 {
                return Ok(BundlePose::new(pose.clone(), PoseVariables::FIXED));
            }
            let center = pose.center() + nalgebra::Vector3::new(0.02, -0.01, 0.03);
            let perturbed = WorldToCameraPose::from_rotation_center(*pose.rotation(), center)?;
            Ok(BundlePose::new(perturbed, PoseVariables::FREE))
        })
        .collect::<Result<Vec<_>, Box<dyn std::error::Error>>>()?;
    let initial_points = points
        .iter()
        .map(|point| BundlePoint::try_new(point + nalgebra::Vector3::new(0.05, 0.02, -0.04)))
        .collect::<Result<Vec<_>, _>>()?;
    let problem = BundleProblem::builder(
        pose_blocks,
        vec![BundleIntrinsic::try_new(
            intrinsic,
            IntrinsicVariables::FIXED,
        )?],
        views,
        initial_points,
        observations,
    )
    .build()?;

    let config = SolveConfig::default();
    let solution = NativeBundleAdjuster::new().solve(&problem, config)?;
    solution.audit_for_commit(&problem, &config)?;
    let report = solution.report();
    assert!(report.initial_rmse() > 1.0, "the start is perturbed");
    assert!(report.final_rmse() < 1e-6, "exact observations are matched");
    println!(
        "status {:?} after {} iterations: rmse {:.3e} px -> {:.3e} px",
        report.status(),
        report.iteration_count(),
        report.initial_rmse(),
        report.final_rmse(),
    );
    Ok(())
}
