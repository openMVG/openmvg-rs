// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Calibrate the mounting of a camera on a two-camera rig with the native bundle adjuster.
//!
//! You will learn: how to describe a rig with body poses, a `BundleSensor` and views taken
//! through it, how one camera seen directly and one fixed body pose fix the gauge, and how to
//! read the refined mounting and its covariance.
//! Data: a body carries camera A at its origin and camera B 12 cm to its right, turned 0.02 rad;
//! six body poses on an arc see 40 points through one fixed pinhole camera. The mounting starts
//! a centimeter and 10 mrad off, the five free bodies 5 mrad off, and every point a few
//! centimeters off, against exact observations.
//! Run: cargo run --release -p openmvg-ba --example rig_bundle_adjustment
//! Expected: the audit passes with full rank, the reprojection RMSE falls below 1e-6 px, and the
//! mounting comes back within 1e-8 rad and 1e-8 m of the truth.
//! Next: the "Rigs" section of the crate documentation, and `Gauge` for rigs whose views all see
//! through free sensors.

use nalgebra::{Point3, Rotation3, Vector3};
use openmvg_ba::{
    BundleAdjuster, BundleIntrinsic, BundleObservation, BundlePoint, BundlePose, BundleProblem,
    BundleSensor, BundleView, IntrinsicVariables, NativeBundleAdjuster, Observability,
    PoseVariables, SolveConfig,
};
use openmvg_core::camera::{Camera, CameraModel};
use openmvg_core::model::{CameraIntrinsics, WorldToCameraPose};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let camera = Camera::try_pinhole(700.0, 700.0, 320.0, 240.0)?;
    let intrinsic = CameraIntrinsics::try_new(camera.clone(), 640, 480)?.with_fixed(true);
    // The mounting is a body-to-camera transform: its rotation turns body axes into camera axes,
    // and its center, the lever arm, is camera B's center in body coordinates.
    let mounting = WorldToCameraPose::from_rotation_center(
        Rotation3::from_euler_angles(0.0, -0.02, 0.0),
        Point3::new(0.12, 0.0, 0.0),
    )?;
    // Six world-to-body poses on an arc, turning about every axis so the motion reveals the
    // mounting.
    let mut bodies = Vec::new();
    for index in 0..6 {
        let i = f64::from(index);
        let angle = -0.3 + 0.12 * i;
        let center = Point3::new(4.5 * angle.sin(), 0.1 * i.sin(), 4.5 - 4.5 * angle.cos());
        let rotation = Rotation3::from_euler_angles(0.03 * i.cos(), angle, 0.02 * i);
        bodies.push(WorldToCameraPose::from_rotation_center(rotation, center)?);
    }
    let points: Vec<_> = (0..40)
        .map(|index| {
            let (row, column) = (f64::from(index / 8), f64::from(index % 8));
            let depth = 4.2 + 0.1 * (row - column);
            Point3::new(0.4 * column - 1.6, 0.5 * row - 1.0, depth)
        })
        .collect();

    // Body `b` has view `2b`, camera A seen directly, and view `2b + 1`, camera B through
    // sensor 0. Both use intrinsic block 0.
    let views: Vec<_> = (0..bodies.len())
        .flat_map(|body| {
            let direct = BundleView::new(body, 0);
            [direct, direct.with_sensor(0)]
        })
        .collect();
    let mut observations = Vec::new();
    for (view_index, view) in views.iter().enumerate() {
        let body = &bodies[view.pose()];
        for (point_index, point) in points.iter().enumerate() {
            let mut in_camera = body.project_to_camera(point);
            if view.sensor().is_some() {
                in_camera = mounting.project_to_camera(&in_camera);
            }
            let pixel = camera.project(&in_camera.coords)?;
            observations.push(BundleObservation::try_new(view_index, point_index, pixel)?);
        }
    }

    // Body 0 is fixed and fixes the frame; the free gauge holds the start's distance from it to
    // the farthest body, which sets the scale. The free bodies start turned, not moved, so that
    // distance is the true one and the lever arm comes back at the true scale.
    let mut poses = vec![BundlePose::new(bodies[0].clone(), PoseVariables::FIXED)];
    for body in &bodies[1..] {
        let turned = Rotation3::from_euler_angles(0.005, -0.004, 0.003) * body.rotation();
        let start = WorldToCameraPose::from_rotation_center(turned, *body.center())?;
        poses.push(BundlePose::new(start, PoseVariables::FREE));
    }
    let start_mounting = WorldToCameraPose::from_rotation_center(
        Rotation3::from_euler_angles(0.006, -0.028, 0.004),
        Point3::new(0.13, 0.006, -0.004),
    )?;
    let starts = points
        .iter()
        .map(|point| BundlePoint::try_new(point + Vector3::new(0.03, -0.02, 0.04)));
    let lens = BundleIntrinsic::try_new(intrinsic, IntrinsicVariables::FIXED)?;
    let problem = BundleProblem::builder(
        poses,
        vec![lens],
        views,
        starts.collect::<Result<_, _>>()?,
        observations,
    )
    .with_sensors(vec![BundleSensor::new(start_mounting, PoseVariables::FREE)])
    .build()?;

    let config = SolveConfig::default();
    let solution = NativeBundleAdjuster::new().solve(&problem, config)?;
    solution.audit_for_commit(&problem, &config)?;
    let report = solution.report();
    let full_rank = report.diagnostics().observability() == Observability::FullRank;
    assert!(
        full_rank && report.final_rmse() < 1e-6,
        "exact observations are matched"
    );

    let solved = &solution.sensors()[0];
    let turn_rad = (solved.rotation() * mounting.rotation().inverse()).angle();
    let lever_m = (solved.center() - mounting.center()).norm();
    assert!(turn_rad.max(lever_m) < 1e-8, "the mounting is recovered");
    // The covariance of the six mounting coordinates, for residuals of unit standard deviation;
    // the root of its lever-arm trace is the lever arm's spread per pixel of noise.
    let covariance = report.sensor_covariance(0).ok_or("no covariance")?;
    let lever_sigma_m = covariance.fixed_view::<3, 3>(3, 3).trace().sqrt();
    println!(
        "status {:?}: rmse {:.1e} px, mounting off by {turn_rad:.1e} rad and {lever_m:.1e} m",
        report.status(),
        report.final_rmse(),
    );
    println!("lever-arm standard deviation per pixel of noise: {lever_sigma_m:.2e} m");
    Ok(())
}
