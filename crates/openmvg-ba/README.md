# openmvg-ba

Bundle adjustment (BA) for OpenMVG-rs: refine camera poses, optional intrinsics and 3D points
together, so that every point reprojects as close as possible to the pixels where it was
observed.

```toml
[dependencies]
openmvg-ba = "0.2"
```

Two fixed cameras see nine points; refine the points from a start 5 cm off on each axis, and
check the result:

```rust
use nalgebra::{Point3, Rotation3, Vector3};
use openmvg_ba::{
    BundleAdjuster, BundleIntrinsic, BundleObservation, BundlePoint, BundlePose, BundleProblem,
    BundleView, IntrinsicVariables, NativeBundleAdjuster, PoseVariables, SolveConfig,
};
use openmvg_core::camera::{Camera, CameraModel};
use openmvg_core::model::{CameraIntrinsics, WorldToCameraPose};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let camera = Camera::try_pinhole(800.0, 800.0, 320.0, 240.0)?;
    // A known calibration: `with_fixed(true)` marks it known, and `IntrinsicVariables::FIXED`
    // below keeps the solve from changing it.
    let intrinsic = CameraIntrinsics::try_new(camera.clone(), 640, 480)?.with_fixed(true);
    let mut poses = Vec::new();
    for x in [0.0, 1.0] {
        let center = Point3::new(x, 0.0, 0.0);
        poses.push(WorldToCameraPose::from_rotation_center(Rotation3::identity(), center)?);
    }
    let points: Vec<_> =
        (0..9).map(|i| Point3::new(f64::from(i % 3) - 0.5, f64::from(i / 3) - 1.0, 5.0)).collect();

    // One view per pose, each seen through intrinsic 0: (pose index, intrinsic index).
    let views = (0..poses.len()).map(|pose_index| BundleView::new(pose_index, 0)).collect();
    // One observation per view and point: (view index, point index, pixel).
    let mut observations = Vec::new();
    for (view_index, pose) in poses.iter().enumerate() {
        for (point_index, point) in points.iter().enumerate() {
            let pixel = camera.project(&pose.project_to_camera(point).coords)?;
            observations.push(BundleObservation::try_new(view_index, point_index, pixel)?);
        }
    }

    let offset = Vector3::new(0.05, -0.05, 0.05);
    let start = points.iter().map(|point| BundlePoint::try_new(point + offset));
    let problem = BundleProblem::builder(
        poses.into_iter().map(|pose| BundlePose::new(pose, PoseVariables::FIXED)).collect(),
        vec![BundleIntrinsic::try_new(intrinsic, IntrinsicVariables::FIXED)?],
        views,
        start.collect::<Result<_, _>>()?,
        observations,
    )
    .build()?;
    let config = SolveConfig::default();
    let solution = NativeBundleAdjuster::new().solve(&problem, config)?;
    solution.audit_for_commit(&problem, &config)?;
    assert!(solution.report().final_rmse() < 1e-6);
    Ok(())
}
```

The [crate documentation](https://docs.rs/openmvg-ba) explains the gauge, the robust losses,
camera rigs, how the native adjuster solves a problem and which problems it supports, and how to
read the report before using a result.

## License

Licensed under either of Apache License, Version 2.0 or the MIT license, at your option. See
`LICENSE-APACHE` and `LICENSE-MIT`.
