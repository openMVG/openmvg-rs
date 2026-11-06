// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

#[cfg(feature = "faer")]
use openmvg_ba::PoseVariables;
#[cfg(feature = "faer")]
use openmvg_ba::kernel::multi_view::sparse::{SparsePointBackSubstitution, SparseTopology};
use openmvg_ba::kernel::{
    RelativePose, multi_view::CalibratedBundleAdjustmentProblem, multi_view::MultiViewMeasurements,
    multi_view::MultiViewObservationResidual, multi_view::MultiViewTrackClassification,
    multi_view::MultiViewTrackDiagnostics, multi_view::MultiViewTriangulationReport,
    multi_view::PixelObservation, multi_view::ScaleGauge,
};
#[cfg(feature = "faer")]
use openmvg_ba::kernel::{
    multi_view::BundleAdjustmentPriors, multi_view::FixedVariableBlocks, multi_view::PointPrior,
    multi_view::PosePrior, multi_view::self_calibration::RadialCamera,
    multi_view::self_calibration::SelfCalibratingMeasurements,
    multi_view::sparse::DirectSchurAssembly, multi_view::sparse::IterativeSchurOptions,
    multi_view::sparse::RetainedCrossPrecision, multi_view::sparse::RetainedSchurMatvec,
    multi_view::sparse::SparseWorkspace, multi_view::sparse::SparseWorkspaceOptions,
    multi_view::sparse::refine_ba_multi_view_self_calibrating_grouped_sparse_with_factors,
};
use openmvg_ba::numerics::manifold;
#[cfg(feature = "faer")]
use openmvg_ba::numerics::refine::NoiseModel;
use openmvg_ba::numerics::refine::{self, Options};
use openmvg_core::camera::Camera;
#[cfg(feature = "faer")]
use openmvg_core::camera::{BrownConradyCamera, RadialDistortion, TangentialDistortion};

struct CountingAllocator;

static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        unsafe { System.dealloc(pointer, layout) }
    }

    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        unsafe { System.realloc(pointer, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL_ALLOCATOR: CountingAllocator = CountingAllocator;

fn main() {
    #[cfg(feature = "parallel")]
    let _ = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build_global();
    let ba_truth = RelativePose::new(manifold::exp_so3(&[0.03, -0.06, 0.02]), [0.8, 0.1, 0.1]);
    let ba_initial = RelativePose::new(
        manifold::mat_mul(
            &manifold::exp_so3(&[0.01, -0.008, 0.005]),
            &ba_truth.rotation,
        ),
        [0.79, 0.12, 0.09],
    );
    let ba_truth_points: [[f64; 3]; 8] = std::array::from_fn(|index| {
        [
            (index % 4) as f64 * 0.2 - 0.3,
            (index / 4) as f64 * 0.25 - 0.125,
            3.0 + 0.1 * index as f64,
        ]
    });
    let ba_points = ba_truth_points.map(|point| [point[0] + 0.01, point[1] - 0.01, point[2]]);
    let project = |point: [f64; 3]| {
        [
            500.0 * point[0] / point[2] + 320.0,
            500.0 * point[1] / point[2] + 240.0,
        ]
    };
    let identity_pose = RelativePose::new(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        [0.0; 3],
    );
    let third_truth = RelativePose::new(manifold::exp_so3(&[-0.02, 0.04, 0.01]), [-0.6, 0.1, 0.15]);
    let multi_poses = [
        identity_pose,
        ba_initial,
        RelativePose::new(
            manifold::mat_mul(
                &manifold::exp_so3(&[0.008, -0.006, 0.004]),
                &third_truth.rotation,
            ),
            [-0.58, 0.09, 0.17],
        ),
    ];
    let multi_points = ba_points;
    let multi_truth_poses = [identity_pose, ba_truth, third_truth];
    let multi_observations: [PixelObservation; 24] = std::array::from_fn(|observation| {
        let point = observation / 3;
        let camera = observation % 3;
        let value = if camera == 0 {
            ba_truth_points[point]
        } else {
            let pose = multi_truth_poses[camera];
            [
                pose.rotation[0][0] * ba_truth_points[point][0]
                    + pose.rotation[0][1] * ba_truth_points[point][1]
                    + pose.rotation[0][2] * ba_truth_points[point][2]
                    + pose.translation[0],
                pose.rotation[1][0] * ba_truth_points[point][0]
                    + pose.rotation[1][1] * ba_truth_points[point][1]
                    + pose.rotation[1][2] * ba_truth_points[point][2]
                    + pose.translation[1],
                pose.rotation[2][0] * ba_truth_points[point][0]
                    + pose.rotation[2][1] * ba_truth_points[point][1]
                    + pose.rotation[2][2] * ba_truth_points[point][2]
                    + pose.translation[2],
            ]
        };
        PixelObservation::new(camera, project(value))
    });
    let multi_offsets: [usize; 9] = std::array::from_fn(|point| point * 3);
    let multi_cameras: [Camera; 3] =
        std::array::from_fn(|_| Camera::try_pinhole(500.0, 500.0, 320.0, 240.0).unwrap());
    #[cfg(feature = "faer")]
    let mut sparse_poses = multi_poses;
    #[cfg(feature = "faer")]
    let mut sparse_points = multi_points;
    #[cfg(feature = "faer")]
    let mut sparse_workspace = SparseWorkspace::try_new(
        SparseTopology::calibrated(
            3,
            MultiViewMeasurements::FixedPerspective {
                observations: &multi_observations,
                point_offsets: &multi_offsets,
                cameras: &multi_cameras,
            },
            ScaleGauge::FixedBaseline { camera: 1 },
        ),
        SparseWorkspaceOptions::default(),
    )
    .unwrap();
    #[cfg(all(feature = "faer", feature = "parallel"))]
    let mut parallel_direct_poses = multi_poses;
    #[cfg(all(feature = "faer", feature = "parallel"))]
    let mut parallel_direct_points = multi_points;
    #[cfg(all(feature = "faer", feature = "parallel"))]
    let mut parallel_direct_workspace = SparseWorkspace::try_new(
        SparseTopology::calibrated(
            3,
            MultiViewMeasurements::FixedPerspective {
                observations: &multi_observations,
                point_offsets: &multi_offsets,
                cameras: &multi_cameras,
            },
            ScaleGauge::FixedBaseline { camera: 1 },
        ),
        SparseWorkspaceOptions::direct_parallel(2),
    )
    .unwrap();
    #[cfg(feature = "faer")]
    let mut iterative_sparse_poses = multi_poses;
    #[cfg(feature = "faer")]
    let mut iterative_sparse_points = multi_points;
    #[cfg(feature = "faer")]
    let mut iterative_sparse_workspace = SparseWorkspace::try_new(
        SparseTopology::calibrated(
            3,
            MultiViewMeasurements::FixedPerspective {
                observations: &multi_observations,
                point_offsets: &multi_offsets,
                cameras: &multi_cameras,
            },
            ScaleGauge::FixedBaseline { camera: 1 },
        ),
        SparseWorkspaceOptions::iterative_schur(IterativeSchurOptions::new()),
    )
    .unwrap();
    #[cfg(feature = "faer")]
    iterative_sparse_workspace
        .try_reserve_direct_storage()
        .unwrap();
    #[cfg(feature = "faer")]
    let mut retained_only_poses = multi_poses;
    #[cfg(feature = "faer")]
    let mut retained_only_points = multi_points;
    #[cfg(feature = "faer")]
    let mut retained_only_workspace = SparseWorkspace::try_new(
        SparseTopology::calibrated(
            3,
            MultiViewMeasurements::FixedPerspective {
                observations: &multi_observations,
                point_offsets: &multi_offsets,
                cameras: &multi_cameras,
            },
            ScaleGauge::FixedBaseline { camera: 1 },
        ),
        SparseWorkspaceOptions::iterative_schur(
            IterativeSchurOptions::new().with_exact_camera_rank_diagnostics(false),
        ),
    )
    .unwrap();
    #[cfg(feature = "faer")]
    let mut f32_retained_poses = multi_poses;
    #[cfg(feature = "faer")]
    let mut f32_retained_points = multi_points;
    #[cfg(feature = "faer")]
    let mut f32_retained_workspace = SparseWorkspace::try_new(
        SparseTopology::calibrated(
            3,
            MultiViewMeasurements::FixedPerspective {
                observations: &multi_observations,
                point_offsets: &multi_offsets,
                cameras: &multi_cameras,
            },
            ScaleGauge::FixedBaseline { camera: 1 },
        ),
        SparseWorkspaceOptions::iterative_schur(
            IterativeSchurOptions::new()
                .with_cross_precision(RetainedCrossPrecision::F32)
                .with_exact_camera_rank_diagnostics(false),
        ),
    )
    .unwrap();
    #[cfg(feature = "faer")]
    let mut recomputed_schur_poses = multi_poses;
    #[cfg(feature = "faer")]
    let mut recomputed_schur_points = multi_points;
    #[cfg(feature = "faer")]
    let mut recomputed_schur_workspace = SparseWorkspace::try_new(
        SparseTopology::calibrated(
            3,
            MultiViewMeasurements::FixedPerspective {
                observations: &multi_observations,
                point_offsets: &multi_offsets,
                cameras: &multi_cameras,
            },
            ScaleGauge::FixedBaseline { camera: 1 },
        ),
        SparseWorkspaceOptions::iterative_schur(
            IterativeSchurOptions::new()
                .with_matvec(RetainedSchurMatvec::Recomputed)
                .with_exact_camera_rank_diagnostics(false),
        ),
    )
    .unwrap();
    #[cfg(feature = "faer")]
    recomputed_schur_workspace
        .try_reserve_direct_storage()
        .unwrap();
    #[cfg(all(feature = "faer", feature = "parallel"))]
    let mut parallel_recomputed_poses = multi_poses;
    #[cfg(all(feature = "faer", feature = "parallel"))]
    let mut parallel_recomputed_points = multi_points;
    #[cfg(all(feature = "faer", feature = "parallel"))]
    let mut parallel_recomputed_workspace = SparseWorkspace::try_new(
        SparseTopology::calibrated(
            3,
            MultiViewMeasurements::FixedPerspective {
                observations: &multi_observations,
                point_offsets: &multi_offsets,
                cameras: &multi_cameras,
            },
            ScaleGauge::FixedBaseline { camera: 1 },
        ),
        SparseWorkspaceOptions::iterative_schur(
            IterativeSchurOptions::new()
                .with_matvec(RetainedSchurMatvec::RecomputedParallel { threads: 2 })
                .with_exact_camera_rank_diagnostics(false),
        ),
    )
    .unwrap();
    #[cfg(all(feature = "faer", feature = "parallel"))]
    parallel_recomputed_workspace
        .try_reserve_direct_storage()
        .unwrap();
    #[cfg(all(feature = "faer", feature = "parallel"))]
    let mut point_major_poses = multi_poses;
    #[cfg(all(feature = "faer", feature = "parallel"))]
    let mut point_major_points = multi_points;
    #[cfg(all(feature = "faer", feature = "parallel"))]
    let mut point_major_workspace = SparseWorkspace::try_new(
        SparseTopology::calibrated(
            3,
            MultiViewMeasurements::FixedPerspective {
                observations: &multi_observations,
                point_offsets: &multi_offsets,
                cameras: &multi_cameras,
            },
            ScaleGauge::FixedBaseline { camera: 1 },
        ),
        SparseWorkspaceOptions::iterative_schur(
            IterativeSchurOptions::new()
                .with_matvec(RetainedSchurMatvec::PointMajorParallel { threads: 2 })
                .with_exact_camera_rank_diagnostics(false),
        ),
    )
    .unwrap();
    #[cfg(feature = "faer")]
    let self_truth_cameras = [
        RadialCamera::new(500.0, 0.02, -0.005),
        RadialCamera::new(520.0, -0.015, 0.004),
        RadialCamera::new(480.0, 0.01, -0.003),
    ];
    #[cfg(feature = "faer")]
    let self_observations: [PixelObservation; 24] = std::array::from_fn(|observation| {
        let point = observation / 3;
        let camera = observation % 3;
        let value = if camera == 0 {
            ba_truth_points[point]
        } else {
            let pose = multi_truth_poses[camera];
            [
                pose.rotation[0][0] * ba_truth_points[point][0]
                    + pose.rotation[0][1] * ba_truth_points[point][1]
                    + pose.rotation[0][2] * ba_truth_points[point][2]
                    + pose.translation[0],
                pose.rotation[1][0] * ba_truth_points[point][0]
                    + pose.rotation[1][1] * ba_truth_points[point][1]
                    + pose.rotation[1][2] * ba_truth_points[point][2]
                    + pose.translation[1],
                pose.rotation[2][0] * ba_truth_points[point][0]
                    + pose.rotation[2][1] * ba_truth_points[point][1]
                    + pose.rotation[2][2] * ba_truth_points[point][2]
                    + pose.translation[2],
            ]
        };
        let normalized = [value[0] / value[2], value[1] / value[2]];
        let radius_squared = normalized[0] * normalized[0] + normalized[1] * normalized[1];
        let camera_model = self_truth_cameras[camera];
        let distortion = 1.0
            + camera_model.k1 * radius_squared
            + camera_model.k2 * radius_squared * radius_squared;
        PixelObservation::new(
            camera,
            normalized.map(|coordinate| camera_model.focal * distortion * coordinate),
        )
    });
    #[cfg(feature = "faer")]
    let self_cameras = [
        RadialCamera::new(510.0, 0.018, -0.004),
        RadialCamera::new(510.0, -0.012, 0.003),
        RadialCamera::new(490.0, 0.012, -0.004),
    ];
    #[cfg(feature = "faer")]
    let mut sparse_self_poses = multi_poses;
    #[cfg(feature = "faer")]
    let mut sparse_self_points = multi_points;
    #[cfg(feature = "faer")]
    let mut sparse_self_cameras = self_cameras;
    #[cfg(feature = "faer")]
    let mut sparse_self_workspace = SparseWorkspace::try_new(
        SparseTopology::grouped(
            3,
            3,
            &[0, 1, 2],
            SelfCalibratingMeasurements::new(&self_observations, &multi_offsets),
            ScaleGauge::FixedBaseline { camera: 1 },
        ),
        SparseWorkspaceOptions::direct(),
    )
    .unwrap();
    #[cfg(all(feature = "faer", feature = "parallel"))]
    let mut parallel_direct_self_poses = multi_poses;
    #[cfg(all(feature = "faer", feature = "parallel"))]
    let mut parallel_direct_self_points = multi_points;
    #[cfg(all(feature = "faer", feature = "parallel"))]
    let mut parallel_direct_self_cameras = self_cameras;
    #[cfg(all(feature = "faer", feature = "parallel"))]
    let mut parallel_direct_self_workspace = SparseWorkspace::try_new(
        SparseTopology::grouped(
            3,
            3,
            &[0, 1, 2],
            SelfCalibratingMeasurements::new(&self_observations, &multi_offsets),
            ScaleGauge::FixedBaseline { camera: 1 },
        ),
        SparseWorkspaceOptions::direct_parallel(2),
    )
    .unwrap();
    #[cfg(feature = "faer")]
    let mut retained_self_poses = multi_poses;
    #[cfg(feature = "faer")]
    let mut retained_self_points = multi_points;
    #[cfg(feature = "faer")]
    let mut retained_self_cameras = self_cameras;
    #[cfg(feature = "faer")]
    let mut retained_self_workspace = SparseWorkspace::try_new(
        SparseTopology::grouped(
            3,
            3,
            &[0, 1, 2],
            SelfCalibratingMeasurements::new(&self_observations, &multi_offsets),
            ScaleGauge::FixedBaseline { camera: 1 },
        ),
        SparseWorkspaceOptions::iterative_schur(IterativeSchurOptions::new().with_matvec(
            if cfg!(feature = "parallel") {
                RetainedSchurMatvec::PointMajorParallel { threads: 2 }
            } else {
                RetainedSchurMatvec::Fused
            },
        )),
    )
    .unwrap();
    #[cfg(feature = "faer")]
    let mut recomputed_self_poses = multi_poses;
    #[cfg(feature = "faer")]
    let mut recomputed_self_points = multi_points;
    #[cfg(feature = "faer")]
    let mut recomputed_self_cameras = self_cameras;
    #[cfg(feature = "faer")]
    let mut recomputed_self_workspace = SparseWorkspace::try_new(
        SparseTopology::grouped(
            3,
            3,
            &[0, 1, 2],
            SelfCalibratingMeasurements::new(&self_observations, &multi_offsets),
            ScaleGauge::FixedBaseline { camera: 1 },
        ),
        SparseWorkspaceOptions::iterative_schur(
            IterativeSchurOptions::new().with_matvec(RetainedSchurMatvec::Recomputed),
        ),
    )
    .unwrap();
    #[cfg(feature = "faer")]
    let fixed_poses = [false, false, true];
    #[cfg(feature = "faer")]
    let fixed_points = [true, false, false, false, false, false, false, false];
    #[cfg(feature = "faer")]
    let identity6 = std::array::from_fn(|row| {
        std::array::from_fn(|column| if row == column { 1.0 } else { 0.0 })
    });
    #[cfg(feature = "faer")]
    let identity3 = std::array::from_fn(|row| {
        std::array::from_fn(|column| if row == column { 1.0 } else { 0.0 })
    });
    #[cfg(feature = "faer")]
    let pose_priors = [PosePrior {
        camera: 1,
        mean: ba_truth,
        sqrt_information: identity6,
    }];
    #[cfg(feature = "faer")]
    let point_priors = [PointPrior {
        point: 1,
        mean: ba_truth_points[1],
        sqrt_information: identity3,
    }];
    let multi_problem = CalibratedBundleAdjustmentProblem::new(
        MultiViewMeasurements::FixedPerspective {
            observations: &multi_observations,
            point_offsets: &multi_offsets,
            cameras: &multi_cameras,
        },
        ScaleGauge::FixedBaseline { camera: 1 },
    );
    #[cfg(feature = "faer")]
    let factor_problem = CalibratedBundleAdjustmentProblem::new(
        MultiViewMeasurements::FixedPerspective {
            observations: &multi_observations,
            point_offsets: &multi_offsets,
            cameras: &multi_cameras,
        },
        // The fixed camera and point and the priors set the scale.
        ScaleGauge::Free,
    );
    #[cfg(feature = "faer")]
    let factor_fixed = FixedVariableBlocks {
        camera_poses: &fixed_poses,
        points: &fixed_points,
        intrinsics: &[],
        intrinsic_dimensions: &[],
    };
    #[cfg(feature = "faer")]
    let factor_priors = BundleAdjustmentPriors {
        poses: &pose_priors,
        points: &point_priors,
        intrinsics: &[],
    };
    #[cfg(feature = "faer")]
    let mut factor_poses = multi_poses;
    #[cfg(feature = "faer")]
    let mut factor_points = multi_points;
    #[cfg(feature = "faer")]
    let mut factor_workspace = SparseWorkspace::try_new(
        SparseTopology::calibrated(3, factor_problem.measurements(), factor_problem.gauge())
            .with_fixed_blocks(factor_fixed),
        SparseWorkspaceOptions::default(),
    )
    .unwrap();
    let mut observation_residuals = [MultiViewObservationResidual::default(); 24];
    let mut track_diagnostics = [MultiViewTrackDiagnostics::default(); 8];
    let mut observation_inliers = [false; 24];
    let mut track_classifications = [MultiViewTrackClassification::Stable; 8];
    let mut triangulation_reports = [MultiViewTriangulationReport::default(); 8];
    let track_selection = [true, false, true, false, true, false, true, false];
    // The workspaces the native adjuster builds: the calibrated pose-mask constructor with its
    // direct options, with the column-owned direct assembly and the point-major operator that it
    // selects on larger problems, with a fixed distorted lens, and with a pinhole, a fisheye and a
    // spherical camera; and the grouped self-calibration pose-mask constructor with the same three
    // policies. Both take the anchor held by its mask and a translation-only camera.
    #[cfg(feature = "faer")]
    let distorted_cameras: [Camera; 3] = std::array::from_fn(|_| {
        Camera::BrownConrady(
            BrownConradyCamera::try_new(
                openmvg_core::camera::PinholeCamera::try_new(500.0, 500.0, 320.0, 240.0).unwrap(),
                RadialDistortion::K1K2(-0.02, 0.003),
                TangentialDistortion::P1P2(0.001, -0.0005),
            )
            .unwrap(),
        )
    });
    #[cfg(feature = "faer")]
    let wide_cameras = [
        multi_cameras[0].clone(),
        Camera::Fisheye(
            openmvg_core::camera::FisheyeCamera::try_new(
                openmvg_core::camera::PinholeCamera::try_new(300.0, 302.0, 320.0, 240.0).unwrap(),
                openmvg_core::camera::FisheyeDistortion::K1K2(0.02, -0.003),
            )
            .unwrap(),
        ),
        Camera::Spherical(openmvg_core::camera::SphericalCamera::try_new(1024).unwrap()),
    ];
    // The same rays through the wide cameras: a projection depends on the direction alone.
    #[cfg(feature = "faer")]
    let wide_observations: [PixelObservation; 24] = std::array::from_fn(|observation| {
        let measured = multi_observations[observation];
        let direction = nalgebra::Vector3::new(
            (measured.point[0] - 320.0) / 500.0,
            (measured.point[1] - 240.0) / 500.0,
            1.0,
        );
        let pixel =
            openmvg_core::camera::CameraModel::project(&wide_cameras[measured.camera], &direction)
                .unwrap();
        PixelObservation::new(measured.camera, [pixel.x, pixel.y])
    });
    #[cfg(feature = "faer")]
    let (native_start, native_fixed, native_self_fixed, mut native_cases, mut native_grouped) = {
        let gauge = ScaleGauge::FixedBaseline { camera: 1 };
        let masks = [
            PoseVariables::FIXED,
            PoseVariables::FREE,
            PoseVariables::FIXED.with_translation(true),
        ];
        // Camera 0 and point 0 fixed, so the grouped and sharded assemblies carry a fixed point.
        let fixed = FixedVariableBlocks {
            camera_poses: &[true, false, false],
            points: &[true, false, false, false, false, false, false, false],
            intrinsics: &[],
            intrinsic_dimensions: &[],
        };
        let self_fixed = FixedVariableBlocks {
            intrinsics: &[false, false],
            intrinsic_dimensions: &[3, 3],
            ..fixed
        };
        let pixel = MultiViewMeasurements::FixedPerspective {
            observations: &multi_observations,
            point_offsets: &multi_offsets,
            cameras: &multi_cameras,
        };
        let distorted = MultiViewMeasurements::FixedPerspective {
            observations: &multi_observations,
            point_offsets: &multi_offsets,
            cameras: &distorted_cameras,
        };
        let wide = MultiViewMeasurements::FixedPerspective {
            observations: &wide_observations,
            point_offsets: &multi_offsets,
            cameras: &wide_cameras,
        };
        // Without `parallel` the point-major operator runs its shards in order.
        let iterative = IterativeSchurOptions::new()
            .with_relative_tolerance(1e-1)
            .with_direct_fallback(false)
            .with_matvec(RetainedSchurMatvec::PointMajorParallel { threads: 2 });
        // Camera 0 fixed, the others translation-only: the translation-only operator.
        let translation_masks = [
            PoseVariables::FIXED,
            PoseVariables::FIXED.with_translation(true),
            PoseVariables::FIXED.with_translation(true),
        ];
        let mut cases = [
            (pixel, &masks, SparseWorkspaceOptions::direct_auto()),
            (pixel, &masks, SparseWorkspaceOptions::direct_parallel(2)),
            (
                pixel,
                &masks,
                SparseWorkspaceOptions::iterative_schur(iterative),
            ),
            (pixel, &masks, SparseWorkspaceOptions::auto()),
            (
                pixel,
                &translation_masks,
                SparseWorkspaceOptions::direct_auto(),
            ),
            (distorted, &masks, SparseWorkspaceOptions::direct_auto()),
            (wide, &masks, SparseWorkspaceOptions::direct_auto()),
            (
                wide,
                &masks,
                SparseWorkspaceOptions::iterative_schur(iterative),
            ),
        ]
        .map(|(measurements, masks, options)| {
            let workspace = SparseWorkspace::try_new(
                SparseTopology::calibrated_with_pose_masks(3, measurements, gauge, masks)
                    .with_fixed_blocks(fixed),
                options,
            )
            .unwrap();
            (measurements, workspace)
        });
        // The iterative workspace keeps its exact final-rank storage lazy, like the iterative
        // cases above; reserving it is a no-op for the others.
        for (_, workspace) in &mut cases {
            workspace.try_reserve_direct_storage().unwrap();
        }
        let self_measurements =
            SelfCalibratingMeasurements::new(&self_observations, &multi_offsets);
        let direct = |assembly| {
            SparseWorkspace::try_new(
                SparseTopology::grouped_with_pose_masks(
                    3,
                    2,
                    &[0, 0, 1],
                    self_measurements,
                    gauge,
                    &masks,
                )
                .with_fixed_blocks(self_fixed),
                SparseWorkspaceOptions::direct_with_assembly(
                    SparsePointBackSubstitution::Cached,
                    assembly,
                ),
            )
        };
        // The last operator misses every PCG tolerance, so each step falls back to the direct
        // system of its cached rows, column-owned on its pool, through the materializer its
        // construction built for the exact rank assessment of its f64 rows.
        let grouped = [
            direct(DirectSchurAssembly::Auto),
            direct(DirectSchurAssembly::Parallel { threads: 2 }),
            SparseWorkspace::try_new(
                SparseTopology::grouped_with_pose_masks(
                    3,
                    2,
                    &[0, 0, 1],
                    self_measurements,
                    gauge,
                    &masks,
                )
                .with_fixed_blocks(self_fixed),
                SparseWorkspaceOptions::iterative_schur(iterative),
            ),
            SparseWorkspace::try_new(
                SparseTopology::grouped_with_pose_masks(
                    3,
                    2,
                    &[0, 0, 1],
                    self_measurements,
                    gauge,
                    &masks,
                )
                .with_fixed_blocks(self_fixed),
                SparseWorkspaceOptions::auto(),
            ),
            SparseWorkspace::try_new(
                SparseTopology::grouped_with_pose_masks(
                    3,
                    2,
                    &[0, 0, 1],
                    self_measurements,
                    gauge,
                    &masks,
                )
                .with_fixed_blocks(self_fixed),
                SparseWorkspaceOptions::iterative_schur(
                    IterativeSchurOptions::new()
                        .with_maximum_iterations(1)
                        .with_relative_tolerance(1e-14)
                        .with_matvec(RetainedSchurMatvec::PointMajorParallel { threads: 2 }),
                ),
            ),
        ]
        .map(Result::unwrap);
        let start = (multi_poses, multi_points, self_cameras);
        (start, fixed, self_fixed, cases, grouped)
    };
    // A rig that mixes lenses: camera 2's group is a fixed Brown-Conrady camera with unequal focal
    // lengths, `k3` and tangential distortion, measured in raw pixels, next to the refined radial
    // group of cameras 0 and 1, with the direct and the iterative policies.
    #[cfg(feature = "faer")]
    let mixed_lenses = [
        None,
        Some(Camera::BrownConrady(
            BrownConradyCamera::try_new(
                openmvg_core::camera::PinholeCamera::try_new(480.0, 470.0, 320.0, 240.0).unwrap(),
                RadialDistortion::K1K2K3(0.01, -0.003, 0.001),
                TangentialDistortion::P1P2(0.0004, -0.0002),
            )
            .unwrap(),
        )),
    ];
    #[cfg(feature = "faer")]
    let mixed_observations: [PixelObservation; 24] = std::array::from_fn(|observation| {
        let (point, camera) = (observation / 3, observation % 3);
        let Some(lens) = &mixed_lenses[usize::from(camera == 2)] else {
            return self_observations[observation];
        };
        let pose = multi_truth_poses[camera];
        let seen = nalgebra::Vector3::from(std::array::from_fn(|row| {
            (0..3)
                .map(|column| pose.rotation[row][column] * ba_truth_points[point][column])
                .sum::<f64>()
                + pose.translation[row]
        }));
        let pixel = openmvg_core::camera::CameraModel::project(lens, &seen).unwrap();
        PixelObservation::new(camera, [pixel.x, pixel.y])
    });
    #[cfg(feature = "faer")]
    let mixed_measurements = SelfCalibratingMeasurements::new(&mixed_observations, &multi_offsets)
        .with_fixed_lenses(&mixed_lenses);
    #[cfg(feature = "faer")]
    let mixed_fixed = FixedVariableBlocks {
        intrinsics: &[false, true],
        ..native_self_fixed
    };
    #[cfg(feature = "faer")]
    let mut mixed_grouped = [
        SparseWorkspaceOptions::direct_with_assembly(
            SparsePointBackSubstitution::Cached,
            DirectSchurAssembly::Auto,
        ),
        SparseWorkspaceOptions::iterative_schur(
            IterativeSchurOptions::new()
                .with_relative_tolerance(1e-1)
                .with_direct_fallback(false)
                .with_matvec(RetainedSchurMatvec::PointMajorParallel { threads: 2 }),
        ),
    ]
    .map(|options| {
        let mut workspace = SparseWorkspace::try_new(
            SparseTopology::grouped(
                3,
                2,
                &[0, 0, 1],
                mixed_measurements,
                ScaleGauge::FixedBaseline { camera: 1 },
            )
            .with_fixed_blocks(mixed_fixed),
            options,
        )
        .unwrap();
        workspace.try_reserve_direct_storage().unwrap();
        workspace
    });
    #[cfg(feature = "faer")]
    let mut grouped_fallback_steps = [0; 5];
    // A rig: each pose seen directly, through the fixed identity sensor 0, and through sensor 1,
    // free, which starts off its mounting; each point seen by the six views.
    #[cfg(feature = "faer")]
    let rig_view_poses = [0, 1, 2, 0, 1, 2];
    #[cfg(feature = "faer")]
    let rig_view_sensors = [0, 0, 0, 1, 1, 1];
    #[cfg(feature = "faer")]
    let rig_mount = RelativePose::new(manifold::exp_so3(&[0.01, 0.02, -0.01]), [-0.2, 0.01, 0.0]);
    #[cfg(feature = "faer")]
    let rig_observations: [PixelObservation; 48] = std::array::from_fn(|observation| {
        let (point, view) = (observation / 6, observation % 6);
        let apply = |pose: &RelativePose, point: [f64; 3]| -> [f64; 3] {
            std::array::from_fn(|row| {
                (0..3)
                    .map(|column| pose.rotation[row][column] * point[column])
                    .sum::<f64>()
                    + pose.translation[row]
            })
        };
        let body = apply(
            &multi_truth_poses[rig_view_poses[view]],
            ba_truth_points[point],
        );
        let seen = if rig_view_sensors[view] == 1 {
            apply(&rig_mount, body)
        } else {
            body
        };
        PixelObservation::new(view, project(seen))
    });
    #[cfg(feature = "faer")]
    let rig_offsets: [usize; 9] = std::array::from_fn(|point| point * 6);
    #[cfg(feature = "faer")]
    let rig_cameras: [Camera; 6] =
        std::array::from_fn(|_| Camera::try_pinhole(500.0, 500.0, 320.0, 240.0).unwrap());
    #[cfg(feature = "faer")]
    let rig_measurements = MultiViewMeasurements::FixedPerspectiveViews {
        observations: &rig_observations,
        point_offsets: &rig_offsets,
        cameras: &rig_cameras,
        view_poses: &rig_view_poses,
        view_sensors: &rig_view_sensors,
    };
    #[cfg(feature = "faer")]
    let rig_start = [
        identity_pose,
        RelativePose::new(
            manifold::mat_mul(
                &manifold::exp_so3(&[0.004, -0.003, 0.002]),
                &rig_mount.rotation,
            ),
            [-0.19, 0.012, 0.004],
        ),
    ];
    #[cfg(feature = "faer")]
    let mut rig_workspaces = [
        SparseWorkspaceOptions::default(),
        #[cfg(feature = "parallel")]
        SparseWorkspaceOptions::direct_parallel(2),
        SparseWorkspaceOptions::iterative_schur(IterativeSchurOptions::new()),
        SparseWorkspaceOptions::iterative_schur(
            IterativeSchurOptions::new().with_matvec(RetainedSchurMatvec::Recomputed),
        ),
        #[cfg(feature = "parallel")]
        SparseWorkspaceOptions::iterative_schur(
            IterativeSchurOptions::new()
                .with_matvec(RetainedSchurMatvec::PointMajorParallel { threads: 2 }),
        ),
    ]
    .map(|options| {
        let mut workspace = SparseWorkspace::try_new(
            SparseTopology::calibrated(
                3,
                rig_measurements,
                ScaleGauge::FixedBaseline { camera: 1 },
            )
            .with_free_sensors(&[false, true]),
            options,
        )
        .unwrap();
        workspace.try_reserve_direct_storage().unwrap();
        workspace
    });
    // In-solve point deactivation keeps copies of the solve state, sensors included.
    #[cfg(feature = "faer")]
    let mut rig_deactivating = SparseWorkspace::try_new(
        SparseTopology::calibrated(3, rig_measurements, ScaleGauge::FixedBaseline { camera: 1 })
            .with_free_sensors(&[false, true]),
        SparseWorkspaceOptions::default(),
    )
    .unwrap()
    .with_point_deactivation();
    // The rig self-calibrating one lens, which every view shares, through the free sensor.
    #[cfg(feature = "faer")]
    let rig_centered = rig_observations.map(|observation| {
        let [x, y] = observation.point;
        PixelObservation::new(observation.camera, [x - 320.0, y - 240.0])
    });
    #[cfg(feature = "faer")]
    let rig_self_measurements = SelfCalibratingMeasurements::new(&rig_centered, &rig_offsets)
        .with_view_poses(&rig_view_poses)
        .with_view_sensors(&rig_view_sensors);
    #[cfg(feature = "faer")]
    let mut rig_self_workspaces = [
        SparseWorkspaceOptions::default(),
        SparseWorkspaceOptions::iterative_schur(IterativeSchurOptions::new()),
    ]
    .map(|options| {
        let mut workspace = SparseWorkspace::try_new(
            SparseTopology::grouped(
                3,
                1,
                &[0; 6],
                rig_self_measurements,
                ScaleGauge::FixedBaseline { camera: 1 },
            )
            .with_free_sensors(&[false, true]),
            options,
        )
        .unwrap();
        workspace.try_reserve_direct_storage().unwrap();
        workspace
    });
    // Each sparse solve runs on its workspace's pool, so the pool's job queue takes one job per
    // solve, far fewer than the 63 its first block holds, and allocates nothing.
    ALLOCATIONS.store(0, Ordering::SeqCst);
    let _ = multi_problem
        .evaluate(
            &multi_poses,
            &multi_points,
            refine::Loss::L2,
            &mut observation_residuals,
            &mut track_diagnostics,
        )
        .unwrap();
    multi_problem
        .triangulate_tracks(
            &multi_poses,
            &[],
            &mut triangulation_reports,
            Options::l2(2),
        )
        .unwrap();
    let _ = multi_problem
        .evaluate_track_lifecycle(
            &multi_poses,
            &multi_points,
            refine::Loss::L2,
            3.0,
            &mut observation_residuals,
            &mut track_diagnostics,
            &mut observation_inliers,
            &mut track_classifications,
        )
        .unwrap();
    multi_problem
        .triangulate_selected_tracks(
            &multi_poses,
            &observation_inliers,
            &track_selection,
            &mut triangulation_reports,
            Options::l2(2),
        )
        .unwrap();
    #[cfg(feature = "faer")]
    let _ = openmvg_ba::kernel::multi_view::sparse::refine_ba_multi_view_sparse_with_factors(
        &mut factor_poses,
        &mut factor_points,
        &mut [],
        factor_problem.measurements(),
        factor_problem.gauge(),
        factor_fixed,
        factor_priors,
        &mut factor_workspace,
        Options::l2(2),
        factor_problem.noise(),
    )
    .unwrap();
    #[cfg(feature = "faer")]
    let _ = openmvg_ba::kernel::multi_view::sparse::refine_ba_multi_view_sparse(
        &mut sparse_poses,
        &mut sparse_points,
        MultiViewMeasurements::FixedPerspective {
            observations: &multi_observations,
            point_offsets: &multi_offsets,
            cameras: &multi_cameras,
        },
        ScaleGauge::FixedBaseline { camera: 1 },
        &mut sparse_workspace,
        Options::l2(2),
        NoiseModel::Unit,
    )
    .unwrap();
    #[cfg(all(feature = "faer", feature = "parallel"))]
    let _ = openmvg_ba::kernel::multi_view::sparse::refine_ba_multi_view_sparse(
        &mut parallel_direct_poses,
        &mut parallel_direct_points,
        MultiViewMeasurements::FixedPerspective {
            observations: &multi_observations,
            point_offsets: &multi_offsets,
            cameras: &multi_cameras,
        },
        ScaleGauge::FixedBaseline { camera: 1 },
        &mut parallel_direct_workspace,
        Options::l2(2),
        NoiseModel::Unit,
    )
    .unwrap();
    #[cfg(all(feature = "faer", feature = "parallel"))]
    let _ = openmvg_ba::kernel::multi_view::sparse::refine_ba_multi_view_sparse(
        &mut point_major_poses,
        &mut point_major_points,
        MultiViewMeasurements::FixedPerspective {
            observations: &multi_observations,
            point_offsets: &multi_offsets,
            cameras: &multi_cameras,
        },
        ScaleGauge::FixedBaseline { camera: 1 },
        &mut point_major_workspace,
        Options::l2(2),
        NoiseModel::Unit,
    )
    .unwrap();
    #[cfg(feature = "faer")]
    let _ = openmvg_ba::kernel::multi_view::sparse::refine_ba_multi_view_sparse(
        &mut iterative_sparse_poses,
        &mut iterative_sparse_points,
        MultiViewMeasurements::FixedPerspective {
            observations: &multi_observations,
            point_offsets: &multi_offsets,
            cameras: &multi_cameras,
        },
        ScaleGauge::FixedBaseline { camera: 1 },
        &mut iterative_sparse_workspace,
        Options::l2(2),
        NoiseModel::Unit,
    )
    .unwrap();
    #[cfg(feature = "faer")]
    let _ = openmvg_ba::kernel::multi_view::sparse::refine_ba_multi_view_sparse(
        &mut retained_only_poses,
        &mut retained_only_points,
        MultiViewMeasurements::FixedPerspective {
            observations: &multi_observations,
            point_offsets: &multi_offsets,
            cameras: &multi_cameras,
        },
        ScaleGauge::FixedBaseline { camera: 1 },
        &mut retained_only_workspace,
        Options::l2(2),
        NoiseModel::Unit,
    )
    .unwrap();
    #[cfg(feature = "faer")]
    let _ = openmvg_ba::kernel::multi_view::sparse::refine_ba_multi_view_sparse(
        &mut f32_retained_poses,
        &mut f32_retained_points,
        MultiViewMeasurements::FixedPerspective {
            observations: &multi_observations,
            point_offsets: &multi_offsets,
            cameras: &multi_cameras,
        },
        ScaleGauge::FixedBaseline { camera: 1 },
        &mut f32_retained_workspace,
        Options::l2(2),
        NoiseModel::Unit,
    )
    .unwrap();
    #[cfg(feature = "faer")]
    let _ = openmvg_ba::kernel::multi_view::sparse::refine_ba_multi_view_sparse(
        &mut recomputed_schur_poses,
        &mut recomputed_schur_points,
        MultiViewMeasurements::FixedPerspective {
            observations: &multi_observations,
            point_offsets: &multi_offsets,
            cameras: &multi_cameras,
        },
        ScaleGauge::FixedBaseline { camera: 1 },
        &mut recomputed_schur_workspace,
        Options::l2(2),
        NoiseModel::Unit,
    )
    .unwrap();
    #[cfg(all(feature = "faer", feature = "parallel"))]
    let _ = openmvg_ba::kernel::multi_view::sparse::refine_ba_multi_view_sparse(
        &mut parallel_recomputed_poses,
        &mut parallel_recomputed_points,
        MultiViewMeasurements::FixedPerspective {
            observations: &multi_observations,
            point_offsets: &multi_offsets,
            cameras: &multi_cameras,
        },
        ScaleGauge::FixedBaseline { camera: 1 },
        &mut parallel_recomputed_workspace,
        Options::l2(2),
        NoiseModel::Unit,
    )
    .unwrap();
    #[cfg(feature = "faer")]
    let _ = refine_ba_multi_view_self_calibrating_grouped_sparse_with_factors(
        &mut sparse_self_poses,
        &mut sparse_self_points,
        &mut [],
        &mut sparse_self_cameras,
        &[0, 1, 2],
        SelfCalibratingMeasurements::new(&self_observations, &multi_offsets),
        ScaleGauge::FixedBaseline { camera: 1 },
        FixedVariableBlocks::NONE,
        BundleAdjustmentPriors::NONE,
        &mut sparse_self_workspace,
        Options::l2(2),
        NoiseModel::Unit,
    )
    .unwrap();
    #[cfg(all(feature = "faer", feature = "parallel"))]
    let _ = refine_ba_multi_view_self_calibrating_grouped_sparse_with_factors(
        &mut parallel_direct_self_poses,
        &mut parallel_direct_self_points,
        &mut [],
        &mut parallel_direct_self_cameras,
        &[0, 1, 2],
        SelfCalibratingMeasurements::new(&self_observations, &multi_offsets),
        ScaleGauge::FixedBaseline { camera: 1 },
        FixedVariableBlocks::NONE,
        BundleAdjustmentPriors::NONE,
        &mut parallel_direct_self_workspace,
        Options::l2(2),
        NoiseModel::Unit,
    )
    .unwrap();
    #[cfg(feature = "faer")]
    let _ = refine_ba_multi_view_self_calibrating_grouped_sparse_with_factors(
        &mut retained_self_poses,
        &mut retained_self_points,
        &mut [],
        &mut retained_self_cameras,
        &[0, 1, 2],
        SelfCalibratingMeasurements::new(&self_observations, &multi_offsets),
        ScaleGauge::FixedBaseline { camera: 1 },
        FixedVariableBlocks::NONE,
        BundleAdjustmentPriors::NONE,
        &mut retained_self_workspace,
        Options::l2(2),
        NoiseModel::Unit,
    )
    .unwrap();
    #[cfg(feature = "faer")]
    let _ = refine_ba_multi_view_self_calibrating_grouped_sparse_with_factors(
        &mut recomputed_self_poses,
        &mut recomputed_self_points,
        &mut [],
        &mut recomputed_self_cameras,
        &[0, 1, 2],
        SelfCalibratingMeasurements::new(&self_observations, &multi_offsets),
        ScaleGauge::FixedBaseline { camera: 1 },
        FixedVariableBlocks::NONE,
        BundleAdjustmentPriors::NONE,
        &mut recomputed_self_workspace,
        Options::l2(2),
        NoiseModel::Unit,
    )
    .unwrap();
    #[cfg(feature = "faer")]
    {
        let gauge = ScaleGauge::FixedBaseline { camera: 1 };
        for (measurements, workspace) in &mut native_cases {
            let (mut poses, mut points, _) = native_start;
            let _ =
                openmvg_ba::kernel::multi_view::sparse::refine_ba_multi_view_sparse_with_factors(
                    &mut poses,
                    &mut points,
                    &mut [],
                    *measurements,
                    gauge,
                    native_fixed,
                    BundleAdjustmentPriors::NONE,
                    workspace,
                    Options::l2(2),
                    NoiseModel::Unit,
                )
                .unwrap();
        }
        for (workspace, fallback_steps) in
            native_grouped.iter_mut().zip(&mut grouped_fallback_steps)
        {
            let (mut poses, mut points, cameras) = native_start;
            let mut groups = [cameras[0], cameras[2]];
            *fallback_steps = refine_ba_multi_view_self_calibrating_grouped_sparse_with_factors(
                &mut poses,
                &mut points,
                &mut [],
                &mut groups,
                &[0, 0, 1],
                SelfCalibratingMeasurements::new(&self_observations, &multi_offsets),
                gauge,
                native_self_fixed,
                BundleAdjustmentPriors::NONE,
                workspace,
                Options::l2(2),
                NoiseModel::Unit,
            )
            .unwrap()
            .direct_fallback_steps;
        }
        for workspace in rig_workspaces.iter_mut().chain([&mut rig_deactivating]) {
            let (mut poses, mut points, mut sensors) = (multi_poses, multi_points, rig_start);
            let report =
                openmvg_ba::kernel::multi_view::sparse::refine_ba_multi_view_sparse_with_factors(
                    &mut poses,
                    &mut points,
                    &mut sensors,
                    rig_measurements,
                    gauge,
                    FixedVariableBlocks::NONE,
                    BundleAdjustmentPriors::NONE,
                    workspace,
                    Options::l2(2),
                    NoiseModel::Unit,
                )
                .unwrap();
            assert!(report.accepted_step_count > 0);
            assert_ne!(sensors[1].translation, rig_start[1].translation);
        }
        for workspace in &mut rig_self_workspaces {
            let (mut poses, mut points, mut sensors) = (multi_poses, multi_points, rig_start);
            let mut lenses = [RadialCamera::new(505.0, 0.0, 0.0)];
            let report = refine_ba_multi_view_self_calibrating_grouped_sparse_with_factors(
                &mut poses,
                &mut points,
                &mut sensors,
                &mut lenses,
                &[0; 6],
                rig_self_measurements,
                gauge,
                FixedVariableBlocks::NONE,
                BundleAdjustmentPriors::NONE,
                workspace,
                Options::l2(2),
                NoiseModel::Unit,
            )
            .unwrap();
            assert!(report.accepted_step_count > 0);
            assert_ne!(sensors[1].translation, rig_start[1].translation);
        }
        for workspace in &mut mixed_grouped {
            let (mut poses, mut points, cameras) = native_start;
            let mut groups = [cameras[0], cameras[2]];
            let report = refine_ba_multi_view_self_calibrating_grouped_sparse_with_factors(
                &mut poses,
                &mut points,
                &mut [],
                &mut groups,
                &[0, 0, 1],
                mixed_measurements,
                gauge,
                mixed_fixed,
                BundleAdjustmentPriors::NONE,
                workspace,
                Options::l2(2),
                NoiseModel::Unit,
            )
            .unwrap();
            assert!(report.accepted_step_count > 0);
            // Camera 2's rows are pixels of its fixed lens: through the radial value its
            // table entry replaces, they would not fit these bounds.
            assert!(report.initial_rmse < 10.0);
            assert!(report.final_rmse < 1.0);
            assert_eq!(
                groups[1], cameras[2],
                "a fixed camera's group keeps its value"
            );
        }
    }

    assert_eq!(ALLOCATIONS.load(Ordering::SeqCst), 0);
    #[cfg(feature = "faer")]
    assert!(grouped_fallback_steps[4] > 0);
}
