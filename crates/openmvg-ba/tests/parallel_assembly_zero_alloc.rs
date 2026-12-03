// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

#![cfg(all(feature = "faer", feature = "parallel"))]

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use openmvg_ba::kernel::multi_view::sparse::{
    IterativeSchurOptions, RetainedSchurMatvec, SparseTopology,
};
use openmvg_ba::kernel::{
    RelativePose, multi_view::MultiViewMeasurements, multi_view::PixelObservation,
    multi_view::ScaleGauge, multi_view::sparse::SparseBundleAdjustmentReport,
    multi_view::sparse::SparseCameraRankAssessment, multi_view::sparse::SparseWorkspace,
    multi_view::sparse::SparseWorkspaceOptions, multi_view::sparse::refine_ba_multi_view_sparse,
};
use openmvg_ba::numerics::refine::{NoiseModel, Options};
use openmvg_core::camera::{Camera, PinholeCamera};

struct CountingAllocator;

static COUNTING: AtomicBool = AtomicBool::new(false);
static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if COUNTING.load(Ordering::Relaxed) {
            ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        unsafe { System.dealloc(pointer, layout) }
    }

    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        if COUNTING.load(Ordering::Relaxed) {
            ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.realloc(pointer, layout, size) }
    }
}

#[global_allocator]
static GLOBAL_ALLOCATOR: CountingAllocator = CountingAllocator;

const IDENTITY: [[f64; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
const GAUGE: ScaleGauge = ScaleGauge::FixedBaseline { camera: 1 };

fn transform(pose: &RelativePose, point: &[f64; 3]) -> [f64; 3] {
    std::array::from_fn(|row| {
        (0..3)
            .map(|column| pose.rotation[row][column] * point[column])
            .sum::<f64>()
            + pose.translation[row]
    })
}

/// Exact observations of every point by every camera, with point offsets.
fn observe(
    camera: &PinholeCamera,
    poses: &[RelativePose],
    points: &[[f64; 3]],
) -> (Vec<PixelObservation>, Vec<usize>) {
    let mut observations = Vec::with_capacity(points.len() * poses.len());
    let mut point_offsets = Vec::with_capacity(points.len() + 1);
    point_offsets.push(0);
    for point in points {
        for (camera_index, pose) in poses.iter().enumerate() {
            let value = transform(pose, point);
            observations.push(PixelObservation::new(
                camera_index,
                [
                    camera.focal_x() * value[0] / value[2] + camera.principal_x(),
                    camera.focal_y() * value[1] / value[2] + camera.principal_y(),
                ],
            ));
        }
        point_offsets.push(observations.len());
    }
    (observations, point_offsets)
}

/// Cameras on a ring, each `phase_step` radians and `height_step` higher than the last, that all
/// see a grid of `point_count` points; the initial poses are shifted by `pose_shift` and the
/// initial points by a few millimeters off the truth.
struct RingScene {
    cameras: Vec<Camera>,
    observations: Vec<PixelObservation>,
    point_offsets: Vec<usize>,
    initial_poses: Vec<RelativePose>,
    initial_points: Vec<[f64; 3]>,
}

impl RingScene {
    fn new(
        camera_count: usize,
        phase_step: f64,
        height_step: f64,
        point_count: usize,
        pose_shift: f64,
    ) -> Self {
        let truth_poses: Vec<_> = (0..camera_count)
            .map(|camera| {
                let phase = phase_step * camera as f64;
                let translation = if camera == 0 {
                    [0.0; 3]
                } else {
                    [
                        0.6 * phase.cos(),
                        0.6 * phase.sin(),
                        height_step * camera as f64,
                    ]
                };
                RelativePose::new(IDENTITY, translation)
            })
            .collect();
        let camera = PinholeCamera::try_new(700.0, 690.0, 320.0, 240.0).unwrap();
        let truth_points: Vec<_> = (0..point_count)
            .map(|index| {
                [
                    -1.0 + 0.28 * (index % 8) as f64,
                    -0.75 + 0.3 * (index / 8) as f64,
                    4.0 + 0.15 * (index % 5) as f64,
                ]
            })
            .collect();
        let (observations, point_offsets) = observe(&camera, &truth_poses, &truth_points);
        let initial_poses = truth_poses
            .iter()
            .enumerate()
            .map(|(camera, pose)| {
                let mut pose = *pose;
                if camera > 0 {
                    pose.translation[camera % 3] += pose_shift;
                }
                pose
            })
            .collect();
        let initial_points = truth_points
            .iter()
            .enumerate()
            .map(|(index, point)| {
                let offset = 0.004 * (index % 7) as f64;
                [point[0] + offset, point[1] - offset, point[2] + 0.012]
            })
            .collect();
        Self {
            cameras: vec![Camera::Pinhole(camera); camera_count],
            observations,
            point_offsets,
            initial_poses,
            initial_points,
        }
    }

    fn measurements(&self) -> MultiViewMeasurements<'_> {
        MultiViewMeasurements::FixedPerspective {
            observations: &self.observations,
            point_offsets: &self.point_offsets,
            cameras: &self.cameras,
        }
    }
}

/// The bits of every refined pose and point.
fn solution_bits(poses: &[RelativePose], points: &[[f64; 3]]) -> Vec<u64> {
    poses
        .iter()
        .flat_map(|pose| pose.rotation.iter().flatten().chain(&pose.translation))
        .chain(points.iter().flatten())
        .map(|value| value.to_bits())
        .collect()
}

/// Refine once to reserve lazy storage, then refine again from the same start
/// while counting every allocation. Both run on the workspace's pool, so its
/// parallel phases queue no jobs. Returns the counted solve's results.
fn warm_solve(
    initial_poses: &[RelativePose],
    initial_points: &[[f64; 3]],
    measurements: MultiViewMeasurements<'_>,
    workspace: &mut SparseWorkspace,
) -> (
    SparseBundleAdjustmentReport,
    Vec<RelativePose>,
    Vec<[f64; 3]>,
    usize,
) {
    let mut poses = initial_poses.to_vec();
    let mut points = initial_points.to_vec();
    let mut refine = |poses: &mut [RelativePose], points: &mut [[f64; 3]]| {
        refine_ba_multi_view_sparse(
            poses,
            points,
            measurements,
            GAUGE,
            workspace,
            Options::l2(8),
            NoiseModel::Unit,
        )
    };
    let warmup = refine(&mut poses, &mut points).unwrap();
    assert!(warmup.final_cost.is_finite());

    poses.copy_from_slice(initial_poses);
    points.copy_from_slice(initial_points);
    ALLOCATIONS.store(0, Ordering::SeqCst);
    COUNTING.store(true, Ordering::SeqCst);
    let report = refine(&mut poses, &mut points);
    COUNTING.store(false, Ordering::SeqCst);
    let allocations = ALLOCATIONS.load(Ordering::SeqCst);
    (report.unwrap(), poses, points, allocations)
}

/// A direct solve on a pooled workspace certifies the rank of a reduced camera system of more
/// than 128 coordinates: the warm solve still allocates nothing, and every pool size returns the
/// same bits and diagnostics.
fn pooled_rank_certificate_is_allocation_free_and_pool_invariant() {
    const CAMERAS: usize = 32;
    let scene = RingScene::new(CAMERAS, 0.4, 0.01, 48, 0.03);
    let measurements = scene.measurements();
    let solve = |threads| {
        let mut workspace = SparseWorkspace::try_new(
            SparseTopology::calibrated(CAMERAS, measurements, GAUGE),
            SparseWorkspaceOptions::direct_parallel(threads),
        )
        .unwrap();
        let (report, poses, points, allocations) = warm_solve(
            &scene.initial_poses,
            &scene.initial_points,
            measurements,
            &mut workspace,
        );
        assert_eq!(allocations, 0);
        (report, solution_bits(&poses, &points))
    };

    let (one, one_bits) = solve(1);
    assert!(one.diagnostics.pose_dimension > 128);
    assert_eq!(
        one.diagnostics.pose_rank,
        SparseCameraRankAssessment::FullRank
    );
    let (three, three_bits) = solve(3);
    assert_eq!(three.diagnostics, one.diagnostics);
    assert_eq!(three.final_cost.to_bits(), one.final_cost.to_bits());
    assert_eq!(three_bits, one_bits);
}

/// Ninety cameras that all see every point give a dense reduced camera system of 533 rows, which
/// is factored as five tile rows on the workspace's pool. However wide the pool the solve is called
/// from, its warm solve allocates nothing, even though a worker may multiply tiles for the first
/// time only then, and every pool returns the same bits.
fn wide_pool_tiled_factorization_is_allocation_free_and_pool_invariant() {
    const CAMERAS: usize = 90;
    let scene = RingScene::new(CAMERAS, 0.07, 0.004, 40, 0.02);
    let measurements = scene.measurements();
    let solve = |threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let mut workspace = SparseWorkspace::try_new(
                    SparseTopology::calibrated(CAMERAS, measurements, GAUGE),
                    SparseWorkspaceOptions::direct_parallel(4),
                )
                .unwrap();
                let (report, poses, points, allocations) = warm_solve(
                    &scene.initial_poses,
                    &scene.initial_points,
                    measurements,
                    &mut workspace,
                );
                assert_eq!(allocations, 0, "{threads} threads");
                (report, solution_bits(&poses, &points))
            })
    };

    let (one, one_bits) = solve(1);
    assert!(one.diagnostics.pose_dimension >= 512);
    for threads in [8, 16, 32] {
        let (wide, wide_bits) = solve(threads);
        assert_eq!(wide.diagnostics, one.diagnostics);
        assert_eq!(wide.final_cost.to_bits(), one.final_cost.to_bits());
        assert_eq!(wide_bits, one_bits, "{threads} threads");
    }
}

/// Thirty-two cameras split the iterative solve's product and its block-Jacobi step into block
/// ranges joined on the operator's pool. The warm solve still allocates nothing, and every pool
/// width returns the same bits.
fn split_iterative_solve_is_allocation_free_and_pool_invariant() {
    const CAMERAS: usize = 32;
    let scene = RingScene::new(CAMERAS, 0.4, 0.01, 48, 0.03);
    let measurements = scene.measurements();
    let solve = |threads| {
        let mut workspace = SparseWorkspace::try_new(
            SparseTopology::calibrated(CAMERAS, measurements, GAUGE),
            SparseWorkspaceOptions::iterative_schur(
                IterativeSchurOptions::new()
                    .with_matvec(RetainedSchurMatvec::PointMajorParallel { threads }),
            ),
        )
        .unwrap();
        let (report, poses, points, allocations) = warm_solve(
            &scene.initial_poses,
            &scene.initial_points,
            measurements,
            &mut workspace,
        );
        assert_eq!(allocations, 0, "{threads} threads");
        (report, solution_bits(&poses, &points))
    };

    let (one, one_bits) = solve(1);
    assert!(one.final_cost.is_finite());
    for threads in [2, 4] {
        let (wide, wide_bits) = solve(threads);
        assert_eq!(wide.diagnostics, one.diagnostics);
        assert_eq!(wide.final_cost.to_bits(), one.final_cost.to_bits());
        assert_eq!(wide_bits, one_bits, "{threads} threads");
    }
}

fn main() {
    pooled_rank_certificate_is_allocation_free_and_pool_invariant();
    wide_pool_tiled_factorization_is_allocation_free_and_pool_invariant();
    split_iterative_solve_is_allocation_free_and_pool_invariant();
}
