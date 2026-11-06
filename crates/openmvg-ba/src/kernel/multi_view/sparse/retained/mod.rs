// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Retained Schur camera solve by preconditioned conjugate gradients (PCG).
//!
//! The reduced camera system `S = U − W V̂⁻¹ Wᵀ`, with `V̂` the damped point blocks, is never
//! formed. The workspace retains `U` as one block per camera pose, then one per intrinsic
//! group, with the pose-to-intrinsic edges between them.
//! Each product `S x` adds the point coupling `W V̂⁻¹ Wᵀ x` point by point, from cross rows cached
//! at assembly or recomputed at the linearization state ([`RetainedSchurMatvec`] picks the
//! operator). The parallel operators split the points into shards that the topology alone
//! defines and merge them in shard order, so the bits do not depend on the pool width.
//!
//! PCG is preconditioned with block Jacobi on the diagonal blocks of `S`; calibrated solves add a
//! coarse correction on the seven similarity motions (see `preconditioner`). Calibrated solves
//! stop on the preconditioned residual and self-calibrating ones on a depth-weighted Euclidean
//! residual (see `super::pcg`). The step is rejected when a block fails to factor, or when the
//! recomputed relative residual is non-finite or above the tolerance.

mod block;
mod common;
mod matvec;
mod operator;
mod parallel;
mod plan;
mod point_major;
mod preconditioner;
mod recomputed;
mod runs;

pub(super) use block::{PackedCameraBlockFactor, PackedSymmetricCameraBlock, PoseIntrinsicEdge};
pub(super) use common::{RejectedSchurSolve, SchurAttempt, SchurSolve};
#[cfg(all(test, feature = "parallel"))]
use parallel::AUTO_MAXIMUM_PARALLEL_AUXILIARY_BYTES;
#[cfg(feature = "parallel")]
pub(super) use parallel::try_build_retained_schur_pool;
#[cfg(all(test, feature = "parallel"))]
use parallel::{AUTO_MAXIMUM_THREADS, auto_available_threads};
pub(super) use parallel::{
    auto_parallel_threads, balanced_contiguous_ranges, deterministic_point_major_shards,
};
pub(super) use plan::RetainedMatvecPlan;
pub(super) use runs::{BlockRun, BlockRuns, GroupRuns};

use common::{dot, dot3};
use matvec::SchurMatvecWorkspace;
use operator::{
    BlockFactor, ReducedBlocks, accumulate_diagonal_coupling_range, blocks_are_finite, rejected,
};
use point_major::{ShardRows, shard_bytes};
use preconditioner::{BlockJacobi, CameraPreconditioner, SimilarityCoarse};

use crate::kernel::RelativePose;
use crate::kernel::multi_view::CameraPoseVariables;
use crate::kernel::point_block::PackedPointBlock;
use crate::numerics::refine::{Loss, NoiseModel};

use super::super::model::ObservationModel;
use super::super::schur::{self, HessianAccumulator, PointCrossCacheMut};
#[cfg(test)]
use super::api::IterativeSchurOptions;
use super::api::{RetainedSchurMatvec, SparseBundleAdjustmentError, SparseCameraSolver};
#[cfg(feature = "parallel")]
use super::candidate::{
    CandidateExecutor, CandidateInputs, PointMetrics, RecomputedSteps, evaluate_point,
};
use super::direct::add_sparse_symmetric;
#[cfg(feature = "parallel")]
use super::direct_assembly::DirectSchurAssemblyWorkspace;
use super::workspace::{PointCrossCache, SparseWorkspaceCore};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

/// The largest block: a full pose; an intrinsic group has at most 3 coordinates.
const POSE_BLOCK_DIMENSION: usize = 6;
const PACKED_BLOCK_STORAGE: usize = POSE_BLOCK_DIMENSION * (POSE_BLOCK_DIMENSION + 1) / 2;

type PackedBlock = PackedSymmetricCameraBlock<POSE_BLOCK_DIMENSION, PACKED_BLOCK_STORAGE>;

/// The linearized state an operator recomputes its cross rows at; cached operators read only
/// the model.
#[derive(Clone, Copy)]
pub(super) struct RecomputedSchurContext<'a> {
    pub model: ObservationModel<'a>,
    pub poses: &'a [RelativePose],
    pub points: &'a [[f64; 3]],
    pub gauge: schur::GaugeState,
    pub loss: Loss,
    pub noise: NoiseModel<'a>,
    /// Points whose observations have left the objective during the solve; empty for none.
    pub inactive_points: &'a [bool],
}

/// Cached cross rows, stored in `f64` or `f32`.
pub(super) trait PointCrossStorage: Sync {
    type Rows<'a>: PointCrossRows
    where
        Self: 'a;

    fn rows(&self, range: std::ops::Range<usize>) -> Self::Rows<'_>;
}

/// A range of cached cross rows, each read as `f64`.
pub(super) trait PointCrossRows: Copy + Send + Sync {
    fn row(self, index: usize) -> [f64; 3];
    fn len(self) -> usize;
}

impl PointCrossStorage for [[f64; 3]] {
    type Rows<'a> = &'a [[f64; 3]];

    #[inline(always)]
    fn rows(&self, range: std::ops::Range<usize>) -> Self::Rows<'_> {
        &self[range]
    }
}

impl PointCrossRows for &[[f64; 3]] {
    #[inline(always)]
    fn row(self, index: usize) -> [f64; 3] {
        self[index]
    }

    #[inline(always)]
    fn len(self) -> usize {
        self.len()
    }
}

impl PointCrossStorage for [[f32; 3]] {
    type Rows<'a> = &'a [[f32; 3]];

    #[inline(always)]
    fn rows(&self, range: std::ops::Range<usize>) -> Self::Rows<'_> {
        &self[range]
    }
}

impl PointCrossRows for &[[f32; 3]] {
    #[inline(always)]
    fn row(self, index: usize) -> [f64; 3] {
        self[index].map(f64::from)
    }

    #[inline(always)]
    fn len(self) -> usize {
        self.len()
    }
}

fn pcg_iteration_limit(camera_dimension: usize, configured_maximum: usize) -> usize {
    configured_maximum.min(camera_dimension)
}

/// Bytes of a calibrated retained workspace that Auto estimates. Its shard term is a formula of
/// its own, separate from [`estimated_self_calibrating_retained_bytes`]. Cached rows on a pool
/// add `materializer_bytes` at the shard count: their column-owned materializer, which the exact
/// steps and the exact final system build.
pub(super) fn estimated_calibrated_retained_bytes(
    camera_count: usize,
    point_count: usize,
    dimension: usize,
    observation_count: usize,
    point_cache_bytes: usize,
    recomputed: bool,
    materializer_bytes: impl Fn(usize) -> usize,
) -> usize {
    let base = camera_count
        .saturating_mul(2 * std::mem::size_of::<PackedBlock>() + std::mem::size_of::<BlockFactor>())
        .saturating_add(point_count.saturating_mul(std::mem::size_of::<PackedPointBlock>()))
        .saturating_add(dimension.saturating_mul(6 * std::mem::size_of::<f64>()))
        .saturating_add(SimilarityCoarse::bytes(dimension))
        .saturating_add(point_cache_bytes);
    let worker_bytes = shard_bytes(camera_count, 0, dimension);
    let parallel_threads = auto_parallel_threads(observation_count, worker_bytes);
    let parallel_shards = parallel_threads
        .and_then(|_| deterministic_point_major_shards(observation_count, worker_bytes));
    let parallel = parallel_shards.map_or(0, |shards| {
        shards
            .saturating_mul(
                worker_bytes.saturating_add(dimension.saturating_mul(std::mem::size_of::<f64>())),
            )
            .saturating_add((shards + 1) * std::mem::size_of::<usize>())
    });
    if recomputed && parallel_threads.is_none() {
        base.saturating_add(dimension.saturating_mul(
            3 * std::mem::size_of::<f64>()
                + std::mem::size_of::<usize>()
                + std::mem::size_of::<bool>(),
        ))
    } else {
        // Recomputed rows materialize serially, with no materializer.
        let materializer = if recomputed {
            0
        } else {
            parallel_shards.map_or(0, materializer_bytes)
        };
        base.saturating_add(parallel).saturating_add(materializer)
    }
}

/// Return the recomputed operator Auto selects: parallel when the topology admits shards.
pub(super) fn automatic_recomputed_matvec(
    camera_count: usize,
    dimension: usize,
    observation_count: usize,
) -> RetainedSchurMatvec {
    let worker_bytes = shard_bytes(camera_count, 0, dimension);
    auto_parallel_threads(observation_count, worker_bytes)
        .map_or(RetainedSchurMatvec::Recomputed, |threads| {
            RetainedSchurMatvec::RecomputedParallel { threads }
        })
}

/// Estimate the bytes of a self-calibrating retained workspace for Auto, with
/// `materializer_bytes` at the shard count of a pool, as for
/// [`estimated_calibrated_retained_bytes`].
#[allow(clippy::too_many_arguments)]
pub(super) fn estimated_self_calibrating_retained_bytes(
    block_count: usize,
    active_edge_count: usize,
    point_count: usize,
    point_parameter_count: usize,
    dimension: usize,
    observation_count: usize,
    point_cache_bytes: usize,
    materializer_bytes: impl Fn(usize) -> usize,
) -> usize {
    let base = block_count
        .saturating_mul(2 * std::mem::size_of::<PackedBlock>() + std::mem::size_of::<BlockFactor>())
        .saturating_add(active_edge_count.saturating_mul(std::mem::size_of::<PoseIntrinsicEdge>()))
        .saturating_add(block_count.saturating_mul(3 * std::mem::size_of::<usize>()))
        .saturating_add(point_count.saturating_mul(std::mem::size_of::<PackedPointBlock>()))
        .saturating_add(point_parameter_count.saturating_mul(std::mem::size_of::<u32>()))
        .saturating_add(
            dimension.saturating_mul(5 * std::mem::size_of::<f64>() + std::mem::size_of::<usize>()),
        )
        .saturating_add(point_cache_bytes);
    base.saturating_add(auto_point_major_bytes(
        block_count,
        active_edge_count,
        point_count,
        dimension,
        observation_count,
        materializer_bytes,
    ))
}

/// Estimate the bytes of the point-major operator Auto selects for self-calibration: one partial
/// product and one linearization scratch per shard, the candidate metrics its pool sums in point
/// order, and `materializer_bytes` at the shard count; 0 when Auto keeps the fused operator.
fn auto_point_major_bytes(
    block_count: usize,
    active_edge_count: usize,
    point_count: usize,
    dimension: usize,
    observation_count: usize,
    materializer_bytes: impl Fn(usize) -> usize,
) -> usize {
    let worker_bytes = dimension.saturating_mul(std::mem::size_of::<f64>());
    auto_parallel_threads(observation_count, worker_bytes)
        .and_then(|_| deterministic_point_major_shards(observation_count, worker_bytes))
        .map_or(0, |shards| {
            let matvec = shards
                .saturating_mul(worker_bytes)
                .saturating_add((shards + 1) * std::mem::size_of::<usize>());
            let linearization_worker_bytes = block_count
                .saturating_mul(std::mem::size_of::<PackedBlock>())
                .saturating_add(
                    active_edge_count.saturating_mul(std::mem::size_of::<PoseIntrinsicEdge>()),
                )
                .saturating_add(dimension.saturating_mul(
                    6 * std::mem::size_of::<f64>()
                        + std::mem::size_of::<usize>()
                        + std::mem::size_of::<bool>(),
                ));
            let linearization =
                deterministic_point_major_shards(observation_count, linearization_worker_bytes)
                    .map_or(0, |linearization_shards| {
                        shards
                            .min(linearization_shards)
                            .saturating_mul(linearization_worker_bytes)
                            .saturating_add(
                                (linearization_shards + 1)
                                    .saturating_mul(std::mem::size_of::<usize>()),
                            )
                    });
            let candidate_point_metrics =
                point_count.saturating_mul(std::mem::size_of::<super::candidate::PointMetrics>());
            matvec
                .saturating_add(linearization)
                .saturating_add(candidate_point_metrics)
                .saturating_add(materializer_bytes(shards))
        })
}

/// The retained blocks and edges as a Hessian accumulator: a value inside a block adds to it,
/// one between a pose and an intrinsic group it is seen through to their edge, and any other
/// coupling marks the assembly invalid, since the retained system cannot hold it.
pub(super) struct RetainedHessian<'a> {
    blocks: &'a mut [PackedBlock],
    edges: &'a mut [PoseIntrinsicEdge],
    pose_edges: &'a [usize],
    parameter_blocks: &'a [usize],
    block_offsets: &'a [usize],
    camera_count: usize,
    valid: bool,
}

/// The edge of `edges` between pose block `pose_block` and intrinsic block `intrinsic_block`, if
/// any, with `pose_edges` where each pose block's edges start.
#[inline]
fn pose_intrinsic_edge<'e>(
    edges: &'e mut [PoseIntrinsicEdge],
    pose_edges: &[usize],
    pose_block: usize,
    intrinsic_block: usize,
) -> Option<&'e mut PoseIntrinsicEdge> {
    let start = *pose_edges.get(pose_block)?;
    let end = pose_edges
        .get(pose_block + 1)
        .copied()
        .unwrap_or(edges.len());
    edges
        .get_mut(start..end)?
        .iter_mut()
        .find(|edge| edge.intrinsic_block == intrinsic_block)
}

impl HessianAccumulator for RetainedHessian<'_> {
    fn clear(&mut self) {
        for block in &mut *self.blocks {
            block.values.fill(0.0);
        }
        for edge in &mut *self.edges {
            edge.values.fill(0.0);
        }
        self.valid = true;
    }

    #[inline]
    fn add_symmetric(&mut self, row: usize, column: usize, value: f64) {
        let Some((&row_block, &column_block)) = self
            .parameter_blocks
            .get(row)
            .zip(self.parameter_blocks.get(column))
        else {
            self.valid = false;
            return;
        };
        if row_block == column_block {
            let offset = self.block_offsets[row_block];
            self.blocks[row_block].add(row - offset, column - offset, value);
            return;
        }

        let (pose_block, pose_parameter, intrinsic_block, intrinsic_parameter) =
            if row_block < self.camera_count && column_block >= self.camera_count {
                (row_block, row, column_block, column)
            } else if column_block < self.camera_count && row_block >= self.camera_count {
                (column_block, column, row_block, row)
            } else {
                self.valid = false;
                return;
            };
        let Some(edge) =
            pose_intrinsic_edge(self.edges, self.pose_edges, pose_block, intrinsic_block)
        else {
            self.valid = false;
            return;
        };
        edge.add(
            pose_parameter - self.block_offsets[pose_block],
            intrinsic_parameter - self.block_offsets[intrinsic_block],
            value,
        );
    }

    #[inline]
    fn add_gram(
        &mut self,
        rows: &[usize],
        columns: &[usize],
        lower: bool,
        left: [&[f64]; 2],
        right: [&[f64]; 2],
    ) {
        // Runs are consecutive, so their end points decide the owning block.
        let owner = |parameters: &[usize]| {
            let first = *parameters.first()?;
            let block = *self.parameter_blocks.get(first)?;
            (*self.parameter_blocks.get(*parameters.last()?)? == block)
                .then(|| (block, first - self.block_offsets[block]))
        };
        // A lower run is also its own column run.
        let row_run = owner(rows);
        let column_run = if lower { row_run } else { owner(columns) };
        let (Some((row_block, row_local)), Some((column_block, column_local))) =
            (row_run, column_run)
        else {
            return schur::add_gram_scalar(self, rows, columns, lower, left, right);
        };
        if row_block == column_block {
            self.blocks[row_block].add_gram(row_local, column_local, lower, left, right);
            return;
        }

        let pose_rows = row_block < self.camera_count && column_block >= self.camera_count;
        let (pose_block, intrinsic_block) = if pose_rows {
            (row_block, column_block)
        } else if column_block < self.camera_count && row_block >= self.camera_count {
            (column_block, row_block)
        } else {
            self.valid = false;
            return;
        };
        let Some(edge) =
            pose_intrinsic_edge(self.edges, self.pose_edges, pose_block, intrinsic_block)
        else {
            self.valid = false;
            return;
        };
        if pose_rows {
            edge.add_gram(row_local, column_local, left, right);
        } else {
            edge.add_gram(column_local, row_local, right, left);
        }
    }

    fn is_finite(&self) -> bool {
        self.valid
            && blocks_are_finite(self.blocks)
            && self
                .edges
                .iter()
                .all(|edge| edge.values.iter().all(|value| value.is_finite()))
    }
}

/// The retained Schur operator of one workspace and its PCG solve.
///
/// The reduced system is never formed; see the module docs for the operator and the
/// preconditioner.
pub(super) struct RetainedSchurWorkspace {
    /// One block per camera pose, then one per intrinsic group.
    blocks: Vec<PackedBlock>,
    preconditioner: CameraPreconditioner,
    /// The pose-to-intrinsic coupling of every camera with every group it is seen through,
    /// ordered by camera, where both have free coordinates; none for calibrated cameras.
    edges: Vec<PoseIntrinsicEdge>,
    /// Where each camera's edges start in `edges`, which they fill to the next camera's start;
    /// empty for calibrated cameras.
    pose_edges: Vec<usize>,
    point_hessians: Vec<PackedPointBlock>,
    /// The block of every reduced coordinate.
    parameter_blocks: Vec<usize>,
    block_offsets: Vec<usize>,
    block_dimensions: Vec<usize>,
    camera_count: usize,
    solution: Vec<f64>,
    residual: Vec<f64>,
    preconditioned: Vec<f64>,
    direction: Vec<f64>,
    product: Vec<f64>,
    matvec_policy: RetainedSchurMatvec,
    matvec: SchurMatvecWorkspace,
    #[cfg(feature = "parallel")]
    fallback_materializer: Option<Box<DirectSchurAssemblyWorkspace>>,
    /// Make the next materializer build fail, as an allocation failure would.
    #[cfg(all(test, feature = "parallel"))]
    pub(super) fail_next_materializer_for_test: bool,
    maximum_iterations: usize,
    relative_tolerance_bits: u64,
    /// The residual measure PCG stops on: preconditioned for calibrated cameras, Euclidean with
    /// intrinsic groups.
    pcg_stop: super::pcg::PcgStop,
}

impl RetainedSchurWorkspace {
    /// The retained operator of the pose blocks in `camera_offsets` and `camera_dimensions`
    /// and the intrinsic-group blocks in `intrinsic_offsets` and `intrinsic_dimensions`, of a
    /// `self_calibrating` topology whose free cameras couple with the free groups of
    /// `pose_group_edges`, ascending `(camera, group)` pairs, for `point_count` points and
    /// `observation_count` observations; parallel operators balance their shards on
    /// `point_work`, the prefix-summed work of each point.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_new(
        camera_offsets: &[usize],
        camera_dimensions: &[usize],
        intrinsic_offsets: &[usize],
        intrinsic_dimensions: &[usize],
        self_calibrating: bool,
        pose_group_edges: &[(usize, usize)],
        point_count: usize,
        observation_count: usize,
        point_work: &[usize],
        matvec_policy: RetainedSchurMatvec,
        maximum_iterations: usize,
        relative_tolerance: f64,
    ) -> Result<Self, SparseBundleAdjustmentError> {
        let camera_count = camera_offsets.len();
        let block_offsets = [camera_offsets, intrinsic_offsets].concat();
        let block_dimensions = [camera_dimensions, intrinsic_dimensions].concat();
        let dimension = block_offsets
            .iter()
            .zip(&block_dimensions)
            .map(|(&offset, &dimension)| offset + dimension)
            .max()
            .unwrap_or(0);
        let mut parameter_blocks = vec![0; dimension];
        for (block, (&offset, &block_dimension)) in
            block_offsets.iter().zip(&block_dimensions).enumerate()
        {
            parameter_blocks[offset..offset + block_dimension].fill(block);
        }
        let mut edges = Vec::new();
        let mut pose_edges = Vec::new();
        if self_calibrating {
            // One start per camera: the edges are ordered by camera.
            for &(camera, group) in pose_group_edges {
                edges.push(PoseIntrinsicEdge::new(camera, camera_count + group));
            }
            pose_edges = vec![0; camera_count];
            let mut next = 0;
            for (camera, start) in pose_edges.iter_mut().enumerate() {
                *start = next;
                while pose_group_edges
                    .get(next)
                    .is_some_and(|&(edge_camera, _)| edge_camera == camera)
                {
                    next += 1;
                }
            }
        }
        let matvec = SchurMatvecWorkspace::try_new(
            matvec_policy,
            observation_count,
            block_offsets.len(),
            &edges,
            dimension,
            point_work,
        )?;
        Ok(Self {
            blocks: vec![PackedBlock::default(); block_offsets.len()],
            preconditioner: {
                let smoother = BlockJacobi::new(block_offsets.len());
                // Calibrated solves stop on the block-Jacobi norm, which the coarse correction
                // leaves unchanged; self-calibrating ones keep block Jacobi alone.
                if !self_calibrating {
                    CameraPreconditioner::TwoLevel {
                        smoother,
                        coarse: Box::new(SimilarityCoarse::new(dimension)),
                    }
                } else {
                    CameraPreconditioner::BlockJacobi(smoother)
                }
            },
            edges,
            pose_edges,
            point_hessians: vec![PackedPointBlock::default(); point_count],
            parameter_blocks,
            block_offsets,
            block_dimensions,
            camera_count,
            solution: vec![0.0; dimension],
            residual: vec![0.0; dimension],
            preconditioned: vec![0.0; dimension],
            direction: vec![0.0; dimension],
            product: vec![0.0; dimension],
            matvec_policy,
            matvec,
            #[cfg(feature = "parallel")]
            fallback_materializer: None,
            #[cfg(all(test, feature = "parallel"))]
            fail_next_materializer_for_test: false,
            maximum_iterations,
            relative_tolerance_bits: relative_tolerance.to_bits(),
            pcg_stop: if !self_calibrating {
                super::pcg::PcgStop::PreconditionedResidual
            } else {
                super::pcg::PcgStop::EuclideanResidual
            },
        })
    }

    pub(super) const fn camera_solver(&self) -> SparseCameraSolver {
        SparseCameraSolver::IterativeSchur
    }

    /// Return the blocks and edges as a Hessian accumulator, and the point blocks, for a serial
    /// assembly.
    pub(super) fn assembly_buffers(&mut self) -> (RetainedHessian<'_>, &mut [PackedPointBlock]) {
        let Self {
            blocks,
            edges,
            pose_edges,
            point_hessians,
            parameter_blocks,
            block_offsets,
            camera_count,
            ..
        } = self;
        (
            RetainedHessian {
                blocks,
                edges,
                pose_edges,
                parameter_blocks,
                block_offsets,
                camera_count: *camera_count,
                valid: true,
            },
            point_hessians,
        )
    }

    /// Assemble on the operator's shards, merged in shard order; `None` without shards, for the
    /// serial assembly.
    pub(super) fn assemble_on_shards(
        &mut self,
        problem: schur::BaProblemView<'_>,
        policy: schur::LinearizationPolicy<'_>,
        sparse: &mut SparseWorkspaceCore,
    ) -> Option<schur::Assembly> {
        let Self {
            blocks,
            edges,
            pose_edges,
            point_hessians,
            parameter_blocks,
            block_offsets,
            camera_count,
            matvec,
            ..
        } = self;
        let shards = matvec.shards_mut()?;
        let hessian = RetainedHessian {
            blocks,
            edges,
            pose_edges,
            parameter_blocks,
            block_offsets,
            camera_count: *camera_count,
            valid: true,
        };
        Some(shards.assemble(problem, policy, hessian, sparse, point_hessians))
    }

    pub(super) fn retained_bytes(&self) -> usize {
        let bytes = self.blocks.capacity() * std::mem::size_of::<PackedBlock>()
            + self.preconditioner.retained_bytes()
            + self.edges.capacity() * std::mem::size_of::<PoseIntrinsicEdge>()
            + self.pose_edges.capacity() * std::mem::size_of::<usize>()
            + self.point_hessians.capacity() * std::mem::size_of::<PackedPointBlock>()
            + (self.parameter_blocks.capacity()
                + self.block_offsets.capacity()
                + self.block_dimensions.capacity())
                * std::mem::size_of::<usize>()
            + (self.solution.capacity()
                + self.residual.capacity()
                + self.preconditioned.capacity()
                + self.direction.capacity()
                + self.product.capacity())
                * std::mem::size_of::<f64>()
            + self.matvec.retained_bytes();
        #[cfg(feature = "parallel")]
        let bytes = bytes
            + self
                .fallback_materializer
                .as_ref()
                .map_or(0, |materializer| materializer.auxiliary_bytes());
        bytes
    }

    #[cfg(feature = "unstable-internals")]
    pub const fn matvec_policy(&self) -> RetainedSchurMatvec {
        self.matvec_policy
    }

    pub const fn uses_recomputed_cross_rows(&self) -> bool {
        matches!(
            self.matvec_policy,
            RetainedSchurMatvec::Recomputed | RetainedSchurMatvec::RecomputedParallel { .. }
        )
    }

    /// Invert the free point blocks a recomputed operator applies; true for cached rows.
    pub fn prepare_recomputed_point_blocks(&mut self, fixed_points: &[bool]) -> bool {
        if !self.uses_recomputed_cross_rows() {
            return true;
        }
        let invert = |(point, hessian): (usize, &mut PackedPointBlock)| {
            (!fixed_points.is_empty() && fixed_points[point]) || hessian.invert_in_place()
        };
        #[cfg(feature = "parallel")]
        if let Some(shards) = self.matvec.shards() {
            return shards
                .pool
                .install(|| self.point_hessians.par_iter_mut().enumerate().all(invert));
        }
        self.point_hessians.iter_mut().enumerate().all(invert)
    }

    pub const fn parallel_threads(&self) -> Option<usize> {
        self.matvec.parallel_threads()
    }

    /// Return the workers of the column-owned materializer of cached rows on a pool, and the
    /// workers its budget counts: every shard the topology admits, or the explicit worker count
    /// if larger, so the budget is the same at every pool width. `None` for recomputed rows or
    /// without a pool, which materialize serially.
    #[cfg(feature = "parallel")]
    pub(super) fn materializer_threads(&self) -> Option<(usize, usize)> {
        if self.uses_recomputed_cross_rows() {
            return None;
        }
        let shards = self.matvec.shards()?;
        Some((shards.threads, shards.threads.max(shards.logical_shards)))
    }

    /// Build, once, the column-owned executor that materializes a pool's cached rows. It runs on
    /// the operator's pool, so a workspace owns a single pool.
    #[cfg(feature = "parallel")]
    pub(super) fn ensure_fallback_materializer(
        &mut self,
        sparse: &SparseWorkspaceCore,
    ) -> Result<(), SparseBundleAdjustmentError> {
        let Some(threads) = self.parallel_threads() else {
            return Ok(());
        };
        if self.fallback_materializer.is_none() {
            #[cfg(test)]
            if std::mem::take(&mut self.fail_next_materializer_for_test) {
                return Err(SparseBundleAdjustmentError::NumericalWorkspaceAllocation);
            }
            let (reduced_dimension, reduced_value_count) =
                super::workspace::reduced_pattern_size(sparse.cholesky.as_ref());
            let base_block_edges: Vec<_> = self
                .edges
                .iter()
                .map(|edge| (edge.intrinsic_block, edge.pose_block))
                .collect();
            self.fallback_materializer = Some(Box::new(DirectSchurAssemblyWorkspace::try_new(
                threads,
                sparse.signature.point_pose_offsets(),
                &sparse.point_cross_offsets,
                sparse.block_runs(),
                &self.block_dimensions,
                &base_block_edges,
                reduced_dimension,
                reduced_value_count,
                &sparse.scatter,
                self.thread_pool().cloned(),
            )?));
        }
        Ok(())
    }

    /// Assemble the direct system column-owned on the operator's pool, through the materializer
    /// the caller built; `None` without it.
    #[cfg(feature = "parallel")]
    pub(super) fn assemble_direct_parallel(
        &mut self,
        problem: schur::BaProblemView<'_>,
        policy: schur::LinearizationPolicy<'_>,
        sparse: &mut SparseWorkspaceCore,
    ) -> Option<schur::Assembly> {
        let Self {
            point_hessians,
            fallback_materializer,
            ..
        } = self;
        let direct = fallback_materializer.as_deref_mut()?;
        Some(super::assembly::assemble_column_owned(
            problem,
            policy,
            sparse,
            direct,
            point_hessians,
        ))
    }

    #[cfg(feature = "unstable-internals")]
    pub const fn iterative_maximum_iterations(&self) -> usize {
        self.maximum_iterations
    }

    pub const fn iterative_relative_tolerance(&self) -> f64 {
        f64::from_bits(self.relative_tolerance_bits)
    }

    /// Return the worker pool of a parallel operator.
    #[cfg(feature = "parallel")]
    pub(super) fn thread_pool(&self) -> Option<&std::sync::Arc<rayon::ThreadPool>> {
        self.matvec.shards().map(|shards| &shards.pool)
    }

    /// Return where candidate points run: on the point-major operator's pool, on the recomputed
    /// operator's shards with their own point-step scratch, or serially.
    #[cfg(feature = "parallel")]
    pub(super) fn candidate_executor(&mut self) -> CandidateExecutor<'_> {
        if matches!(self.matvec, SchurMatvecWorkspace::RecomputedParallel(_)) {
            return CandidateExecutor::RecomputedShards(self);
        }
        match &self.matvec {
            SchurMatvecWorkspace::PointMajorParallel(shards) => {
                CandidateExecutor::Pool(&shards.pool)
            }
            SchurMatvecWorkspace::Fused
            | SchurMatvecWorkspace::Recomputed(_)
            | SchurMatvecWorkspace::RecomputedParallel(_) => CandidateExecutor::Serial,
        }
    }

    /// Evaluate every candidate point on the recomputed operator's shards; false when a point
    /// fails or the operator has no shards.
    #[cfg(feature = "parallel")]
    pub(super) fn evaluate_recomputed_candidates(
        &mut self,
        inputs: &CandidateInputs<'_>,
        steps: RecomputedSteps<'_>,
        candidate_poses: &[RelativePose],
        candidate_points: &mut [[f64; 3]],
        point_metrics: &mut [PointMetrics],
    ) -> bool {
        let SchurMatvecWorkspace::RecomputedParallel(shards) = &mut self.matvec else {
            return false;
        };
        shards.evaluate_recomputed_candidates(
            inputs,
            steps,
            candidate_poses,
            candidate_points,
            point_metrics,
        )
    }

    /// Solve the system assembled at `context` by PCG, to `relative_tolerance` when it confirms
    /// a convergence candidate or to the configured tolerance.
    ///
    /// A parallel operator runs the whole solve on its pool and splits the block-Jacobi step into
    /// about two block ranges per worker, of at least 16 blocks each.
    pub fn solve(
        &mut self,
        context: RecomputedSchurContext<'_>,
        sparse: &SparseWorkspaceCore,
        relative_tolerance: Option<f64>,
    ) -> SchurAttempt {
        #[cfg(feature = "parallel")]
        if let Some(shards) = self.matvec.shards() {
            let pool = std::sync::Arc::clone(&shards.pool);
            let leaf_blocks = self.blocks.len().div_ceil(2 * shards.threads).max(16);
            return pool
                .install(|| self.solve_in_place(context, sparse, relative_tolerance, leaf_blocks));
        }
        self.solve_in_place(context, sparse, relative_tolerance, usize::MAX)
    }

    /// [`Self::solve`] on the calling thread, the block-Jacobi step in ranges of at most
    /// `leaf_blocks` blocks.
    fn solve_in_place(
        &mut self,
        context: RecomputedSchurContext<'_>,
        sparse: &SparseWorkspaceCore,
        relative_tolerance: Option<f64>,
        leaf_blocks: usize,
    ) -> SchurAttempt {
        let is_confirmation = relative_tolerance.is_some();
        let relative_tolerance =
            relative_tolerance.unwrap_or_else(|| f64::from_bits(self.relative_tolerance_bits));
        if !self.factor_preconditioner(context, sparse) {
            return rejected(0, None);
        }
        // In exact arithmetic CG converges within the system dimension. A confirmation solve may
        // need more iterations after finite-precision loss of conjugacy, up to the configured
        // maximum.
        let maximum_iterations = if is_confirmation {
            self.maximum_iterations
        } else {
            pcg_iteration_limit(self.solution.len(), self.maximum_iterations)
        };
        let Self {
            blocks,
            edges,
            block_offsets,
            block_dimensions,
            preconditioner,
            point_hessians,
            matvec,
            solution,
            residual,
            preconditioned,
            direction,
            product,
            pcg_stop,
            ..
        } = self;
        let blocks = ReducedBlocks {
            blocks,
            edges,
            offsets: block_offsets,
            dimensions: block_dimensions,
        };
        if let CameraPreconditioner::TwoLevel { coarse, .. } = preconditioner {
            coarse.prepare(
                sparse.layout.variable_layout(&sparse.signature),
                context.gauge,
                context.poses,
                |input, output| {
                    matvec.apply_reduced_system(
                        context,
                        sparse,
                        blocks,
                        point_hessians,
                        input,
                        output,
                    );
                },
            );
        }
        super::pcg::solve(
            &sparse.gradient,
            super::pcg::PcgBuffers {
                solution,
                residual,
                preconditioned,
                direction,
                product,
            },
            super::pcg::PcgOptions {
                maximum_iterations,
                relative_tolerance,
                require_bounded_residual: true,
                stop: *pcg_stop,
            },
            |input, output| {
                matvec.apply_reduced_system(context, sparse, blocks, point_hessians, input, output);
            },
            |residual, preconditioned| {
                preconditioner.solve(blocks, residual, preconditioned, leaf_blocks)
            },
            |residual| match pcg_stop {
                super::pcg::PcgStop::PreconditionedResidual => super::pcg::norm(residual),
                super::pcg::PcgStop::EuclideanResidual => sparse.camera_angle_norm(residual),
            },
        )
    }

    pub fn copy_step_to(&self, step: &mut [f64]) {
        step.copy_from_slice(&self.solution);
    }

    /// The product `S x` of the reduced system and the solution of the last accepted solve.
    ///
    /// PCG accepts a solve only after recomputing the true residual `b − S x`, which leaves
    /// `S x` in `product`; a zero right-hand side leaves a zero product.
    pub fn solve_product(&self) -> &[f64] {
        &self.product
    }

    /// Form the exact reduced system in the direct storage, for a direct step; false when an
    /// entry falls outside the pattern, a value is not finite, or a pool has no materializer.
    ///
    /// The blocks and edges come first, then every free point's coupling: from rows recomputed
    /// at `context`, or from the cached rows, column-owned on the operator's pool through the
    /// materializer reserved with the direct storage, or serially without a pool.
    pub fn materialize_schur(
        &mut self,
        context: RecomputedSchurContext<'_>,
        sparse: &mut SparseWorkspaceCore,
    ) -> bool {
        if !self.seed_materialized_blocks(sparse) {
            return false;
        }
        let recomputed = match &mut self.matvec {
            SchurMatvecWorkspace::Recomputed(workspace) => Some(workspace),
            SchurMatvecWorkspace::RecomputedParallel(shards) => shards
                .scratch
                .first_mut()
                .map(|shard| &mut shard.recomputed),
            SchurMatvecWorkspace::Fused | SchurMatvecWorkspace::PointMajorParallel(_) => None,
        };
        if let Some(workspace) = recomputed {
            return workspace.materialize(context, sparse, &self.point_hessians);
        }

        #[cfg(feature = "parallel")]
        if self.parallel_threads().is_some() {
            let Some(materializer) = self.fallback_materializer.as_deref_mut() else {
                return false;
            };
            return materializer.materialize_cached(
                &sparse.scatter,
                &mut sparse.values,
                &self.point_hessians,
                &sparse.point_inverse_cross_values,
            );
        }
        self.materialize_point_coupling_serial(sparse)
    }

    fn seed_materialized_blocks(&self, sparse: &mut SparseWorkspaceCore) -> bool {
        sparse.values.fill(0.0);
        for (block, (&offset, &dimension)) in self
            .blocks
            .iter()
            .zip(self.block_offsets.iter().zip(&self.block_dimensions))
        {
            for row in 0..dimension {
                for column in 0..=row {
                    if !add_sparse_symmetric(
                        sparse,
                        offset + row,
                        offset + column,
                        block.get(row, column),
                    ) {
                        return false;
                    }
                }
            }
        }
        for edge in &self.edges {
            let pose_offset = self.block_offsets[edge.pose_block];
            let intrinsic_offset = self.block_offsets[edge.intrinsic_block];
            let pose_dimension = self.block_dimensions[edge.pose_block];
            let intrinsic_dimension = self.block_dimensions[edge.intrinsic_block];
            for pose_local in 0..pose_dimension {
                for intrinsic_local in 0..intrinsic_dimension {
                    if !add_sparse_symmetric(
                        sparse,
                        pose_offset + pose_local,
                        intrinsic_offset + intrinsic_local,
                        edge.values[pose_local * 3 + intrinsic_local],
                    ) {
                        return false;
                    }
                }
            }
        }
        true
    }

    fn materialize_point_coupling_serial(&self, sparse: &mut SparseWorkspaceCore) -> bool {
        for point in 0..sparse.signature.point_count() {
            let range = sparse.point_cross_offsets[point]..sparse.point_cross_offsets[point + 1];
            if range.is_empty() {
                continue;
            }
            let mut active_count = 0;
            let SparseWorkspaceCore {
                signature,
                layout,
                group_runs,
                active_parameters,
                ..
            } = &mut *sparse;
            group_runs
                .runs(
                    signature.point_pose_offsets(),
                    signature.point_poses(),
                    layout.camera_offsets(),
                    layout.camera_dimensions(),
                    layout.intrinsic_offsets(),
                    layout.intrinsic_dimensions(),
                )
                .for_each(
                    point,
                    |BlockRun {
                         offset, dimension, ..
                     }| {
                        for local in 0..dimension {
                            if let Some(parameter) = active_parameters.get_mut(active_count) {
                                *parameter = offset + local;
                            }
                            active_count += 1;
                        }
                    },
                );
            if range.len() != active_count {
                return false;
            }
            for row in 0..active_count {
                for column in 0..=row {
                    let row_cross = sparse.point_inverse_cross_values.get(range.start + row);
                    let column_cross = sparse.point_inverse_cross_values.get(range.start + column);
                    let value = -self.point_hessians[point].bilinear(&row_cross, &column_cross);
                    let row_parameter = sparse.active_parameters[row];
                    let column_parameter = sparse.active_parameters[column];
                    if !add_sparse_symmetric(sparse, row_parameter, column_parameter, value) {
                        return false;
                    }
                }
            }
        }
        sparse.values.iter().all(|value| value.is_finite())
    }

    #[cfg(all(test, feature = "parallel"))]
    fn materialize_schur_serial_for_test(&self, sparse: &mut SparseWorkspaceCore) -> bool {
        self.seed_materialized_blocks(sparse) && self.materialize_point_coupling_serial(sparse)
    }

    /// Factor every block of the block-Jacobi preconditioner: the retained block less its point
    /// coupling, floored against the damping diagonal of `sparse`.
    fn factor_preconditioner(
        &mut self,
        context: RecomputedSchurContext<'_>,
        sparse: &SparseWorkspaceCore,
    ) -> bool {
        if !self.build_diagonal_point_coupling(context, sparse) {
            return false;
        }
        let operator = ReducedBlocks {
            blocks: &self.blocks,
            edges: &self.edges,
            offsets: &self.block_offsets,
            dimensions: &self.block_dimensions,
        };
        self.preconditioner
            .smoother_mut()
            .factor(operator, &sparse.diagonal)
    }

    /// Build the point coupling within every block, from the cached rows or, for a recomputed
    /// operator, from rows recomputed at `context`.
    fn build_diagonal_point_coupling(
        &mut self,
        context: RecomputedSchurContext<'_>,
        sparse: &SparseWorkspaceCore,
    ) -> bool {
        let Self {
            matvec,
            point_hessians,
            preconditioner,
            ..
        } = self;
        let diagonal_point_coupling = &mut preconditioner.smoother_mut().coupling;
        match (&sparse.point_inverse_cross_values, matvec) {
            (_, SchurMatvecWorkspace::RecomputedParallel(shards)) => shards
                .build_diagonal_coupling::<[[f64; 3]]>(
                    sparse,
                    point_hessians,
                    ShardRows::Recomputed(&context),
                    diagonal_point_coupling,
                ),
            (_, SchurMatvecWorkspace::Recomputed(workspace)) => {
                for block in &mut *diagonal_point_coupling {
                    block.values.fill(0.0);
                }
                workspace.accumulate_diagonal_range(
                    context,
                    sparse,
                    point_hessians,
                    diagonal_point_coupling,
                    0,
                    sparse.signature.point_count(),
                ) && blocks_are_finite(diagonal_point_coupling)
            }
            (PointCrossCache::F64(crosses), matvec) => build_cached_diagonal(
                matvec,
                sparse,
                point_hessians,
                crosses.as_slice(),
                diagonal_point_coupling,
            ),
            (PointCrossCache::F32(crosses), matvec) => build_cached_diagonal(
                matvec,
                sparse,
                point_hessians,
                crosses.as_slice(),
                diagonal_point_coupling,
            ),
            (PointCrossCache::Recomputed { .. }, _) => false,
        }
    }

    /// Return the relative block-Jacobi norm `√(rᵀB⁻¹r / bᵀB⁻¹b)` of the true residual
    /// `r = b − S x` of the current solution, with `b = −g`.
    #[cfg(test)]
    fn true_residual_ratio(
        &mut self,
        context: RecomputedSchurContext<'_>,
        sparse: &SparseWorkspaceCore,
    ) -> f64 {
        let Self {
            blocks,
            edges,
            block_offsets,
            block_dimensions,
            preconditioner,
            point_hessians,
            matvec,
            solution,
            residual,
            preconditioned,
            direction,
            ..
        } = self;
        let blocks = ReducedBlocks {
            blocks,
            edges,
            offsets: block_offsets,
            dimensions: block_dimensions,
        };
        matvec.apply_reduced_system(context, sparse, blocks, point_hessians, solution, direction);
        for (value, gradient) in direction.iter_mut().zip(&sparse.gradient) {
            *value = -*gradient - *value;
        }
        let smoother = preconditioner.smoother();
        smoother.solve(blocks, direction, preconditioned, usize::MAX);
        let residual_energy = dot(direction, preconditioned);
        for (initial, gradient) in residual.iter_mut().zip(&sparse.gradient) {
            *initial = -*gradient;
        }
        smoother.solve(blocks, residual, preconditioned, usize::MAX);
        (residual_energy / dot(residual, preconditioned)).sqrt()
    }
}

#[cfg(test)]
impl RetainedSchurWorkspace {
    /// Return the first point of each shard of a parallel operator, then the point count.
    #[cfg(feature = "parallel")]
    pub(in crate::kernel::multi_view::sparse) fn shard_point_ranges(&self) -> Option<&[usize]> {
        self.matvec
            .shards()
            .map(|shards| shards.point_ranges.as_slice())
    }

    fn reduced_blocks(&self) -> ReducedBlocks<'_> {
        ReducedBlocks {
            blocks: &self.blocks,
            edges: &self.edges,
            offsets: &self.block_offsets,
            dimensions: &self.block_dimensions,
        }
    }

    /// Write `S input` to `output` with the workspace's own operator.
    fn apply_reduced_system(
        &mut self,
        context: RecomputedSchurContext<'_>,
        sparse: &SparseWorkspaceCore,
        input: &[f64],
        output: &mut [f64],
    ) {
        let Self {
            blocks,
            edges,
            block_offsets,
            block_dimensions,
            point_hessians,
            matvec,
            ..
        } = self;
        let blocks = ReducedBlocks {
            blocks,
            edges,
            offsets: block_offsets,
            dimensions: block_dimensions,
        };
        matvec.apply_reduced_system(context, sparse, blocks, point_hessians, input, output);
    }
}

/// Build the point coupling within every block from the cached rows `crosses`, on the operator's
/// shards or serially.
fn build_cached_diagonal<C: PointCrossStorage + ?Sized>(
    matvec: &mut SchurMatvecWorkspace,
    sparse: &SparseWorkspaceCore,
    point_hessians: &[PackedPointBlock],
    crosses: &C,
    output: &mut [PackedBlock],
) -> bool {
    if let Some(shards) = matvec.shards_mut() {
        return shards.build_diagonal_coupling(
            sparse,
            point_hessians,
            ShardRows::Cached(crosses),
            output,
        );
    }
    for block in &mut *output {
        block.values.fill(0.0);
    }
    accumulate_diagonal_coupling_range(
        sparse,
        point_hessians,
        crosses,
        output,
        0,
        sparse.signature.point_count(),
    ) && blocks_are_finite(output)
}

#[cfg(test)]
mod tests;
