// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Retained Schur operator dispatch and policy-specific scratch selection.

use super::operator::{ReducedBlocks, apply_reduced_system};
use super::point_major::{ShardWorkspace, shard_bytes};
use super::recomputed::RecomputedMatvecWorkspace;
use super::*;

pub(super) enum SchurMatvecWorkspace {
    Fused,
    Recomputed(RecomputedMatvecWorkspace),
    RecomputedParallel(ShardWorkspace),
    PointMajorParallel(ShardWorkspace),
}

impl SchurMatvecWorkspace {
    /// Build the operator `policy` selects for `observation_count` observations over
    /// `block_count` blocks and `edge_topology`, the pose-to-intrinsic and the sensor edges, with
    /// shards balanced on `point_work`.
    pub(super) fn try_new(
        policy: RetainedSchurMatvec,
        observation_count: usize,
        block_count: usize,
        edge_topology: (&[PoseIntrinsicEdge], &[SensorEdge]),
        dimension: usize,
        point_work: &[usize],
    ) -> Result<Self, SparseBundleAdjustmentError> {
        let shards = |threads, logical_shards| {
            ShardWorkspace::try_new(
                threads,
                logical_shards,
                block_count,
                edge_topology,
                dimension,
                point_work,
            )
        };
        match RetainedMatvecPlan::compile(
            policy,
            observation_count,
            shard_bytes(block_count, edge_topology.0.len(), dimension)
                .saturating_add(std::mem::size_of_val(edge_topology.1)),
        )? {
            RetainedMatvecPlan::Fused => Ok(Self::Fused),
            RetainedMatvecPlan::Recomputed => {
                Ok(Self::Recomputed(RecomputedMatvecWorkspace::new(dimension)?))
            }
            RetainedMatvecPlan::RecomputedParallel {
                threads,
                logical_shards,
            } => Ok(Self::RecomputedParallel(shards(threads, logical_shards)?)),
            RetainedMatvecPlan::PointMajorParallel {
                threads,
                logical_shards,
            } => Ok(Self::PointMajorParallel(shards(threads, logical_shards)?)),
        }
    }

    /// Return the shards of a parallel operator.
    pub(super) const fn shards(&self) -> Option<&ShardWorkspace> {
        match self {
            Self::RecomputedParallel(shards) | Self::PointMajorParallel(shards) => Some(shards),
            Self::Fused | Self::Recomputed(_) => None,
        }
    }

    pub(super) const fn shards_mut(&mut self) -> Option<&mut ShardWorkspace> {
        match self {
            Self::RecomputedParallel(shards) | Self::PointMajorParallel(shards) => Some(shards),
            Self::Fused | Self::Recomputed(_) => None,
        }
    }

    pub(super) const fn parallel_threads(&self) -> Option<usize> {
        match self.shards() {
            Some(shards) => Some(shards.threads),
            None => None,
        }
    }

    pub(super) fn retained_bytes(&self) -> usize {
        match self {
            Self::Fused => 0,
            Self::Recomputed(workspace) => workspace.retained_bytes(),
            Self::RecomputedParallel(shards) | Self::PointMajorParallel(shards) => {
                shards.retained_bytes()
            }
        }
    }

    /// Write `S input` to `output`; cached operators read the cross rows in `sparse`, recomputed
    /// ones recompute them at `context`.
    pub(super) fn apply_reduced_system(
        &mut self,
        context: RecomputedSchurContext<'_>,
        sparse: &SparseWorkspaceCore,
        blocks: ReducedBlocks<'_>,
        point_hessians: &[PackedPointBlock],
        input: &[f64],
        output: &mut [f64],
    ) {
        if input.is_empty() {
            output.fill(0.0);
            return;
        }
        match self {
            Self::Fused => apply_reduced_system(sparse, blocks, point_hessians, input, output),
            Self::Recomputed(workspace) => {
                workspace.apply(context, sparse, blocks, point_hessians, input, output);
            }
            Self::RecomputedParallel(shards) => {
                shards.apply_recomputed(context, sparse, blocks, point_hessians, input, output);
            }
            Self::PointMajorParallel(shards) => {
                shards.apply(sparse, blocks, point_hessians, input, output);
            }
        }
    }
}
