// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The shards of the parallel retained operators.
//!
//! ```text
//! points  | shard 0 | shard 1 | ... | shard k-1 |   topology-defined ranges, balanced by work
//!              |         |               |
//!          own scratch: blocks, edges, vectors, partial product, cross-row scratch
//!              |         |               |
//!          on the pool with `parallel`, in order without it
//!              v         v               v
//!          merged in shard order  ->  the same bits at every thread count and in every build
//! ```

use super::operator::*;
use super::parallel::join;
use super::recomputed::RecomputedMatvecWorkspace;
use super::*;

/// One shard's scratch: its partial blocks, edges and vectors, its recomputed cross rows, and
/// the point terms of its last assembly, all merged in shard order.
pub(super) struct ShardScratch {
    pub(super) blocks: Vec<PackedBlock>,
    pub(super) edges: Vec<PoseIntrinsicEdge>,
    pub(super) sensor_edges: Vec<SensorEdge>,
    pub(super) gradient: Vec<f64>,
    pub(super) full_gradient: Vec<f64>,
    pub(super) diagonal: Vec<f64>,
    pub(super) recomputed: RecomputedMatvecWorkspace,
    pub(super) assembly: Option<schur::Assembly>,
}

impl ShardScratch {
    fn try_new(
        block_count: usize,
        (edge_topology, sensor_edge_topology): (&[PoseIntrinsicEdge], &[SensorEdge]),
        dimension: usize,
    ) -> Result<Self, SparseBundleAdjustmentError> {
        Ok(Self {
            blocks: vec![PackedBlock::default(); block_count],
            edges: edge_topology.to_vec(),
            sensor_edges: sensor_edge_topology.to_vec(),
            gradient: vec![0.0; dimension],
            full_gradient: vec![0.0; dimension],
            diagonal: vec![0.0; dimension],
            recomputed: RecomputedMatvecWorkspace::new(dimension)?,
            assembly: None,
        })
    }

    fn retained_bytes(&self) -> usize {
        self.blocks.capacity() * std::mem::size_of::<PackedBlock>()
            + self.edges.capacity() * std::mem::size_of::<PoseIntrinsicEdge>()
            + self.sensor_edges.capacity() * std::mem::size_of::<SensorEdge>()
            + (self.gradient.capacity() + self.full_gradient.capacity() + self.diagonal.capacity())
                * std::mem::size_of::<f64>()
            + self.recomputed.retained_bytes()
    }
}

/// Return the bytes of one shard: its scratch and its partial product; callers add its sensor
/// edges.
pub(super) fn shard_bytes(block_count: usize, edge_count: usize, dimension: usize) -> usize {
    let vector_bytes = dimension.saturating_mul(
        7 * std::mem::size_of::<f64>() + std::mem::size_of::<usize>() + std::mem::size_of::<bool>(),
    );
    vector_bytes
        .saturating_add(block_count.saturating_mul(std::mem::size_of::<PackedBlock>()))
        .saturating_add(edge_count.saturating_mul(std::mem::size_of::<PoseIntrinsicEdge>()))
}

/// The shards of a parallel retained operator: point ranges defined by the topology alone,
/// each with its own scratch and partial product.
pub(super) struct ShardWorkspace {
    pub(super) threads: usize,
    /// The shards the topology admits, which a short point list can cap; with `threads`, the
    /// workers the budget of the column-owned materializer counts.
    #[cfg(feature = "parallel")]
    pub(super) logical_shards: usize,
    pub(super) dimension: usize,
    pub(super) point_ranges: Vec<usize>,
    pub(super) partial_outputs: Vec<f64>,
    pub(super) scratch: Vec<ShardScratch>,
    #[cfg(feature = "parallel")]
    pub(super) pool: std::sync::Arc<rayon::ThreadPool>,
}

/// The state, policy and layout of one sharded assembly.
#[derive(Clone, Copy)]
struct ShardAssemblyContext<'a> {
    problem: schur::BaProblemView<'a>,
    policy: schur::LinearizationPolicy<'a>,
    layout: schur::VariableLayout<'a>,
    dimension: usize,
    pose_edges: &'a [usize],
    sensor_edge_starts: &'a [usize],
    first_sensor_block: usize,
    parameter_blocks: &'a [usize],
    block_offsets: &'a [usize],
    camera_count: usize,
    point_cross_offsets: &'a [usize],
}

impl ShardWorkspace {
    /// Split `point_work`, the prefix sum of each point's work, into `logical_shards` ranges run
    /// on a pool of `threads` workers.
    pub(super) fn try_new(
        threads: usize,
        logical_shards: usize,
        block_count: usize,
        edge_topology: (&[PoseIntrinsicEdge], &[SensorEdge]),
        dimension: usize,
        point_work: &[usize],
    ) -> Result<Self, SparseBundleAdjustmentError> {
        let point_ranges = balanced_contiguous_ranges(point_work, logical_shards);
        let shard_count = point_ranges.len().saturating_sub(1);
        let partial_len = shard_count
            .checked_mul(dimension)
            .ok_or(SparseBundleAdjustmentError::RetainedSchurIndexCapacityOverflow)?;
        Ok(Self {
            threads,
            #[cfg(feature = "parallel")]
            logical_shards,
            dimension,
            point_ranges,
            partial_outputs: vec![0.0; partial_len],
            scratch: (0..shard_count)
                .map(|_| ShardScratch::try_new(block_count, edge_topology, dimension))
                .collect::<Result<_, _>>()?,
            #[cfg(feature = "parallel")]
            pool: std::sync::Arc::new(try_build_retained_schur_pool(threads)?),
        })
    }

    pub(super) fn retained_bytes(&self) -> usize {
        self.partial_outputs.capacity() * std::mem::size_of::<f64>()
            + self.point_ranges.capacity() * std::mem::size_of::<usize>()
            + self
                .scratch
                .iter()
                .map(ShardScratch::retained_bytes)
                .sum::<usize>()
    }

    /// Run `shard` on every point range with its partial product and scratch.
    ///
    /// Every shard is its own task (`with_max_len(1)`): otherwise Rayon's adaptive splitter can
    /// stop at pairs of shards when workers join late, leaving some workers twice the work. Each
    /// shard writes only its own partial and scratch, so which worker runs it does not change a
    /// bit.
    fn for_each_shard(
        &mut self,
        shard: impl Fn(std::ops::Range<usize>, &mut [f64], &mut ShardScratch) + Sync + Send,
    ) {
        let dimension = self.dimension;
        #[cfg(feature = "parallel")]
        self.pool.install(|| {
            self.point_ranges
                .par_windows(2)
                .zip(self.partial_outputs.par_chunks_mut(dimension.max(1)))
                .zip(self.scratch.par_iter_mut())
                .with_max_len(1)
                .for_each(|((range, partial), scratch)| {
                    shard(range[0]..range[1], partial, scratch)
                });
        });
        #[cfg(not(feature = "parallel"))]
        self.point_ranges
            .windows(2)
            .zip(self.partial_outputs.chunks_mut(dimension.max(1)))
            .zip(self.scratch.iter_mut())
            .for_each(|((range, partial), scratch)| shard(range[0]..range[1], partial, scratch));
    }

    /// Write `S input` to `output` from the cached cross rows, each shard summing its points'
    /// coupling into its partial product.
    pub(super) fn apply(
        &mut self,
        sparse: &SparseWorkspaceCore,
        blocks: ReducedBlocks<'_>,
        point_hessians: &[PackedPointBlock],
        input: &[f64],
        output: &mut [f64],
    ) {
        self.for_each_shard(|range, partial, _| {
            partial.fill(0.0);
            accumulate_point_coupling_range::<true>(
                sparse,
                point_hessians,
                input,
                partial,
                range.start,
                range.end,
                1.0,
            );
        });
        self.reduce(blocks, input, output);
    }

    /// [`Self::apply`] with the cross rows recomputed at `context`; a shard with a point that does
    /// not project fills its partial with `NaN`, which the PCG checks reject.
    pub(super) fn apply_recomputed(
        &mut self,
        context: RecomputedSchurContext<'_>,
        sparse: &SparseWorkspaceCore,
        blocks: ReducedBlocks<'_>,
        point_inverses: &[PackedPointBlock],
        input: &[f64],
        output: &mut [f64],
    ) {
        self.for_each_shard(|range, partial, scratch| {
            partial.fill(0.0);
            if !scratch.recomputed.apply_point_range(
                context,
                sparse,
                point_inverses,
                input,
                partial,
                range.start,
                range.end,
                1.0,
            ) {
                partial.fill(f64::NAN);
            }
        });
        self.reduce(blocks, input, output);
    }

    /// Write `B input − Σ partials` to `output`, split over block ranges on the pool: about four
    /// ranges per worker, of at least 8 blocks each, each summing the partials in shard order.
    fn reduce(&self, blocks: ReducedBlocks<'_>, input: &[f64], output: &mut [f64]) {
        #[cfg(feature = "parallel")]
        self.pool.install(|| {
            reduce_point_major_outputs(
                blocks,
                &self.partial_outputs,
                self.dimension,
                input,
                output,
                -1.0,
                blocks.blocks.len().div_ceil(4 * self.threads).max(8),
            );
        });
        #[cfg(not(feature = "parallel"))]
        reduce_point_major_outputs(
            blocks,
            &self.partial_outputs,
            self.dimension,
            input,
            output,
            -1.0,
            usize::MAX,
        );
    }

    /// Build the point coupling within every block from `rows`, each shard into its own blocks,
    /// merged in shard order; false when a point fails or a value is not finite.
    pub(super) fn build_diagonal_coupling<C: PointCrossStorage + ?Sized>(
        &mut self,
        sparse: &SparseWorkspaceCore,
        point_hessians: &[PackedPointBlock],
        rows: ShardRows<'_, C>,
        output: &mut [PackedBlock],
    ) -> bool {
        self.for_each_shard(|range, _, scratch| {
            for block in &mut scratch.blocks {
                block.values.fill(0.0);
            }
            let valid = match rows {
                ShardRows::Cached(crosses) => accumulate_diagonal_coupling_range(
                    sparse,
                    point_hessians,
                    crosses,
                    &mut scratch.blocks,
                    range.start,
                    range.end,
                ),
                ShardRows::Recomputed(context) => scratch.recomputed.accumulate_diagonal_range(
                    *context,
                    sparse,
                    point_hessians,
                    &mut scratch.blocks,
                    range.start,
                    range.end,
                ),
            };
            if !valid && let Some(block) = scratch.blocks.first_mut() {
                block.values[0] = f64::NAN;
            }
        });
        if !self
            .scratch
            .iter()
            .all(|scratch| blocks_are_finite(&scratch.blocks))
        {
            return false;
        }
        for block in &mut *output {
            block.values.fill(0.0);
        }
        for scratch in &self.scratch {
            for (target, source) in output.iter_mut().zip(&scratch.blocks) {
                for (target, source) in target.values.iter_mut().zip(source.values) {
                    *target += source;
                }
            }
        }
        blocks_are_finite(output)
    }

    /// Assemble the retained blocks, edges, vectors and point rows of `problem` on the shards,
    /// then the camera priors, damping and checks of the merged system.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn assemble(
        &mut self,
        problem: schur::BaProblemView<'_>,
        policy: schur::LinearizationPolicy<'_>,
        hessian: RetainedHessian<'_>,
        sparse: &mut SparseWorkspaceCore,
        point_hessians: &mut [PackedPointBlock],
    ) -> schur::Assembly {
        let SparseWorkspaceCore {
            signature,
            layout: reduced_layout,
            gradient,
            full_gradient,
            diagonal,
            point_cache_valid,
            point_inverse_gradients,
            point_damping_diagonals,
            point_cross_offsets,
            point_inverse_cross_values,
            ..
        } = sparse;
        let layout = reduced_layout.variable_layout(signature);
        let RetainedHessian {
            blocks,
            edges,
            pose_edges,
            sensors:
                SensorEdgesMut {
                    edges: sensor_edges,
                    starts: sensor_edge_starts,
                    first_block: first_sensor_block,
                },
            parameter_blocks,
            block_offsets,
            camera_count,
            ..
        } = hessian;
        let context = ShardAssemblyContext {
            problem,
            policy,
            layout,
            dimension: reduced_layout.dimension(),
            pose_edges,
            sensor_edge_starts,
            first_sensor_block,
            parameter_blocks,
            block_offsets,
            camera_count,
            point_cross_offsets,
        };
        let point_steps = (!point_cache_valid.is_empty()).then_some(schur::PointStepCacheBuffers {
            valid: point_cache_valid,
            inverse_gradients: point_inverse_gradients,
            damping_diagonals: point_damping_diagonals,
        });
        let point_count = problem.points.len();
        if point_hessians.len() != point_count
            || point_cross_offsets.len() != point_count + 1
            || self.point_ranges.last().copied() != Some(point_count)
        {
            return schur::Assembly::invalid();
        }
        let point_ranges = &self.point_ranges;
        let scratch = &mut self.scratch;
        let assemble = || {
            assemble_shards(
                context,
                point_ranges,
                scratch,
                problem.points,
                0,
                point_steps,
                point_inverse_cross_values.as_mut(),
                0,
                point_hessians,
            );
        };
        #[cfg(feature = "parallel")]
        self.pool.install(assemble);
        #[cfg(not(feature = "parallel"))]
        assemble();

        for block in &mut *blocks {
            block.values.fill(0.0);
        }
        for edge in &mut *edges {
            edge.values.fill(0.0);
        }
        for edge in &mut *sensor_edges {
            edge.values.fill(0.0);
        }
        gradient.fill(0.0);
        full_gradient.fill(0.0);
        diagonal.fill(0.0);
        // Every partial sum merges in shard order, so the result does not depend on the pool.
        let mut assembly = schur::Assembly::empty();
        for scratch in &mut self.scratch {
            match scratch.assembly.take() {
                Some(shard) => assembly.merge(shard),
                None => return schur::Assembly::invalid(),
            }
            for (target, source) in blocks.iter_mut().zip(&scratch.blocks) {
                for (target, source) in target.values.iter_mut().zip(source.values) {
                    *target += source;
                }
            }
            for (target, source) in edges.iter_mut().zip(&scratch.edges) {
                for (target, source) in target.values.iter_mut().zip(source.values) {
                    *target += source;
                }
            }
            for (target, source) in sensor_edges.iter_mut().zip(&scratch.sensor_edges) {
                for (target, source) in target.values.iter_mut().zip(source.values) {
                    *target += source;
                }
            }
            for (target, source) in gradient.iter_mut().zip(&scratch.gradient) {
                *target += source;
            }
            for (target, source) in full_gradient.iter_mut().zip(&scratch.full_gradient) {
                *target += source;
            }
            for (target, source) in diagonal.iter_mut().zip(&scratch.diagonal) {
                *target += source;
            }
        }
        let mut hessian = RetainedHessian {
            blocks,
            edges,
            pose_edges,
            sensors: SensorEdgesMut {
                edges: sensor_edges,
                starts: sensor_edge_starts,
                first_block: first_sensor_block,
            },
            parameter_blocks,
            block_offsets,
            camera_count,
            valid: true,
        };
        let accumulate_camera_priors = match layout.pose_variables {
            CameraPoseVariables::RotationAndTranslation => schur::accumulate_camera_priors,
            CameraPoseVariables::TranslationOnly => {
                schur::accumulate_camera_priors_translation_only
            }
        };
        accumulate_camera_priors(
            problem.model,
            problem.poses,
            policy.gauge,
            layout,
            problem.priors,
            policy.prior_sqrt_scale,
            &mut hessian,
            gradient,
            full_gradient,
            diagonal,
            &mut assembly,
        );
        schur::finalize_assembly(
            &mut hessian,
            gradient,
            full_gradient,
            diagonal,
            policy.damping,
            reduced_layout.dimension(),
            layout,
            assembly,
        )
    }

    /// Evaluate every candidate point on the shards, each with its own point-step scratch;
    /// false when a point fails.
    #[cfg(feature = "parallel")]
    pub(super) fn evaluate_recomputed_candidates(
        &mut self,
        inputs: &CandidateInputs<'_>,
        steps: RecomputedSteps<'_>,
        candidate_poses: &[RelativePose],
        candidate_points: &mut [[f64; 3]],
        point_metrics: &mut [PointMetrics],
    ) -> bool {
        let Self {
            point_ranges,
            scratch,
            pool,
            ..
        } = self;
        pool.install(|| {
            evaluate_candidate_shards(
                inputs,
                steps,
                candidate_poses,
                point_ranges,
                scratch,
                candidate_points,
                point_metrics,
                0,
            )
        })
    }
}

/// Where a shard reads its cross rows: the cached ones, or recomputed at a state.
pub(super) enum ShardRows<'a, C: ?Sized> {
    Cached(&'a C),
    Recomputed(&'a RecomputedSchurContext<'a>),
}

impl<C: ?Sized> Clone for ShardRows<'_, C> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<C: ?Sized> Copy for ShardRows<'_, C> {}

/// Assemble each shard's points into its own scratch, splitting the point slices between the
/// two halves of the shards.
#[allow(clippy::too_many_arguments)]
fn assemble_shards(
    context: ShardAssemblyContext<'_>,
    shard_ranges: &[usize],
    scratch: &mut [ShardScratch],
    points: &[[f64; 3]],
    point_start: usize,
    point_steps: Option<schur::PointStepCacheBuffers<'_>>,
    inverse_crosses: PointCrossCacheMut<'_>,
    cross_start: usize,
    point_hessians: &mut [PackedPointBlock],
) {
    if let [shard] = scratch {
        let ShardScratch {
            blocks,
            edges,
            sensor_edges,
            gradient,
            full_gradient,
            diagonal,
            recomputed,
            assembly,
        } = shard;
        let mut hessian = RetainedHessian {
            blocks,
            edges,
            pose_edges: context.pose_edges,
            sensors: SensorEdgesMut {
                edges: sensor_edges,
                starts: context.sensor_edge_starts,
                first_block: context.first_sensor_block,
            },
            parameter_blocks: context.parameter_blocks,
            block_offsets: context.block_offsets,
            camera_count: context.camera_count,
            valid: true,
        };
        let point_cache = schur::PointCacheBuffers {
            point_steps,
            cross_offsets: context.point_cross_offsets,
            inverse_cross_values: inverse_crosses,
            point_offset: point_start,
            cross_offset: cross_start,
            damped_hessians: Some(point_hessians),
        };
        let assemble_range = match context.layout.pose_variables {
            CameraPoseVariables::RotationAndTranslation => schur::assemble_retained_range,
            CameraPoseVariables::TranslationOnly => schur::assemble_retained_range_translation_only,
        };
        let mut result = assemble_range(
            context.problem.model,
            context.problem.poses,
            points,
            point_start,
            context.problem.fixed.points,
            context.problem.inactive_points,
            context.problem.priors.points,
            context.policy.prior_sqrt_scale,
            context.policy.gauge,
            context.policy.loss,
            context.policy.noise,
            context.policy.damping,
            context.dimension,
            &mut hessian,
            gradient,
            full_gradient,
            diagonal,
            &mut recomputed.cross,
            &mut recomputed.active_parameters,
            &mut recomputed.parameter_marks,
            context.layout,
            point_cache,
        );
        result.valid &= hessian.is_finite();
        *assembly = Some(result);
        return;
    }
    if scratch.is_empty() {
        return;
    }
    let middle = scratch.len() / 2;
    let point_split = shard_ranges[middle];
    let local_point_split = point_split - point_start;
    let cross_split = context.point_cross_offsets[point_split];
    let local_cross_split = cross_split - cross_start;
    let (left_scratch, right_scratch) = scratch.split_at_mut(middle);
    let (left_points, right_points) = points.split_at(local_point_split);
    let (left_steps, right_steps) = split_point_steps(point_steps, local_point_split);
    let (left_hessians, right_hessians) = point_hessians.split_at_mut(local_point_split);
    let (left_crosses, right_crosses) = inverse_crosses.split_at_mut(local_cross_split);
    join(
        || {
            assemble_shards(
                context,
                &shard_ranges[..=middle],
                left_scratch,
                left_points,
                point_start,
                left_steps,
                left_crosses,
                cross_start,
                left_hessians,
            );
        },
        || {
            assemble_shards(
                context,
                &shard_ranges[middle..],
                right_scratch,
                right_points,
                point_split,
                right_steps,
                right_crosses,
                cross_split,
                right_hessians,
            );
        },
    );
}

fn split_point_steps(
    point_steps: Option<schur::PointStepCacheBuffers<'_>>,
    middle: usize,
) -> (
    Option<schur::PointStepCacheBuffers<'_>>,
    Option<schur::PointStepCacheBuffers<'_>>,
) {
    match point_steps {
        Some(schur::PointStepCacheBuffers {
            valid,
            inverse_gradients,
            damping_diagonals,
        }) => {
            let (left_valid, right_valid) = valid.split_at_mut(middle);
            let (left_gradients, right_gradients) = inverse_gradients.split_at_mut(middle);
            let (left_diagonals, right_diagonals) = damping_diagonals.split_at_mut(middle);
            (
                Some(schur::PointStepCacheBuffers {
                    valid: left_valid,
                    inverse_gradients: left_gradients,
                    damping_diagonals: left_diagonals,
                }),
                Some(schur::PointStepCacheBuffers {
                    valid: right_valid,
                    inverse_gradients: right_gradients,
                    damping_diagonals: right_diagonals,
                }),
            )
        }
        None => (None, None),
    }
}

#[cfg(feature = "parallel")]
#[allow(clippy::too_many_arguments)]
fn evaluate_candidate_shards(
    inputs: &CandidateInputs<'_>,
    steps: RecomputedSteps<'_>,
    candidate_poses: &[RelativePose],
    point_ranges: &[usize],
    scratch: &mut [ShardScratch],
    candidate_points: &mut [[f64; 3]],
    point_metrics: &mut [PointMetrics],
    point_start: usize,
) -> bool {
    if let [shard] = scratch {
        let worker = &mut shard.recomputed;
        for (local_point, (candidate, metrics)) in
            candidate_points.iter_mut().zip(point_metrics).enumerate()
        {
            let point = point_start + local_point;
            let Some((position, evaluated)) =
                evaluate_point(inputs, candidate_poses, point, || {
                    steps.step(point, worker.point_step_scratch())
                })
            else {
                return false;
            };
            *candidate = position;
            *metrics = evaluated;
        }
        return true;
    }
    let middle = scratch.len() / 2;
    let point_split = point_ranges[middle];
    let local_split = point_split - point_start;
    let (left_scratch, right_scratch) = scratch.split_at_mut(middle);
    let (left_points, right_points) = candidate_points.split_at_mut(local_split);
    let (left_metrics, right_metrics) = point_metrics.split_at_mut(local_split);
    let (left, right) = join(
        || {
            evaluate_candidate_shards(
                inputs,
                steps,
                candidate_poses,
                &point_ranges[..=middle],
                left_scratch,
                left_points,
                left_metrics,
                point_start,
            )
        },
        || {
            evaluate_candidate_shards(
                inputs,
                steps,
                candidate_poses,
                &point_ranges[middle..],
                right_scratch,
                right_points,
                right_metrics,
                point_split,
            )
        },
    );
    left && right
}
