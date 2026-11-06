// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Retained block algebra and fused point-coupling kernels.

use super::parallel::join;
use super::*;

pub(super) fn rejected(terms: usize, relative_residual: Option<f64>) -> SchurAttempt {
    SchurAttempt::Rejected(RejectedSchurSolve {
        terms,
        relative_residual,
    })
}

pub(super) type BlockFactor = PackedCameraBlockFactor<POSE_BLOCK_DIMENSION, PACKED_BLOCK_STORAGE>;

/// The retained reduced-system blocks without the point coupling: one block per pose, per
/// intrinsic group and per sensor, the pose-to-intrinsic and the sensor edges, and where each
/// block sits.
#[derive(Clone, Copy)]
pub(super) struct ReducedBlocks<'a> {
    pub(super) blocks: &'a [PackedBlock],
    pub(super) edges: &'a [PoseIntrinsicEdge],
    pub(super) sensor_edges: &'a [SensorEdge],
    pub(super) offsets: &'a [usize],
    pub(super) dimensions: &'a [usize],
}

impl ReducedBlocks<'_> {
    /// Write `B input` to `output`, with `B` the blocks and edges.
    pub(super) fn apply(self, input: &[f64], output: &mut [f64]) {
        self.apply_range(0..self.blocks.len(), 0, input, output);
    }

    /// Write the rows of `B input` that belong to the blocks `range` to `output`, whose first
    /// value is coordinate `parameter_start`: each block's product, then the edges that touch the
    /// range, in edge order, then the sensor edges. Every coordinate sees the operations of the
    /// whole product in the same order, so a split into ranges does not change a bit.
    fn apply_range(
        self,
        range: std::ops::Range<usize>,
        parameter_start: usize,
        input: &[f64],
        output: &mut [f64],
    ) {
        output.fill(0.0);
        for block in range.clone() {
            let offset = self.offsets[block];
            let dimension = self.dimensions[block];
            let local = offset - parameter_start;
            self.blocks[block].multiply_add(
                &input[offset..offset + dimension],
                &mut output[local..local + dimension],
                dimension,
            );
        }
        self.apply_edges(self.edges, range.clone(), parameter_start, input, output);
        self.apply_edges(self.sensor_edges, range, parameter_start, input, output);
    }

    /// Add the products of `edges`, both ways, to the rows of `output` that belong to the blocks
    /// `range`, as in [`Self::apply_range`].
    fn apply_edges<const COLUMNS: usize, const STORAGE: usize>(
        self,
        edges: &[BlockEdge<COLUMNS, STORAGE>],
        range: std::ops::Range<usize>,
        parameter_start: usize,
        input: &[f64],
        output: &mut [f64],
    ) {
        for edge in edges {
            let row_rows = range.contains(&edge.row_block);
            let column_rows = range.contains(&edge.column_block);
            if !(row_rows || column_rows) {
                continue;
            }
            let row_offset = self.offsets[edge.row_block];
            let column_offset = self.offsets[edge.column_block];
            let row_dimension = self.dimensions[edge.row_block];
            let column_dimension = self.dimensions[edge.column_block];
            for row_local in 0..row_dimension {
                for column_local in 0..column_dimension {
                    let value = edge.get(row_local, column_local);
                    if row_rows {
                        output[row_offset - parameter_start + row_local] +=
                            value * input[column_offset + column_local];
                    }
                    if column_rows {
                        output[column_offset - parameter_start + column_local] +=
                            value * input[row_offset + row_local];
                    }
                }
            }
        }
    }
}

/// Solve every block of the block-Jacobi preconditioner, in ranges of at most `leaf_blocks`
/// blocks run through [`join`]. Each block is solved alone on its own coordinates, so the split
/// does not change a bit.
pub(super) fn solve_blocks(
    factors: &[BlockFactor],
    offsets: &[usize],
    dimensions: &[usize],
    right: &[f64],
    solution: &mut [f64],
    leaf_blocks: usize,
) {
    solve_block_range(
        factors,
        offsets,
        dimensions,
        right,
        0..dimensions.len(),
        0,
        solution,
        leaf_blocks,
    );
}

#[allow(clippy::too_many_arguments)]
fn solve_block_range(
    factors: &[BlockFactor],
    offsets: &[usize],
    dimensions: &[usize],
    right: &[f64],
    range: std::ops::Range<usize>,
    parameter_start: usize,
    solution: &mut [f64],
    leaf_blocks: usize,
) {
    if range.len() > leaf_blocks.max(1) {
        let middle = range.start + range.len() / 2;
        let split = offsets[middle];
        let (left, right_solution) = solution.split_at_mut(split - parameter_start);
        join(
            || {
                solve_block_range(
                    factors,
                    offsets,
                    dimensions,
                    right,
                    range.start..middle,
                    parameter_start,
                    left,
                    leaf_blocks,
                );
            },
            || {
                solve_block_range(
                    factors,
                    offsets,
                    dimensions,
                    right,
                    middle..range.end,
                    split,
                    right_solution,
                    leaf_blocks,
                );
            },
        );
        return;
    }
    solution.fill(0.0);
    for block in range {
        let dimension = dimensions[block];
        if dimension > 0 {
            let offset = offsets[block];
            let local = offset - parameter_start;
            factors[block].solve(
                &right[offset..offset + dimension],
                &mut solution[local..local + dimension],
                dimension,
            );
        }
    }
}

#[cfg(test)]
pub(super) fn apply_point_coupling(
    sparse: &SparseWorkspaceCore,
    point_hessians: &[PackedPointBlock],
    input: &[f64],
    output: &mut [f64],
) {
    output.fill(0.0);
    accumulate_point_coupling_range::<true>(
        sparse,
        point_hessians,
        input,
        output,
        0,
        sparse.signature.point_count(),
        1.0,
    );
}

/// Add `scale` times the point coupling of points `point_start..point_end` to `output`, from
/// the cached cross rows.
#[allow(clippy::too_many_arguments)]
pub(super) fn accumulate_point_coupling_range<const UNIT_SCALE: bool>(
    sparse: &SparseWorkspaceCore,
    point_hessians: &[PackedPointBlock],
    input: &[f64],
    output: &mut [f64],
    point_start: usize,
    point_end: usize,
    scale: f64,
) {
    debug_assert!(!UNIT_SCALE || scale == 1.0);
    match &sparse.point_inverse_cross_values {
        PointCrossCache::F64(crosses) => accumulate_point_coupling_range_f64::<UNIT_SCALE>(
            sparse,
            point_hessians,
            crosses.as_slice(),
            input,
            output,
            point_start,
            point_end,
            scale,
        ),
        PointCrossCache::F32(crosses) => accumulate_point_coupling_range_for(
            sparse,
            point_hessians,
            crosses.as_slice(),
            input,
            output,
            point_start,
            point_end,
            scale,
        ),
        // Dispatch selects this operator only for retained cross-row storage.
        #[allow(clippy::unreachable)]
        PointCrossCache::Recomputed { .. } => {
            unreachable!("recomputed cross rows use the recomputed operator")
        }
    }
}

/// [`accumulate_point_coupling_range`] over `f64` cached rows.
#[allow(clippy::too_many_arguments)]
#[inline(never)]
pub(super) fn accumulate_point_coupling_range_f64<const UNIT_SCALE: bool>(
    sparse: &SparseWorkspaceCore,
    point_hessians: &[PackedPointBlock],
    crosses: &[[f64; 3]],
    input: &[f64],
    output: &mut [f64],
    point_start: usize,
    point_end: usize,
    scale: f64,
) {
    if sparse.anchored_six_camera_layout {
        accumulate_anchored_six_point_coupling_range_f64::<UNIT_SCALE>(
            sparse,
            point_hessians,
            crosses,
            input,
            output,
            point_start,
            point_end,
            scale,
        );
        return;
    }
    let runs = sparse.block_runs();
    for (point, point_hessian) in point_hessians
        .iter()
        .enumerate()
        .take(point_end)
        .skip(point_start)
    {
        let range = sparse.point_cross_offsets[point]..sparse.point_cross_offsets[point + 1];
        if range.is_empty() {
            continue;
        }
        let inverse_crosses = &crosses[range];
        let mut cache_index = 0;
        let mut inverse_cross_sum = [0.0; 3];
        runs.for_each(
            point,
            |BlockRun {
                 offset, dimension, ..
             }| {
                if dimension == POSE_BLOCK_DIMENSION {
                    accumulate_six_cross_products_f64(
                        &inverse_crosses[cache_index..cache_index + POSE_BLOCK_DIMENSION],
                        &input[offset..offset + POSE_BLOCK_DIMENSION],
                        &mut inverse_cross_sum,
                    );
                } else {
                    for local in 0..dimension {
                        let inverse_cross = inverse_crosses[cache_index + local];
                        for coordinate in 0..3 {
                            inverse_cross_sum[coordinate] +=
                                inverse_cross[coordinate] * input[offset + local];
                        }
                    }
                }
                cache_index += dimension;
            },
        );
        let weighted_sum = point_hessian.multiply(&inverse_cross_sum);
        cache_index = 0;
        runs.for_each(
            point,
            |BlockRun {
                 offset, dimension, ..
             }| {
                if dimension == POSE_BLOCK_DIMENSION {
                    scatter_six_cross_products_f64::<UNIT_SCALE>(
                        &inverse_crosses[cache_index..cache_index + POSE_BLOCK_DIMENSION],
                        &weighted_sum,
                        &mut output[offset..offset + POSE_BLOCK_DIMENSION],
                        scale,
                    );
                } else {
                    for local in 0..dimension {
                        let coupling = dot3(&inverse_crosses[cache_index + local], &weighted_sum);
                        if UNIT_SCALE {
                            output[offset + local] += coupling;
                        } else {
                            output[offset + local] += scale * coupling;
                        }
                    }
                }
                cache_index += dimension;
            },
        );
    }
}

/// [`accumulate_point_coupling_range_f64`] for the anchored layout: camera 0 is fixed and has no
/// rows, every other camera is a full pose starting at coordinate `6 (c − 1)`, and there are no
/// global blocks, so the runs need no lookup.
#[allow(clippy::too_many_arguments)]
fn accumulate_anchored_six_point_coupling_range_f64<const UNIT_SCALE: bool>(
    sparse: &SparseWorkspaceCore,
    point_hessians: &[PackedPointBlock],
    crosses: &[[f64; 3]],
    input: &[f64],
    output: &mut [f64],
    point_start: usize,
    point_end: usize,
    scale: f64,
) {
    for (point, point_hessian) in point_hessians
        .iter()
        .enumerate()
        .take(point_end)
        .skip(point_start)
    {
        let range = sparse.point_cross_offsets[point]..sparse.point_cross_offsets[point + 1];
        if range.is_empty() {
            continue;
        }
        let inverse_crosses = &crosses[range];
        let mut cache_index = 0;
        let mut inverse_cross_sum = [0.0; 3];
        for observation in sparse.signature.point_pose_offsets()[point]
            ..sparse.signature.point_pose_offsets()[point + 1]
        {
            let camera = sparse.signature.point_poses()[observation] as usize;
            if camera == 0 {
                continue;
            }
            let offset = (camera - 1) * POSE_BLOCK_DIMENSION;
            accumulate_six_cross_products_f64(
                &inverse_crosses[cache_index..cache_index + POSE_BLOCK_DIMENSION],
                &input[offset..offset + POSE_BLOCK_DIMENSION],
                &mut inverse_cross_sum,
            );
            cache_index += POSE_BLOCK_DIMENSION;
        }
        let weighted_sum = point_hessian.multiply(&inverse_cross_sum);
        cache_index = 0;
        for observation in sparse.signature.point_pose_offsets()[point]
            ..sparse.signature.point_pose_offsets()[point + 1]
        {
            let camera = sparse.signature.point_poses()[observation] as usize;
            if camera == 0 {
                continue;
            }
            let offset = (camera - 1) * POSE_BLOCK_DIMENSION;
            scatter_six_cross_products_f64::<UNIT_SCALE>(
                &inverse_crosses[cache_index..cache_index + POSE_BLOCK_DIMENSION],
                &weighted_sum,
                &mut output[offset..offset + POSE_BLOCK_DIMENSION],
                scale,
            );
            cache_index += POSE_BLOCK_DIMENSION;
        }
        debug_assert_eq!(cache_index, inverse_crosses.len());
    }
}

/// Add `Σᵢ crosses[i] input[i]` over a pose's six rows to `output`.
#[inline(always)]
pub(super) fn accumulate_six_cross_products_f64(
    crosses: &[[f64; 3]],
    input: &[f64],
    output: &mut [f64; 3],
) {
    for local in 0..POSE_BLOCK_DIMENSION {
        let cross = crosses[local];
        let value = input[local];
        output[0] += cross[0] * value;
        output[1] += cross[1] * value;
        output[2] += cross[2] * value;
    }
}

/// Add `scale crosses[i] · input` to `output[i]` for a pose's six rows.
#[inline(always)]
fn scatter_six_cross_products_f64<const UNIT_SCALE: bool>(
    crosses: &[[f64; 3]],
    input: &[f64; 3],
    output: &mut [f64],
    scale: f64,
) {
    for local in 0..POSE_BLOCK_DIMENSION {
        let coupling = dot3(&crosses[local], input);
        if UNIT_SCALE {
            output[local] += coupling;
        } else {
            output[local] += scale * coupling;
        }
    }
}

/// [`accumulate_point_coupling_range`] over cached rows of either precision.
#[allow(clippy::too_many_arguments)]
#[inline(never)]
pub(super) fn accumulate_point_coupling_range_for<C: PointCrossStorage + ?Sized>(
    sparse: &SparseWorkspaceCore,
    point_hessians: &[PackedPointBlock],
    crosses: &C,
    input: &[f64],
    output: &mut [f64],
    point_start: usize,
    point_end: usize,
    scale: f64,
) {
    if sparse.anchored_six_camera_layout {
        accumulate_anchored_six_point_coupling_range(
            sparse,
            point_hessians,
            crosses,
            input,
            output,
            point_start,
            point_end,
            scale,
        );
        return;
    }
    let runs = sparse.block_runs();
    for (point, point_hessian) in point_hessians
        .iter()
        .enumerate()
        .take(point_end)
        .skip(point_start)
    {
        let range = sparse.point_cross_offsets[point]..sparse.point_cross_offsets[point + 1];
        if range.is_empty() {
            continue;
        }
        let inverse_crosses = crosses.rows(range);
        let mut cache_index = 0;
        let mut inverse_cross_sum = [0.0; 3];
        runs.for_each(
            point,
            |BlockRun {
                 offset, dimension, ..
             }| {
                if dimension == POSE_BLOCK_DIMENSION {
                    accumulate_six_cross_products(
                        inverse_crosses,
                        cache_index,
                        &input[offset..offset + POSE_BLOCK_DIMENSION],
                        &mut inverse_cross_sum,
                    );
                } else {
                    for local in 0..dimension {
                        let inverse_cross = inverse_crosses.row(cache_index + local);
                        for coordinate in 0..3 {
                            inverse_cross_sum[coordinate] +=
                                inverse_cross[coordinate] * input[offset + local];
                        }
                    }
                }
                cache_index += dimension;
            },
        );
        let weighted_sum = point_hessian.multiply(&inverse_cross_sum);
        cache_index = 0;
        runs.for_each(
            point,
            |BlockRun {
                 offset, dimension, ..
             }| {
                if dimension == POSE_BLOCK_DIMENSION {
                    scatter_six_cross_products(
                        inverse_crosses,
                        cache_index,
                        &weighted_sum,
                        &mut output[offset..offset + POSE_BLOCK_DIMENSION],
                        scale,
                    );
                } else {
                    for local in 0..dimension {
                        let inverse_cross = inverse_crosses.row(cache_index + local);
                        output[offset + local] += scale * dot3(&inverse_cross, &weighted_sum);
                    }
                }
                cache_index += dimension;
            },
        );
    }
}

/// [`accumulate_point_coupling_range_for`] for the anchored layout of
/// [`accumulate_anchored_six_point_coupling_range_f64`].
#[allow(clippy::too_many_arguments)]
pub(super) fn accumulate_anchored_six_point_coupling_range<C: PointCrossStorage + ?Sized>(
    sparse: &SparseWorkspaceCore,
    point_hessians: &[PackedPointBlock],
    crosses: &C,
    input: &[f64],
    output: &mut [f64],
    point_start: usize,
    point_end: usize,
    scale: f64,
) {
    for (point, point_hessian) in point_hessians
        .iter()
        .enumerate()
        .take(point_end)
        .skip(point_start)
    {
        let range = sparse.point_cross_offsets[point]..sparse.point_cross_offsets[point + 1];
        if range.is_empty() {
            continue;
        }
        let inverse_crosses = crosses.rows(range);
        let mut cache_index = 0;
        let mut inverse_cross_sum = [0.0; 3];
        for observation in sparse.signature.point_pose_offsets()[point]
            ..sparse.signature.point_pose_offsets()[point + 1]
        {
            let camera = sparse.signature.point_poses()[observation] as usize;
            if camera == 0 {
                continue;
            }
            let offset = (camera - 1) * POSE_BLOCK_DIMENSION;
            accumulate_six_cross_products(
                inverse_crosses,
                cache_index,
                &input[offset..offset + POSE_BLOCK_DIMENSION],
                &mut inverse_cross_sum,
            );
            cache_index += POSE_BLOCK_DIMENSION;
        }
        let weighted_sum = point_hessian.multiply(&inverse_cross_sum);
        cache_index = 0;
        for observation in sparse.signature.point_pose_offsets()[point]
            ..sparse.signature.point_pose_offsets()[point + 1]
        {
            let camera = sparse.signature.point_poses()[observation] as usize;
            if camera == 0 {
                continue;
            }
            let offset = (camera - 1) * POSE_BLOCK_DIMENSION;
            scatter_six_cross_products(
                inverse_crosses,
                cache_index,
                &weighted_sum,
                &mut output[offset..offset + POSE_BLOCK_DIMENSION],
                scale,
            );
            cache_index += POSE_BLOCK_DIMENSION;
        }
        debug_assert_eq!(cache_index, inverse_crosses.len());
    }
}

/// [`accumulate_six_cross_products_f64`] over rows of either precision, from row `start`.
#[inline(always)]
pub(super) fn accumulate_six_cross_products<C: PointCrossRows>(
    crosses: C,
    start: usize,
    input: &[f64],
    output: &mut [f64; 3],
) {
    for (local, &value) in input.iter().take(POSE_BLOCK_DIMENSION).enumerate() {
        let cross = crosses.row(start + local);
        output[0] += cross[0] * value;
        output[1] += cross[1] * value;
        output[2] += cross[2] * value;
    }
}

/// [`scatter_six_cross_products_f64`] over rows of either precision, from row `start`.
#[inline(always)]
pub(super) fn scatter_six_cross_products<C: PointCrossRows>(
    crosses: C,
    start: usize,
    input: &[f64; 3],
    output: &mut [f64],
    scale: f64,
) {
    for (local, value) in output.iter_mut().take(POSE_BLOCK_DIMENSION).enumerate() {
        *value += scale * dot3(&crosses.row(start + local), input);
    }
}

/// Write `B input + coupling_scale Σ partials` to `output`, each coordinate summing its shards'
/// partial products in shard order.
///
/// The work splits into ranges of at most `leaf_blocks` blocks run through [`join`], each
/// writing its own coordinates: the block rows first, then the partials. Every coordinate sees
/// the same operations in the same order at any split, so the bits do not depend on the pool
/// width.
pub(super) fn reduce_point_major_outputs(
    blocks: ReducedBlocks<'_>,
    partial_outputs: &[f64],
    dimension: usize,
    input: &[f64],
    output: &mut [f64],
    coupling_scale: f64,
    leaf_blocks: usize,
) {
    debug_assert_eq!(output.len(), dimension);
    reduce_block_range(
        blocks,
        partial_outputs,
        dimension,
        input,
        0..blocks.blocks.len(),
        0,
        output,
        coupling_scale,
        leaf_blocks,
    );
}

#[allow(clippy::too_many_arguments)]
fn reduce_block_range(
    blocks: ReducedBlocks<'_>,
    partial_outputs: &[f64],
    dimension: usize,
    input: &[f64],
    range: std::ops::Range<usize>,
    parameter_start: usize,
    output: &mut [f64],
    coupling_scale: f64,
    leaf_blocks: usize,
) {
    if range.len() > leaf_blocks.max(1) {
        let middle = range.start + range.len() / 2;
        let split = blocks.offsets[middle];
        let (left, right) = output.split_at_mut(split - parameter_start);
        join(
            || {
                reduce_block_range(
                    blocks,
                    partial_outputs,
                    dimension,
                    input,
                    range.start..middle,
                    parameter_start,
                    left,
                    coupling_scale,
                    leaf_blocks,
                );
            },
            || {
                reduce_block_range(
                    blocks,
                    partial_outputs,
                    dimension,
                    input,
                    middle..range.end,
                    split,
                    right,
                    coupling_scale,
                    leaf_blocks,
                );
            },
        );
        return;
    }
    blocks.apply_range(range, parameter_start, input, output);
    for (parameter, target) in (parameter_start..).zip(output.iter_mut()) {
        let coupling: f64 = partial_outputs
            .chunks(dimension)
            .map(|partial| partial[parameter])
            .sum();
        *target += coupling_scale * coupling;
    }
}

/// Write the fused product `S input` to `output`, every point in order.
pub(super) fn apply_reduced_system(
    sparse: &SparseWorkspaceCore,
    blocks: ReducedBlocks<'_>,
    point_hessians: &[PackedPointBlock],
    input: &[f64],
    output: &mut [f64],
) {
    blocks.apply(input, output);
    accumulate_point_coupling_range::<false>(
        sparse,
        point_hessians,
        input,
        output,
        0,
        sparse.signature.point_count(),
        -1.0,
    );
}

/// Add each point's coupling within every block, `W_b V̂⁻¹ W_bᵀ`, for points
/// `point_start..point_end` to `output`; false when a point's rows do not match its runs.
#[allow(clippy::too_many_arguments)]
pub(super) fn accumulate_diagonal_coupling_range<C: PointCrossStorage + ?Sized>(
    sparse: &SparseWorkspaceCore,
    point_hessians: &[PackedPointBlock],
    crosses: &C,
    output: &mut [PackedBlock],
    point_start: usize,
    point_end: usize,
) -> bool {
    let runs = sparse.block_runs();
    for (point, point_hessian) in point_hessians
        .iter()
        .enumerate()
        .take(point_end)
        .skip(point_start)
    {
        let range = sparse.point_cross_offsets[point]..sparse.point_cross_offsets[point + 1];
        if range.is_empty() {
            continue;
        }
        let inverse_crosses = crosses.rows(range);
        let mut cache_index = 0;
        let mut matches = true;
        runs.for_each(
            point,
            |BlockRun {
                 block, dimension, ..
             }| {
                matches &= cache_index + dimension <= inverse_crosses.len();
                if !matches {
                    return;
                }
                for row in 0..dimension {
                    let left = inverse_crosses.row(cache_index + row);
                    for column in 0..=row {
                        let right = inverse_crosses.row(cache_index + column);
                        output[block].add(row, column, point_hessian.bilinear(&left, &right));
                    }
                }
                cache_index += dimension;
            },
        );
        if !matches || cache_index != inverse_crosses.len() {
            return false;
        }
    }
    true
}

/// Return whether every value of `blocks` is finite.
pub(super) fn blocks_are_finite(blocks: &[PackedBlock]) -> bool {
    blocks
        .iter()
        .all(|block| block.values.iter().all(|value| value.is_finite()))
}
