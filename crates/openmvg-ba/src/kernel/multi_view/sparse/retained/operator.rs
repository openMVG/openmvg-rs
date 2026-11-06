// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Retained block algebra and fused point-coupling kernels.

use super::*;

pub(super) fn rejected(terms: usize, relative_residual: Option<f64>) -> SchurAttempt {
    SchurAttempt::Rejected(RejectedSchurSolve {
        terms,
        relative_residual,
    })
}

pub(super) type BlockFactor = PackedCameraBlockFactor<POSE_BLOCK_DIMENSION, PACKED_BLOCK_STORAGE>;

/// The retained reduced-system blocks without the point coupling: one block per pose and per
/// intrinsic group, the pose-to-intrinsic edges, and where each block sits.
#[derive(Clone, Copy)]
pub(super) struct ReducedBlocks<'a> {
    pub(super) blocks: &'a [PackedBlock],
    pub(super) edges: &'a [PoseIntrinsicEdge],
    pub(super) offsets: &'a [usize],
    pub(super) dimensions: &'a [usize],
}

impl ReducedBlocks<'_> {
    /// Write `B input` to `output`, with `B` the blocks and edges.
    pub(super) fn apply(self, input: &[f64], output: &mut [f64]) {
        output.fill(0.0);
        for (block, (&offset, &dimension)) in self
            .blocks
            .iter()
            .zip(self.offsets.iter().zip(self.dimensions))
        {
            block.multiply_add(
                &input[offset..offset + dimension],
                &mut output[offset..offset + dimension],
                dimension,
            );
        }
        for edge in self.edges {
            let pose_offset = self.offsets[edge.pose_block];
            let intrinsic_offset = self.offsets[edge.intrinsic_block];
            let pose_dimension = self.dimensions[edge.pose_block];
            let intrinsic_dimension = self.dimensions[edge.intrinsic_block];
            for pose_local in 0..pose_dimension {
                for intrinsic_local in 0..intrinsic_dimension {
                    let value = edge.values[pose_local * 3 + intrinsic_local];
                    output[pose_offset + pose_local] +=
                        value * input[intrinsic_offset + intrinsic_local];
                    output[intrinsic_offset + intrinsic_local] +=
                        value * input[pose_offset + pose_local];
                }
            }
        }
    }
}

/// Solve every block of the block-Jacobi preconditioner.
pub(super) fn solve_blocks(
    factors: &[BlockFactor],
    offsets: &[usize],
    dimensions: &[usize],
    right: &[f64],
    solution: &mut [f64],
) {
    solution.fill(0.0);
    for (block, (&offset, &dimension)) in offsets.iter().zip(dimensions).enumerate() {
        if dimension > 0 {
            factors[block].solve(
                &right[offset..offset + dimension],
                &mut solution[offset..offset + dimension],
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

/// Write `blocks input + coupling_scale * sum of the partial couplings` to `output`: every
/// parameter sums its shards' partial products in shard order.
pub(super) fn reduce_point_major_outputs(
    blocks: Option<ReducedBlocks<'_>>,
    partial_outputs: &[f64],
    dimension: usize,
    input: &[f64],
    output: &mut [f64],
    coupling_scale: f64,
) {
    match blocks {
        Some(blocks) => blocks.apply(input, output),
        None => output.fill(0.0),
    }
    for (parameter, target) in output.iter_mut().enumerate().take(dimension) {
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
