// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Reduced-system sparsity, scalar scatter, and its symbolic Cholesky analysis.

use std::collections::BTreeSet;

use crate::numerics::sparse::{SparseCholesky, SymmetricPattern};

use crate::kernel::multi_view::MultiViewBundleAdjustmentError;
use crate::kernel::multi_view::model::ObservationModel;
use crate::kernel::multi_view::sparse::api::SparseBundleAdjustmentError;

use super::SparseWorkspaceCore;
use super::topology::{RowGroups, SelfCalibrationSignature};

pub(in crate::kernel::multi_view::sparse) struct SparseScatter {
    parameter_blocks: Vec<u32>,
    parameter_locals: Vec<u8>,
    block_dimensions: Vec<u8>,
    block_value_offsets: Vec<usize>,
    block_col_ptr: Vec<usize>,
    block_rows: Vec<u32>,
    edge_start_ptr: Vec<usize>,
    column_starts: Vec<usize>,
}

impl SparseScatter {
    pub(super) fn empty() -> Self {
        Self {
            parameter_blocks: Vec::new(),
            parameter_locals: Vec::new(),
            block_dimensions: Vec::new(),
            block_value_offsets: vec![0],
            block_col_ptr: Vec::new(),
            block_rows: Vec::new(),
            edge_start_ptr: Vec::new(),
            column_starts: Vec::new(),
        }
    }

    #[cfg(feature = "unstable-internals")]
    pub(super) fn capacity_bytes(&self) -> usize {
        self.parameter_blocks.capacity() * std::mem::size_of::<u32>()
            + self.parameter_locals.capacity() * std::mem::size_of::<u8>()
            + self.block_dimensions.capacity() * std::mem::size_of::<u8>()
            + (self.block_value_offsets.capacity()
                + self.block_col_ptr.capacity()
                + self.edge_start_ptr.capacity()
                + self.column_starts.capacity())
                * std::mem::size_of::<usize>()
            + self.block_rows.capacity() * std::mem::size_of::<u32>()
    }

    pub(in crate::kernel::multi_view::sparse) fn try_new(
        pattern: &SymmetricPattern,
        block_offsets: &[usize],
        block_dimensions: &[usize],
    ) -> Result<Self, SparseBundleAdjustmentError> {
        let column_pointers = pattern.column_pointers();
        let row_indices = pattern.row_indices();
        let dimension = pattern.dimension();
        let mut parameter_blocks = vec![0u32; dimension];
        let mut parameter_locals = vec![0u8; dimension];
        let compact_block_dimensions = block_dimensions
            .iter()
            .map(|&dimension| {
                u8::try_from(dimension)
                    .map_err(|_| SparseBundleAdjustmentError::RetainedSchurIndexCapacityOverflow)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut block_value_offsets = Vec::with_capacity(block_offsets.len() + 1);
        for &offset in block_offsets {
            block_value_offsets.push(column_pointers[offset]);
        }
        block_value_offsets.push(row_indices.len());
        for (block, (&offset, &block_dimension)) in
            block_offsets.iter().zip(block_dimensions).enumerate()
        {
            let block = u32::try_from(block)
                .map_err(|_| SparseBundleAdjustmentError::RetainedSchurIndexCapacityOverflow)?;
            for local in 0..block_dimension {
                parameter_blocks[offset + local] = block;
                parameter_locals[offset + local] = u8::try_from(local)
                    .map_err(|_| SparseBundleAdjustmentError::RetainedSchurIndexCapacityOverflow)?;
            }
        }

        let mut block_col_ptr = Vec::with_capacity(block_offsets.len() + 1);
        let mut block_rows = Vec::new();
        let mut edge_start_ptr = vec![0usize];
        let mut column_starts = Vec::new();
        block_col_ptr.push(0);
        for (column_block, (&column_offset, &column_dimension)) in
            block_offsets.iter().zip(block_dimensions).enumerate()
        {
            if column_dimension > 0 {
                let scalar_range =
                    column_pointers[column_offset]..column_pointers[column_offset + 1];
                let mut previous = None;
                for &row in &row_indices[scalar_range] {
                    let row_block = parameter_blocks[row] as usize;
                    if previous == Some(row_block) {
                        continue;
                    }
                    previous = Some(row_block);
                    block_rows.push(u32::try_from(row_block).map_err(|_| {
                        SparseBundleAdjustmentError::RetainedSchurIndexCapacityOverflow
                    })?);
                    let row_offset = block_offsets[row_block];
                    for column_local in 0..column_dimension {
                        let column = column_offset + column_local;
                        let row = if row_block == column_block {
                            column
                        } else {
                            row_offset
                        };
                        let range = column_pointers[column]..column_pointers[column + 1];
                        let local = row_indices[range.clone()]
                            .binary_search(&row)
                            .map_err(|_| SparseBundleAdjustmentError::SymbolicFactorization)?;
                        column_starts.push(range.start + local);
                    }
                    edge_start_ptr.push(column_starts.len());
                }
            }
            block_col_ptr.push(block_rows.len());
        }
        Ok(Self {
            parameter_blocks,
            parameter_locals,
            block_dimensions: compact_block_dimensions,
            block_value_offsets,
            block_col_ptr,
            block_rows,
            edge_start_ptr,
            column_starts,
        })
    }

    pub(in crate::kernel::multi_view::sparse) fn block_count(&self) -> usize {
        self.block_dimensions.len()
    }

    pub(in crate::kernel::multi_view::sparse) fn block_dimension(
        &self,
        block: usize,
    ) -> Option<usize> {
        self.block_dimensions.get(block).copied().map(usize::from)
    }

    pub(in crate::kernel::multi_view::sparse) fn parameter_location(
        &self,
        parameter: usize,
    ) -> Option<(usize, usize)> {
        Some((
            *self.parameter_blocks.get(parameter)? as usize,
            *self.parameter_locals.get(parameter)? as usize,
        ))
    }

    /// Block and first local index of a run of consecutive parameters, when
    /// the whole run lies inside one block.
    #[inline]
    pub(in crate::kernel::multi_view::sparse) fn parameter_run_location(
        &self,
        run: &[usize],
    ) -> Option<(usize, usize)> {
        let (&first, &last) = (run.first()?, run.last()?);
        debug_assert!(run.windows(2).all(|pair| pair[1] == pair[0] + 1));
        let (block, local) = self.parameter_location(first)?;
        (self.parameter_location(last)? == (block, local + run.len() - 1)).then_some((block, local))
    }

    pub(in crate::kernel::multi_view::sparse) fn block_column_value_span(
        &self,
        block: usize,
    ) -> Option<std::ops::Range<usize>> {
        Some(
            *self.block_value_offsets.get(block)?
                ..*self.block_value_offsets.get(block.checked_add(1)?)?,
        )
    }

    /// Scalar-column starts for one lower-triangular block edge.
    ///
    /// Each returned position addresses the first stored row of the edge in
    /// the corresponding scalar column. Diagonal edges therefore start at
    /// the scalar diagonal, while off-diagonal edges start at row-local zero.
    pub(in crate::kernel::multi_view::sparse) fn block_edge_column_starts(
        &self,
        row_block: usize,
        column_block: usize,
    ) -> Option<&[usize]> {
        if row_block < column_block {
            return None;
        }
        let range = *self.block_col_ptr.get(column_block)?
            ..*self.block_col_ptr.get(column_block.checked_add(1)?)?;
        let edge_local = self
            .block_rows
            .get(range.clone())?
            .binary_search(&u32::try_from(row_block).ok()?)
            .ok()?;
        let edge = range.start + edge_local;
        let starts =
            *self.edge_start_ptr.get(edge)?..*self.edge_start_ptr.get(edge.checked_add(1)?)?;
        self.column_starts.get(starts)
    }

    /// Row blocks of every stored edge of one block column, ascending from its
    /// diagonal, and the scalar-column starts of those edges in the same
    /// order: one start per scalar column of the block for each edge.
    pub(in crate::kernel::multi_view::sparse) fn block_column_edges(
        &self,
        column_block: usize,
    ) -> Option<(&[u32], &[usize])> {
        let edges = *self.block_col_ptr.get(column_block)?
            ..*self.block_col_ptr.get(column_block.checked_add(1)?)?;
        let starts = *self.edge_start_ptr.get(edges.start)?..*self.edge_start_ptr.get(edges.end)?;
        Some((self.block_rows.get(edges)?, self.column_starts.get(starts)?))
    }

    #[inline]
    pub(in crate::kernel::multi_view::sparse) fn position(
        &self,
        row: usize,
        column: usize,
    ) -> Option<usize> {
        let (row, column) = if row >= column {
            (row, column)
        } else {
            (column, row)
        };
        let row_block = *self.parameter_blocks.get(row)? as usize;
        let column_block = *self.parameter_blocks.get(column)? as usize;
        let range = self.block_col_ptr[column_block]..self.block_col_ptr[column_block + 1];
        let edge_local = self.block_rows[range.clone()]
            .binary_search(&(row_block as u32))
            .ok()?;
        let edge = range.start + edge_local;
        let column_local = self.parameter_locals[column] as usize;
        let row_local = self.parameter_locals[row] as usize;
        let start = self.column_starts[self.edge_start_ptr[edge] + column_local];
        Some(
            start
                + if row_block == column_block {
                    row_local.checked_sub(column_local)?
                } else {
                    row_local
                },
        )
    }
}

/// Analyze the reduced pattern of a `dimension`-wide system whose blocks start at
/// `block_offsets` and whose block columns are `block_columns`: its scalar scatter and its
/// symbolic Cholesky factor, without numeric storage; a large system with a nearly dense factor
/// is factored as dense tiles in parallel ([`SparseCholesky::analyze_tiled`]). Nothing is kept
/// when either fails.
pub(super) fn analyze_reduced_pattern(
    dimension: usize,
    block_columns: &[Vec<usize>],
    block_offsets: &[usize],
    block_dimensions: &[usize],
) -> Result<(SparseCholesky, SparseScatter), SparseBundleAdjustmentError> {
    let (column_pointers, row_indices) =
        reduced_pattern(block_columns, dimension, block_offsets, block_dimensions);
    let pattern = SymmetricPattern::new(dimension, column_pointers, row_indices)
        .ok_or(SparseBundleAdjustmentError::SymbolicFactorization)?;
    let scatter = SparseScatter::try_new(&pattern, block_offsets, block_dimensions)?;
    let cholesky = SparseCholesky::analyze_tiled(pattern)
        .ok_or(SparseBundleAdjustmentError::SymbolicFactorization)?;
    Ok((cholesky, scatter))
}

/// Analyze the reduced pattern of `core`, whose rows see through the intrinsic groups of
/// `grouping` (none for calibrated cameras), and keep it with its entry count.
pub(super) fn analyze_direct_pattern(
    core: &mut SparseWorkspaceCore,
    grouping: Option<&SelfCalibrationSignature>,
) -> Result<(), SparseBundleAdjustmentError> {
    let (camera_to_group, view_rows) = pattern_groups(grouping, core.signature.point_offsets());
    let block_columns = reduced_block_columns(
        core.signature.point_pose_offsets(),
        core.signature.point_poses(),
        camera_to_group,
        view_rows,
        core.layout.camera_dimensions(),
        core.layout.intrinsic_dimensions(),
        core.signature.fixed_points(),
    );
    let block_offsets = [
        core.layout.camera_offsets(),
        core.layout.intrinsic_offsets(),
    ]
    .concat();
    let block_dimensions = [
        core.layout.camera_dimensions(),
        core.layout.intrinsic_dimensions(),
    ]
    .concat();
    let reduced_nonzero_count = reduced_nonzero_count(&block_columns, &block_dimensions);
    let (cholesky, scatter) = analyze_reduced_pattern(
        core.layout.dimension(),
        &block_columns,
        &block_offsets,
        &block_dimensions,
    )?;
    core.reduced_nonzero_count = reduced_nonzero_count;
    core.cholesky = Some(cholesky);
    core.scatter = scatter;
    Ok(())
}

/// Where each point's cross rows start, over its observing cameras' pose blocks and the free
/// blocks of their intrinsic groups, each counted once; and the number of free blocks the
/// points reference, summed over the points. Fixed points have no row.
pub(super) fn point_cross_offsets(
    model: ObservationModel<'_>,
    point_count: usize,
    camera_dimensions: &[usize],
    intrinsic_dimensions: &[usize],
    fixed_points: &[bool],
) -> Result<(Vec<usize>, usize), MultiViewBundleAdjustmentError> {
    let camera_count = camera_dimensions.len();
    let mut offsets = Vec::with_capacity(point_count + 1);
    let mut marks = vec![false; camera_count + intrinsic_dimensions.len()];
    let mut touched = Vec::new();
    let mut count = 0usize;
    let mut active_block_references = 0usize;
    offsets.push(0);
    for point in 0..point_count {
        touched.clear();
        if fixed_points.is_empty() || !fixed_points[point] {
            for observation in model.offsets()[point]..model.offsets()[point + 1] {
                let camera = model.camera(observation);
                let blocks = [Some((camera, camera_dimensions[camera]))]
                    .into_iter()
                    .chain([model
                        .observation_group(observation)
                        .map(|group| (camera_count + group, intrinsic_dimensions[group]))]);
                for (block, dimension) in blocks.flatten() {
                    if dimension == 0 || marks[block] {
                        continue;
                    }
                    marks[block] = true;
                    touched.push(block);
                    active_block_references = active_block_references
                        .checked_add(1)
                        .ok_or(MultiViewBundleAdjustmentError::CameraCapacityOverflow)?;
                    count = count
                        .checked_add(dimension)
                        .ok_or(MultiViewBundleAdjustmentError::CameraCapacityOverflow)?;
                }
            }
        }
        for &block in &touched {
            marks[block] = false;
        }
        offsets.push(count);
    }
    Ok((offsets, active_block_references))
}

/// The rows of a self-calibrating topology whose rows name views: the rows of each point, the
/// view each row names, and the distinct `(camera, group)` pairs the rows see through.
#[derive(Clone, Copy)]
pub(super) struct ViewRows<'a> {
    pub(super) observation_offsets: &'a [usize],
    pub(super) observation_views: &'a [u32],
    pub(super) camera_group_pairs: &'a [(usize, usize)],
}

/// The group table and, when rows name views, the rows of `grouping` for the reduced pattern,
/// with `observation_offsets` the rows of each point; no groups for calibrated cameras.
pub(super) fn pattern_groups<'a>(
    grouping: Option<&'a SelfCalibrationSignature>,
    observation_offsets: &'a [usize],
) -> (&'a [usize], Option<ViewRows<'a>>) {
    match grouping.map(SelfCalibrationSignature::row_groups) {
        None => (&[], None),
        Some(RowGroups::PerCamera(camera_to_group)) => (camera_to_group, None),
        Some(RowGroups::PerView {
            observation_views,
            view_groups,
        }) => (
            view_groups,
            grouping.map(|grouping| ViewRows {
                observation_offsets,
                observation_views,
                camera_group_pairs: grouping.camera_group_pairs(),
            }),
        ),
    }
}

/// The block columns of the reduced pattern: for each pose block, then each intrinsic-group
/// block, the ascending blocks of its lower triangle, itself included when it has free
/// coordinates.
///
/// A free point couples every pair of free blocks it observes through. A fixed point couples
/// only each observing camera with its intrinsic group. A calibrated topology passes no groups.
/// With `view_rows`, `camera_to_group` holds each view's group, every `(camera, group)` pair a
/// row sees through is coupled, and a free point's groups are its rows'.
pub(super) fn reduced_block_columns(
    point_offsets: &[usize],
    observation_cameras: &[u32],
    camera_to_group: &[usize],
    view_rows: Option<ViewRows<'_>>,
    camera_dimensions: &[usize],
    intrinsic_dimensions: &[usize],
    fixed_points: &[bool],
) -> Vec<Vec<usize>> {
    const MAX_BITMAP_BYTES: usize = 256 * 1024 * 1024;

    reduced_block_columns_with_bitmap_limit(
        point_offsets,
        observation_cameras,
        camera_to_group,
        view_rows,
        camera_dimensions,
        intrinsic_dimensions,
        fixed_points,
        MAX_BITMAP_BYTES,
    )
}

/// [`reduced_block_columns`] with a bitmap of at most `maximum_bitmap_bytes`, beyond which the
/// columns are ordered sets.
#[allow(clippy::too_many_arguments)]
pub(super) fn reduced_block_columns_with_bitmap_limit(
    point_offsets: &[usize],
    observation_cameras: &[u32],
    camera_to_group: &[usize],
    view_rows: Option<ViewRows<'_>>,
    camera_dimensions: &[usize],
    intrinsic_dimensions: &[usize],
    fixed_points: &[bool],
    maximum_bitmap_bytes: usize,
) -> Vec<Vec<usize>> {
    let camera_count = camera_dimensions.len();
    let block_count = camera_count + intrinsic_dimensions.len();
    let words_per_column = block_count.div_ceil(u64::BITS as usize);
    let mut columns = match block_count
        .checked_mul(words_per_column)
        .filter(|&len| len <= maximum_bitmap_bytes / std::mem::size_of::<u64>())
    {
        Some(bitmap_len) => BlockColumns::Bitmap {
            bits: vec![0u64; bitmap_len],
            words_per_column,
        },
        // Build the visibility graph at block granularity. Expanding every observation pair
        // directly to scalar parameters performs up to 36 identical ordered-set insertions for
        // each 6x6 block and dominates setup on multi-million-observation scenes.
        None => BlockColumns::Sets(vec![BTreeSet::new(); block_count]),
    };
    let group = |camera: usize| {
        camera_to_group
            .get(camera)
            .map(|&group| (camera_count + group, intrinsic_dimensions[group]))
    };
    for (camera, &dimension) in camera_dimensions.iter().enumerate() {
        if dimension > 0 {
            columns.insert(camera, camera);
        }
    }
    for (group, &dimension) in intrinsic_dimensions.iter().enumerate() {
        if dimension > 0 {
            columns.insert(camera_count + group, camera_count + group);
        }
    }
    // Rows that name views couple every pair they see through, fixed points' rows included.
    if let Some(rows) = view_rows {
        for &(camera, group) in rows.camera_group_pairs {
            if camera_dimensions[camera] > 0 && intrinsic_dimensions[group] > 0 {
                columns.insert(camera, camera_count + group);
            }
        }
    }
    let mut active_blocks = Vec::new();
    for point in 0..point_offsets.len().saturating_sub(1) {
        let cameras = &observation_cameras[point_offsets[point]..point_offsets[point + 1]];
        if !fixed_points.is_empty() && fixed_points[point] {
            if view_rows.is_some() {
                continue;
            }
            for &camera in cameras {
                let camera = camera as usize;
                if let Some((group_block, group_dimension)) = group(camera)
                    && camera_dimensions[camera] > 0
                    && group_dimension > 0
                {
                    columns.insert(camera, group_block);
                }
            }
            continue;
        }
        active_blocks.clear();
        for &camera in cameras {
            let camera = camera as usize;
            if camera_dimensions[camera] > 0 {
                active_blocks.push(camera);
            }
            if view_rows.is_none()
                && let Some((group_block, group_dimension)) = group(camera)
                && group_dimension > 0
            {
                active_blocks.push(group_block);
            }
        }
        if let Some(rows) = view_rows {
            let point_rows = rows.observation_offsets[point]..rows.observation_offsets[point + 1];
            for &view in &rows.observation_views[point_rows] {
                if let Some((group_block, group_dimension)) = group(view as usize)
                    && group_dimension > 0
                {
                    active_blocks.push(group_block);
                }
            }
        }
        active_blocks.sort_unstable();
        active_blocks.dedup();
        for (right_index, &row_block) in active_blocks.iter().enumerate() {
            for &column_block in &active_blocks[..=right_index] {
                columns.insert(column_block, row_block);
            }
        }
    }
    columns.into_rows(block_count)
}

/// The lower-triangle block rows of every block column, as a bitmap or as ordered sets.
enum BlockColumns {
    Bitmap {
        bits: Vec<u64>,
        words_per_column: usize,
    },
    Sets(Vec<BTreeSet<usize>>),
}

impl BlockColumns {
    fn insert(&mut self, column: usize, row: usize) {
        match self {
            Self::Bitmap {
                bits,
                words_per_column,
            } => {
                let word = column * *words_per_column + row / u64::BITS as usize;
                bits[word] |= 1 << (row % u64::BITS as usize);
            }
            Self::Sets(sets) => {
                sets[column].insert(row);
            }
        }
    }

    /// The ascending rows of each of the `block_count` columns.
    fn into_rows(self, block_count: usize) -> Vec<Vec<usize>> {
        match self {
            Self::Bitmap {
                bits,
                words_per_column,
            } => (0..block_count)
                .map(|column| {
                    let mut rows = Vec::new();
                    let start = column * words_per_column;
                    for (word_index, &source) in
                        bits[start..start + words_per_column].iter().enumerate()
                    {
                        let mut word = source;
                        while word != 0 {
                            let row =
                                word_index * u64::BITS as usize + word.trailing_zeros() as usize;
                            if row < block_count {
                                rows.push(row);
                            }
                            word &= word - 1;
                        }
                    }
                    rows
                })
                .collect(),
            Self::Sets(sets) => sets
                .into_iter()
                .map(|set| set.into_iter().collect())
                .collect(),
        }
    }
}

/// The scalar entries of the lower triangle of the pattern `block_columns` describes.
pub(super) fn reduced_nonzero_count(block_columns: &[Vec<usize>], dimensions: &[usize]) -> usize {
    block_columns
        .iter()
        .enumerate()
        .map(|(column_block, row_blocks)| {
            (0..dimensions[column_block])
                .map(|column_local| {
                    row_blocks
                        .iter()
                        .map(|&row_block| {
                            dimensions[row_block]
                                - usize::from(row_block == column_block) * column_local
                        })
                        .sum::<usize>()
                })
                .sum::<usize>()
        })
        .sum()
}

/// The scalar lower-triangle pattern `(column_pointers, row_indices)` of the `dimension`-wide
/// system whose block columns are `block_columns`.
pub(super) fn reduced_pattern(
    block_columns: &[Vec<usize>],
    dimension: usize,
    offsets: &[usize],
    dimensions: &[usize],
) -> (Vec<usize>, Vec<usize>) {
    let mut col_ptr = Vec::with_capacity(dimension + 1);
    let mut row_idx = Vec::new();
    col_ptr.push(0);
    for (column_block, row_blocks) in block_columns.iter().enumerate() {
        for column_local in 0..dimensions[column_block] {
            for &row_block in row_blocks {
                let row_local_start = if row_block == column_block {
                    column_local
                } else {
                    0
                };
                row_idx.extend(
                    offsets[row_block] + row_local_start
                        ..offsets[row_block] + dimensions[row_block],
                );
            }
            col_ptr.push(row_idx.len());
        }
    }
    debug_assert_eq!(col_ptr.len(), dimension + 1);
    (col_ptr, row_idx)
}
