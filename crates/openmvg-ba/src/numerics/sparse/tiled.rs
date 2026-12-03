// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Dense tiled Cholesky factorization whose bits do not depend on the thread count.
//!
//! The lower triangle is stored as square tiles of a constant size, those of the last tile row and
//! column only partly used, and factored by the right-looking tile algorithm. Within a step every
//! tile is written by one task with single-threaded dense kernels, and a tile receives its updates
//! in the order of the steps, so every floating-point operation happens in the same order whatever
//! the number of threads sharing the tasks.
//!
//! ```text
//! values (lower triangle) -> tiles A_ij, i >= j                    one task per tile
//! for k in 0..t:  A_kk = L_kk L_kkᵀ                                 one task
//!                 L_ik = A_ik L_kk⁻ᵀ               for i > k        one task per tile
//!                 A_ij = A_ij - L_ik L_jkᵀ         for i >= j > k   one task per tile
//! solve: L y = b then Lᵀ x = y, tile by tile on one thread
//! ```
//!
//! # References
//!
//! - A. Buttari, J. Langou, J. Kurzak, J. Dongarra. "A class of parallel tiled linear algebra
//!   algorithms for multicore architectures." Parallel Computing 35(1), 2009, pp. 38-53.
//!   DOI 10.1016/j.parco.2008.10.002.

use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::cholesky::llt::factor::{cholesky_in_place, cholesky_in_place_scratch};
use faer::linalg::matmul::matmul;
use faer::linalg::matmul::triangular::{self, BlockStructure};
use faer::linalg::triangular_solve::{
    solve_lower_triangular_in_place, solve_upper_triangular_in_place,
};
use faer::prelude::{Reborrow, ReborrowMut};
use faer::{Accum, MatMut, MatRef, Par};

/// Rows and columns of a tile. It is a constant because the tiling fixes the order of every
/// floating-point operation.
pub(super) const TILE: usize = 128;
const TILE_VALUES: usize = TILE * TILE;
/// Entries of slack that let the tiles start on a 64-byte boundary.
const ALIGNMENT_SLACK: usize = 8;

/// The tiled lower Cholesky factor of a dense symmetric matrix, with its storage.
pub(super) struct TiledCholesky {
    dimension: usize,
    /// Tiles per side.
    tiles: usize,
    /// The lower tiles, tile column after tile column, each column-major, starting at `offset`.
    storage: Vec<f64>,
    offset: usize,
    scratch: MemBuffer,
}

/// Index of the first tile of tile column `column`.
const fn column_start(tiles: usize, column: usize) -> usize {
    column * tiles - column * column.saturating_sub(1) / 2
}

/// Index of the tile at tile row `row` and tile column `column`, `row >= column`.
const fn tile_index(tiles: usize, row: usize, column: usize) -> usize {
    column_start(tiles, column) + row - column
}

/// Tile row and column of the tile `index`, searching from tile column `first_column`.
fn coordinates(tiles: usize, first_column: usize, index: usize) -> (usize, usize) {
    let mut column = first_column;
    while column + 1 < tiles && column_start(tiles, column + 1) <= index {
        column += 1;
    }
    (column + index - column_start(tiles, column), column)
}

/// The `rows x columns` corner of tile `index`: the tiles of the last tile row and column hold
/// fewer than [`TILE`] rows or columns of the matrix.
fn tile(tiles: &[f64], index: usize, rows: usize, columns: usize) -> MatRef<'_, f64> {
    MatRef::from_column_major_slice_with_stride(
        &tiles[index * TILE_VALUES..(index + 1) * TILE_VALUES],
        rows,
        columns,
        TILE,
    )
}

fn tile_mut(tile: &mut [f64], rows: usize, columns: usize) -> MatMut<'_, f64> {
    MatMut::from_column_major_slice_with_stride_mut(tile, rows, columns, TILE)
}

/// Run `operation` on every tile of `tiles` with its position, one task per tile.
fn for_each_tile(tiles: &mut [f64], operation: impl Fn(usize, &mut [f64]) + Send + Sync) {
    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        tiles
            .par_chunks_exact_mut(TILE_VALUES)
            .enumerate()
            .with_max_len(1)
            .for_each(|(index, tile)| operation(index, tile));
    }
    #[cfg(not(feature = "parallel"))]
    tiles
        .as_chunks_mut::<TILE_VALUES>()
        .0
        .iter_mut()
        .enumerate()
        .for_each(|(index, tile)| operation(index, tile));
}

/// Rows, columns and depth of the product [`warm_up_workers`] runs: above the 16³ entries
/// from which faer's dense kernels pack their operands, and at most 48 rows, the shape that packs
/// the most.
const WARM_UP: usize = 32;

/// Run one [`WARM_UP`]-wide product on the calling thread and on every worker of the current Rayon
/// pool. faer's dense kernels keep a packing buffer per thread, allocated on its first large
/// product; the tiles spread over the workers, and a solve run on a workspace's own pool may run
/// on any of its workers, so without this a worker could multiply for the first time, and
/// allocate, in a later factorization.
pub(crate) fn warm_up_workers() {
    let multiply = || {
        let operand = [0.0; WARM_UP * WARM_UP];
        let mut product = [0.0; WARM_UP * WARM_UP];
        matmul(
            MatMut::from_column_major_slice_mut(&mut product, WARM_UP, WARM_UP),
            Accum::Replace,
            MatRef::from_column_major_slice(&operand, WARM_UP, WARM_UP),
            MatRef::from_column_major_slice(&operand, WARM_UP, WARM_UP),
            1.0,
            Par::Seq,
        );
        std::hint::black_box(&product);
    };
    multiply();
    #[cfg(feature = "parallel")]
    rayon::broadcast(|_| multiply());
}

fn zeroed(length: usize) -> Option<Vec<f64>> {
    let mut values = Vec::new();
    values.try_reserve_exact(length).ok()?;
    values.resize(length, 0.0);
    Some(values)
}

impl TiledCholesky {
    /// Storage for a `dimension`-wide matrix, with faer's packing buffers filled on the calling
    /// thread and every worker of the current pool; `None` when an allocation fails.
    pub(super) fn try_new(dimension: usize) -> Option<Self> {
        let tiles = dimension.div_ceil(TILE);
        let values = tiles
            .checked_mul(tiles + 1)?
            .checked_div(2)?
            .checked_mul(TILE_VALUES)?;
        let storage = zeroed(values.checked_add(ALIGNMENT_SLACK)?)?;
        // The alignment only helps speed, so tiles that cannot be aligned start at the front.
        let offset = match storage.as_ptr().align_offset(64) {
            offset if offset <= ALIGNMENT_SLACK => offset,
            _ => 0,
        };
        let scratch = MemBuffer::try_new(cholesky_in_place_scratch::<f64>(
            TILE,
            Par::Seq,
            Default::default(),
        ))
        .ok()?;
        warm_up_workers();
        Some(Self {
            dimension,
            tiles,
            storage,
            offset,
            scratch,
        })
    }

    /// Values the tiles of a `dimension`-wide matrix hold.
    pub(super) const fn value_count(dimension: usize) -> usize {
        let tiles = dimension.div_ceil(TILE);
        column_start(tiles, tiles) * TILE_VALUES
    }

    /// Bytes held by the tiles and the scratch.
    pub(super) fn bytes(&self) -> usize {
        self.storage.capacity() * std::mem::size_of::<f64>() + self.scratch.len()
    }

    /// The [`Self::bytes`] of the storage [`Self::try_new`] allocates for a `dimension`-wide
    /// matrix, without allocating it.
    pub(super) fn bytes_for(dimension: usize) -> usize {
        Self::value_count(dimension)
            .saturating_add(ALIGNMENT_SLACK)
            .saturating_mul(std::mem::size_of::<f64>())
            .saturating_add(
                cholesky_in_place_scratch::<f64>(TILE, Par::Seq, Default::default()).size_bytes(),
            )
    }

    /// Rows of the matrix in tile row `row`.
    fn extent(&self, row: usize) -> usize {
        TILE.min(self.dimension - row * TILE)
    }

    fn tile_values(&self) -> &[f64] {
        let count = column_start(self.tiles, self.tiles);
        &self.storage[self.offset..self.offset + count * TILE_VALUES]
    }

    /// Factor the matrix with `values` on the compressed-column pattern; only entries on or below
    /// the diagonal are read. `false` when the matrix is not numerically positive definite.
    pub(super) fn factor(
        &mut self,
        column_pointers: &[usize],
        row_indices: &[usize],
        values: &[f64],
    ) -> bool {
        let (dimension, tiles) = (self.dimension, self.tiles);
        let extent = |row: usize| TILE.min(dimension - row * TILE);
        let count = column_start(tiles, tiles);
        let storage = &mut self.storage[self.offset..self.offset + count * TILE_VALUES];
        for_each_tile(storage, |index, tile| {
            let (row, column) = coordinates(tiles, 0, index);
            tile.fill(0.0);
            for local_column in 0..extent(column) {
                let global_column = column * TILE + local_column;
                let first_row = if row == column {
                    global_column
                } else {
                    row * TILE
                };
                let end_row = row * TILE + extent(row);
                let entries = column_pointers[global_column]..column_pointers[global_column + 1];
                let rows = &row_indices[entries.clone()];
                let start = rows.partition_point(|&entry| entry < first_row);
                let end = rows.partition_point(|&entry| entry < end_row);
                for (entry, &global_row) in (start..end).zip(&rows[start..end]) {
                    tile[local_column * TILE + global_row - row * TILE] =
                        values[entries.start + entry];
                }
            }
        });
        for step in 0..tiles {
            let width = extent(step);
            let (done, trailing) =
                storage.split_at_mut(column_start(tiles, step + 1) * TILE_VALUES);
            let (diagonal, below) =
                done[column_start(tiles, step) * TILE_VALUES..].split_at_mut(TILE_VALUES);
            if cholesky_in_place(
                tile_mut(diagonal, width, width),
                Default::default(),
                Par::Seq,
                MemStack::new(&mut self.scratch),
                Default::default(),
            )
            .is_err()
            {
                return false;
            }
            let diagonal = tile(diagonal, 0, width, width);
            for_each_tile(below, |index, panel| {
                let rows = extent(step + 1 + index);
                solve_lower_triangular_in_place(
                    diagonal,
                    tile_mut(panel, rows, width).transpose_mut(),
                    Par::Seq,
                );
            });
            let panel = &*below;
            let first = column_start(tiles, step + 1);
            for_each_tile(trailing, |index, target| {
                let (row, column) = coordinates(tiles, step + 1, first + index);
                let left = tile(panel, row - step - 1, extent(row), width);
                let right = tile(panel, column - step - 1, extent(column), width).transpose();
                let target = tile_mut(target, extent(row), extent(column));
                if row == column {
                    triangular::matmul(
                        target,
                        BlockStructure::TriangularLower,
                        Accum::Add,
                        left,
                        BlockStructure::Rectangular,
                        right,
                        BlockStructure::Rectangular,
                        -1.0,
                        Par::Seq,
                    );
                } else {
                    matmul(target, Accum::Add, left, right, -1.0, Par::Seq);
                }
            });
        }
        true
    }

    /// Overwrite `right_hand_sides`, `columns` column-major columns, with the solution of the
    /// factored system.
    pub(super) fn solve_in_place(&self, right_hand_sides: &mut [f64], columns: usize) {
        let mut solution =
            MatMut::from_column_major_slice_mut(right_hand_sides, self.dimension, columns);
        self.forward_substitution(solution.rb_mut(), 0);
        let (factor, tiles) = (self.tile_values(), self.tiles);
        for row in (0..tiles).rev() {
            let height = self.extent(row);
            let (mut head, solved) = solution.rb_mut().split_at_row_mut(row * TILE + height);
            let mut current = head.rb_mut().subrows_mut(row * TILE, height);
            for below in row + 1..tiles {
                matmul(
                    current.rb_mut(),
                    Accum::Add,
                    tile(
                        factor,
                        tile_index(tiles, below, row),
                        self.extent(below),
                        height,
                    )
                    .transpose(),
                    solved
                        .rb()
                        .subrows((below - row - 1) * TILE, self.extent(below)),
                    -1.0,
                    Par::Seq,
                );
            }
            solve_upper_triangular_in_place(
                tile(factor, tile_index(tiles, row, row), height, height).transpose(),
                current,
                Par::Seq,
            );
        }
    }

    /// Solve `L Y = B` in place for the rows of `solution` from tile row `first_tile` on, the
    /// rows above it being zero.
    fn forward_substitution(&self, mut solution: MatMut<'_, f64>, first_tile: usize) {
        let (factor, tiles) = (self.tile_values(), self.tiles);
        for row in first_tile..tiles {
            let height = self.extent(row);
            let (solved, mut rest) = solution
                .rb_mut()
                .split_at_row_mut((row - first_tile) * TILE);
            let mut current = rest.rb_mut().subrows_mut(0, height);
            for column in first_tile..row {
                matmul(
                    current.rb_mut(),
                    Accum::Add,
                    tile(factor, tile_index(tiles, row, column), height, TILE),
                    solved.rb().subrows((column - first_tile) * TILE, TILE),
                    -1.0,
                    Par::Seq,
                );
            }
            solve_lower_triangular_in_place(
                tile(factor, tile_index(tiles, row, row), height, height),
                current,
                Par::Seq,
            );
        }
    }

    /// The block of the inverse at `variables`, at most `N` valid indices, as the Gram matrix of
    /// `Y = L⁻¹ E` for the unit columns `E` of `variables`. It allocates its own columns, so
    /// concurrent calls give the same bits; `None` when that allocation fails.
    pub(super) fn inverse_block<const N: usize>(
        &self,
        variables: &[usize],
    ) -> Option<[[f64; N]; N]> {
        let Some(first_tile) = variables.iter().min().map(|&variable| variable / TILE) else {
            return Some([[0.0; N]; N]);
        };
        let count = variables.len();
        // Rows above the first variable's tile stay zero through the forward substitution.
        let rows = self.dimension - first_tile * TILE;
        let mut columns = zeroed(rows * count)?;
        for (column, &variable) in variables.iter().enumerate() {
            columns[column * rows + variable - first_tile * TILE] = 1.0;
        }
        self.forward_substitution(
            MatMut::from_column_major_slice_mut(&mut columns, rows, count),
            first_tile,
        );
        Some(super::gram_block(&columns, rows, count))
    }
}
