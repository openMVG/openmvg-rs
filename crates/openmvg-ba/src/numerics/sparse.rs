// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Deterministic sparse Cholesky factorization of symmetric positive definite systems.
//!
//! ```text
//! pattern -> AMD ordering + symbolic factor (once) -> reserve factor and scratch (once)
//!            analyze_tiled: dimension >= 512 and factor work >= 0.85 of dense -> dense tiles
//! per system: values -> numeric LLT (sparse, one thread | tiles, one task per tile)
//!             -> triangular solves in place -> finite check
//! ```
//!
//! A symmetric positive definite matrix factors as `A = L Lᵀ`, with `L` lower triangular; a solve
//! is then one forward and one backward substitution. Eliminating a variable couples all of its
//! neighbors, so `L` has entries, called fill, where `A` has none, and the order of elimination
//! decides how much. A fill-reducing permutation `P`, here approximate minimum degree (AMD),
//! factors `P A Pᵀ = L Lᵀ` instead. The positions of the entries of `L` depend only on the
//! pattern of `A`, so a symbolic analysis computes them once, and each numeric factorization
//! fills in values on that structure. A simplicial factor stores `L` column by column; a
//! supernodal one groups columns with the same structure into dense blocks for dense kernels.
//!
//! Bundle adjustment, its observability probe, rotation averaging, and global positioning all
//! factor a sparse symmetric positive definite system in compressed columns. [`SymmetricPattern`]
//! holds the structure; [`SparseCholesky`] takes it, orders it once by approximate minimum degree
//! and analyzes its symbolic factor, and every later factorization and solve reuses that analysis
//! and its storage without allocating. Only entries on or below the diagonal are read.
//!
//! The sparse factorization and its solves run on one thread (`Par::Seq`): faer's Rayon
//! factorization can change the result bits with the worker count, and these solves must be
//! bit-identical across thread counts. A solve's result also depends on its number of
//! right-hand sides, so a caller keeps that number fixed rather than batching or splitting
//! columns.
//!
//! A large system whose factor fills almost all of its dense triangle gains nothing from
//! sparsity, and one thread then does dense work. [`SparseCholesky::analyze_tiled`] factors such
//! a system as dense tiles of a constant size instead, one task per tile on the current Rayon
//! pool. The tile size fixes the order of every operation, so the bits stay the same at every
//! thread count, though they differ from the sparse factorization's at rounding level.
//!
//! This module is shared by the workspace crates and carries no semver guarantee.
//!
//! # References
//!
//! - P. R. Amestoy, T. A. Davis, I. S. Duff. "An approximate minimum degree ordering algorithm."
//!   SIAM Journal on Matrix Analysis and Applications 17(4), 1996, pp. 886-905.
//!   DOI 10.1137/S0895479894278952.
//! - T. A. Davis. *Direct Methods for Sparse Linear Systems.* SIAM, 2006.
//!   DOI 10.1137/1.9780898718881.

use faer::dyn_stack::{MemBuffer, MemStack, StackReq};
use faer::sparse::linalg::SupernodalThreshold;
use faer::sparse::linalg::cholesky::supernodal::SupernodalLltRef;
use faer::sparse::linalg::cholesky::{
    CholeskySymbolicParams, LltRef, SymbolicCholesky, SymbolicCholeskyRaw, SymmetricOrdering,
    factorize_symbolic_cholesky,
};
use faer::sparse::linalg::triangular_solve::solve_lower_triangular_in_place;
use faer::sparse::{SparseColMatRef, SymbolicSparseColMat};
use faer::{Conj, MatMut, Par, Side};

mod tiled;

use tiled::TiledCholesky;
#[cfg(feature = "parallel")]
pub(crate) use tiled::warm_up_workers;

/// Smallest dimension that [`SparseCholesky::analyze_tiled`] factors as dense tiles, four tiles:
/// fewer give the threads too little to share.
const TILED_MINIMUM_DIMENSION: usize = 512;
/// Smallest work of the sparse factorization, as a share of a dense one, at which
/// [`SparseCholesky::analyze_tiled`] factors as dense tiles. The tiles always do the dense work,
/// so below it the sparse factor is faster on one thread.
const TILED_MINIMUM_WORK_SHARE: f64 = 0.85;

#[cfg(test)]
thread_local! {
    /// While set, [`SparseCholesky::analyze_tiled`] on this thread takes the tiles whatever the
    /// size and fill, so tests reach the tiled factorization through small problems.
    pub(crate) static TILES_FOR_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The Gram matrix `Yᵀ Y` of the first `count` columns of the column-major `Y` with `rows` rows,
/// zero-padded to `N`; each product sums its rows in order.
fn gram_block<const N: usize>(columns: &[f64], rows: usize, count: usize) -> [[f64; N]; N] {
    let mut block = [[0.0; N]; N];
    for first in 0..count {
        for second in 0..=first {
            let product = columns[first * rows..(first + 1) * rows]
                .iter()
                .zip(&columns[second * rows..(second + 1) * rows])
                .map(|(a, b)| a * b)
                .sum::<f64>();
            block[first][second] = product;
            block[second][first] = product;
        }
    }
    block
}

/// Multiply-adds of the numeric factorization with `symbolic`: the sum of the squared column
/// counts of its factor.
fn factorization_work(symbolic: &SymbolicCholesky<usize>) -> f64 {
    let squared = |count: usize| (count as f64).powi(2);
    match symbolic.raw() {
        SymbolicCholeskyRaw::Simplicial(factor) => factor
            .col_ptr()
            .windows(2)
            .map(|bounds| squared(bounds[1] - bounds[0]))
            .sum(),
        SymbolicCholeskyRaw::Supernodal(factor) => (0..factor.n_supernodes())
            .map(|supernode| {
                let below = factor.col_ptr_for_row_idx()[supernode + 1]
                    - factor.col_ptr_for_row_idx()[supernode];
                let columns =
                    factor.supernode_end()[supernode] - factor.supernode_begin()[supernode];
                (1..=columns)
                    .map(|count| squared(count + below))
                    .sum::<f64>()
            })
            .sum(),
    }
}

/// Structure of a square sparse matrix in compressed columns with sorted rows.
///
/// Only entries on or below the diagonal take part in a factorization, so a caller may store
/// the lower triangle alone or both triangles.
pub struct SymmetricPattern {
    inner: SymbolicSparseColMat<usize>,
}

impl SymmetricPattern {
    /// The `dimension x dimension` pattern whose column `c` holds the rows
    /// `row_indices[column_pointers[c]..column_pointers[c + 1]]`.
    ///
    /// `None` unless there are `dimension + 1` nondecreasing column pointers starting at zero
    /// and ending at the row count, and every column's rows are strictly increasing and below
    /// `dimension`.
    #[must_use]
    pub fn new(
        dimension: usize,
        column_pointers: Vec<usize>,
        row_indices: Vec<usize>,
    ) -> Option<Self> {
        let valid = column_pointers.len() == dimension.checked_add(1)?
            && column_pointers.first() == Some(&0)
            && column_pointers.last() == Some(&row_indices.len())
            && column_pointers
                .iter()
                .all(|&pointer| pointer <= row_indices.len())
            && column_pointers.windows(2).all(|bounds| {
                bounds[0] <= bounds[1]
                    && row_indices[bounds[0]..bounds[1]]
                        .windows(2)
                        .all(|rows| rows[0] < rows[1])
                    && row_indices[bounds[0]..bounds[1]]
                        .last()
                        .is_none_or(|&row| row < dimension)
            });
        valid.then(|| Self {
            inner: SymbolicSparseColMat::new_checked(
                dimension,
                dimension,
                column_pointers,
                None,
                row_indices,
            ),
        })
    }

    /// Number of rows and columns.
    #[must_use]
    pub fn dimension(&self) -> usize {
        self.inner.ncols()
    }

    /// Start of each column in [`Self::row_indices`], plus the total count.
    #[must_use]
    pub fn column_pointers(&self) -> &[usize] {
        self.inner.col_ptr()
    }

    /// Row of every stored entry, column by column.
    #[must_use]
    pub fn row_indices(&self) -> &[usize] {
        self.inner.row_idx()
    }

    /// Number of stored entries, the length of a value array on this pattern.
    #[must_use]
    pub fn value_count(&self) -> usize {
        self.row_indices().len()
    }
}

/// A pattern with its symbolic Cholesky analysis and reusable numeric storage.
pub struct SparseCholesky {
    pattern: SymmetricPattern,
    symbolic: SymbolicCholesky<usize>,
    factor: Vec<f64>,
    scratch: Option<MemBuffer>,
    right_hand_sides: usize,
    factored: bool,
    /// Whether [`Self::reserve`] stores the factor as dense tiles instead.
    tiles_pay: bool,
    tiled: Option<TiledCholesky>,
}

impl SparseCholesky {
    /// Order `pattern` by approximate minimum degree and analyze its symbolic factor; `None`
    /// when faer rejects the pattern.
    #[must_use]
    pub fn analyze(pattern: SymmetricPattern) -> Option<Self> {
        Self::analyze_with(pattern, CholeskySymbolicParams::default())
    }

    /// [`Self::analyze`] with a simplicial factor. A positive-definiteness certificate needs no
    /// supernodes, whose dense kernels fill faer's large thread-local packing cache.
    #[must_use]
    pub fn analyze_simplicial(pattern: SymmetricPattern) -> Option<Self> {
        Self::analyze_with(
            pattern,
            CholeskySymbolicParams {
                supernodal_flop_ratio_threshold: SupernodalThreshold::FORCE_SIMPLICIAL,
                ..Default::default()
            },
        )
    }

    /// [`Self::analyze`] that factors a large matrix with a nearly dense factor as dense tiles on
    /// the current Rayon pool, with the same bits at every thread count.
    ///
    /// The tiles take over from a dimension of 512 when the sparse factorization would do at
    /// least 0.85 of the work of a dense one. They keep the natural order of the variables, so
    /// their bits differ from the sparse factor's at rounding level.
    ///
    /// faer's dense kernels keep a packing buffer on every thread that multiplies, outside
    /// [`Self::reserved_bytes`] and any workspace budget.
    /// [`Self::reserve`] fills it on the calling thread and every worker of the current pool, so
    /// factorizations on that pool allocate nothing; on another pool they may.
    #[must_use]
    pub fn analyze_tiled(pattern: SymmetricPattern) -> Option<Self> {
        let mut cholesky = Self::analyze(pattern)?;
        let dimension = cholesky.pattern.dimension();
        cholesky.tiles_pay = dimension >= TILED_MINIMUM_DIMENSION
            && 3.0 * factorization_work(&cholesky.symbolic) / (dimension as f64).powi(3)
                >= TILED_MINIMUM_WORK_SHARE;
        #[cfg(test)]
        if TILES_FOR_TEST.get() {
            cholesky.tiles_pay = true;
        }
        Some(cholesky)
    }

    fn analyze_with(pattern: SymmetricPattern, params: CholeskySymbolicParams) -> Option<Self> {
        let symbolic = factorize_symbolic_cholesky(
            pattern.inner.as_ref(),
            Side::Lower,
            SymmetricOrdering::Amd,
            params,
        )
        .ok()?;
        Some(Self {
            pattern,
            symbolic,
            factor: Vec::new(),
            scratch: None,
            right_hand_sides: 0,
            factored: false,
            tiles_pay: false,
            tiled: None,
        })
    }

    /// The analyzed pattern; [`Self::factor`] takes values in its order.
    #[must_use]
    pub fn pattern(&self) -> &SymmetricPattern {
        &self.pattern
    }

    /// Multiply-adds of a sparse numeric factorization with this analysis, the sum of the squared
    /// column counts of its factor, known before any storage is reserved; a property of the
    /// pattern alone, whether or not the factorization runs as dense tiles.
    #[must_use]
    pub fn factorization_work(&self) -> f64 {
        factorization_work(&self.symbolic)
    }

    /// Number of entries of the Cholesky factor, known before any storage is reserved: those of
    /// the tiles when [`Self::analyze_tiled`] chose them.
    #[must_use]
    pub fn factor_value_count(&self) -> usize {
        if self.tiles_pay {
            TiledCholesky::value_count(self.pattern.dimension())
        } else {
            self.symbolic.len_val()
        }
    }

    /// Allocate the factor and the scratch for solves of up to `right_hand_sides` columns;
    /// `false` when the scratch cannot be allocated. Storage already large enough is kept.
    #[must_use]
    pub fn reserve(&mut self, right_hand_sides: usize) -> bool {
        if self.tiles_pay {
            // The tiled solves need no storage of their own.
            if self.tiled.is_none() {
                let Some(tiled) = TiledCholesky::try_new(self.pattern.dimension()) else {
                    return false;
                };
                self.tiled = Some(tiled);
                self.factored = false;
            }
            self.right_hand_sides = self.right_hand_sides.max(right_hand_sides);
            return true;
        }
        if self.scratch.is_some() && right_hand_sides <= self.right_hand_sides {
            return true;
        }
        let Ok(scratch) = MemBuffer::try_new(self.scratch_requirement(right_hand_sides)) else {
            return false;
        };
        self.factor = vec![0.0; self.symbolic.len_val()];
        self.scratch = Some(scratch);
        self.right_hand_sides = right_hand_sides;
        self.factored = false;
        true
    }

    /// The bytes [`Self::reserved_bytes`] reports once [`Self::reserve`] has reserved storage for
    /// `right_hand_sides` columns where none was, computed without allocating it: what a memory
    /// budget counts before the storage exists.
    #[must_use]
    pub fn bytes_to_reserve(&self, right_hand_sides: usize) -> usize {
        if self.tiles_pay {
            return TiledCholesky::bytes_for(self.pattern.dimension());
        }
        self.symbolic
            .len_val()
            .saturating_mul(std::mem::size_of::<f64>())
            .saturating_add(self.scratch_requirement(right_hand_sides).size_bytes())
    }

    /// The scratch of a numeric factorization and of solves of up to `right_hand_sides` columns,
    /// which [`Self::reserve`] allocates and [`Self::bytes_to_reserve`] counts.
    fn scratch_requirement(&self, right_hand_sides: usize) -> StackReq {
        StackReq::or(
            self.symbolic
                .factorize_numeric_llt_scratch::<f64>(Par::Seq, Default::default()),
            self.symbolic
                .solve_in_place_scratch::<f64>(right_hand_sides, Par::Seq),
        )
    }

    /// Bytes held by the factor and the scratch.
    #[must_use]
    pub fn reserved_bytes(&self) -> usize {
        self.factor.capacity() * std::mem::size_of::<f64>()
            + self.scratch.as_ref().map_or(0, |buffer| buffer.len())
            + self.tiled.as_ref().map_or(0, TiledCholesky::bytes)
    }

    /// Factor the matrix with `values` on [`Self::pattern`].
    ///
    /// `false` when the storage is not reserved, `values` does not match the pattern in length,
    /// or the matrix is not numerically positive definite.
    #[must_use]
    pub fn factor(&mut self, values: &[f64]) -> bool {
        self.factored = false;
        if values.len() != self.pattern.value_count() {
            return false;
        }
        if let Some(tiled) = self.tiled.as_mut() {
            self.factored = tiled.factor(
                self.pattern.column_pointers(),
                self.pattern.row_indices(),
                values,
            );
            return self.factored;
        }
        let Some(scratch) = self.scratch.as_mut() else {
            return false;
        };
        self.factored = self
            .symbolic
            .factorize_numeric_llt(
                &mut self.factor,
                SparseColMatRef::new(self.pattern.inner.as_ref(), values),
                Side::Lower,
                Default::default(),
                Par::Seq,
                MemStack::new(scratch),
                Default::default(),
            )
            .is_ok();
        self.factored
    }

    /// Forget the last factorization, as a failed [`Self::factor`] does: solves and inverse
    /// blocks fail until the next successful one.
    pub fn discard_factor(&mut self) {
        self.factored = false;
    }

    /// Overwrite `right_hand_sides`, column-major columns of the pattern's dimension, with the
    /// solution of the last successful factorization.
    ///
    /// `false` without one, when the column count exceeds the reserved one, or when the
    /// solution is not finite.
    #[must_use]
    pub fn solve_in_place(&mut self, right_hand_sides: &mut [f64]) -> bool {
        let dimension = self.pattern.dimension();
        let Some(columns) = right_hand_sides.len().checked_div(dimension) else {
            return right_hand_sides.is_empty() && self.factored;
        };
        if !self.factored
            || columns * dimension != right_hand_sides.len()
            || columns > self.right_hand_sides
        {
            return false;
        }
        if let Some(tiled) = self.tiled.as_ref() {
            tiled.solve_in_place(right_hand_sides, columns);
            return right_hand_sides.iter().all(|value| value.is_finite());
        }
        let Some(scratch) = self.scratch.as_mut() else {
            return false;
        };
        LltRef::new(&self.symbolic, &self.factor).solve_in_place_with_conj(
            Conj::No,
            MatMut::from_column_major_slice_mut(right_hand_sides, dimension, columns),
            Par::Seq,
            MemStack::new(scratch),
        );
        right_hand_sides.iter().all(|value| value.is_finite())
    }

    /// The block of the inverse of the last factored matrix at `variables`, at most `N` of them.
    ///
    /// With the factorization `P A Pᵀ = L Lᵀ`, the block is `Yᵀ Y` for `Y = L⁻¹ P E`, where `E`
    /// holds the unit columns of `variables`: one forward solve, and every variance is a sum of
    /// squares, so never negative. Unlike the solves, it allocates its own columns and scratch on
    /// each call, so concurrent calls give the same bits; the solve runs on one thread and the
    /// products in a fixed order. `None` without a factorization, with an invalid variable, when an
    /// allocation fails, or when the block is not finite.
    #[must_use]
    pub fn inverse_block<const N: usize>(&self, variables: &[usize]) -> Option<[[f64; N]; N]> {
        let dimension = self.pattern.dimension();
        let count = variables.len();
        if !self.factored || count > N || variables.iter().any(|&variable| variable >= dimension) {
            return None;
        }
        if let Some(tiled) = self.tiled.as_ref() {
            return tiled
                .inverse_block::<N>(variables)
                .filter(|block| block.iter().flatten().all(|value| value.is_finite()));
        }
        let mut columns = Vec::new();
        columns.try_reserve_exact(dimension * count).ok()?;
        columns.resize(dimension * count, 0.0);
        let inverse_permutation = self
            .symbolic
            .perm()
            .map(|permutation| permutation.arrays().1);
        for (column, &variable) in variables.iter().enumerate() {
            let row = inverse_permutation.map_or(variable, |inverse| inverse[variable]);
            columns[column * dimension + row] = 1.0;
        }
        let solved = MatMut::from_column_major_slice_mut(&mut columns, dimension, count);
        match self.symbolic.raw() {
            SymbolicCholeskyRaw::Simplicial(symbolic) => solve_lower_triangular_in_place(
                SparseColMatRef::new(symbolic.factor(), &self.factor),
                Conj::No,
                solved,
                Par::Seq,
            ),
            SymbolicCholeskyRaw::Supernodal(symbolic) => {
                let mut scratch =
                    MemBuffer::try_new(symbolic.solve_in_place_scratch::<f64>(count, Par::Seq))
                        .ok()?;
                SupernodalLltRef::new(symbolic, &self.factor).l_solve_with_conj(
                    Conj::No,
                    solved,
                    Par::Seq,
                    MemStack::new(&mut scratch),
                );
            }
        }
        let block = gram_block::<N>(&columns, dimension, count);
        block
            .iter()
            .flatten()
            .all(|value| value.is_finite())
            .then_some(block)
    }
}

#[cfg(test)]
mod tests {
    use super::{SparseCholesky, SymmetricPattern};
    use faer::sparse::linalg::SupernodalThreshold;
    use faer::sparse::linalg::cholesky::{CholeskySymbolicParams, SymbolicCholeskyRaw};

    /// Ten coupled 3x3 blocks and an arrowhead of three variables, the first three, tied to all of
    /// them. AMD orders the arrowhead last, a permutation that is not its own inverse, so a block
    /// read with the wrong direction of it is wrong.
    fn arrowhead() -> (SymmetricPattern, Vec<f64>, nalgebra::DMatrix<f64>) {
        let dimension = 33;
        let mut dense = nalgebra::DMatrix::<f64>::zeros(dimension, dimension);
        for row in 0..dimension {
            for column in 0..=row {
                if column < 3 || row / 3 == column / 3 {
                    let value = if row == column {
                        40.0 + row as f64
                    } else {
                        ((row * 7 + column * 3) % 11) as f64 / 11.0 - 0.5
                    };
                    dense[(row, column)] = value;
                    dense[(column, row)] = value;
                }
            }
        }
        let (mut pointers, mut rows, mut values) = (vec![0], Vec::new(), Vec::new());
        for column in 0..dimension {
            for row in column..dimension {
                if dense[(row, column)] != 0.0 {
                    rows.push(row);
                    values.push(dense[(row, column)]);
                }
            }
            pointers.push(rows.len());
        }
        let pattern = SymmetricPattern::new(dimension, pointers, rows).expect("valid pattern");
        (pattern, values, dense)
    }

    /// The lower triangle of the `dimension` x `dimension` pattern with an entry where `coupled`.
    fn pattern_of(dimension: usize, coupled: impl Fn(usize, usize) -> bool) -> SymmetricPattern {
        let (mut pointers, mut rows) = (vec![0], Vec::new());
        for column in 0..dimension {
            rows.extend((column..dimension).filter(|&row| coupled(row, column)));
            pointers.push(rows.len());
        }
        SymmetricPattern::new(dimension, pointers, rows).expect("valid pattern")
    }

    #[test]
    fn factorization_work_sums_the_squared_column_counts_of_the_factor() {
        // A dense 12 x 12 factor has columns of 12, 11, ..., 1 entries; two uncoupled 6 x 6
        // blocks have 6, ..., 1 twice; the arrowhead, ordered last, adds its three rows below each
        // of the ten blocks (6, 5, 4 each) and keeps 3, 2, 1 of its own in a simplicial factor.
        let sum_of_squares = |n: usize| (n * (n + 1) * (2 * n + 1) / 6) as f64;
        for threshold in [
            SupernodalThreshold::FORCE_SIMPLICIAL,
            SupernodalThreshold::FORCE_SUPERNODAL,
        ] {
            let params = CholeskySymbolicParams {
                supernodal_flop_ratio_threshold: threshold,
                ..Default::default()
            };
            let work = |pattern| {
                SparseCholesky::analyze_with(pattern, params)
                    .expect("analysis")
                    .factorization_work()
            };
            assert_eq!(work(pattern_of(12, |_, _| true)), sum_of_squares(12));
            assert_eq!(
                work(pattern_of(12, |row, column| row / 6 == column / 6)),
                2.0 * sum_of_squares(6)
            );
            // Supernodes merged across the blocks store explicit zeros, whose multiply-adds count.
            let arrowhead_work = 10.0 * (36.0 + 25.0 + 16.0) + 14.0;
            if threshold == SupernodalThreshold::FORCE_SIMPLICIAL {
                assert_eq!(work(arrowhead().0), arrowhead_work);
            } else {
                assert!(work(arrowhead().0) >= arrowhead_work);
            }
        }
    }

    #[test]
    fn inverse_blocks_match_the_dense_inverse_for_both_factor_layouts() {
        for threshold in [
            SupernodalThreshold::FORCE_SIMPLICIAL,
            SupernodalThreshold::FORCE_SUPERNODAL,
        ] {
            let (pattern, values, dense) = arrowhead();
            let inverse = dense.clone().try_inverse().expect("invertible");
            let params = CholeskySymbolicParams {
                supernodal_flop_ratio_threshold: threshold,
                ..Default::default()
            };
            let mut cholesky = SparseCholesky::analyze_with(pattern, params).expect("analysis");
            let (forward, backward) = cholesky.symbolic.perm().expect("ordered").arrays();
            assert_ne!(
                forward, backward,
                "the test needs a permutation unlike its inverse"
            );
            assert_eq!(
                matches!(cholesky.symbolic.raw(), SymbolicCholeskyRaw::Supernodal(_)),
                threshold == SupernodalThreshold::FORCE_SUPERNODAL
            );
            assert!(cholesky.reserve(1) && cholesky.factor(&values));
            for variables in [&[4][..], &[3, 5], &[1, 17], &[31, 2, 30]] {
                let block = cholesky.inverse_block::<3>(variables).expect("block");
                for (a, &first) in variables.iter().enumerate() {
                    for (b, &second) in variables.iter().enumerate() {
                        let expected = inverse[(first, second)];
                        let scale = (inverse[(first, first)] * inverse[(second, second)]).sqrt();
                        assert!(
                            (block[a][b] - expected).abs() <= 1e-12 * scale,
                            "{variables:?} ({a}, {b}): {} vs {expected}",
                            block[a][b]
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn inverse_block_refuses_out_of_contract_requests() {
        let (pattern, values, _) = arrowhead();
        let mut cholesky = SparseCholesky::analyze(pattern).expect("analysis");
        // Nothing factored yet.
        assert!(cholesky.inverse_block::<3>(&[0]).is_none());
        assert!(cholesky.reserve(1) && cholesky.factor(&values));
        assert!(cholesky.inverse_block::<3>(&[33]).is_none());
        assert!(cholesky.inverse_block::<1>(&[0, 1]).is_none());
    }

    /// Lower triangle of the 3x3 matrix [[4, 1, 0], [1, 3, 1], [0, 1, 2]].
    fn lower() -> (SymmetricPattern, Vec<f64>) {
        let pattern = SymmetricPattern::new(3, vec![0, 2, 4, 5], vec![0, 1, 1, 2, 2]);
        (
            pattern.expect("valid pattern"),
            vec![4.0, 1.0, 3.0, 1.0, 2.0],
        )
    }

    fn residual(solution: &[f64], rhs: &[f64]) -> f64 {
        let product = [
            4.0 * solution[0] + solution[1],
            solution[0] + 3.0 * solution[1] + solution[2],
            solution[1] + 2.0 * solution[2],
        ];
        product
            .iter()
            .zip(rhs)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max)
    }

    #[test]
    fn solves_every_reserved_right_hand_side() {
        let (pattern, values) = lower();
        let mut cholesky = SparseCholesky::analyze(pattern).expect("analysis");
        assert!(cholesky.reserve(2));
        assert!(cholesky.factor(&values));
        let mut rhs = vec![1.0, 2.0, 3.0, -1.0, 0.5, 4.0];
        assert!(cholesky.solve_in_place(&mut rhs));
        assert!(residual(&rhs[..3], &[1.0, 2.0, 3.0]) < 1e-14);
        assert!(residual(&rhs[3..], &[-1.0, 0.5, 4.0]) < 1e-14);
        let mut three = vec![0.0; 9];
        assert!(!cholesky.solve_in_place(&mut three));
    }

    #[test]
    fn entries_above_the_diagonal_are_ignored() {
        let (pattern, values) = lower();
        let full = SymmetricPattern::new(3, vec![0, 2, 5, 7], vec![0, 1, 0, 1, 2, 1, 2])
            .expect("valid pattern");
        // Upper entries hold garbage the factorization must not read.
        let full_values = [4.0, 1.0, 99.0, 3.0, 1.0, -99.0, 2.0];
        let mut solutions = Vec::new();
        for (pattern, values) in [(pattern, &values[..]), (full, &full_values[..])] {
            let mut cholesky = SparseCholesky::analyze(pattern).expect("analysis");
            assert!(cholesky.reserve(1) && cholesky.factor(values));
            let mut rhs = vec![1.0, 2.0, 3.0];
            assert!(cholesky.solve_in_place(&mut rhs));
            solutions.push(rhs);
        }
        assert_eq!(solutions[0], solutions[1]);
    }

    #[test]
    fn simplicial_analysis_factors_and_solves() {
        let (pattern, values) = lower();
        let mut cholesky = SparseCholesky::analyze_simplicial(pattern).expect("analysis");
        assert!(cholesky.reserve(1) && cholesky.factor(&values));
        let mut rhs = vec![1.0, 2.0, 3.0];
        assert!(cholesky.solve_in_place(&mut rhs));
        assert!(residual(&rhs, &[1.0, 2.0, 3.0]) < 1e-14);
    }

    #[test]
    fn refuses_to_factor_or_solve_out_of_contract() {
        let (pattern, values) = lower();
        let mut cholesky = SparseCholesky::analyze(pattern).expect("analysis");
        // Nothing reserved yet.
        assert!(!cholesky.factor(&values));
        assert!(cholesky.reserve(1));
        assert!(!cholesky.solve_in_place(&mut [1.0, 2.0, 3.0]));
        assert!(!cholesky.factor(&values[..4]));
        // Indefinite: the first pivot is negative.
        assert!(!cholesky.factor(&[-4.0, 1.0, 3.0, 1.0, 2.0]));
        assert!(!cholesky.solve_in_place(&mut [1.0, 2.0, 3.0]));
        assert!(cholesky.factor(&values));
        assert!(cholesky.solve_in_place(&mut [1.0, 2.0, 3.0]));
    }

    #[test]
    fn rejects_malformed_patterns() {
        assert!(SymmetricPattern::new(2, vec![0, 1], vec![0]).is_none());
        assert!(SymmetricPattern::new(2, vec![1, 1, 1], vec![0]).is_none());
        assert!(SymmetricPattern::new(2, vec![0, 3, 1], vec![0]).is_none());
        assert!(SymmetricPattern::new(2, vec![0, 2, 1], vec![0, 1]).is_none());
        assert!(SymmetricPattern::new(2, vec![0, 2, 2], vec![1, 0]).is_none());
        assert!(SymmetricPattern::new(2, vec![0, 2, 2], vec![0, 0]).is_none());
        assert!(SymmetricPattern::new(2, vec![0, 1, 2], vec![0, 2]).is_none());
        assert!(SymmetricPattern::new(2, vec![0, 1, 2], vec![0, 1]).is_some());
    }

    /// A symmetric positive definite `dimension`-wide matrix of 9-wide blocks, block `a` coupled
    /// to block `b` when their cyclic distance is at most `window`: the pattern of its lower
    /// triangle, the values on it, and the dense matrix.
    fn banded_blocks(
        dimension: usize,
        window: usize,
    ) -> (SymmetricPattern, Vec<f64>, nalgebra::DMatrix<f64>) {
        let blocks = dimension.div_ceil(9);
        let mut state = 0x5eed_u64;
        let mut random = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 11) as f64 / (1_u64 << 53) as f64 - 0.5
        };
        let mut dense = nalgebra::DMatrix::<f64>::zeros(dimension, dimension);
        for column in 0..dimension {
            for row in column + 1..dimension {
                let distance = (row / 9 - column / 9).min(blocks - (row / 9 - column / 9));
                if distance <= window {
                    let value = random();
                    dense[(row, column)] = value;
                    dense[(column, row)] = value;
                }
            }
        }
        for row in 0..dimension {
            dense[(row, row)] = 1.0 + dense.row(row).iter().map(|value| value.abs()).sum::<f64>();
        }
        let (mut pointers, mut rows, mut values) = (vec![0], Vec::new(), Vec::new());
        for column in 0..dimension {
            for row in column..dimension {
                if row == column || dense[(row, column)] != 0.0 {
                    rows.push(row);
                    values.push(dense[(row, column)]);
                }
            }
            pointers.push(rows.len());
        }
        let pattern = SymmetricPattern::new(dimension, pointers, rows).expect("valid pattern");
        (pattern, values, dense)
    }

    /// [`banded_blocks`] analyzed with the tiles taken at any size.
    fn tiled(
        dimension: usize,
        window: usize,
    ) -> (SparseCholesky, Vec<f64>, nalgebra::DMatrix<f64>) {
        let (pattern, values, dense) = banded_blocks(dimension, window);
        super::TILES_FOR_TEST.set(true);
        let cholesky = SparseCholesky::analyze_tiled(pattern).expect("analysis");
        super::TILES_FOR_TEST.set(false);
        assert!(cholesky.tiles_pay);
        (cholesky, values, dense)
    }

    /// Variable sets inside one tile, across tile borders, and in the last, partial tile.
    const BLOCK_REQUESTS: [&[usize]; 4] = [&[4], &[127, 128], &[299, 5, 140], &[260, 261, 262]];

    #[test]
    fn tiled_factor_solve_and_inverse_blocks_match_the_sparse_factor() {
        // 300 rows leave a partial third tile; the band keeps a third of the tiles' blocks zero.
        let (mut tiles, values, dense) = tiled(300, 8);
        let (pattern, _, _) = banded_blocks(300, 8);
        let mut sparse = SparseCholesky::analyze(pattern).expect("analysis");
        assert!(!sparse.tiles_pay);
        assert!(tiles.reserve(2) && tiles.factor(&values));
        assert!(sparse.reserve(2) && sparse.factor(&values));
        let rhs: Vec<f64> = (0..600).map(|index| (0.37 * index as f64).sin()).collect();
        let (mut tiled_solution, mut sparse_solution) = (rhs.clone(), rhs.clone());
        assert!(tiles.solve_in_place(&mut tiled_solution));
        assert!(sparse.solve_in_place(&mut sparse_solution));
        for column in 0..2 {
            let range = column * 300..(column + 1) * 300;
            let solution = nalgebra::DVector::from_column_slice(&tiled_solution[range.clone()]);
            let target = nalgebra::DVector::from_column_slice(&rhs[range.clone()]);
            assert!((&dense * &solution - &target).norm() <= 1e-14 * target.norm());
            let reference = nalgebra::DVector::from_column_slice(&sparse_solution[range]);
            assert!((solution - &reference).norm() <= 1e-13 * reference.norm());
        }
        let inverse = dense.try_inverse().expect("invertible");
        for variables in BLOCK_REQUESTS {
            let block = tiles.inverse_block::<3>(variables).expect("tiled block");
            let reference = sparse.inverse_block::<3>(variables).expect("sparse block");
            for (a, &first) in variables.iter().enumerate() {
                for (b, &second) in variables.iter().enumerate() {
                    let scale = (inverse[(first, first)] * inverse[(second, second)]).sqrt();
                    assert!((block[a][b] - inverse[(first, second)]).abs() <= 1e-13 * scale);
                    assert!((block[a][b] - reference[a][b]).abs() <= 1e-13 * scale);
                }
            }
        }
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn tiled_results_have_the_same_bits_at_any_thread_count() {
        let (mut cholesky, values, _) = tiled(700, 30);
        assert!(cholesky.reserve(1));
        let mut run = |threads: usize| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .expect("test pool is constructible")
                .install(|| {
                    assert!(cholesky.factor(&values));
                    let mut solution: Vec<f64> =
                        (0..700).map(|index| (0.11 * index as f64).cos()).collect();
                    assert!(cholesky.solve_in_place(&mut solution));
                    let blocks: Vec<[[f64; 3]; 3]> = [&[0, 1, 2][..], &[511, 512], &[699]]
                        .iter()
                        .map(|variables| cholesky.inverse_block::<3>(variables).expect("block"))
                        .collect();
                    (solution, blocks)
                })
        };
        let reference = run(1);
        for threads in [2, 7] {
            assert_eq!(run(threads), reference, "{threads} threads");
        }
    }

    #[test]
    fn bytes_to_reserve_predicts_the_reserved_storage_of_every_factor_layout() {
        // A budget counts the storage before it exists: the prediction matches what reserve
        // allocates for simplicial, supernodal and tiled factors, for one or two columns.
        let supernodal = CholeskySymbolicParams {
            supernodal_flop_ratio_threshold: SupernodalThreshold::FORCE_SUPERNODAL,
            ..Default::default()
        };
        let factor = |layout: usize| {
            match layout {
                0 => SparseCholesky::analyze_simplicial(arrowhead().0),
                1 => SparseCholesky::analyze_with(arrowhead().0, supernodal),
                2 => SparseCholesky::analyze(banded_blocks(300, 8).0),
                _ => Some(tiled(300, 8).0),
            }
            .expect("analysis")
        };
        for layout in 0..4 {
            for right_hand_sides in [1, 2] {
                let mut cholesky = factor(layout);
                let predicted = cholesky.bytes_to_reserve(right_hand_sides);
                assert_eq!(cholesky.reserved_bytes(), 0, "layout {layout}");
                assert!(cholesky.reserve(right_hand_sides), "layout {layout}");
                assert!(predicted > 0, "layout {layout}");
                assert_eq!(cholesky.reserved_bytes(), predicted, "layout {layout}");
            }
        }
    }

    #[test]
    fn tiled_factor_reads_only_the_lower_triangle() {
        let (mut lower, values, _) = tiled(150, 20);
        // The same matrix with both triangles stored and garbage above the diagonal.
        let (mut pointers, mut rows, mut full_values) = (vec![0], Vec::new(), Vec::new());
        let pattern = lower.pattern();
        for column in 0..150 {
            for row in 0..column {
                let entries = pattern.column_pointers()[row]..pattern.column_pointers()[row + 1];
                if pattern.row_indices()[entries].contains(&column) {
                    rows.push(row);
                    full_values.push(1.0e3);
                }
            }
            let entries = pattern.column_pointers()[column]..pattern.column_pointers()[column + 1];
            rows.extend_from_slice(&pattern.row_indices()[entries.clone()]);
            full_values.extend_from_slice(&values[entries]);
            pointers.push(rows.len());
        }
        super::TILES_FOR_TEST.set(true);
        let mut full = SymmetricPattern::new(150, pointers, rows)
            .and_then(SparseCholesky::analyze_tiled)
            .expect("analysis");
        super::TILES_FOR_TEST.set(false);
        let mut solutions = Vec::new();
        for (cholesky, values) in [(&mut lower, &values), (&mut full, &full_values)] {
            assert!(cholesky.reserve(1) && cholesky.factor(values));
            let mut solution = vec![1.0; 150];
            assert!(cholesky.solve_in_place(&mut solution));
            solutions.push(solution);
        }
        assert_eq!(solutions[0], solutions[1]);
    }

    #[test]
    fn tiled_factor_refuses_out_of_contract_and_indefinite_matrices() {
        let (mut cholesky, mut values, _) = tiled(150, 20);
        // Two tile rows: three tiles of 128 x 128 values.
        assert_eq!(cholesky.factor_value_count(), 3 * 128 * 128);
        assert!(!cholesky.factor(&values), "nothing reserved yet");
        assert!(cholesky.reserve(1));
        assert!(!cholesky.factor(&values[1..]));
        assert!(cholesky.factor(&values));
        assert!(
            !cholesky.solve_in_place(&mut [1.0; 300]),
            "more columns than reserved"
        );
        assert!(cholesky.inverse_block::<1>(&[0, 1]).is_none());
        assert!(cholesky.inverse_block::<3>(&[150]).is_none());
        // A negative pivot in the second tile.
        values[cholesky.pattern().column_pointers()[140]] = -1.0;
        assert!(!cholesky.factor(&values));
        assert!(!cholesky.solve_in_place(&mut [1.0; 150]));
        assert!(cholesky.inverse_block::<3>(&[0]).is_none());
    }

    #[test]
    fn tiles_take_over_only_large_systems_with_a_nearly_dense_factor() {
        let analyzed = |dimension, window| {
            let (pattern, _, _) = banded_blocks(dimension, window);
            SparseCholesky::analyze_tiled(pattern)
                .expect("analysis")
                .tiles_pay
        };
        assert!(!analyzed(450, 50), "dense but small");
        assert!(analyzed(540, 30), "large and dense");
        assert!(!analyzed(1080, 10), "large with a sparse factor");
    }
}
