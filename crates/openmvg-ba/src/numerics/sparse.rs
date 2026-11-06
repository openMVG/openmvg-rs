// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Deterministic sparse Cholesky factorization of symmetric positive definite systems.
//!
//! Bundle adjustment, its observability probe, rotation averaging, and global positioning all
//! factor a sparse symmetric positive definite system in compressed columns. [`SymmetricPattern`]
//! holds the structure; [`SparseCholesky`] takes it, orders it once by approximate minimum degree
//! and analyzes its symbolic factor, and every later factorization and solve reuses that analysis
//! and its storage without allocating. Only entries on or below the diagonal are read.
//!
//! Every factorization and solve runs on one thread (`Par::Seq`): faer's Rayon factorization can
//! change the result bits with the worker count, and these solves must be bit-identical across
//! thread counts. A solve's result also depends on its number of right-hand sides, so a caller
//! keeps that number fixed rather than batching or splitting columns.
//!
//! ```text
//! pattern -> AMD ordering + symbolic factor (once) -> reserve factor and scratch (once)
//! per system: values -> numeric LLT -> triangular solves in place -> finite check
//! ```
//!
//! This module is shared by the workspace crates and carries no semver guarantee.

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
        })
    }

    /// The analyzed pattern; [`Self::factor`] takes values in its order.
    #[must_use]
    pub fn pattern(&self) -> &SymmetricPattern {
        &self.pattern
    }

    /// Number of entries of the Cholesky factor, known before any storage is reserved.
    #[must_use]
    pub fn factor_value_count(&self) -> usize {
        self.symbolic.len_val()
    }

    /// Allocate the factor and the scratch for solves of up to `right_hand_sides` columns;
    /// `false` when the scratch cannot be allocated. Storage already large enough is kept.
    #[must_use]
    pub fn reserve(&mut self, right_hand_sides: usize) -> bool {
        if self.scratch.is_some() && right_hand_sides <= self.right_hand_sides {
            return true;
        }
        let Ok(scratch) = MemBuffer::try_new(StackReq::or(
            self.symbolic
                .factorize_numeric_llt_scratch::<f64>(Par::Seq, Default::default()),
            self.symbolic
                .solve_in_place_scratch::<f64>(right_hand_sides, Par::Seq),
        )) else {
            return false;
        };
        self.factor = vec![0.0; self.symbolic.len_val()];
        self.scratch = Some(scratch);
        self.right_hand_sides = right_hand_sides;
        self.factored = false;
        true
    }

    /// Bytes held by the factor and the scratch.
    #[must_use]
    pub fn reserved_bytes(&self) -> usize {
        self.factor.capacity() * std::mem::size_of::<f64>()
            + self.scratch.as_ref().map_or(0, |buffer| buffer.len())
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
        let mut block = [[0.0; N]; N];
        for first in 0..count {
            for second in 0..=first {
                let product = columns[first * dimension..(first + 1) * dimension]
                    .iter()
                    .zip(&columns[second * dimension..(second + 1) * dimension])
                    .map(|(a, b)| a * b)
                    .sum::<f64>();
                block[first][second] = product;
                block[second][first] = product;
            }
        }
        block
            .iter()
            .flatten()
            .all(|value| value.is_finite())
            .then_some(block)
    }
}

/// Run one 32-wide product on the calling thread and on every worker of the current Rayon pool.
/// faer's dense kernels keep a packing buffer per thread, allocated on its first large product;
/// a solve run on a workspace's own pool may run on any of its workers, so without this a worker
/// could multiply for the first time, and allocate, in a later factorization.
#[cfg(all(feature = "parallel", feature = "unstable-internals"))]
pub(crate) fn warm_up_workers() {
    const WARM_UP: usize = 32;
    let multiply = || {
        let operand = [0.0; WARM_UP * WARM_UP];
        let mut product = [0.0; WARM_UP * WARM_UP];
        faer::linalg::matmul::matmul(
            faer::MatMut::from_column_major_slice_mut(&mut product, WARM_UP, WARM_UP),
            faer::Accum::Replace,
            faer::MatRef::from_column_major_slice(&operand, WARM_UP, WARM_UP),
            faer::MatRef::from_column_major_slice(&operand, WARM_UP, WARM_UP),
            1.0,
            faer::Par::Seq,
        );
        std::hint::black_box(&product);
    };
    multiply();
    rayon::broadcast(|_| multiply());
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
}
