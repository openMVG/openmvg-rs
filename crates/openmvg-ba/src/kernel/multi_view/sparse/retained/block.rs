// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Packed symmetric block algebra and pose-to-intrinsic coupling shared by retained Schur
//! backends.

use super::super::super::schur::add_scaled_pair;

/// Storage of one pose block's coupling with an intrinsic-group block: at most 6 pose rows by
/// 3 intrinsic columns.
const MAXIMUM_EDGE_STORAGE: usize = 6 * 3;

/// The coupling of one camera's pose block with its intrinsic group's block, row-major over the
/// pose coordinates.
#[derive(Clone, Copy)]
pub(crate) struct PoseIntrinsicEdge {
    pub(crate) pose_block: usize,
    pub(crate) intrinsic_block: usize,
    pub(crate) values: [f64; MAXIMUM_EDGE_STORAGE],
}

impl PoseIntrinsicEdge {
    pub(crate) const fn new(pose_block: usize, intrinsic_block: usize) -> Self {
        Self {
            pose_block,
            intrinsic_block,
            values: [0.0; MAXIMUM_EDGE_STORAGE],
        }
    }

    #[inline]
    pub(crate) fn add(&mut self, pose_local: usize, intrinsic_local: usize, value: f64) {
        self.values[pose_local * 3 + intrinsic_local] += value;
    }

    /// Add `pose[0][i] * intrinsic[0][j]` and then `pose[1][i] * intrinsic[1][j]`
    /// at `(pose_start + i, intrinsic_start + j)`.
    #[inline]
    pub(crate) fn add_gram(
        &mut self,
        pose_start: usize,
        intrinsic_start: usize,
        pose: [&[f64]; 2],
        intrinsic: [&[f64]; 2],
    ) {
        let (pose_rows, _) = self.values.as_chunks_mut::<3>();
        for ((row, &first), &second) in pose_rows[pose_start..].iter_mut().zip(pose[0]).zip(pose[1])
        {
            add_scaled_pair(
                &mut row[intrinsic_start..],
                intrinsic[0],
                first,
                intrinsic[1],
                second,
            );
        }
    }
}

/// A symmetric block of at most `MAX_DIMENSION` coordinates, its lower triangle packed row by
/// row.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PackedSymmetricCameraBlock<const MAX_DIMENSION: usize, const STORAGE: usize> {
    pub(crate) values: [f64; STORAGE],
}

impl<const MAX_DIMENSION: usize, const STORAGE: usize> Default
    for PackedSymmetricCameraBlock<MAX_DIMENSION, STORAGE>
{
    fn default() -> Self {
        assert!(
            STORAGE >= MAX_DIMENSION * (MAX_DIMENSION + 1) / 2,
            "packed symmetric storage is too small for its maximum dimension"
        );
        Self {
            values: [0.0; STORAGE],
        }
    }
}

impl<const MAX_DIMENSION: usize, const STORAGE: usize>
    PackedSymmetricCameraBlock<MAX_DIMENSION, STORAGE>
{
    /// Return the packed index of `(row, column)`, read through the lower triangle.
    #[inline]
    pub(crate) const fn index(row: usize, column: usize) -> usize {
        let (row, column) = if row >= column {
            (row, column)
        } else {
            (column, row)
        };
        row * (row + 1) / 2 + column
    }

    #[inline]
    pub(crate) fn get(&self, row: usize, column: usize) -> f64 {
        self.values[Self::index(row, column)]
    }

    #[inline]
    pub(crate) fn add(&mut self, row: usize, column: usize, value: f64) {
        self.values[Self::index(row, column)] += value;
    }

    /// Add `left[0][i] * right[0][j]` and then `left[1][i] * right[1][j]` at
    /// `(row + i, column + j)`, as in `HessianAccumulator::add_gram`.
    ///
    /// With `lower`, the rows and columns are the same run and only pairs
    /// `j <= i` are visited; otherwise the two runs are disjoint.
    #[inline]
    pub(crate) fn add_gram(
        &mut self,
        row: usize,
        column: usize,
        lower: bool,
        left: [&[f64]; 2],
        right: [&[f64]; 2],
    ) {
        if lower {
            // A fixed run length unrolls the triangle into straight-line code.
            let unrolled = match left[0].len() {
                1 => self.add_lower::<1>(row, left),
                2 => self.add_lower::<2>(row, left),
                3 => self.add_lower::<3>(row, left),
                4 => self.add_lower::<4>(row, left),
                5 => self.add_lower::<5>(row, left),
                6 => self.add_lower::<6>(row, left),
                _ => None,
            };
            if unrolled.is_some() {
                return;
            }
        }
        // Only the lower triangle is stored, so a block above the diagonal is
        // added through its transpose.
        let (row, column, left, right) = if row >= column {
            (row, column, left, right)
        } else {
            (column, row, right, left)
        };
        // Packed row `row + i` stores its columns contiguously, and the next
        // row begins `row + i + 1` values later.
        let mut first = Self::index(row, column);
        for (i, (&row_first, &row_second)) in left[0].iter().zip(left[1]).enumerate() {
            let count = if lower { i + 1 } else { right[0].len() };
            add_scaled_pair(
                &mut self.values[first..first + count],
                right[0],
                row_first,
                right[1],
                row_second,
            );
            first += row + i + 1;
        }
    }

    /// [`Self::add_gram`] for a lower run of `D` parameters from `row`, or
    /// `None` when `terms` are shorter than the run.
    #[inline(always)]
    fn add_lower<const D: usize>(&mut self, row: usize, terms: [&[f64]; 2]) -> Option<()> {
        // Local copies cannot alias the block, so each entry is loaded and
        // stored once.
        let (first, second) = (*terms[0].first_chunk::<D>()?, *terms[1].first_chunk::<D>()?);
        let mut start = Self::index(row, row);
        for i in 0..D {
            add_scaled_pair(
                &mut self.values[start..=start + i],
                &first[..=i],
                first[i],
                &second[..=i],
                second[i],
            );
            start += row + i + 1;
        }
        Some(())
    }

    /// Add the product of the leading `dimension` coordinates with `input` to `output`.
    pub(crate) fn multiply_add(&self, input: &[f64], output: &mut [f64], dimension: usize) {
        self.multiply_add_scaled(input, output, dimension, 1.0);
    }

    pub(crate) fn multiply_add_scaled(
        &self,
        input: &[f64],
        output: &mut [f64],
        dimension: usize,
        scale: f64,
    ) {
        debug_assert!(dimension <= MAX_DIMENSION);
        for row in 0..dimension {
            for column in 0..=row {
                let value = scale * self.get(row, column);
                output[row] += value * input[column];
                if row != column {
                    output[column] += value * input[row];
                }
            }
        }
    }
}

/// The Cholesky factor of a [`PackedSymmetricCameraBlock`] after Jacobi scaling:
/// `A = D L Lᵀ D`, with `D` the square roots of the floored diagonal and `L` packed like the
/// block.
#[derive(Clone)]
pub(crate) struct PackedCameraBlockFactor<const MAX_DIMENSION: usize, const STORAGE: usize> {
    lower: [f64; STORAGE],
    scale: [f64; MAX_DIMENSION],
}

impl<const MAX_DIMENSION: usize, const STORAGE: usize> Default
    for PackedCameraBlockFactor<MAX_DIMENSION, STORAGE>
{
    fn default() -> Self {
        assert!(
            STORAGE >= MAX_DIMENSION * (MAX_DIMENSION + 1) / 2,
            "packed factor storage is too small for its maximum dimension"
        );
        Self {
            lower: [0.0; STORAGE],
            scale: [0.0; MAX_DIMENSION],
        }
    }
}

impl<const MAX_DIMENSION: usize, const STORAGE: usize>
    PackedCameraBlockFactor<MAX_DIMENSION, STORAGE>
{
    /// Factor the leading `dimension` coordinates of `matrix`; false when the dimension is out of
    /// range, `curvature` is shorter, a value is not finite, a curvature is not positive, or a
    /// scaled pivot is not above `64 ε`.
    ///
    /// `curvature` holds each coordinate's unreduced curvature, the damping diagonal. Coordinate
    /// `i` is scaled by `sqrt(max(a_ii, 64 ε curvature[i]))`, so the pivot test is relative to the
    /// coordinate's own scale; floor and diagonal share its units, so the test does not depend
    /// on the units of the scene, as a floor relative to the block's largest diagonal, which
    /// mixes rotation with translation curvature, would. A diagonal entry that is zero or negative
    /// leaves a scaled pivot that the test rejects.
    pub(crate) fn factor(
        &mut self,
        matrix: &PackedSymmetricCameraBlock<MAX_DIMENSION, STORAGE>,
        dimension: usize,
        curvature: &[f64],
    ) -> bool {
        if dimension == 0 || dimension > MAX_DIMENSION || curvature.len() < dimension {
            return false;
        }
        self.lower.fill(0.0);
        for (index, &curvature) in curvature[..dimension].iter().enumerate() {
            let diagonal = matrix.get(index, index);
            if !(diagonal.is_finite() && curvature.is_finite() && curvature > 0.0) {
                return false;
            }
            self.scale[index] = diagonal.max(64.0 * f64::EPSILON * curvature).sqrt();
        }
        for row in 0..dimension {
            for column in 0..=row {
                let mut value = matrix.get(row, column) / (self.scale[row] * self.scale[column]);
                for inner in 0..column {
                    value -= self.lower
                        [PackedSymmetricCameraBlock::<MAX_DIMENSION, STORAGE>::index(row, inner)]
                        * self.lower[PackedSymmetricCameraBlock::<MAX_DIMENSION, STORAGE>::index(
                            column, inner,
                        )];
                }
                if row == column {
                    if !(value.is_finite() && value > 64.0 * f64::EPSILON) {
                        return false;
                    }
                    self.lower[PackedSymmetricCameraBlock::<MAX_DIMENSION, STORAGE>::index(
                        row, column,
                    )] = value.sqrt();
                } else {
                    self.lower[PackedSymmetricCameraBlock::<MAX_DIMENSION, STORAGE>::index(
                        row, column,
                    )] = value
                        / self.lower[PackedSymmetricCameraBlock::<MAX_DIMENSION, STORAGE>::index(
                            column, column,
                        )];
                }
            }
        }
        true
    }

    /// Solve `A solution = right` on the leading `dimension` coordinates.
    pub(crate) fn solve(&self, right: &[f64], solution: &mut [f64], dimension: usize) {
        debug_assert!(dimension <= MAX_DIMENSION);
        for row in 0..dimension {
            let mut value = right[row] / self.scale[row];
            for (column, &known) in solution[..row].iter().enumerate() {
                value -= self.lower
                    [PackedSymmetricCameraBlock::<MAX_DIMENSION, STORAGE>::index(row, column)]
                    * known;
            }
            solution[row] = value
                / self.lower[PackedSymmetricCameraBlock::<MAX_DIMENSION, STORAGE>::index(row, row)];
        }
        for row in (0..dimension).rev() {
            let mut value = solution[row];
            for (column, &known) in solution.iter().enumerate().take(dimension).skip(row + 1) {
                value -= self.lower
                    [PackedSymmetricCameraBlock::<MAX_DIMENSION, STORAGE>::index(column, row)]
                    * known;
            }
            solution[row] = value
                / self.lower[PackedSymmetricCameraBlock::<MAX_DIMENSION, STORAGE>::index(row, row)];
        }
        for (value, scale) in solution.iter_mut().zip(&self.scale).take(dimension) {
            *value /= scale;
        }
    }
}
