// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The preconditioner of the retained camera solve: block Jacobi, with an additive coarse
//! correction on the seven similarity motions for calibrated cameras.
//!
//! ```text
//! block Jacobi   B = the diagonal blocks of S = U − W V̂⁻¹ Wᵀ, each factored by LLT
//! coarse space   N = the 7 similarity generators at the current poses and sensors (D × 7)
//!                E = Nᵀ S N, from 7 products with S, equilibrated and factored by LLT,
//!                    dropping dependent generators
//! two levels     z = B⁻¹ r + N E⁻¹ Nᵀ r          (additive: symmetric, so plain PCG applies)
//! ```
//!
//! Block Jacobi sees each camera alone, so the motions that move every camera together, the
//! scene turning, sliding or scaling against the fixed anchor, are what PCG resolves last. The
//! coarse term `N E⁻¹ Nᵀ r` is the Galerkin solution of `S z = r` on those seven directions: it
//! alone satisfies `Nᵀ S z = Nᵀ r`. The preconditioner adds it to `B⁻¹ r`, so the complete
//! `z` does not solve the system on them (with `S = B = I`, `N = e₁` and `r = e₁`, `z = 2e₁`);
//! the additive form keeps the preconditioner symmetric positive definite, as plain PCG needs,
//! and still hands PCG the global modes in each iteration.
//!
//! Removing the slow global modes with a coarse space goes back to deflated conjugate gradients
//! (Nicolaides 1987); taking that space from the rigid-body modes is the near-null-space idea of
//! smoothed aggregation (Vaněk, Mandel and Brezina 1996). Here the coarse basis is the seven
//! similarity motions of the scene. The stop measure stays the block-Jacobi norm `rᵀB⁻¹r`,
//! so the coarse space changes how fast PCG converges, not where it stops.
//!
//! Self-calibrating solves use block Jacobi alone.
//!
//! # References
//!
//! - R. A. Nicolaides. "Deflation of conjugate gradients with applications to boundary value
//!   problems." SIAM Journal on Numerical Analysis 24(2), 1987, pp. 355-365.
//!   DOI 10.1137/0724027.
//! - P. Vaněk, J. Mandel, M. Brezina. "Algebraic multigrid by smoothed aggregation for second
//!   and fourth order elliptic problems." Computing 56(3), 1996, pp. 179-196.
//!   DOI 10.1007/BF02238511.

use super::super::super::schur::{
    GaugeState, SIMILARITY_GENERATORS, VariableLayout, camera_generators,
};
use super::operator::{BlockFactor, solve_blocks};
use super::*;

/// Block Jacobi: the point coupling within every block, and the factor of every block of `S`.
pub(super) struct BlockJacobi {
    /// The point coupling `W V̂⁻¹ Wᵀ` within every block.
    pub(super) coupling: Vec<PackedBlock>,
    factors: Vec<BlockFactor>,
}

impl BlockJacobi {
    /// Block Jacobi on `block_count` blocks.
    pub(super) fn new(block_count: usize) -> Self {
        Self {
            coupling: vec![PackedBlock::default(); block_count],
            factors: vec![BlockFactor::default(); block_count],
        }
    }

    fn retained_bytes(&self) -> usize {
        self.coupling.capacity() * std::mem::size_of::<PackedBlock>()
            + self.factors.capacity() * std::mem::size_of::<BlockFactor>()
    }

    /// Factor every diagonal block of `S`: the retained block less the point coupling in
    /// `coupling`, which the caller builds first, each coordinate floored against its own
    /// unreduced curvature in `curvature`, the damping diagonal; false when one is not positive
    /// definite.
    pub(super) fn factor(&mut self, operator: ReducedBlocks<'_>, curvature: &[f64]) -> bool {
        for (block, factor) in self.factors.iter_mut().enumerate() {
            let offset = operator.offsets[block];
            let dimension = operator.dimensions[block];
            if dimension == 0 {
                continue;
            }
            let mut preconditioner = operator.blocks[block];
            for (value, coupling) in preconditioner
                .values
                .iter_mut()
                .zip(&self.coupling[block].values)
            {
                *value -= coupling;
            }
            let Some(curvature) = curvature.get(offset..offset + dimension) else {
                return false;
            };
            if !factor.factor(&preconditioner, dimension, curvature) {
                return false;
            }
        }
        true
    }

    /// Write `B⁻¹ right` to `solution`, in ranges of at most `leaf_blocks` blocks on the current
    /// pool.
    pub(super) fn solve(
        &self,
        operator: ReducedBlocks<'_>,
        right: &[f64],
        solution: &mut [f64],
        leaf_blocks: usize,
    ) {
        solve_blocks(
            &self.factors,
            operator.offsets,
            operator.dimensions,
            right,
            solution,
            leaf_blocks,
        );
    }
}

/// The camera preconditioner of one retained workspace.
pub(super) enum CameraPreconditioner {
    /// Block Jacobi alone.
    BlockJacobi(BlockJacobi),
    /// Block Jacobi plus the additive coarse correction on the similarity motions.
    TwoLevel {
        smoother: BlockJacobi,
        coarse: Box<SimilarityCoarse>,
    },
}

impl CameraPreconditioner {
    pub(super) const fn smoother(&self) -> &BlockJacobi {
        match self {
            Self::BlockJacobi(smoother) | Self::TwoLevel { smoother, .. } => smoother,
        }
    }

    pub(super) const fn smoother_mut(&mut self) -> &mut BlockJacobi {
        match self {
            Self::BlockJacobi(smoother) | Self::TwoLevel { smoother, .. } => smoother,
        }
    }

    pub(super) fn retained_bytes(&self) -> usize {
        match self {
            Self::BlockJacobi(smoother) => smoother.retained_bytes(),
            Self::TwoLevel { smoother, coarse } => {
                smoother.retained_bytes() + coarse.retained_bytes()
            }
        }
    }

    /// Write `M⁻¹ right` to `solution`, the block-Jacobi step in ranges of at most `leaf_blocks`
    /// blocks on the current pool. With the coarse correction, return the block-Jacobi energy
    /// `rightᵀ B⁻¹ right`, the stop measure; `None` when it equals `rightᵀ solution`.
    pub(super) fn solve(
        &self,
        operator: ReducedBlocks<'_>,
        right: &[f64],
        solution: &mut [f64],
        leaf_blocks: usize,
    ) -> Option<f64> {
        self.smoother()
            .solve(operator, right, solution, leaf_blocks);
        let Self::TwoLevel { coarse, .. } = self else {
            return None;
        };
        let energy = dot(right, solution);
        coarse.add_correction(right, solution);
        Some(energy)
    }
}

/// Pivots of the equilibrated coarse matrix at or below this drop their generator: its part
/// `S`-orthogonal to the kept ones carries at most 1e-10 of its energy `NᵢᵀSNᵢ` (1e-5 of its
/// `S`-norm).
const COARSE_PIVOT_FLOOR: f64 = 1e-10;

/// The coarse space of the seven similarity generators and the factor of `NᵀSN`.
pub(super) struct SimilarityCoarse {
    /// The generators `N`, column-major: one column of the reduced dimension per generator.
    generators: Vec<f64>,
    /// `S N`, column-major.
    products: Vec<f64>,
    /// `1/√(NᵢᵀSNᵢ)`, which equilibrates the coarse matrix.
    scales: [f64; SIMILARITY_GENERATORS],
    /// The lower Cholesky factor of the equilibrated `NᵀSN` on the kept generators.
    factor: [[f64; SIMILARITY_GENERATORS]; SIMILARITY_GENERATORS],
    kept: [bool; SIMILARITY_GENERATORS],
}

impl SimilarityCoarse {
    /// Allocate a coarse space of `dimension` reduced coordinates.
    pub(super) fn new(dimension: usize) -> Self {
        Self {
            generators: vec![0.0; SIMILARITY_GENERATORS * dimension],
            products: vec![0.0; SIMILARITY_GENERATORS * dimension],
            scales: [0.0; SIMILARITY_GENERATORS],
            factor: [[0.0; SIMILARITY_GENERATORS]; SIMILARITY_GENERATORS],
            kept: [false; SIMILARITY_GENERATORS],
        }
    }

    /// Return the bytes of the coarse space of `dimension` reduced coordinates.
    pub(super) const fn bytes(dimension: usize) -> usize {
        2 * SIMILARITY_GENERATORS * dimension * std::mem::size_of::<f64>()
    }

    fn retained_bytes(&self) -> usize {
        (self.generators.capacity() + self.products.capacity()) * std::mem::size_of::<f64>()
    }

    /// Build the generators at `poses` and `sensors` in the chart of `layout` and `gauge`, take
    /// their products with `S` through `apply_operator`, and factor `NᵀSN`, dropping the
    /// generators that are zero or dependent on the previous ones.
    #[allow(clippy::needless_range_loop)] // The symmetric 7×7 matrix pairs row and column indices.
    pub(super) fn prepare(
        &mut self,
        layout: VariableLayout<'_>,
        gauge: GaugeState,
        poses: &[RelativePose],
        sensors: &[RelativePose],
        mut apply_operator: impl FnMut(&[f64], &mut [f64]),
    ) {
        camera_generators(layout, gauge, poses, sensors, &mut self.generators);
        let dimension = self.generators.len() / SIMILARITY_GENERATORS;
        let column = |generator: usize| generator * dimension..(generator + 1) * dimension;
        for generator in 0..SIMILARITY_GENERATORS {
            apply_operator(
                &self.generators[column(generator)],
                &mut self.products[column(generator)],
            );
        }
        let mut coarse = [[0.0; SIMILARITY_GENERATORS]; SIMILARITY_GENERATORS];
        for row in 0..SIMILARITY_GENERATORS {
            for other in 0..=row {
                let value = 0.5
                    * (dot(&self.generators[column(row)], &self.products[column(other)])
                        + dot(&self.generators[column(other)], &self.products[column(row)]));
                coarse[row][other] = value;
                coarse[other][row] = value;
            }
        }
        for (generator, scale) in self.scales.iter_mut().enumerate() {
            let diagonal = coarse[generator][generator];
            *scale = if diagonal.is_finite() && diagonal > 0.0 {
                diagonal.sqrt().recip()
            } else {
                0.0
            };
        }
        self.kept = [false; SIMILARITY_GENERATORS];
        self.factor = [[0.0; SIMILARITY_GENERATORS]; SIMILARITY_GENERATORS];
        for pivot in 0..SIMILARITY_GENERATORS {
            if self.scales[pivot] == 0.0 {
                continue;
            }
            let scaled = |row: usize, column: usize| {
                self.scales[row] * coarse[row][column] * self.scales[column]
            };
            let mut diagonal = scaled(pivot, pivot);
            for previous in 0..pivot {
                if self.kept[previous] {
                    diagonal -= self.factor[pivot][previous] * self.factor[pivot][previous];
                }
            }
            if !(diagonal.is_finite() && diagonal > COARSE_PIVOT_FLOOR) {
                continue;
            }
            let root = diagonal.sqrt();
            self.factor[pivot][pivot] = root;
            for row in pivot + 1..SIMILARITY_GENERATORS {
                let mut value = scaled(row, pivot);
                for previous in 0..pivot {
                    if self.kept[previous] {
                        value -= self.factor[row][previous] * self.factor[pivot][previous];
                    }
                }
                self.factor[row][pivot] = value / root;
            }
            self.kept[pivot] = true;
        }
    }

    /// Add `N E⁻¹ Nᵀ right` to `solution` on the kept generators.
    #[allow(clippy::needless_range_loop)] // The triangular solves pair row and column indices.
    fn add_correction(&self, right: &[f64], solution: &mut [f64]) {
        let dimension = self.generators.len() / SIMILARITY_GENERATORS;
        let mut coefficients = [0.0; SIMILARITY_GENERATORS];
        for generator in 0..SIMILARITY_GENERATORS {
            if self.kept[generator] {
                let column = &self.generators[generator * dimension..(generator + 1) * dimension];
                coefficients[generator] = self.scales[generator] * dot(column, right);
            }
        }
        for row in 0..SIMILARITY_GENERATORS {
            if !self.kept[row] {
                continue;
            }
            let mut value = coefficients[row];
            for previous in 0..row {
                if self.kept[previous] {
                    value -= self.factor[row][previous] * coefficients[previous];
                }
            }
            coefficients[row] = value / self.factor[row][row];
        }
        for row in (0..SIMILARITY_GENERATORS).rev() {
            if !self.kept[row] {
                continue;
            }
            let mut value = coefficients[row];
            for next in row + 1..SIMILARITY_GENERATORS {
                if self.kept[next] {
                    value -= self.factor[next][row] * coefficients[next];
                }
            }
            coefficients[row] = value / self.factor[row][row];
        }
        for generator in 0..SIMILARITY_GENERATORS {
            if !self.kept[generator] {
                continue;
            }
            let coefficient = self.scales[generator] * coefficients[generator];
            let column = &self.generators[generator * dimension..(generator + 1) * dimension];
            for (value, generator) in solution.iter_mut().zip(column) {
                *value += coefficient * generator;
            }
        }
    }
}
