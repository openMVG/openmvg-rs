// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Exact sparse-direct Schur factorization and the camera-rank certificate.

use crate::kernel::RelativePose;
use crate::kernel::multi_view::CameraPoseVariables;
use crate::numerics::sparse::{SparseCholesky, SymmetricPattern};

use super::super::schur::{
    HessianAccumulator, add_block_scalar, add_gram_scalar, add_scaled_pair, parameter_run_end,
};
use super::api::SparseCameraRankAssessment;
use super::workspace::{SparseScatter, SparseWorkspaceCore, rank_certificate_len};

pub(super) struct SparseHessian<'a> {
    pub(super) scatter: &'a SparseScatter,
    pub(super) values: &'a mut [f64],
    pub(super) pattern_complete: bool,
}

impl HessianAccumulator for SparseHessian<'_> {
    fn clear(&mut self) {
        self.values.fill(0.0);
        self.pattern_complete = true;
    }

    #[inline]
    fn add_symmetric(&mut self, row: usize, column: usize, value: f64) {
        match self.scatter.position(row, column) {
            Some(position) => self.values[position] += value,
            None => self.pattern_complete = false,
        }
    }

    fn is_finite(&self) -> bool {
        self.pattern_complete && self.values.iter().all(|value| value.is_finite())
    }

    #[inline]
    fn run_end(&self, parameters: &[usize], start: usize) -> usize {
        let block_remaining = parameters
            .get(start)
            .and_then(|&parameter| self.scatter.parameter_location(parameter))
            .and_then(|(block, local)| self.scatter.block_dimension(block)?.checked_sub(local))
            .unwrap_or(1);
        parameter_run_end(parameters, start, block_remaining)
    }

    #[inline]
    fn add_block(
        &mut self,
        rows: &[usize],
        columns: &[usize],
        lower: bool,
        value: impl FnMut(usize, usize) -> f64,
    ) {
        let (Some(row_run), Some(column_run)) = (
            self.scatter.parameter_run_location(rows),
            self.scatter.parameter_run_location(columns),
        ) else {
            return add_block_scalar(self, rows, columns, lower, value);
        };
        let square_lower = lower && row_run == column_run && rows.len() == columns.len();
        if row_run.0 == column_run.0 && !square_lower {
            return add_block_scalar(self, rows, columns, lower, value);
        }
        if self
            .add_edge_block(row_run, column_run, rows.len(), columns.len(), value)
            .is_none()
        {
            self.pattern_complete = false;
        }
    }

    #[inline]
    fn add_gram(
        &mut self,
        rows: &[usize],
        columns: &[usize],
        lower: bool,
        left: [&[f64]; 2],
        right: [&[f64]; 2],
    ) {
        // A lower run is also its own column run.
        let row_run = self.scatter.parameter_run_location(rows);
        let column_run = if lower {
            row_run
        } else {
            self.scatter.parameter_run_location(columns)
        };
        let (Some(row_run), Some(column_run)) = (row_run, column_run) else {
            return add_gram_scalar(self, rows, columns, lower, left, right);
        };
        let added = if row_run.0 != column_run.0 {
            self.add_edge_gram(row_run, column_run, left, right)
        } else if lower {
            // A fixed run length unrolls the triangle into straight-line code.
            match rows.len() {
                1 => self.add_diagonal_gram::<1>(row_run, left),
                2 => self.add_diagonal_gram::<2>(row_run, left),
                3 => self.add_diagonal_gram::<3>(row_run, left),
                4 => self.add_diagonal_gram::<4>(row_run, left),
                5 => self.add_diagonal_gram::<5>(row_run, left),
                6 => self.add_diagonal_gram::<6>(row_run, left),
                _ => return add_gram_scalar(self, rows, columns, lower, left, right),
            }
        } else {
            // A diagonal edge takes only the lower triangle of a whole run.
            return add_gram_scalar(self, rows, columns, lower, left, right);
        };
        if added.is_none() {
            self.pattern_complete = false;
        }
    }
}

impl SparseHessian<'_> {
    /// [`Self::add_edge_block`] for an off-diagonal Gram block of
    /// [`HessianAccumulator::add_gram`]: each stored scalar column segment is
    /// updated in one contiguous pass.
    #[inline]
    fn add_edge_gram(
        &mut self,
        row_run: (usize, usize),
        column_run: (usize, usize),
        left: [&[f64]; 2],
        right: [&[f64]; 2],
    ) -> Option<()> {
        // Stored edges are lower triangular in block order; an upper block is
        // written through its transpose.
        let ((row_block, row_local), (column_block, column_local), left, right) =
            if row_run.0 > column_run.0 {
                (row_run, column_run, left, right)
            } else {
                (column_run, row_run, right, left)
            };
        let starts = self
            .scatter
            .block_edge_column_starts(row_block, column_block)?;
        let starts = starts.get(column_local..column_local + right[0].len())?;
        for ((&start, &first), &second) in starts.iter().zip(right[0]).zip(right[1]) {
            let start = start + row_local;
            let column = self.values.get_mut(start..start + left[0].len())?;
            add_scaled_pair(column, left[0], first, left[1], second);
        }
        Some(())
    }

    /// The lower triangle of the Gram block of a run of `D` parameters from
    /// `local` in `block`, or `None` when the pattern does not hold it.
    #[inline(always)]
    fn add_diagonal_gram<const D: usize>(
        &mut self,
        (block, local): (usize, usize),
        terms: [&[f64]; 2],
    ) -> Option<()> {
        let starts = self.scatter.block_edge_column_starts(block, block)?;
        // Local copies cannot alias the values, so each entry is loaded and
        // stored once.
        let (starts, first, second) = (
            *starts.get(local..)?.first_chunk::<D>()?,
            *terms[0].first_chunk::<D>()?,
            *terms[1].first_chunk::<D>()?,
        );
        // Diagonal edges start each scalar column at its diagonal entry.
        for (j, &start) in starts.iter().enumerate() {
            let column = self.values.get_mut(start..start + D - j)?;
            add_scaled_pair(column, &first[j..], first[j], &second[j..], second[j]);
        }
        Some(())
    }

    /// Add a dense block through the scalar columns of its stored edge, or
    /// `None` when the pattern does not hold the block. Blocks on a diagonal
    /// edge must be square and lower triangular.
    #[inline]
    fn add_edge_block(
        &mut self,
        (row_block, row_local): (usize, usize),
        (column_block, column_local): (usize, usize),
        row_count: usize,
        column_count: usize,
        mut value: impl FnMut(usize, usize) -> f64,
    ) -> Option<()> {
        // Stored edges are lower triangular in block order; an upper block is
        // written through its transpose.
        if row_block < column_block {
            let starts = self
                .scatter
                .block_edge_column_starts(column_block, row_block)?;
            for (i, &start) in starts
                .get(row_local..row_local + row_count)?
                .iter()
                .enumerate()
            {
                let column = self
                    .values
                    .get_mut(start + column_local..start + column_local + column_count)?;
                for (j, target) in column.iter_mut().enumerate() {
                    *target += value(i, j);
                }
            }
            return Some(());
        }
        let starts = self
            .scatter
            .block_edge_column_starts(row_block, column_block)?;
        let starts = starts.get(column_local..column_local + column_count)?;
        if row_block > column_block {
            for (j, &start) in starts.iter().enumerate() {
                let column = self
                    .values
                    .get_mut(start + row_local..start + row_local + row_count)?;
                for (i, target) in column.iter_mut().enumerate() {
                    *target += value(i, j);
                }
            }
        } else {
            // Diagonal edges start each scalar column at its diagonal entry.
            for (j, &start) in starts.iter().enumerate() {
                let column = self.values.get_mut(start..start + row_count - j)?;
                for (offset, target) in column.iter_mut().enumerate() {
                    *target += value(j + offset, j);
                }
            }
        }
        Some(())
    }
}

/// Return `stepᵀ S step` for the assembled reduced system `S`, or NaN before the direct pattern
/// is built.
pub(super) fn hessian_quadratic_form(workspace: &SparseWorkspaceCore, step: &[f64]) -> f64 {
    let Some(cholesky) = workspace.cholesky.as_ref() else {
        return f64::NAN;
    };
    let (column_pointers, row_indices) = (
        cholesky.pattern().column_pointers(),
        cholesky.pattern().row_indices(),
    );
    let mut quadratic = 0.0;
    for column in 0..step.len() {
        let range = column_pointers[column]..column_pointers[column + 1];
        for index in range {
            let row = row_indices[index];
            let contribution = workspace.values[index] * step[row] * step[column];
            quadratic += if row == column {
                contribution
            } else {
                2.0 * contribution
            };
        }
    }
    quadratic
}

pub(super) fn factor_camera_system(workspace: &mut SparseWorkspaceCore) -> bool {
    workspace
        .cholesky
        .as_mut()
        .is_some_and(|cholesky| cholesky.factor(&workspace.values))
}

pub(super) fn solve_factored_camera_system(workspace: &mut SparseWorkspaceCore) -> bool {
    for (step, gradient) in workspace.step.iter_mut().zip(&workspace.gradient) {
        *step = -*gradient;
    }
    solve_factored_right_hand_side(workspace)
}

/// Solve the factored camera system for `workspace.step` in place.
///
/// The Newton step and the covariance queries share it; it does no symbolic analysis and no
/// allocation.
pub(super) fn solve_factored_right_hand_side(workspace: &mut SparseWorkspaceCore) -> bool {
    workspace
        .cholesky
        .as_mut()
        .is_some_and(|cholesky| cholesky.solve_in_place(&mut workspace.step))
}

/// The certificate floors each diagonal at `RANK_TOLERANCE_FACTOR * eps` times the unreduced
/// curvature of its coordinate before scaling, and counts an eigenvalue of the Jacobi-scaled
/// system as zero at or below `RANK_TOLERANCE_FACTOR * eps * D * R`, `R` the bound of
/// [`shifted_factorization`] on its largest eigenvalue.
const RANK_TOLERANCE_FACTOR: f64 = 64.0;

/// Certify the rank of the assembled reduced camera system against its expected gauge nullity.
///
/// It runs on the final undamped assembly `A` of a direct or retained solve, and on the
/// assembly of a covariance query. The certificate is an inertia test on the Jacobi-scaled
/// system `S A S`, whose diagonal is one: it bounds the largest eigenvalue by the largest
/// absolute row sum `R` of `S A S` and asks whether `S A S − τ I`, with τ = 64·ε·D·max(R, 1), is
/// positive definite. By Sylvester's law of inertia, that holds exactly when every eigenvalue of
/// `S A S` exceeds τ. `R` is at least the spectral radius, so τ is at least the cutoff
/// 64·ε·D·λmax of the dense spectral rank: the certificate never counts an eigenvalue at or below
/// that cutoff, and counts one as zero up to R / λmax times above it. A bare LLT has no margin:
/// on a system with an exact null direction its last pivot is rounding of either sign, so it can
/// report full rank.
///
/// Each coordinate is scaled by its own diagonal, floored at 64·ε times the coordinate's
/// unreduced curvature: the workspace's damping diagonal, the curvature before point elimination,
/// floored within its block of one unit. Elimination subtracts from that curvature, so a
/// remainder below its rounding gives no scale of its own. Floor and diagonal share the
/// coordinate's units, so `S A S`, and with it the verdict, does not depend on the units of the
/// scene. An expected scale null is lifted first, by adding the unreduced curvature of the camera
/// translation coordinate of largest magnitude to that coordinate.
///
/// The certificate works on the values in place and restores their diagonal bit for bit; it runs
/// on one thread, in the scratch reserved at construction. A failed certificate then searches for
/// its near-null direction ([`near_null_cameras`]) in the same scratch and factor, with the
/// certificate's scaling and bound; it allocates at most the lists of cameras and free sensors,
/// and leaves the factor discarded, as the failed factorization left it. A certificate that
/// passes leaves the factor of its shifted system, which [`sensor_marginals`] reads.
pub(super) fn certify_camera_rank(
    workspace: &mut SparseWorkspaceCore,
    poses: &[RelativePose],
    expected_gauge_nullity: usize,
) -> SparseCameraRankAssessment {
    use SparseCameraRankAssessment::{FullRank, OnlyExpectedScaleGauge, RankDeficientOrIndefinite};
    workspace.rank_deficient_cameras.clear();
    workspace.rank_deficient_sensors.clear();
    let dimension = workspace.layout.dimension();
    if dimension == 0 {
        return FullRank;
    }
    let anchor = match expected_gauge_nullity {
        0 => None,
        1 => match scale_anchor(workspace, poses) {
            Some(anchor) => Some(anchor),
            None => return RankDeficientOrIndefinite,
        },
        _ => return RankDeficientOrIndefinite,
    };
    let SparseWorkspaceCore {
        cholesky,
        values,
        rank_certificate,
        diagonal,
        layout,
        rank_deficient_cameras,
        rank_deficient_sensors,
        ..
    } = workspace;
    let Some(cholesky) = cholesky.as_mut() else {
        return RankDeficientOrIndefinite;
    };
    match rank_cutoff(cholesky, values, diagonal, rank_certificate, anchor) {
        RankCutoff::Exceeded if anchor.is_some() => OnlyExpectedScaleGauge,
        RankCutoff::Exceeded => FullRank,
        RankCutoff::NotExceeded(cutoff) => {
            near_null_cameras(
                cholesky,
                values,
                rank_certificate,
                NearNullSystem {
                    anchor,
                    curvature: diagonal,
                    cutoff,
                    camera_offsets: layout.camera_offsets(),
                    camera_dimensions: layout.camera_dimensions(),
                    sensor_offsets: layout.sensor_offsets(),
                    sensor_dimensions: layout.sensor_dimensions(),
                },
                rank_deficient_cameras,
                rank_deficient_sensors,
            );
            RankDeficientOrIndefinite
        }
        RankCutoff::Refused => RankDeficientOrIndefinite,
    }
}

/// What the inertia test of [`rank_cutoff`] found.
enum RankCutoff {
    /// Every eigenvalue of the scaled system exceeds the cutoff.
    Exceeded,
    /// Some eigenvalue does not. The scratch holds the saved diagonal, then the Jacobi scaling.
    NotExceeded(Cutoff),
    /// The test could not run: the storage does not match the pattern, a diagonal entry is
    /// missing, a value or the bound is not finite, or an unreduced curvature is not positive
    /// and finite.
    Refused,
}

/// The numbers a failed inertia test used, which the near-null search reuses.
#[derive(Clone, Copy)]
struct Cutoff {
    /// max(R, 1), with `R` the largest absolute row sum of `S A S`, a bound on its eigenvalues.
    largest_eigenvalue: f64,
    /// τ = 64·ε·D·max(R, 1).
    shift: f64,
}

/// Test whether every eigenvalue of the Jacobi-scaled symmetric matrix `values`, after the
/// unreduced curvature `curvature[anchor]` is added to the diagonal entry `anchor`, exceeds
/// 64·ε·D·max(R, 1), `D` being the dimension of `cholesky`'s pattern.
///
/// `curvature` holds the unreduced curvature of each coordinate, against which
/// [`shifted_factorization`] floors its diagonal. The diagonal of `values` changes during the
/// test and is restored bit for bit from `scratch`, which holds [`rank_certificate_len`] values:
/// the saved diagonal, then the 3·D values of [`shifted_factorization`]. Like the factorization,
/// the test reads only the entries on and below the diagonal. A missing diagonal entry refuses
/// the test.
fn rank_cutoff(
    cholesky: &mut SparseCholesky,
    values: &mut [f64],
    curvature: &[f64],
    scratch: &mut [f64],
    anchor: Option<usize>,
) -> RankCutoff {
    let dimension = cholesky.pattern().dimension();
    if values.len() != cholesky.pattern().value_count()
        || curvature.len() != dimension
        || scratch.len() != rank_certificate_len(dimension)
    {
        return RankCutoff::Refused;
    }
    let (saved, vectors) = scratch.split_at_mut(dimension);
    for (column, saved) in saved.iter_mut().enumerate() {
        let Some(slot) = sparse_position(cholesky.pattern(), column, column) else {
            return RankCutoff::Refused;
        };
        *saved = values[slot];
    }
    if let Some(anchor) = anchor
        && let Some(slot) = sparse_position(cholesky.pattern(), anchor, anchor)
    {
        values[slot] += curvature[anchor];
    }
    let cutoff = shifted_factorization(cholesky, values, curvature, vectors);
    for (column, &saved) in saved.iter().enumerate() {
        if let Some(slot) = sparse_position(cholesky.pattern(), column, column) {
            values[slot] = saved;
        }
    }
    cutoff
}

/// Test whether `S A S − τ I` is positive definite, for the matrix `A` of `values` on
/// `cholesky`'s pattern, its Jacobi scaling `S` and τ = 64·ε·D·max(R, 1).
///
/// `S` scales coordinate i by `1 / sqrt(max(a_ii, 64·ε·curvature[i]))`. `R` is the largest
/// absolute row sum of `S A S`, which bounds the modulus of every eigenvalue of a symmetric
/// matrix (Gershgorin), from one pass over the stored entries: an entry below the diagonal
/// counts in its row and in its column. The factorization takes the congruent `A − τ S⁻²`
/// instead: congruence by the positive diagonal `S` keeps the inertia, so only the diagonal of
/// `values` changes. `vectors` holds `3 * D` values of scratch: it keeps the diagonal of `S` in
/// its first `D`, and the row sums take the next `D`.
fn shifted_factorization(
    cholesky: &mut SparseCholesky,
    values: &mut [f64],
    curvature: &[f64],
    vectors: &mut [f64],
) -> RankCutoff {
    let pattern = cholesky.pattern();
    let dimension = pattern.dimension();
    let (column_pointers, row_indices) = (pattern.column_pointers(), pattern.row_indices());
    let (scale, vectors) = vectors.split_at_mut(dimension);
    let row_sums = &mut vectors[..dimension];

    for ((column, scale), &curvature) in scale.iter_mut().enumerate().zip(curvature) {
        let Some(slot) = sparse_position(pattern, column, column) else {
            return RankCutoff::Refused;
        };
        let diagonal = values[slot];
        if !(diagonal.is_finite() && curvature.is_finite() && curvature > 0.0) {
            return RankCutoff::Refused;
        }
        *scale = scaled_diagonal_floor(diagonal, curvature).sqrt().recip();
        if !scale.is_finite() {
            return RankCutoff::Refused;
        }
    }

    row_sums.fill(0.0);
    for column in 0..dimension {
        for index in column_pointers[column]..column_pointers[column + 1] {
            let row = row_indices[index];
            if row < column {
                continue;
            }
            let magnitude = (values[index] * scale[row] * scale[column]).abs();
            row_sums[column] += magnitude;
            if row != column {
                row_sums[row] += magnitude;
            }
        }
    }
    if !row_sums.iter().all(|sum| sum.is_finite()) {
        return RankCutoff::Refused;
    }
    let largest_eigenvalue = row_sums.iter().copied().fold(1.0, f64::max);
    let shift = RANK_TOLERANCE_FACTOR * f64::EPSILON * dimension as f64 * largest_eigenvalue;
    for (column, &curvature) in curvature.iter().enumerate() {
        if let Some(slot) = sparse_position(pattern, column, column) {
            values[slot] -= shift * scaled_diagonal_floor(values[slot], curvature);
        }
    }
    if cholesky.factor(values) {
        RankCutoff::Exceeded
    } else {
        RankCutoff::NotExceeded(Cutoff {
            largest_eigenvalue,
            shift,
        })
    }
}

/// The entry of `S⁻²` for a diagonal entry and the unreduced curvature of its coordinate:
/// `max(diagonal, 64·ε·curvature)`.
fn scaled_diagonal_floor(diagonal: f64, curvature: f64) -> f64 {
    diagonal.max(RANK_TOLERANCE_FACTOR * f64::EPSILON * curvature)
}

/// The fixed start of the inverse iteration, 1 + (i mod 7)·10⁻³ at coordinate `i`.
///
/// Fixed, it makes the bits depend on the matrix alone. A constant start would be orthogonal to
/// every direction that moves two alike cameras by opposite amounts; the small ramp, of period 7,
/// breaks that symmetry for any two cameras whose first coordinates are not a multiple of 7
/// apart.
fn fill_start_vector(x: &mut [f64]) {
    for (index, value) in x.iter_mut().enumerate() {
        *value = 1.0 + (index % 7) as f64 * 1e-3;
    }
}

/// Compute `y = A x` for the symmetric `A` whose lower triangle `values` lies on the compressed
/// columns `column_pointers` and `row_indices`; entries above the diagonal are ignored. It is the
/// inner loop of the marginal refinement, so it is always inlined.
#[inline(always)]
fn symmetric_lower_product(
    column_pointers: &[usize],
    row_indices: &[usize],
    values: &[f64],
    x: &[f64],
    y: &mut [f64],
) {
    y.fill(0.0);
    for (column, &x_column) in x.iter().enumerate() {
        let mut sum = 0.0;
        for index in column_pointers[column]..column_pointers[column + 1] {
            let row = row_indices[index];
            if row > column {
                y[row] += values[index] * x_column;
                sum += values[index] * x[row];
            } else if row == column {
                sum += values[index] * x_column;
            }
        }
        y[column] += sum;
    }
}

fn scale_anchor(workspace: &SparseWorkspaceCore, poses: &[RelativePose]) -> Option<usize> {
    let mut best = None;
    let mut magnitude = 0.0;
    for (camera, pose) in poses.iter().enumerate().skip(1) {
        let dimension = workspace.layout.camera_dimensions()[camera];
        let translation_offset = match workspace.signature.pose_variables() {
            CameraPoseVariables::RotationAndTranslation if dimension >= 6 => 3,
            CameraPoseVariables::TranslationOnly if dimension >= 3 => 0,
            CameraPoseVariables::RotationAndTranslation | CameraPoseVariables::TranslationOnly => {
                continue;
            }
        };
        if dimension < translation_offset + 3 {
            continue;
        }
        let offset = workspace.layout.camera_offsets()[camera];
        for coordinate in 0..3 {
            let candidate = pose.translation[coordinate].abs();
            if candidate > magnitude {
                magnitude = candidate;
                best = Some(offset + translation_offset + coordinate);
            }
        }
    }
    best.filter(|_| magnitude > 0.0)
}

fn sparse_position(pattern: &SymmetricPattern, row: usize, column: usize) -> Option<usize> {
    let range = pattern.column_pointers()[column]..pattern.column_pointers()[column + 1];
    pattern.row_indices()[range.clone()]
        .binary_search(&row)
        .ok()
        .map(|local| range.start + local)
}

pub(super) fn add_sparse_symmetric(
    workspace: &mut SparseWorkspaceCore,
    row: usize,
    column: usize,
    value: f64,
) -> bool {
    let Some(position) = workspace.scatter.position(row, column) else {
        return false;
    };
    workspace.values[position] += value;
    true
}

/// Inverse iterations of the near-null search.
///
/// With the shift μ that factored, one step shrinks the part of the iterate along an eigenvalue
/// λ of `S A S`, relative to the part along the smallest, λ₁, by (λ₁ + μ) / (λ + μ). The
/// certificate failed, so λ₁ ≤ τ ≤ μ, and the factor is at most 1/2 wherever λ ≥ 3μ: 40 steps
/// take those parts below 2⁻⁴⁰ ≈ 10⁻¹² in amplitude, 10⁻²⁴ in energy, far below any share that
/// counts. The eigenvalues under 3μ stay mixed in, and the list names their cameras as well:
/// when μ is τ or 10τ, they are near-null too.
const NEAR_NULL_ITERATIONS: usize = 40;

/// The system a failed certificate tested, for [`near_null_cameras`].
struct NearNullSystem<'a> {
    /// The diagonal entry the certificate lifted by its unreduced curvature, for an expected
    /// scale null.
    anchor: Option<usize>,
    /// The unreduced curvature of each coordinate, the reference of the certificate's floor.
    curvature: &'a [f64],
    /// The certificate's bound and shift.
    cutoff: Cutoff,
    camera_offsets: &'a [usize],
    camera_dimensions: &'a [usize],
    /// The free sensors' blocks, which follow the cameras in the participation ratio.
    sensor_offsets: &'a [usize],
    sensor_dimensions: &'a [usize],
}

/// Where a failed certificate's near-null direction lies: the cameras and the free sensors the
/// direction moves, written to `cameras` and `sensors` in ascending order.
///
/// The direction is the eigenvector of the smallest eigenvalue of `S A S`, the certificate's
/// Jacobi-scaled system with its lift added. Inverse iteration finds it on `S A S + μ I`, with
/// `μ = 10^k τ` for the first `k ≥ 0` that factors, through the congruent `A + μ S⁻²`:
/// `(S A S + μ I)⁻¹ v = S⁻¹ (A + μ S⁻²)⁻¹ S⁻¹ v`. The search gives up after the first μ above
/// the certificate's bound `max(R, 1)`: `S A S + μ I` is then positive definite even where
/// `S A S` is indefinite, whose eigenvalues are at least −R, and a larger shift would no longer
/// single out the smallest eigenvalue. [`locate_near_null_direction`] says which cameras it
/// reports.
///
/// The search starts from what the failed certificate left in `scratch`, the saved diagonal and
/// the diagonal of `S`, and reuses τ and the bound; the rest of `scratch` holds the iterate and
/// the camera energies. The diagonal of `values` is restored bit for bit, and the factor is
/// discarded, as the failed certificate left it. Both lists stay empty when no shift factors.
fn near_null_cameras(
    cholesky: &mut SparseCholesky,
    values: &mut [f64],
    scratch: &mut [f64],
    system: NearNullSystem<'_>,
    cameras: &mut Vec<usize>,
    sensors: &mut Vec<usize>,
) {
    cameras.clear();
    sensors.clear();
    let dimension = cholesky.pattern().dimension();
    if scratch.len() != rank_certificate_len(dimension) {
        return;
    }
    let (saved, rest) = scratch.split_at_mut(dimension);
    let (scale, rest) = rest.split_at_mut(dimension);
    let (vector, energy) = rest.split_at_mut(dimension);
    let lifted = |column: usize| match system.anchor {
        Some(anchor) if anchor == column => saved[column] + system.curvature[column],
        _ => saved[column],
    };
    let Cutoff {
        largest_eigenvalue,
        shift,
    } = system.cutoff;
    let mut power = 0;
    let factored = loop {
        let mu = shift * 10f64.powi(power);
        for column in 0..dimension {
            if let Some(slot) = sparse_position(cholesky.pattern(), column, column) {
                let value = lifted(column);
                values[slot] = value + mu * scaled_diagonal_floor(value, system.curvature[column]);
            }
        }
        if cholesky.factor(values) {
            break true;
        }
        if mu > largest_eigenvalue {
            break false;
        }
        power += 1;
    };
    for (column, &saved) in saved.iter().enumerate() {
        if let Some(slot) = sparse_position(cholesky.pattern(), column, column) {
            values[slot] = saved;
        }
    }
    if factored {
        locate_near_null_direction(cholesky, scale, vector, energy, &system, cameras);
        // The blocks after the cameras are the free sensors.
        let camera_count = system.camera_offsets.len();
        let first_sensor = cameras.partition_point(|&block| block < camera_count);
        sensors.extend(
            cameras
                .drain(first_sensor..)
                .map(|block| block - camera_count),
        );
    }
    cholesky.discard_factor();
}

/// Inverse iteration on the factor of `A + μ S⁻²` from [`fill_start_vector`] in `vector`, then
/// the blocks that the iterate moves: as many as its participation ratio, largest first.
///
/// The blocks are the cameras, then the free sensors, numbered after the cameras. With eᵢ the
/// share of the iterate's energy on block i, the participation ratio 1 / Σ eᵢ² is the effective
/// number of blocks the direction moves: 1 when one block holds all of it, k when k blocks hold
/// equal shares, 1.6 for shares of 0.76 and 0.23. The list holds the blocks of largest share, as
/// many as the ratio rounded to the nearest integer, and no block without energy. Rounding up
/// would add a camera for any tail, however small, such as a share of 10⁻¹⁴ left by rounding.
/// Each block's share is kept in `energy` at its first coordinate. `blocks` stays empty when a
/// solve fails.
fn locate_near_null_direction(
    cholesky: &mut SparseCholesky,
    scale: &[f64],
    vector: &mut [f64],
    energy: &mut [f64],
    system: &NearNullSystem<'_>,
    blocks: &mut Vec<usize>,
) {
    fill_start_vector(vector);
    for _ in 0..NEAR_NULL_ITERATIONS {
        let norm = vector.iter().map(|value| value * value).sum::<f64>().sqrt();
        if !(norm.is_finite() && norm > 0.0) {
            return;
        }
        for (value, &scale) in vector.iter_mut().zip(scale) {
            *value = *value / norm / scale;
        }
        if !cholesky.solve_in_place(vector) {
            return;
        }
        for (value, &scale) in vector.iter_mut().zip(scale) {
            *value /= scale;
        }
    }
    let total = vector.iter().map(|value| value * value).sum::<f64>();
    if !(total.is_finite() && total > 0.0) {
        return;
    }
    let offsets = || {
        system
            .camera_offsets
            .iter()
            .chain(system.sensor_offsets)
            .zip(
                system
                    .camera_dimensions
                    .iter()
                    .chain(system.sensor_dimensions),
            )
    };
    for (block, (&offset, &size)) in offsets().enumerate() {
        if size == 0 {
            continue;
        }
        energy[offset] = vector[offset..offset + size]
            .iter()
            .map(|value| value * value)
            .sum::<f64>()
            / total;
        blocks.push(block);
    }
    let camera_count = system.camera_offsets.len();
    let share_of = |block: usize| {
        energy[match block.checked_sub(camera_count) {
            None => system.camera_offsets[block],
            Some(sensor) => system.sensor_offsets[sensor],
        }]
    };
    let shares = blocks.iter().map(|&block| share_of(block)).sum::<f64>();
    let squares = blocks
        .iter()
        .map(|&block| share_of(block) * share_of(block))
        .sum::<f64>();
    if !(shares.is_finite() && squares > 0.0) {
        blocks.clear();
        return;
    }
    let count = (shares * shares / squares).round() as usize;
    blocks.sort_by(|&left, &right| {
        share_of(right)
            .total_cmp(&share_of(left))
            .then(left.cmp(&right))
    });
    let moved = blocks
        .iter()
        .take_while(|&&block| share_of(block) > 0.0)
        .count();
    blocks.truncate(count.min(moved));
    blocks.sort_unstable();
}

/// Write the marginal covariance of each free sensor's six coordinates, rotation then
/// translation, to the workspace in sensor order, row-major.
///
/// The covariance is the sensor's diagonal block of `A⁻¹`, for the reduced camera system `A` in
/// `values` that a certificate passed with no expected null; the driver calls it only then.
///
/// The certificate leaves the factor of the shifted `M = A − τ S⁻²`. Each column `x = A⁻¹ eₖ`
/// starts at `M⁻¹ eₖ` and takes the iterative refinement `x ← x + M⁻¹ (eₖ − A x)`: as
/// `A = M + τ S⁻²`, a step multiplies the error by `τ M⁻¹ S⁻²`, whose spectral radius
/// ρ = τ / (λmin − τ) for the smallest eigenvalue λmin of `S A S` is small unless λmin lies near
/// the certificate's cutoff τ. The first correction is the shift's own effect on the column,
/// `−τ M⁻¹ S⁻² x₀`, which is `−ρ x₀` along the weakest direction: a column that it moves by more
/// than half its length has ρ > 1/2, so λmin < 3τ, where the refinement need not converge, and
/// then no covariance is reported. Otherwise the refinement stops at the first
/// correction that does not shrink, the rounding level, and after at most 53 steps, the bits of
/// an `f64`. The block is then symmetrized, `(C + Cᵀ) / 2`, and reported only when it is
/// positive definite, which its Cholesky factorization tests: a covariance is never indefinite.
///
/// No factorization of the camera system runs: the solves reuse the certificate's factor, and
/// the products read `values` on its pattern, in the certificate's scratch, on one thread. A
/// failed first solve, a column too near the cutoff or a block that is not positive definite
/// leaves no covariance at all; a correction solve that fails stops that column's refinement.
pub(super) fn sensor_marginals(workspace: &mut SparseWorkspaceCore) {
    let SparseWorkspaceCore {
        cholesky,
        values,
        rank_certificate,
        layout,
        sensor_covariances,
        ..
    } = workspace;
    sensor_covariances.clear();
    let dimension = layout.dimension();
    let Some(cholesky) = cholesky.as_mut() else {
        return;
    };
    if rank_certificate.len() != rank_certificate_len(dimension)
        || values.len() != cholesky.pattern().value_count()
    {
        return;
    }
    let (column, rest) = rank_certificate.split_at_mut(dimension);
    let correction = &mut rest[..dimension];
    for (&offset, &size) in layout
        .sensor_offsets()
        .iter()
        .zip(layout.sensor_dimensions())
    {
        if size != 6 {
            continue;
        }
        let mut block = [0.0; 36];
        for coordinate in 0..6 {
            let target = offset + coordinate;
            column.fill(0.0);
            column[target] = 1.0;
            if !cholesky.solve_in_place(column) {
                sensor_covariances.clear();
                return;
            }
            // The first correction may be at most half the start, in length.
            let mut previous = 0.25 * column.iter().map(|value| value * value).sum::<f64>();
            for step in 0..f64::MANTISSA_DIGITS {
                let pattern = cholesky.pattern();
                symmetric_lower_product(
                    pattern.column_pointers(),
                    pattern.row_indices(),
                    values,
                    column,
                    correction,
                );
                for value in correction.iter_mut() {
                    *value = -*value;
                }
                correction[target] += 1.0;
                if !cholesky.solve_in_place(correction) {
                    break;
                }
                let size = correction.iter().map(|value| value * value).sum::<f64>();
                // The solve checked that the correction is finite.
                if size >= previous {
                    if step == 0 {
                        sensor_covariances.clear();
                        return;
                    }
                    break;
                }
                previous = size;
                for (value, &step) in column.iter_mut().zip(correction.iter()) {
                    *value += step;
                }
            }
            for row in 0..6 {
                block[6 * row + coordinate] = column[offset + row];
            }
        }
        for row in 0..6 {
            for other in 0..row {
                let mean = 0.5 * (block[6 * row + other] + block[6 * other + row]);
                block[6 * row + other] = mean;
                block[6 * other + row] = mean;
            }
        }
        if !positive_definite(&block) {
            sensor_covariances.clear();
            return;
        }
        sensor_covariances.push(block);
    }
}

/// Whether the symmetric row-major 6 × 6 `block` is positive definite: its Cholesky factorization
/// meets only positive pivots.
fn positive_definite(block: &[f64; 36]) -> bool {
    let mut factor = [0.0; 36];
    for row in 0..6 {
        for column in 0..=row {
            let sum = (0..column).fold(block[6 * row + column], |sum, k| {
                sum - factor[6 * row + k] * factor[6 * column + k]
            });
            if row == column {
                // A NaN pivot fails as a non-positive one.
                if sum.is_nan() || sum <= 0.0 {
                    return false;
                }
                factor[6 * row + row] = sum.sqrt();
            } else {
                factor[6 * row + column] = sum / factor[6 * column + column];
            }
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::{RANK_TOLERANCE_FACTOR, RankCutoff, positive_definite, rank_cutoff};
    use crate::numerics::sparse::{SparseCholesky, SymmetricPattern};
    use nalgebra::{DMatrix, DVector};

    /// The unreduced curvature the tests pair with `matrix`: its diagonal as one block of one
    /// unit, floored as the damping diagonal is, at 64·ε times the largest, or 1 when no entry is
    /// positive.
    fn curvature(matrix: &DMatrix<f64>) -> Vec<f64> {
        let largest = matrix.diagonal().iter().copied().fold(0.0, f64::max);
        let floor = if largest > 0.0 {
            RANK_TOLERANCE_FACTOR * f64::EPSILON * largest
        } else {
            1.0
        };
        matrix
            .diagonal()
            .iter()
            .map(|value| value.max(floor))
            .collect()
    }

    /// The eigenvalues of the matrix the certificate tests, `matrix` scaled as it scales it, and
    /// the certificate's bound max(R, 1), `R` the largest absolute row sum of that matrix.
    fn scaled_spectrum(matrix: &DMatrix<f64>) -> (DVector<f64>, f64) {
        let dimension = matrix.nrows();
        let curvature = curvature(matrix);
        let scale = DVector::from_fn(dimension, |index, _| {
            let floor = RANK_TOLERANCE_FACTOR * f64::EPSILON * curvature[index];
            matrix[(index, index)].max(floor).sqrt().recip()
        });
        let scaled = DMatrix::from_fn(dimension, dimension, |row, column| {
            matrix[(row, column)] * scale[row] * scale[column]
        });
        let bound = scaled
            .row_iter()
            .map(|row| row.iter().map(|value| value.abs()).sum::<f64>())
            .fold(1.0, f64::max);
        (scaled.symmetric_eigenvalues(), bound)
    }

    /// The dense spectral rank whose cutoff the certificate keeps, as its oracle: the rank of the
    /// certificate's scaled matrix, counting the eigenvalues above 64·ε·D·λmax, or `None` when
    /// one lies below minus that cutoff.
    fn spectral_rank(matrix: &DMatrix<f64>) -> Option<usize> {
        let (eigenvalues, _) = scaled_spectrum(matrix);
        let cutoff =
            RANK_TOLERANCE_FACTOR * f64::EPSILON * matrix.nrows() as f64 * eigenvalues.amax();
        if eigenvalues.iter().any(|&value| value < -cutoff) {
            return None;
        }
        Some(eigenvalues.iter().filter(|&&value| value > cutoff).count())
    }

    /// The certificate of `matrix` with [`curvature`], its lower triangle stored on a dense
    /// pattern, which it must leave unchanged.
    fn certifies_full_rank(matrix: &DMatrix<f64>) -> bool {
        let dimension = matrix.nrows();
        let (mut column_pointers, mut row_indices, mut values) = (vec![0], Vec::new(), Vec::new());
        for column in 0..dimension {
            for row in column..dimension {
                row_indices.push(row);
                values.push(matrix[(row, column)]);
            }
            column_pointers.push(row_indices.len());
        }
        let pattern = SymmetricPattern::new(dimension, column_pointers, row_indices).unwrap();
        let mut cholesky = SparseCholesky::analyze(pattern).unwrap();
        assert!(cholesky.reserve(1));
        let before: Vec<u64> = values.iter().map(|value| value.to_bits()).collect();
        let mut scratch = vec![0.0; 4 * dimension];
        let full_rank = matches!(
            rank_cutoff(
                &mut cholesky,
                &mut values,
                &curvature(matrix),
                &mut scratch,
                None
            ),
            RankCutoff::Exceeded
        );
        let after: Vec<u64> = values.iter().map(|value| value.to_bits()).collect();
        assert_eq!(after, before);
        full_rank
    }

    struct Random(u64);

    impl Random {
        /// Uniform in [-0.5, 0.5).
        fn next(&mut self) -> f64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 11) as f64 / (1_u64 << 53) as f64 - 0.5
        }
    }

    /// Symmetric `F S Fᵀ` with `F` random `dimension × rank` and `S` a sign pattern.
    fn random_symmetric(
        dimension: usize,
        rank: usize,
        indefinite: bool,
        random: &mut Random,
    ) -> DMatrix<f64> {
        let factor = DMatrix::from_fn(dimension, rank, |_, _| random.next());
        let signs = DVector::from_fn(rank, |index, _| {
            if indefinite && index % 3 == 2 {
                -1.0
            } else {
                1.0
            }
        });
        &factor * DMatrix::from_diagonal(&signs) * factor.transpose()
    }

    #[test]
    fn certificate_reports_null_directions_and_indefiniteness() {
        let mut random = Random(0x2545_f491_4f6c_dd1d);
        for (dimension, rank, indefinite, full) in [
            (40, 40, false, true),
            (40, 33, false, false),
            (40, 39, false, false),
            (40, 40, true, false),
        ] {
            let matrix = random_symmetric(dimension, rank, indefinite, &mut random);
            let oracle = spectral_rank(&matrix);
            assert_eq!(oracle == Some(dimension), full, "rank {rank}, {oracle:?}");
            assert_eq!(certifies_full_rank(&matrix), full, "rank {rank}");
        }
        let from_rows =
            |rows: [[f64; 3]; 3]| DMatrix::from_fn(3, 3, |row, column| rows[row][column]);
        let full = from_rows([[1.0, 0.0, 0.0], [0.0, 1e-6, 0.0], [0.0, 0.0, 2.0]]);
        assert!(certifies_full_rank(&full));
        // A null direction inside rounding, one along a coordinate axis, and one along none.
        let roundoff = from_rows([
            [1.0, 1.0, 0.0],
            [1.0, 1.0 - f64::EPSILON, 0.0],
            [0.0, 0.0, 0.5],
        ]);
        let deficient = from_rows([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]);
        // 105 I - v v^T with v = [1, 2, 10].
        let rotated_null = from_rows([
            [104.0, -2.0, -10.0],
            [-2.0, 101.0, -20.0],
            [-10.0, -20.0, 5.0],
        ]);
        let indefinite = from_rows([[1.0, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, -1e-3]]);
        let zero = DMatrix::zeros(3, 3);
        let mut not_finite = full.clone();
        not_finite[(1, 1)] = f64::NAN;
        for matrix in [
            roundoff,
            deficient,
            rotated_null,
            indefinite,
            zero,
            not_finite,
        ] {
            assert!(!certifies_full_rank(&matrix), "{matrix}");
        }
    }

    #[test]
    fn certificate_refuses_a_pattern_without_a_diagonal_entry() {
        // [[2, 1], [1, 0]] with the zero diagonal entry not stored.
        let pattern = SymmetricPattern::new(2, vec![0, 2, 2], vec![0, 1]).unwrap();
        let mut cholesky = SparseCholesky::analyze(pattern).unwrap();
        assert!(cholesky.reserve(1));
        assert!(matches!(
            rank_cutoff(
                &mut cholesky,
                &mut [2.0, 1.0],
                &[2.0, 1.0],
                &mut [0.0; 8],
                None
            ),
            RankCutoff::Refused
        ));
    }

    /// A zero diagonal entry against a positive curvature is a null coordinate, which the test
    /// rejects; a curvature that is zero, negative or not finite gives no floor, and the test
    /// refuses to run.
    #[test]
    fn certificate_floors_against_a_positive_finite_curvature_only() {
        // [[1, 0], [0, 0]], both diagonal entries stored.
        let pattern = SymmetricPattern::new(2, vec![0, 2, 3], vec![0, 1, 1]).unwrap();
        let mut cholesky = SparseCholesky::analyze(pattern).unwrap();
        assert!(cholesky.reserve(1));
        let mut values = [1.0, 0.0, 0.0];
        let mut scratch = [0.0; 8];
        assert!(matches!(
            rank_cutoff(&mut cholesky, &mut values, &[1.0, 1.0], &mut scratch, None),
            RankCutoff::NotExceeded(_)
        ));
        for curvature in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(matches!(
                rank_cutoff(
                    &mut cholesky,
                    &mut values,
                    &[1.0, curvature],
                    &mut scratch,
                    None
                ),
                RankCutoff::Refused
            ));
        }
        assert_eq!(values, [1.0, 0.0, 0.0]);
    }

    /// A unit-diagonal 16 × 16 matrix whose smallest eigenvalue, 7e-13, lies below the cutoff
    /// 64·ε·D·λmax = 9.1e-13, with λmax = 4 along a direction that a start vector of period 7 is
    /// orthogonal to: the first 14 coordinates are correlated by ±3/13, the same sign within each
    /// half of seven, and the last two by 1 − 7e-13. The row-sum bound is λmax itself here, so the
    /// certificate gives the oracle's verdict.
    #[test]
    fn certificate_cutoff_is_never_below_the_spectral_one() {
        let dimension = 16;
        let mut matrix = DMatrix::identity(dimension, dimension);
        for row in 0..14 {
            for column in 0..14 {
                if row != column {
                    let sign = if (row < 7) == (column < 7) { 1.0 } else { -1.0 };
                    matrix[(row, column)] = sign * 3.0 / 13.0;
                }
            }
        }
        matrix[(14, 15)] = 1.0 - 7e-13;
        matrix[(15, 14)] = 1.0 - 7e-13;
        let (eigenvalues, bound) = scaled_spectrum(&matrix);
        assert!((eigenvalues.max() - 4.0).abs() < 1e-12 && (bound - 4.0).abs() < 1e-12);
        assert_eq!(spectral_rank(&matrix), Some(dimension - 1));
        assert!(!certifies_full_rank(&matrix));
    }

    /// One eigenvalue at `epsilon` times the largest, under a random rotation and optionally a
    /// diagonal scaling over six orders of magnitude. The certificate never passes a matrix with
    /// an eigenvalue at or below the oracle's cutoff 64·ε·D·λmax. Its own cutoff,
    /// 64·ε·D·max(R, 1), is 3.8e-12 to 4.0e-12 for 60 coordinates and 2.5e-11 to 2.7e-11 for 240,
    /// 2.5 to 4.3 times the oracle's on these dense matrices. It gives the oracle's verdict from
    /// 1e-10 up and from 1e-14 down, and the exact verdict of its own cutoff away from that cutoff.
    #[test]
    fn certificate_matches_the_spectral_oracle_across_the_cutoff() {
        let epsilons = [
            1e-6, 1e-8, 1e-10, 1e-11, 3e-12, 1e-12, 3e-13, 1e-13, 1e-14, 1e-15, 1e-16, 1e-17, 0.0,
            -1e-15, -1e-13,
        ];
        let mut random = Random(0x9e37_79b9_7f4a_7c15);
        for dimension in [60, 240] {
            for trial in 0..2 {
                let rotation = DMatrix::from_fn(dimension, dimension, |_, _| random.next())
                    .qr()
                    .q();
                let mut spectrum = DVector::from_fn(dimension, |_, _| 0.55 + 0.9 * random.next());
                spectrum[1] = 1.0;
                let scaling = DVector::from_fn(dimension, |_, _| 10f64.powf(6.0 * random.next()));
                for &epsilon in &epsilons {
                    spectrum[0] = epsilon;
                    let matrix =
                        &rotation * DMatrix::from_diagonal(&spectrum) * rotation.transpose();
                    let scaled = DMatrix::from_fn(dimension, dimension, |row, column| {
                        matrix[(row, column)] * scaling[row] * scaling[column]
                    });
                    for (matrix, scaled) in [(&matrix, false), (&scaled, true)] {
                        let case = format!(
                            "dimension {dimension}, trial {trial}, epsilon {epsilon:e}, scaled {scaled}"
                        );
                        let oracle = spectral_rank(matrix) == Some(dimension);
                        let certificate = certifies_full_rank(matrix);
                        assert!(oracle || !certificate, "{case}");
                        let (eigenvalues, bound) = scaled_spectrum(matrix);
                        let cutoff =
                            RANK_TOLERANCE_FACTOR * f64::EPSILON * dimension as f64 * bound;
                        let smallest = eigenvalues.min();
                        if smallest > 2.0 * cutoff || smallest < 0.5 * cutoff {
                            assert_eq!(certificate, smallest > cutoff, "{case}");
                        }
                        if epsilon >= 1e-10 || epsilon <= 1e-14 {
                            assert_eq!(oracle, epsilon >= 1e-10, "{case}");
                            assert_eq!(certificate, oracle, "{case}");
                        }
                    }
                }
            }
        }
    }

    /// A sensor covariance is reported only when positive definite: a block with a negative
    /// eigenvalue, which a refinement too near the certificate's cutoff could leave, or a NaN,
    /// fails the test.
    #[test]
    fn only_a_positive_definite_sensor_block_counts_as_a_covariance() {
        let mut block = [0.0; 36];
        for index in 0..6 {
            block[7 * index] = 1.0 + index as f64;
        }
        block[1] = 0.5;
        block[6] = 0.5;
        assert!(positive_definite(&block));
        // Coordinates 0 and 1 correlated beyond their variances: eigenvalue 1.5 - sqrt(4.25) < 0.
        let mut indefinite = block;
        (indefinite[1], indefinite[6]) = (2.0, 2.0);
        assert!(!positive_definite(&indefinite));
        let mut not_a_number = block;
        not_a_number[35] = f64::NAN;
        assert!(!positive_definite(&not_a_number));
    }
}
