// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Analytic cross-row recomputation kernels and their scratch.

#[cfg(feature = "parallel")]
use super::super::candidate::PointStepScratch;
use super::operator::ReducedBlocks;
use super::*;

/// Recompute one point's weighted analytic cross rows at `context` into `cross`, and return the
/// number of active parameters, listed in `active_parameters`; `None` when the point does not
/// project.
#[allow(clippy::too_many_arguments)]
fn recompute_point_cross_rows(
    context: RecomputedSchurContext<'_>,
    point: usize,
    layout: schur::VariableLayout<'_>,
    cross: &mut [f64],
    active_parameters: &mut [usize],
    parameter_marks: &mut [bool],
) -> Option<usize> {
    let recompute = match layout.pose_variables {
        CameraPoseVariables::RotationAndTranslation => schur::recompute_point_cross_rows,
        CameraPoseVariables::TranslationOnly => schur::recompute_point_cross_rows_translation_only,
    };
    recompute(
        context.model,
        context.poses,
        &context.points[point],
        point,
        context.gauge,
        context.loss,
        context.noise,
        layout,
        cross,
        active_parameters,
        parameter_marks,
    )
}

/// The scratch of one point's recomputed cross rows: a row slot for every reduced parameter and
/// the list of the active ones, allocated once.
pub(super) struct RecomputedMatvecWorkspace {
    pub(super) cross: Vec<f64>,
    pub(super) active_parameters: Vec<usize>,
    pub(super) parameter_marks: Vec<bool>,
}

impl RecomputedMatvecWorkspace {
    pub(super) fn new(dimension: usize) -> Result<Self, SparseBundleAdjustmentError> {
        let cross_len = dimension
            .checked_mul(3)
            .ok_or(SparseBundleAdjustmentError::RetainedSchurIndexCapacityOverflow)?;
        Ok(Self {
            cross: vec![0.0; cross_len],
            active_parameters: vec![0; dimension],
            parameter_marks: vec![false; dimension],
        })
    }

    #[cfg(feature = "parallel")]
    pub(super) fn point_step_scratch(&mut self) -> PointStepScratch<'_> {
        PointStepScratch {
            cross: &mut self.cross,
            active_parameters: &mut self.active_parameters,
            parameter_marks: &mut self.parameter_marks,
        }
    }

    pub(super) fn retained_bytes(&self) -> usize {
        self.cross.capacity() * std::mem::size_of::<f64>()
            + self.active_parameters.capacity() * std::mem::size_of::<usize>()
            + self.parameter_marks.capacity() * std::mem::size_of::<bool>()
    }

    fn recompute(
        &mut self,
        context: RecomputedSchurContext<'_>,
        sparse: &SparseWorkspaceCore,
        point: usize,
    ) -> Option<usize> {
        recompute_point_cross_rows(
            context,
            point,
            sparse.layout.variable_layout(&sparse.signature),
            &mut self.cross,
            &mut self.active_parameters,
            &mut self.parameter_marks,
        )
    }

    /// Write `S input` to `output`, recomputing every cross row; all `NaN` when a point does not
    /// project.
    pub(super) fn apply(
        &mut self,
        context: RecomputedSchurContext<'_>,
        sparse: &SparseWorkspaceCore,
        blocks: ReducedBlocks<'_>,
        point_inverses: &[PackedPointBlock],
        input: &[f64],
        output: &mut [f64],
    ) {
        blocks.apply(input, output);
        if !self.apply_point_range(
            context,
            sparse,
            point_inverses,
            input,
            output,
            0,
            sparse.signature.point_count(),
            -1.0,
        ) {
            output.fill(f64::NAN);
        }
    }

    /// Add `coupling_scale` times the coupling of the free, active points in
    /// `point_start..point_end` to `output`; false when a point does not project.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn apply_point_range(
        &mut self,
        context: RecomputedSchurContext<'_>,
        sparse: &SparseWorkspaceCore,
        point_inverses: &[PackedPointBlock],
        input: &[f64],
        output: &mut [f64],
        point_start: usize,
        point_end: usize,
        coupling_scale: f64,
    ) -> bool {
        let fixed_points = sparse.signature.fixed_points();
        for (point, point_inverse) in point_inverses
            .iter()
            .enumerate()
            .take(point_end)
            .skip(point_start)
        {
            if (!fixed_points.is_empty() && fixed_points[point])
                || (!context.inactive_points.is_empty() && context.inactive_points[point])
            {
                continue;
            }
            let Some(active_count) = self.recompute(context, sparse, point) else {
                return false;
            };
            let mut cross_sum = [0.0; 3];
            for &parameter in &self.active_parameters[..active_count] {
                let row = schur::cross_row(&self.cross, parameter);
                for coordinate in 0..3 {
                    cross_sum[coordinate] += row[coordinate] * input[parameter];
                }
            }
            let inverse_sum = point_inverse.multiply(&cross_sum);
            for &parameter in &self.active_parameters[..active_count] {
                let row = schur::cross_row(&self.cross, parameter);
                output[parameter] += coupling_scale * dot3(&row, &inverse_sum);
            }
        }
        true
    }

    /// Add each free point's coupling within every block, for points `point_start..point_end`,
    /// to `output`; false when a point does not project.
    pub(super) fn accumulate_diagonal_range(
        &mut self,
        context: RecomputedSchurContext<'_>,
        sparse: &SparseWorkspaceCore,
        point_inverses: &[PackedPointBlock],
        output: &mut [PackedBlock],
        point_start: usize,
        point_end: usize,
    ) -> bool {
        let fixed_points = sparse.signature.fixed_points();
        let runs = sparse.block_runs();
        for (point, point_inverse) in point_inverses
            .iter()
            .enumerate()
            .take(point_end)
            .skip(point_start)
        {
            if (!fixed_points.is_empty() && fixed_points[point])
                || (!context.inactive_points.is_empty() && context.inactive_points[point])
            {
                continue;
            }
            if self.recompute(context, sparse, point).is_none() {
                return false;
            }
            let cross = &self.cross;
            runs.for_each(
                point,
                |BlockRun {
                     block,
                     offset,
                     dimension,
                 }| {
                    for row in 0..dimension {
                        let left = schur::cross_row(cross, offset + row);
                        for column in 0..=row {
                            let right = schur::cross_row(cross, offset + column);
                            output[block].add(row, column, point_inverse.bilinear(&left, &right));
                        }
                    }
                },
            );
        }
        true
    }

    /// Add every free point's coupling `−W V̂⁻¹ Wᵀ` to the materialized system; false when a
    /// point does not project, an entry falls outside the pattern, or a value is not finite.
    pub(super) fn materialize(
        &mut self,
        context: RecomputedSchurContext<'_>,
        sparse: &mut SparseWorkspaceCore,
        point_inverses: &[PackedPointBlock],
    ) -> bool {
        for (point, inverse) in point_inverses.iter().enumerate() {
            let fixed_points = sparse.signature.fixed_points();
            if (!fixed_points.is_empty() && fixed_points[point])
                || (!context.inactive_points.is_empty() && context.inactive_points[point])
            {
                continue;
            }
            let Some(active_count) = self.recompute(context, sparse, point) else {
                return false;
            };
            for (row_index, &row_parameter) in
                self.active_parameters[..active_count].iter().enumerate()
            {
                let row = schur::cross_row(&self.cross, row_parameter);
                for &column_parameter in &self.active_parameters[..=row_index] {
                    let column = schur::cross_row(&self.cross, column_parameter);
                    let value = -inverse.bilinear(&row, &column);
                    if !add_sparse_symmetric(sparse, row_parameter, column_parameter, value) {
                        return false;
                    }
                }
            }
        }
        sparse.values.iter().all(|value| value.is_finite())
    }
}
