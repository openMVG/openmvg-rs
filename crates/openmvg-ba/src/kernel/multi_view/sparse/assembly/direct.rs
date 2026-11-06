// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Assembly of the reduced camera system into the direct sparse pattern.

use super::assemble_with_pose_variables;
use crate::kernel::multi_view::CameraPoseVariables;
use crate::kernel::multi_view::schur;
#[cfg(not(feature = "parallel"))]
use crate::kernel::multi_view::schur::HessianAccumulator;
use crate::kernel::multi_view::sparse::api::SparsePointBackSubstitution;
use crate::kernel::multi_view::sparse::direct::SparseHessian;
use crate::kernel::multi_view::sparse::direct_assembly::DirectSchurAssemblyWorkspace;
#[cfg(feature = "parallel")]
use crate::kernel::multi_view::sparse::direct_assembly::{
    DirectPointCacheMut, DirectReducedAssemblyMut,
};
use crate::kernel::multi_view::sparse::workspace::SparseWorkspaceCore;
use crate::kernel::point_block::PackedPointBlock;

/// Assemble the reduced camera system with the column-owned executor: the points are linearized
/// in shards, then each executor column materializes its own Schur entries, so the values do not
/// depend on the thread count.
pub(in crate::kernel::multi_view::sparse) fn assemble_column_owned(
    problem: schur::BaProblemView<'_>,
    policy: schur::LinearizationPolicy<'_>,
    core: &mut SparseWorkspaceCore,
    direct: &mut DirectSchurAssemblyWorkspace,
    point_hessians: &mut [PackedPointBlock],
) -> schur::Assembly {
    let dimension = core.dimension();
    let layout = core.layout.variable_layout(&core.signature);
    let point_steps =
        (!core.point_cache_valid.is_empty()).then_some(schur::PointStepCacheBuffers {
            valid: &mut core.point_cache_valid,
            inverse_gradients: &mut core.point_inverse_gradients,
            damping_diagonals: &mut core.point_damping_diagonals,
        });
    #[cfg(feature = "parallel")]
    let mut assembly = {
        let mut assembly = direct.assemble_points(
            problem,
            policy,
            layout,
            &core.scatter,
            DirectPointCacheMut {
                point_steps,
                cross_offsets: &core.point_cross_offsets,
                inverse_crosses: core.point_inverse_cross_values.as_mut(),
                point_hessians: &mut *point_hessians,
            },
            DirectReducedAssemblyMut {
                gradient: &mut core.gradient,
                full_gradient: &mut core.full_gradient,
                diagonal: &mut core.diagonal,
            },
        );
        if assembly.valid && !direct.seed_base_values(&core.scatter, &mut core.values) {
            assembly.valid = false;
        }
        assembly
    };
    #[cfg(not(feature = "parallel"))]
    let mut assembly = {
        let mut hessian = SparseHessian {
            scatter: &core.scatter,
            values: &mut core.values,
            pattern_complete: true,
        };
        let point_cache = schur::PointCacheBuffers {
            point_steps,
            cross_offsets: &core.point_cross_offsets,
            inverse_cross_values: core.point_inverse_cross_values.as_mut(),
            point_offset: 0,
            cross_offset: 0,
            damped_hessians: Some(&mut *point_hessians),
        };
        let mut assembly = assemble_with_pose_variables(
            problem,
            policy,
            schur::SchurAssemblyMut {
                dimension,
                layout,
                materialize_schur: false,
                finalize: false,
                hessian: &mut hessian,
                gradient: &mut core.gradient,
                full_gradient: &mut core.full_gradient,
                diagonal: &mut core.diagonal,
                cross: &mut core.cross,
                active_parameters: &mut core.active_parameters,
                parameter_marks: &mut core.parameter_marks,
                point_cache: Some(point_cache),
            },
        );
        assembly.valid &= hessian.is_finite();
        assembly
    };
    if !assembly.valid {
        return assembly;
    }
    #[cfg(feature = "parallel")]
    let materialized = direct.materialize_cached(
        &core.scatter,
        &mut core.values,
        point_hessians,
        &core.point_inverse_cross_values,
    );
    #[cfg(not(feature = "parallel"))]
    let materialized = core
        .point_inverse_cross_values
        .f64_rows()
        .is_some_and(|inverse_crosses| {
            direct.materialize(
                &core.scatter,
                &mut core.values,
                point_hessians,
                inverse_crosses,
            )
        });
    if !materialized {
        assembly.valid = false;
        return assembly;
    }
    let mut hessian = SparseHessian {
        scatter: &core.scatter,
        values: &mut core.values,
        pattern_complete: true,
    };
    let accumulate_camera_priors = match layout.pose_variables {
        CameraPoseVariables::RotationAndTranslation => schur::accumulate_camera_priors,
        CameraPoseVariables::TranslationOnly => schur::accumulate_camera_priors_translation_only,
    };
    accumulate_camera_priors(
        problem.model,
        problem.poses,
        policy.gauge,
        layout,
        problem.priors,
        policy.prior_sqrt_scale,
        &mut hessian,
        &mut core.gradient,
        &mut core.full_gradient,
        &mut core.diagonal,
        &mut assembly,
    );
    schur::finalize_assembly(
        &mut hessian,
        &core.gradient,
        &core.full_gradient,
        &mut core.diagonal,
        policy.damping,
        dimension,
        layout,
        assembly,
    )
}

/// Assemble the reduced camera system point by point through the scalar scatter, caching the
/// point steps when the workspace back-substitutes from them.
pub(in crate::kernel::multi_view::sparse) fn assemble_scatter(
    problem: schur::BaProblemView<'_>,
    policy: schur::LinearizationPolicy<'_>,
    core: &mut SparseWorkspaceCore,
) -> schur::Assembly {
    let dimension = core.dimension();
    let layout = core.layout.variable_layout(&core.signature);
    let mut hessian = SparseHessian {
        scatter: &core.scatter,
        values: &mut core.values,
        pattern_complete: true,
    };
    let point_cache = (core.point_back_substitution == SparsePointBackSubstitution::Cached)
        .then_some(schur::PointCacheBuffers {
            point_steps: Some(schur::PointStepCacheBuffers {
                valid: &mut core.point_cache_valid,
                inverse_gradients: &mut core.point_inverse_gradients,
                damping_diagonals: &mut core.point_damping_diagonals,
            }),
            cross_offsets: &core.point_cross_offsets,
            inverse_cross_values: core.point_inverse_cross_values.as_mut(),
            point_offset: 0,
            cross_offset: 0,
            damped_hessians: None,
        });
    assemble_with_pose_variables(
        problem,
        policy,
        schur::SchurAssemblyMut {
            dimension,
            layout,
            materialize_schur: true,
            finalize: true,
            hessian: &mut hessian,
            gradient: &mut core.gradient,
            full_gradient: &mut core.full_gradient,
            diagonal: &mut core.diagonal,
            cross: &mut core.cross,
            active_parameters: &mut core.active_parameters,
            parameter_marks: &mut core.parameter_marks,
            point_cache,
        },
    )
}
