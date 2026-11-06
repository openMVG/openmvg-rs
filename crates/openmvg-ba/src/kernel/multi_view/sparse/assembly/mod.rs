// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Reduced system assembly for every sparse workspace.
//!
//! A retained workspace assembles its operator blocks and point rows, on its pool when it has a
//! parallel operator; every other call materializes the direct system, column-owned or by
//! scatter. A call with `retain_schur` false on a retained workspace asks for exact information,
//! the final diagnostics, the covariance or the intrinsic certification, and always materializes
//! fresh `f64` terms: column-owned on the operator's pool only when its rows are `f64`, because
//! that assembly passes the terms through the rows, and by scatter otherwise.

mod direct;

pub(super) use direct::{assemble_column_owned, assemble_scatter};

use crate::kernel::RelativePose;
use crate::kernel::multi_view::model::ObservationModel;
use crate::kernel::multi_view::schur::{self, GaugeState};
use crate::kernel::multi_view::sparse::retained::RetainedSchurWorkspace;
use crate::kernel::multi_view::sparse::workspace::{
    DirectAssemblyState, SparseBackend, SparseWorkspace, SparseWorkspaceCore,
};
use crate::kernel::multi_view::{BundleAdjustmentPriors, CameraPoseVariables, FixedVariableBlocks};
use crate::kernel::point_block::PackedPointBlock;
use crate::numerics::refine::{Loss, NoiseModel};

/// Assemble the reduced system of `workspace` at one state, with unit prior weights.
#[allow(clippy::too_many_arguments)]
pub(in crate::kernel::multi_view::sparse) fn assemble_sparse(
    model: ObservationModel<'_>,
    poses: &[RelativePose],
    points: &[[f64; 3]],
    gauge: GaugeState,
    loss: Loss,
    noise: NoiseModel<'_>,
    damping: f64,
    retain_schur: bool,
    fixed: FixedVariableBlocks<'_>,
    priors: BundleAdjustmentPriors<'_>,
    workspace: &mut SparseWorkspace,
) -> schur::Assembly {
    assemble_sparse_without(
        model,
        poses,
        points,
        gauge,
        loss,
        noise,
        damping,
        retain_schur,
        fixed,
        priors,
        &[],
        workspace,
    )
}

/// Run [`assemble_sparse`] without the observations of the points set in `inactive_points`.
#[allow(clippy::too_many_arguments)]
pub(in crate::kernel::multi_view::sparse) fn assemble_sparse_without(
    model: ObservationModel<'_>,
    poses: &[RelativePose],
    points: &[[f64; 3]],
    gauge: GaugeState,
    loss: Loss,
    noise: NoiseModel<'_>,
    damping: f64,
    retain_schur: bool,
    fixed: FixedVariableBlocks<'_>,
    priors: BundleAdjustmentPriors<'_>,
    inactive_points: &[bool],
    workspace: &mut SparseWorkspace,
) -> schur::Assembly {
    assemble_sparse_with_prior_scale(
        model,
        poses,
        points,
        gauge,
        loss,
        noise,
        damping,
        retain_schur,
        fixed,
        priors,
        1.0,
        inactive_points,
        workspace,
    )
}

/// Assemble the reduced system of `workspace` at one state, with the square roots of the prior
/// weights scaled by `prior_sqrt_scale` and without the observations of the points set in
/// `inactive_points`.
#[allow(clippy::too_many_arguments)]
pub(in crate::kernel::multi_view::sparse) fn assemble_sparse_with_prior_scale(
    model: ObservationModel<'_>,
    poses: &[RelativePose],
    points: &[[f64; 3]],
    gauge: GaugeState,
    loss: Loss,
    noise: NoiseModel<'_>,
    damping: f64,
    retain_schur: bool,
    fixed: FixedVariableBlocks<'_>,
    priors: BundleAdjustmentPriors<'_>,
    prior_sqrt_scale: f64,
    inactive_points: &[bool],
    workspace: &mut SparseWorkspace,
) -> schur::Assembly {
    let problem = schur::BaProblemView {
        model,
        poses,
        points,
        fixed,
        priors,
        inactive_points,
    };
    let policy = schur::LinearizationPolicy {
        gauge,
        loss,
        noise,
        damping,
        prior_sqrt_scale,
    };
    if retain_schur && workspace.camera_solver().uses_retained_schur() {
        let SparseWorkspace { core, backend, .. } = workspace;
        return match backend {
            SparseBackend::Retained(retained) => assemble_retained(problem, policy, core, retained),
            SparseBackend::Direct(_) => schur::Assembly::invalid(),
        };
    }

    if workspace.ensure_direct_storage().is_err() {
        return schur::Assembly::invalid();
    }

    #[cfg(feature = "parallel")]
    {
        let SparseWorkspace { core, backend, .. } = workspace;
        // The parallel branch writes the fresh terms into the retained rows and materializes
        // them. Recomputed workspaces retain no rows, and rounded rows would add curvature to a
        // null direction; the serial branch below forms fresh f64 Schur terms for both, and for
        // f64 rows whose materializer cannot be built.
        if let SparseBackend::Retained(retained) = backend
            && retained.parallel_threads().is_some()
            && core.point_inverse_cross_values.f64_rows().is_some()
            && retained.ensure_fallback_materializer(core).is_ok()
        {
            return retained
                .assemble_direct_parallel(problem, policy, core)
                .unwrap_or_else(schur::Assembly::invalid);
        }
    }

    let SparseWorkspace { core, backend, .. } = workspace;
    match backend {
        SparseBackend::Direct(DirectAssemblyState::ColumnOwned {
            executor,
            point_hessians,
        }) => assemble_column_owned(problem, policy, core, executor, point_hessians),
        SparseBackend::Direct(DirectAssemblyState::Serial) | SparseBackend::Retained(_) => {
            assemble_scatter(problem, policy, core)
        }
    }
}

/// Assemble the retained operator's blocks, edges and point rows, on its shards when it has
/// them.
fn assemble_retained(
    problem: schur::BaProblemView<'_>,
    policy: schur::LinearizationPolicy<'_>,
    core: &mut SparseWorkspaceCore,
    retained: &mut RetainedSchurWorkspace,
) -> schur::Assembly {
    let assembly = match retained.assemble_on_shards(problem, policy, core) {
        Some(assembly) => assembly,
        None => {
            let buffers = &mut *retained;
            assemble_retained_serial(problem, policy, core, move || buffers.assembly_buffers())
        }
    };
    if assembly.valid && !retained.prepare_recomputed_point_blocks(core.signature.fixed_points()) {
        return schur::Assembly::invalid();
    }
    assembly
}

/// Linearize every point in order into a retained operator's blocks, which `buffers` gives, and
/// its point rows in the core.
fn assemble_retained_serial<'a, H: schur::HessianAccumulator>(
    problem: schur::BaProblemView<'_>,
    policy: schur::LinearizationPolicy<'_>,
    core: &'a mut SparseWorkspaceCore,
    buffers: impl FnOnce() -> (H, &'a mut [PackedPointBlock]),
) -> schur::Assembly {
    let (mut hessian, point_hessians) = buffers();
    let point_steps =
        (!core.point_cache_valid.is_empty()).then_some(schur::PointStepCacheBuffers {
            valid: &mut core.point_cache_valid,
            inverse_gradients: &mut core.point_inverse_gradients,
            damping_diagonals: &mut core.point_damping_diagonals,
        });
    let point_cache = schur::PointCacheBuffers {
        point_steps,
        cross_offsets: &core.point_cross_offsets,
        inverse_cross_values: core.point_inverse_cross_values.as_mut(),
        point_offset: 0,
        cross_offset: 0,
        damped_hessians: Some(point_hessians),
    };
    assemble_with_pose_variables(
        problem,
        policy,
        schur::SchurAssemblyMut {
            dimension: core.layout.dimension(),
            layout: core.layout.variable_layout(&core.signature),
            materialize_schur: false,
            finalize: true,
            hessian: &mut hessian,
            gradient: &mut core.gradient,
            full_gradient: &mut core.full_gradient,
            diagonal: &mut core.diagonal,
            cross: &mut core.cross,
            active_parameters: &mut core.active_parameters,
            parameter_marks: &mut core.parameter_marks,
            point_cache: Some(point_cache),
        },
    )
}

/// Linearize every point into `target` with the pose chart its layout declares.
pub(super) fn assemble_with_pose_variables<H: schur::HessianAccumulator>(
    problem: schur::BaProblemView<'_>,
    policy: schur::LinearizationPolicy<'_>,
    target: schur::SchurAssemblyMut<'_, H>,
) -> schur::Assembly {
    match target.layout.pose_variables {
        CameraPoseVariables::RotationAndTranslation => {
            schur::assemble_with_hessian_problem(problem, policy, target)
        }
        CameraPoseVariables::TranslationOnly => {
            schur::assemble_with_hessian_problem_translation_only(problem, policy, target)
        }
    }
}
