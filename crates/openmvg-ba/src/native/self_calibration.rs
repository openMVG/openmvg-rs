// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Self-calibrating solves that refine shared intrinsic groups.

use super::gauge::{calibrated_gauge_plan, validate_anchor_policy};
use super::lower::Lowered;
use super::raise::raise;
use super::reporting::map_native_error;
use super::{
    SELF_CALIBRATING_PCG_RELATIVE_TOLERANCE, Solved, check_workspace_budget,
    iterative_schur_options, solver_options, sparse_memory_budget,
};
use crate::kernel::multi_view::sparse::{
    DirectSchurAssembly, IterativeSchurOptions, SparseBundleAdjustmentCovarianceError,
    SparseBundleAdjustmentReport, SparseIntrinsicMarginalCovariance, SparsePointBackSubstitution,
    SparseTopology, SparseWorkspace, SparseWorkspaceOptions,
    intrinsic_marginal_covariances_self_calibrating_grouped_sparse,
    refine_ba_multi_view_self_calibrating_grouped_sparse_with_factors,
};
use crate::kernel::multi_view::{
    BundleAdjustmentPriors, FixedVariableBlocks, PixelObservation, self_calibration::RadialCamera,
    self_calibration::SelfCalibratingMeasurements,
};
use crate::numerics::refine::{Loss, Options};
use crate::{BundleProblem, LinearSolver, ResidualSpace, SolveConfig, SolveError};
use openmvg_core::{
    camera::{BrownConradyCamera, Camera, CameraError, CameraModel, RadialDistortion},
    model::CameraIntrinsics,
};

impl Lowered {
    /// Lower a pixel problem that refines intrinsic groups, with their radial table.
    ///
    /// Pixels are measured from each group's principal point, which stays fixed. A fixed group the
    /// radial model cannot represent keeps its camera instead, and its pixels stay raw: a fisheye
    /// or spherical group, or a pinhole or Brown-Conrady group with unequal focal lengths, `k3` or
    /// tangential distortion. Every other group takes the radial model.
    pub(super) fn try_self_calibrating(problem: &BundleProblem) -> Result<Self, SolveError> {
        let intrinsic_indices = super::single_pose_intrinsics(problem).ok_or_else(|| {
            SolveError::Unsupported(
                "native self-calibration requires one intrinsic group per observed pose".to_owned(),
            )
        })?;
        if !matches!(problem.residual_space(), ResidualSpace::Pixels) {
            return Err(SolveError::Unsupported(
                "self-calibration requires pixel residuals".to_owned(),
            ));
        }
        for intrinsic in problem.intrinsics() {
            let variables = intrinsic.variables();
            if variables.radial()
                && matches!(
                    intrinsic.intrinsics().camera(),
                    Camera::BrownConrady(camera)
                        if matches!(camera.radial_distortion(), RadialDistortion::K1K2K3(..))
                )
            {
                return Err(SolveError::Unsupported(
                    "native self-calibration refines at most two declared radial coefficients"
                        .to_owned(),
                ));
            }
            if !variables.is_fixed()
                && (!variables.focal() || variables.principal_point() || variables.tangential())
            {
                return Err(SolveError::Unsupported(
                    "self-calibration refines the focal length and radial coefficients with a fixed principal point"
                        .to_owned(),
                ));
            }
        }
        // Control points that set the frame without a fixed observed pose are not supported with
        // free intrinsics, as `Gauge` documents.
        validate_anchor_policy(problem)?;
        let plan = calibrated_gauge_plan(problem)?;
        let fixed_lenses: Vec<Option<Camera>> = problem
            .intrinsics()
            .iter()
            .map(|intrinsic| {
                let camera = intrinsic.intrinsics().camera();
                (intrinsic.variables().is_fixed() && radial_camera(camera).is_err())
                    .then(|| camera.clone())
            })
            .collect();
        let mut lowered = Self::try_new(problem, plan, false, |row, camera| {
            if fixed_lenses[row.intrinsic()].is_some() {
                return Ok(PixelObservation::new(
                    camera,
                    [row.pixel().x, row.pixel().y],
                ));
            }
            let principal = problem.intrinsics()[row.intrinsic()]
                .intrinsics()
                .camera()
                .principal_point();
            Ok(PixelObservation::new(
                camera,
                [row.pixel().x - principal.x, row.pixel().y - principal.y],
            ))
        })?;
        lowered.intrinsics = problem
            .intrinsics()
            .iter()
            .zip(&fixed_lenses)
            .map(|(intrinsic, fixed_lens)| match fixed_lens {
                // The kernel ignores a fixed lens's radial value.
                Some(_) => Ok(RadialCamera::new(1.0, 0.0, 0.0)),
                None => radial_camera(intrinsic.intrinsics().camera()),
            })
            .collect::<Result<Vec<_>, _>>()?;
        if fixed_lenses.iter().any(Option::is_some) {
            lowered.fixed_lenses = fixed_lenses;
        }
        lowered.camera_to_intrinsic = lowered
            .camera_source_order
            .iter()
            .map(|&source| intrinsic_indices[source])
            .collect();
        lowered.fixed_intrinsics = problem
            .intrinsics()
            .iter()
            .map(|intrinsic| intrinsic.variables().is_fixed())
            .collect();
        lowered.intrinsic_dimensions = problem
            .intrinsics()
            .iter()
            .map(|intrinsic| {
                free_radial_dimension(
                    intrinsic.intrinsics().camera(),
                    intrinsic.variables().radial(),
                )
            })
            .collect();
        Ok(lowered)
    }

    fn measurements(&self) -> SelfCalibratingMeasurements<'_> {
        SelfCalibratingMeasurements::new(&self.observations, &self.point_offsets)
            .with_fixed_lenses(&self.fixed_lenses)
    }
}

/// Largest accepted marginal standard deviation, under unit pixel noise, of each free intrinsic
/// parameter's contribution to the relative radial displacement at the farthest image corner:
/// `σ(log f)`, `σ(k1)·r²`, and `σ(k2)·r⁴`, with `r` the corner's normalized radius. Exact rank
/// cannot certify self-calibration: near-critical motion leaves the reduced system numerically
/// full rank while the intrinsics drift along its weak direction. A required group above this bound
/// is not constrained by its observations and keeps its input intrinsics.
const MAX_INTRINSIC_CORNER_DISPLACEMENT_STD: f64 = 0.01;

/// Solve `problem`, holding the groups that the first pass leaves uncertain or invalid. The veto
/// flag is the last pass's, whose state the solution returns.
pub(super) fn solve_self_calibrating(problem: &BundleProblem, config: &SolveConfig) -> Solved {
    let mut lowered = Lowered::try_self_calibrating(problem)?;
    let initial = (
        lowered.poses.clone(),
        lowered.points.clone(),
        lowered.intrinsics.clone(),
    );
    let options = solver_options(problem, config)?;
    let (report, mut workspace) = refine_self_calibrating(&mut lowered, config, options)?;
    let mut unconstrained = unconstrained_intrinsics(problem, &lowered, &mut workspace, options);
    // A refined camera must still unproject its whole image, waived or certified: a group that ran
    // away from it is held like an uncertain one, rather than failing the whole solve.
    unconstrained.extend(invalid_refined_groups(
        problem,
        &lowered.intrinsics,
        &lowered.fixed_intrinsics,
    ));
    unconstrained.sort_unstable();
    unconstrained.dedup();
    if unconstrained.is_empty() {
        let rejected_candidate = report.step_rejections.candidate > 0;
        return raise(problem, &lowered, &report, None, Vec::new())
            .map(|solution| (solution, rejected_candidate));
    }
    // Re-solve from the input state so the held groups' poses and points do not keep what the
    // first solve's drift along the weak direction absorbed. Fixing parameters only shrinks the
    // other groups' marginals, so they stay constrained. Another group can still run away in that
    // solve; it is held in turn, so every pass holds one more group and the passes end. The report
    // adds the work of the earlier passes to the last one's.
    drop(workspace);
    let mut earlier = report;
    loop {
        (lowered.poses, lowered.points, lowered.intrinsics) = initial.clone();
        for &group in &unconstrained {
            lowered.fixed_intrinsics[group] = true;
        }
        let (report, _) = refine_self_calibrating(&mut lowered, config, options)?;
        let rejected_candidate = report.step_rejections.candidate > 0;
        let report = report.with_earlier_work(&earlier);
        let invalid =
            invalid_refined_groups(problem, &lowered.intrinsics, &lowered.fixed_intrinsics);
        if invalid.is_empty() {
            return raise(problem, &lowered, &report, None, unconstrained)
                .map(|solution| (solution, rejected_candidate));
        }
        earlier = report;
        unconstrained.extend(invalid);
        unconstrained.sort_unstable();
    }
}

/// Free groups whose `refined` focal and distortion do not give a camera that unprojects every
/// pixel of the group's image, which [`CameraIntrinsics::try_new`] checks.
pub(super) fn invalid_refined_groups(
    problem: &BundleProblem,
    refined: &[RadialCamera],
    fixed: &[bool],
) -> Vec<usize> {
    (0..refined.len())
        .filter(|&group| {
            let input = problem.intrinsics()[group].intrinsics();
            let (width, height) = input.dimensions();
            !fixed[group]
                && with_radial_parameters(input.camera(), refined[group])
                    .ok()
                    .and_then(|camera| CameraIntrinsics::try_new(camera, width, height).ok())
                    .is_none()
        })
        .collect()
}

#[cfg(test)]
thread_local! {
    /// While set, every certification on this thread fails as if the final information could not
    /// be factored, a failure test fixtures reach through the workspace budget only with brittle
    /// byte counts.
    pub(super) static CERTIFICATE_UNAVAILABLE_FOR_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Free groups with [`IntrinsicCertification::Required`](crate::IntrinsicCertification) whose
/// marginal uncertainty exceeds [`MAX_INTRINSIC_CORNER_DISPLACEMENT_STD`] or is not finite; every
/// such group when the final information cannot be factored, or its direct storage does not fit
/// the workspace budget, because nothing then certifies them. Waived groups are never held, and
/// when every free group is waived nothing is computed.
fn unconstrained_intrinsics(
    problem: &BundleProblem,
    lowered: &Lowered,
    workspace: &mut SparseWorkspace,
    options: Options,
) -> Vec<usize> {
    let requires_certificate = |group: usize| {
        !lowered.fixed_intrinsics[group]
            && match problem.intrinsics()[group].certification() {
                crate::IntrinsicCertification::Required => true,
                crate::IntrinsicCertification::Waived => false,
            }
    };
    let selected: Vec<bool> = (0..lowered.intrinsics.len())
        .map(requires_certificate)
        .collect();
    if !selected.contains(&true) {
        return Vec::new();
    }
    let marginals = intrinsic_marginals(lowered, &selected, workspace, options.loss);
    #[cfg(test)]
    let marginals = if CERTIFICATE_UNAVAILABLE_FOR_TEST.get() {
        Err(SparseBundleAdjustmentCovarianceError::RankDeficientOrIndefinite)
    } else {
        marginals
    };
    let Ok(marginals) = marginals else {
        return (0..lowered.intrinsics.len())
            .filter(|&group| requires_certificate(group))
            .collect();
    };
    marginals
        .iter()
        .filter(|marginal| {
            let data = problem.intrinsics()[marginal.group].intrinsics();
            let (width, height) = data.dimensions();
            let principal = data.camera().principal_point();
            let focal = lowered.intrinsics[marginal.group].focal;
            let radius_squared = (principal.x.max(f64::from(width) - principal.x) / focal).powi(2)
                + (principal.y.max(f64::from(height) - principal.y) / focal).powi(2);
            let scales = [1.0, radius_squared, radius_squared * radius_squared];
            (0..marginal.dimension).any(|parameter| {
                // A group whose marginal could not be formed (NaN) is as unconstrained as one
                // with a large deviation.
                let deviation = marginal.matrix[parameter][parameter].sqrt() * scales[parameter];
                deviation.is_nan() || deviation > MAX_INTRINSIC_CORNER_DISPLACEMENT_STD
            })
        })
        .map(|marginal| marginal.group)
        .collect()
}

/// The marginal covariances of the `selected` groups' free intrinsics at `lowered`'s state, under
/// unit pixel noise: what certification reads.
fn intrinsic_marginals(
    lowered: &Lowered,
    selected: &[bool],
    workspace: &mut SparseWorkspace,
    loss: Loss,
) -> Result<Vec<SparseIntrinsicMarginalCovariance>, SparseBundleAdjustmentCovarianceError> {
    intrinsic_marginal_covariances_self_calibrating_grouped_sparse(
        &lowered.poses,
        &lowered.points,
        &lowered.intrinsics,
        selected,
        &lowered.camera_to_intrinsic,
        lowered.measurements(),
        lowered.gauge,
        lowered.fixed(),
        workspace,
        loss,
        crate::numerics::refine::NoiseModel::Unit,
    )
}

/// The marginal standard deviations of each free group's `(log f, k1, k2)` prefix, under unit
/// pixel noise, at the state the first solve of `problem` reaches: what certification reads.
#[cfg(test)]
pub(super) fn first_solve_intrinsic_deviations(problem: &BundleProblem) -> Vec<Vec<f64>> {
    let config = SolveConfig::default();
    let options = solver_options(problem, &config).expect("the test problem has valid options");
    let mut lowered =
        Lowered::try_self_calibrating(problem).expect("the test problem is supported");
    let (_, mut workspace) =
        refine_self_calibrating(&mut lowered, &config, options).expect("the test problem solves");
    let selected: Vec<bool> = lowered
        .fixed_intrinsics
        .iter()
        .map(|&fixed| !fixed)
        .collect();
    intrinsic_marginals(&lowered, &selected, &mut workspace, options.loss)
        .expect("the test problem's final information factors")
        .iter()
        .map(|marginal| {
            (0..marginal.dimension)
                .map(|parameter| marginal.matrix[parameter][parameter].sqrt())
                .collect()
        })
        .collect()
}

/// The kernel report of one pass of the self-calibrating solve of `problem`: from the input
/// state, with the `held` groups fixed.
#[cfg(test)]
pub(super) fn pass_report(problem: &BundleProblem, held: &[usize]) -> SparseBundleAdjustmentReport {
    let config = SolveConfig::default();
    let options = solver_options(problem, &config).expect("the test problem has valid options");
    let mut lowered =
        Lowered::try_self_calibrating(problem).expect("the test problem is supported");
    for &group in held {
        lowered.fixed_intrinsics[group] = true;
    }
    refine_self_calibrating(&mut lowered, &config, options)
        .expect("the test problem solves")
        .0
}

fn refine_self_calibrating(
    lowered: &mut Lowered,
    config: &SolveConfig,
    options: Options,
) -> Result<(SparseBundleAdjustmentReport, SparseWorkspace), SolveError> {
    // Field borrows, not the helper methods: the solve mutates poses, points, and intrinsics.
    let measurements =
        SelfCalibratingMeasurements::new(&lowered.observations, &lowered.point_offsets)
            .with_fixed_lenses(&lowered.fixed_lenses);
    let fixed = FixedVariableBlocks {
        camera_poses: &lowered.fixed_poses,
        points: &lowered.fixed_points,
        intrinsics: &lowered.fixed_intrinsics,
        intrinsic_dimensions: &lowered.intrinsic_dimensions,
    };
    let topology = SparseTopology::grouped_with_pose_masks(
        lowered.poses.len(),
        lowered.intrinsics.len(),
        &lowered.camera_to_intrinsic,
        measurements,
        lowered.gauge,
        &lowered.pose_masks,
    )
    .with_fixed_blocks(fixed);
    // Under Auto a self-calibrating solve keeps the default PCG tolerance, 1e-2 on `‖r‖/‖b‖`.
    let workspace_options = match config.linear_solver() {
        LinearSolver::Auto => SparseWorkspaceOptions::auto_with_iterative_relative_tolerance(
            sparse_memory_budget(config),
            IterativeSchurOptions::DEFAULT_RELATIVE_TOLERANCE,
        ),
        LinearSolver::Direct => SparseWorkspaceOptions::direct_with_assembly(
            SparsePointBackSubstitution::Cached,
            DirectSchurAssembly::Auto,
        ),
        LinearSolver::Iterative => SparseWorkspaceOptions::iterative_schur(
            iterative_schur_options(SELF_CALIBRATING_PCG_RELATIVE_TOLERANCE),
        ),
    };
    let mut workspace =
        SparseWorkspace::try_new(topology, workspace_options).map_err(map_native_error)?;
    check_workspace_budget(
        "native self-calibration",
        workspace.execution_decision().budgeted_workspace_bytes(),
        config,
    )?;
    let report = refine_ba_multi_view_self_calibrating_grouped_sparse_with_factors(
        &mut lowered.poses,
        &mut lowered.points,
        &mut lowered.intrinsics,
        &lowered.camera_to_intrinsic,
        measurements,
        lowered.gauge,
        fixed,
        BundleAdjustmentPriors::NONE,
        &mut workspace,
        options,
        crate::numerics::refine::NoiseModel::Unit,
    )
    .map_err(map_native_error)?;
    Ok((report, workspace))
}

/// Free leading `(log focal, k1, k2)` parameters of a refined intrinsic block: exactly the
/// parameters the camera model declares. A pinhole camera refines its focal length, a K1
/// Brown-Conrady camera adds `k1`, and K1K2 adds `k2`. Declared parameters the radial kernel
/// cannot represent are rejected by [`radial_camera`] unless zero, and then stay fixed.
fn free_radial_dimension(camera: &Camera, radial: bool) -> usize {
    match camera {
        Camera::BrownConrady(camera) if radial => match camera.radial_distortion() {
            RadialDistortion::None => 1,
            RadialDistortion::K1(_) => 2,
            RadialDistortion::K1K2(..) | RadialDistortion::K1K2K3(..) => 3,
        },
        _ => 1,
    }
}

/// The radial camera a perspective `camera` self-calibrates; [`with_radial_parameters`] writes one
/// back.
fn radial_camera(camera: &Camera) -> Result<RadialCamera, SolveError> {
    let (focal_x, focal_y, k1, k2, k3, p1, p2) = match camera {
        Camera::Pinhole(camera) => (camera.focal_x(), camera.focal_y(), 0.0, 0.0, 0.0, 0.0, 0.0),
        Camera::BrownConrady(camera) => {
            let radial = camera.radial_distortion();
            let tangential = camera.tangential_distortion();
            (
                camera.focal_x(),
                camera.focal_y(),
                radial.k1(),
                radial.k2(),
                radial.k3(),
                tangential.p1(),
                tangential.p2(),
            )
        }
        Camera::Fisheye(_) | Camera::Spherical(_) => {
            return Err(SolveError::Unsupported(
                "self-calibration refines perspective cameras only".to_owned(),
            ));
        }
    };
    if focal_x != focal_y || k3 != 0.0 || p1 != 0.0 || p2 != 0.0 {
        return Err(SolveError::Unsupported(
            "self-calibration requires isotropic focal length, k1+k2 radial distortion, and no tangential distortion"
                .to_owned(),
        ));
    }
    Ok(RadialCamera::new(focal_x, k1, k2))
}

/// Write refined radial parameters back into the input camera model, keeping its declared
/// distortion variant, principal point, and any parameters held fixed.
pub(super) fn with_radial_parameters(
    camera: &Camera,
    radial: RadialCamera,
) -> Result<Camera, CameraError> {
    let principal = camera.principal_point();
    match camera {
        Camera::BrownConrady(camera) => {
            let distortion = match *camera.radial_distortion() {
                RadialDistortion::None => RadialDistortion::None,
                RadialDistortion::K1(_) => RadialDistortion::K1(radial.k1),
                RadialDistortion::K1K2(..) => RadialDistortion::K1K2(radial.k1, radial.k2),
                RadialDistortion::K1K2K3(_, _, k3) => {
                    RadialDistortion::K1K2K3(radial.k1, radial.k2, k3)
                }
            };
            BrownConradyCamera::try_with_focal(
                radial.focal,
                principal.x,
                principal.y,
                distortion,
                *camera.tangential_distortion(),
            )
            .map(Camera::BrownConrady)
        }
        _ => Camera::try_pinhole(radial.focal, radial.focal, principal.x, principal.y),
    }
}
