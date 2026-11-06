// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Self-calibrating solves that refine shared intrinsic groups.

use std::collections::BTreeSet;

use super::gauge::{calibrated_gauge_plan, observed_cameras, validate_anchor_policy};
use super::lower::Lowered;
use super::raise::raise;
use super::reporting::map_native_error;
use super::{
    Round, SELF_CALIBRATING_PCG_RELATIVE_TOLERANCE, check_workspace_budget,
    iterative_schur_options, solver_options, sparse_memory_budget,
};
use crate::kernel::multi_view::sparse::{
    DirectSchurAssembly, IterativeSchurOptions, SparseBundleAdjustmentCovarianceError,
    SparseBundleAdjustmentReport, SparseCameraRankAssessment, SparseIntrinsicMarginalCovariance,
    SparsePointBackSubstitution, SparseTopology, SparseWorkspace, SparseWorkspaceOptions,
    intrinsic_marginal_covariances_self_calibrating_grouped_sparse,
    refine_ba_multi_view_self_calibrating_grouped_sparse_with_factors,
};
use crate::kernel::multi_view::{
    BundleAdjustmentPriors, FixedVariableBlocks, PixelObservation, self_calibration::RadialCamera,
    self_calibration::SelfCalibratingMeasurements,
};
use crate::numerics::refine::{Loss, Options};
use crate::{BundleProblem, LinearSolver, PoseVariables, ResidualSpace, SolveConfig, SolveError};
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
    /// tangential distortion; every other group takes the radial model. A group no observation
    /// uses stays out of the table and keeps its input values. A pose no observation sees is held
    /// at its input, because the direct solver cannot factor a free block without information; the
    /// other poses keep the gauge plan's masks. When a pose is seen through two or more groups, or
    /// a view through a sensor, the observations name views.
    pub(super) fn try_self_calibrating(problem: &BundleProblem) -> Result<Self, SolveError> {
        let pose_intrinsics = problem
            .pose_intrinsics()
            .filter(|_| !problem.has_observed_sensors());
        if !matches!(problem.residual_space(), ResidualSpace::Pixels) {
            return Err(SolveError::Unsupported(
                "self-calibration requires pixel residuals".to_owned(),
            ));
        }
        let used = problem.observed_intrinsics();
        let intrinsic_source_order: Vec<usize> = (0..problem.intrinsics().len())
            .filter(|&source| used[source])
            .collect();
        let blocks = || {
            intrinsic_source_order
                .iter()
                .map(|&source| &problem.intrinsics()[source])
        };
        for intrinsic in blocks() {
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
        // Whether each block of the problem keeps its fixed lens: a fixed lens the radial model
        // cannot represent, every fisheye and spherical one included.
        let keeps_lens: Vec<bool> = problem
            .intrinsics()
            .iter()
            .map(|intrinsic| {
                intrinsic.variables().is_fixed()
                    && radial_camera(intrinsic.intrinsics().camera()).is_err()
            })
            .collect();
        let fixed_lenses: Vec<Option<Camera>> = intrinsic_source_order
            .iter()
            .map(|&source| {
                keeps_lens[source]
                    .then(|| problem.intrinsics()[source].intrinsics().camera().clone())
            })
            .collect();
        let by_view = pose_intrinsics.is_none();
        let mut lowered = Self::try_new(problem, plan, by_view, |row, camera| {
            let intrinsic = problem.view_of(row).intrinsic();
            if keeps_lens[intrinsic] {
                return Ok(PixelObservation::new(
                    camera,
                    [row.pixel().x, row.pixel().y],
                ));
            }
            let principal = problem.intrinsics()[intrinsic]
                .intrinsics()
                .camera()
                .principal_point();
            Ok(PixelObservation::new(
                camera,
                [row.pixel().x - principal.x, row.pixel().y - principal.y],
            ))
        })?;
        lowered.intrinsics = blocks()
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
        lowered.fixed_intrinsics = blocks()
            .map(|intrinsic| intrinsic.variables().is_fixed())
            .collect();
        lowered.intrinsic_dimensions = blocks()
            .map(|intrinsic| {
                free_radial_dimension(
                    intrinsic.intrinsics().camera(),
                    intrinsic.variables().radial(),
                )
            })
            .collect();
        lowered.intrinsic_source_order = intrinsic_source_order;
        // An unobserved pose or view takes the first lowered block, which it never projects
        // through.
        lowered.camera_to_intrinsic = match &pose_intrinsics {
            Some(pose_intrinsics) => lowered
                .camera_source_order
                .iter()
                .map(|&source| {
                    pose_intrinsics[source]
                        .and_then(|intrinsic| lowered.intrinsic_group(intrinsic))
                        .unwrap_or(0)
                })
                .collect(),
            None => problem
                .views()
                .iter()
                .map(|view| lowered.intrinsic_group(view.intrinsic()).unwrap_or(0))
                .collect(),
        };
        // Nothing determines a pose no observation sees: its placeholder is held, and the raise
        // leaves the pose at its input.
        let observed = observed_cameras(problem);
        for (camera, &source) in lowered.camera_source_order.iter().enumerate() {
            if !observed[source] {
                lowered.pose_masks[camera] = PoseVariables::FIXED;
                lowered.fixed_poses[camera] = true;
            }
        }
        Ok(lowered)
    }

    fn measurements(&self) -> SelfCalibratingMeasurements<'_> {
        SelfCalibratingMeasurements::new(&self.observations, &self.point_offsets)
            .with_fixed_lenses(&self.fixed_lenses)
            .with_view_poses(&self.view_poses)
            .with_view_sensors(&self.view_sensors)
    }
}

/// Largest accepted marginal standard deviation, under unit pixel noise, of each free intrinsic
/// parameter's contribution to the relative radial displacement at the farthest image corner:
/// `σ(log f)`, `σ(k1)·r²`, and `σ(k2)·r⁴`, with `r` the corner's normalized radius. Exact rank
/// cannot certify self-calibration: near-critical motion leaves the reduced system numerically
/// full rank while the intrinsics drift along its weak direction. A required group above this bound
/// is not constrained by its observations and keeps its input intrinsics.
const MAX_INTRINSIC_CORNER_DISPLACEMENT_STD: f64 = 0.01;

/// One round of the self-calibrating solve of `problem`: solve it with the `held` groups fixed at
/// their values in it, then certify the free groups left at the state it reached. The report adds
/// the `earlier` work of the rounds whose state was discarded.
///
/// A group whose refined camera no longer unprojects its whole image is held, whatever its
/// certification, instead of failing the solve; the others are certified with it held at its value
/// in `problem`, as the next round holds it, since a runaway camera is no state to certify them
/// at. The certificate also leaves out the points [`crate::Solution::weak_points`] finds weak:
/// eliminating a block of reciprocal condition `rcond` adds rounding of about `eps / rcond` to the
/// reduced system, far above the certification damping for a weak point, so a verdict that
/// included one would depend on the last bits of the input. The repair holds them out when the
/// solve fails its own certificate; a solution that keeps them was certified without them, which
/// only leaves out observations, so a group certified there is constrained with them too.
pub(super) fn solve_self_calibrating(
    problem: &BundleProblem,
    config: &SolveConfig,
    held: &[usize],
    earlier: Option<&SparseBundleAdjustmentReport>,
) -> Result<Round, SolveError> {
    let mut lowered = Lowered::try_self_calibrating(problem)?;
    lowered.hold_intrinsics(held);
    let options = solver_options(problem, config)?;
    let (mut report, mut workspace) = refine_self_calibrating(&mut lowered, config, options)?;
    let sensor_certificate = super::raise::sensor_certificate(problem, &lowered, &workspace);
    // A free pose no observation sees was held at its input, so nothing determined it: the solve
    // reports it as the calibrated route reports one, rank deficient and named.
    let unobserved_poses = unobserved_free_poses(problem);
    if !unobserved_poses.is_empty() {
        report.diagnostics.pose_rank = SparseCameraRankAssessment::RankDeficientOrIndefinite;
    }
    // This solve's own veto flag, before the earlier work joins its report.
    let rejected_candidate = report.step_rejections.candidate > 0;
    let report = match earlier {
        Some(earlier) => report.with_earlier_work(earlier),
        None => report,
    };
    let invalid = invalid_refined_groups(
        problem,
        &lowered.intrinsic_source_order,
        &lowered.intrinsics,
        &lowered.fixed_intrinsics,
    );
    lowered.hold_intrinsics(&invalid);
    let mut certified_held = held.to_vec();
    certified_held.extend_from_slice(&invalid);
    certified_held.sort_unstable();
    // The free groups no observation uses keep their input values too, and are reported with the
    // held ones; they never enter a certificate, so no round holds them.
    let mut reported = certified_held.clone();
    reported.extend(super::unobserved_free_intrinsics(problem));
    reported.sort_unstable();
    reported.dedup();
    let solution = raise(problem, &lowered, &report, None, reported)?
        .with_rank_deficient_poses(unobserved_poses);
    let solution = super::raise::with_sensor_certificate(solution, sensor_certificate);
    let requires_certificate =
        lowered
            .intrinsic_source_order
            .iter()
            .enumerate()
            .any(|(group, &source)| {
                !lowered.fixed_intrinsics[group]
                    && matches!(
                        problem.intrinsics()[source].certification(),
                        crate::IntrinsicCertification::Required
                    )
            });
    let weak: BTreeSet<usize> = if requires_certificate {
        solution
            .weak_points(problem)
            .map_err(super::reporting::map_solution_error)?
            .into_iter()
            .filter(|&point| !problem.points()[point].is_fixed())
            .collect()
    } else {
        BTreeSet::new()
    };
    let mut unconstrained = if !requires_certificate {
        Vec::new()
    } else if invalid.is_empty() && weak.is_empty() {
        unconstrained_intrinsics(problem, &lowered, &mut workspace, options)
    } else {
        drop(workspace);
        // When removing the weak points would leave no valid problem, the repair keeps them too.
        let kept = problem
            .without_points(Some(&solution), &weak)
            .or_else(|_| problem.without_points(Some(&solution), &BTreeSet::new()))
            .map_err(|error| SolveError::Internal(error.to_string()))?
            .0;
        let mut certified = Lowered::try_self_calibrating(&kept)?;
        certified.hold_intrinsics(&certified_held);
        let mut workspace = self_calibration_workspace(&certified, config, None)?;
        let mut unconstrained =
            unconstrained_intrinsics(&kept, &certified, &mut workspace, options);
        unconstrained.extend(groups_left_without_observations(
            problem, &lowered, &certified,
        ));
        unconstrained
    };
    unconstrained.extend(invalid);
    unconstrained.sort_unstable();
    if !unconstrained.is_empty() {
        return Ok(Round::HoldGroups(unconstrained, report));
    }
    Ok(Round::Certified(
        solution.canonicalize_roundoff_non_descent(problem),
        None,
        rejected_candidate,
    ))
}

/// The free poses of `problem` that no observation sees, in ascending order.
fn unobserved_free_poses(problem: &BundleProblem) -> Vec<usize> {
    let observed = observed_cameras(problem);
    (0..problem.poses().len())
        .filter(|&pose| !observed[pose] && !problem.poses()[pose].variables().is_fixed())
        .collect()
}

/// The problem indices of the free required groups of `lowered` that `certified`, lowered from the
/// same problem without some of its points, no longer lowers: every observation they had saw one of
/// those points, so nothing is left to certify them.
pub(super) fn groups_left_without_observations(
    problem: &BundleProblem,
    lowered: &Lowered,
    certified: &Lowered,
) -> Vec<usize> {
    lowered
        .intrinsic_source_order
        .iter()
        .enumerate()
        .filter(|&(group, &source)| {
            !lowered.fixed_intrinsics[group]
                && matches!(
                    problem.intrinsics()[source].certification(),
                    crate::IntrinsicCertification::Required
                )
                && certified.intrinsic_group(source).is_none()
        })
        .map(|(_, &source)| source)
        .collect()
}

/// The problem indices of the free lowered groups whose `refined` focal and distortion do not
/// give a camera that unprojects every pixel of the group's image, which
/// [`CameraIntrinsics::try_new`] checks. Lowered group `g` is the problem's block `sources[g]`.
pub(super) fn invalid_refined_groups(
    problem: &BundleProblem,
    sources: &[usize],
    refined: &[RadialCamera],
    fixed: &[bool],
) -> Vec<usize> {
    (0..refined.len())
        .filter(|&group| {
            let input = problem.intrinsics()[sources[group]].intrinsics();
            let (width, height) = input.dimensions();
            !fixed[group]
                && with_radial_parameters(input.camera(), refined[group])
                    .ok()
                    .and_then(|camera| CameraIntrinsics::try_new(camera, width, height).ok())
                    .is_none()
        })
        .map(|group| sources[group])
        .collect()
}

#[cfg(test)]
thread_local! {
    /// While set, every certification on this thread fails as if the final information could not
    /// be factored, a failure test fixtures reach through the workspace budget only with brittle
    /// byte counts.
    pub(super) static CERTIFICATE_UNAVAILABLE_FOR_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The problem indices of the free lowered groups with
/// [`IntrinsicCertification::Required`](crate::IntrinsicCertification) whose marginal uncertainty
/// exceeds [`MAX_INTRINSIC_CORNER_DISPLACEMENT_STD`] or is not finite; every such group when the
/// final information cannot be factored, or its direct storage does not fit the workspace budget,
/// because nothing then certifies them. Waived groups are never held, and when every free group is
/// waived nothing is computed.
fn unconstrained_intrinsics(
    problem: &BundleProblem,
    lowered: &Lowered,
    workspace: &mut SparseWorkspace,
    options: Options,
) -> Vec<usize> {
    let source = |group: usize| lowered.intrinsic_source_order[group];
    let requires_certificate = |group: usize| {
        !lowered.fixed_intrinsics[group]
            && match problem.intrinsics()[source(group)].certification() {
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
            .map(source)
            .collect();
    };
    marginals
        .iter()
        .filter(|marginal| {
            let data = problem.intrinsics()[source(marginal.group)].intrinsics();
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
        .map(|marginal| source(marginal.group))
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
        &lowered.sensors,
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
    lowered.hold_intrinsics(held);
    refine_self_calibrating(&mut lowered, &config, options)
        .expect("the test problem solves")
        .0
}

fn refine_self_calibrating(
    lowered: &mut Lowered,
    config: &SolveConfig,
    options: Options,
) -> Result<(SparseBundleAdjustmentReport, SparseWorkspace), SolveError> {
    let mut workspace = self_calibration_workspace(lowered, config, Some(options))?;
    // Field borrows, not the helper methods: the solve mutates poses, points, and intrinsics.
    let measurements =
        SelfCalibratingMeasurements::new(&lowered.observations, &lowered.point_offsets)
            .with_fixed_lenses(&lowered.fixed_lenses)
            .with_view_poses(&lowered.view_poses)
            .with_view_sensors(&lowered.view_sensors);
    let fixed = FixedVariableBlocks {
        camera_poses: &lowered.fixed_poses,
        points: &lowered.fixed_points,
        intrinsics: &lowered.fixed_intrinsics,
        intrinsic_dimensions: &lowered.intrinsic_dimensions,
    };
    let report = refine_ba_multi_view_self_calibrating_grouped_sparse_with_factors(
        &mut lowered.poses,
        &mut lowered.points,
        &mut lowered.sensors,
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

/// The workspace `config` asks for to solve `lowered` with `solve`, or to certify it when `solve`
/// is `None`, within its budget.
fn self_calibration_workspace(
    lowered: &Lowered,
    config: &SolveConfig,
    solve: Option<Options>,
) -> Result<SparseWorkspace, SolveError> {
    let topology = SparseTopology::grouped_with_pose_masks(
        lowered.poses.len(),
        lowered.intrinsics.len(),
        &lowered.camera_to_intrinsic,
        lowered.measurements(),
        lowered.gauge,
        &lowered.pose_masks,
    )
    .with_fixed_blocks(lowered.fixed())
    .with_free_sensors(&lowered.free_sensors);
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
    let mut workspace = SparseWorkspace::try_new(topology, workspace_options)
        .map_err(map_native_error)?
        .resuming(config.resumes());
    if let Some(options) = solve {
        workspace = workspace.with_input_copy_for(options);
    }
    check_workspace_budget(
        "native self-calibration",
        workspace.execution_decision().budgeted_workspace_bytes(),
        config,
    )?;
    Ok(workspace)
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        BundleAdjuster, BundleIntrinsic, BundleObservation, BundlePoint, BundlePose, BundleView,
        IntrinsicCertification, IntrinsicVariables, NativeBundleAdjuster, ResidualScale,
        RobustLoss,
    };
    use nalgebra::{Point3, Rotation3, Vector3};
    use openmvg_core::{PixelThreshold, model::WorldToCameraPose};

    #[test]
    fn a_cauchy_solve_stays_within_the_bytes_its_budget_checked() {
        // Three poses, 24 points and one refined focal length under a Cauchy loss: the L2
        // warm-up needs a copy of the input to return to, which the checked bytes must count.
        let camera = Camera::try_pinhole(620.0, 620.0, 320.0, 240.0).unwrap();
        let truth: Vec<_> = (0..3)
            .map(|i| {
                WorldToCameraPose::from_rotation_center(
                    Rotation3::identity(),
                    Point3::new(f64::from(i), 0.0, 0.0),
                )
                .unwrap()
            })
            .collect();
        let points: Vec<_> = (0..24)
            .map(|i| {
                Point3::new(
                    f64::from(i % 6) * 0.3 - 0.8,
                    f64::from(i / 6) * 0.3 - 0.5,
                    4.0 + f64::from(i % 5) * 0.15,
                )
            })
            .collect();
        let observations = (points.iter().enumerate())
            .flat_map(|(point, position)| {
                let camera = &camera;
                truth.iter().enumerate().map(move |(view, pose)| {
                    let pixel = camera
                        .project(&pose.project_to_camera(position).coords)
                        .unwrap();
                    BundleObservation::try_new(view, point, pixel).unwrap()
                })
            })
            .collect();
        let poses = (truth.iter().enumerate())
            .map(|(i, pose)| {
                let variables = if i == 0 {
                    PoseVariables::FIXED
                } else {
                    PoseVariables::FREE
                };
                BundlePose::new(pose.clone(), variables)
            })
            .collect();
        let intrinsic = BundleIntrinsic::try_new(
            CameraIntrinsics::try_new(camera, 640, 480).unwrap(),
            IntrinsicVariables::FIXED.with_focal(true),
        )
        .unwrap()
        .with_certification(IntrinsicCertification::Waived);
        let initial = points
            .iter()
            .map(|point| BundlePoint::try_new(point + Vector3::new(0.01, -0.01, 0.02)).unwrap())
            .collect();
        let problem = BundleProblem::builder(
            poses,
            vec![intrinsic],
            (0..3).map(|pose| BundleView::new(pose, 0)).collect(),
            initial,
            observations,
        )
        .with_robust_loss(RobustLoss::Cauchy(ResidualScale::Pixels(
            PixelThreshold::try_new(2.0).unwrap(),
        )))
        .build()
        .unwrap();
        let config = SolveConfig::default().with_linear_solver(LinearSolver::Direct);
        let options = solver_options(&problem, &config).unwrap();
        let mut lowered = Lowered::try_self_calibrating(&problem).unwrap();
        let bytes = |solve| {
            self_calibration_workspace(&lowered, &config, solve)
                .unwrap()
                .execution_decision()
                .budgeted_workspace_bytes()
        };
        let checked = bytes(Some(options));
        assert!(
            checked > bytes(None),
            "the copy of the input is not counted"
        );
        let config = config.with_workspace_budget_bytes(checked as u128);
        let (_, workspace) = refine_self_calibrating(&mut lowered, &config, options).unwrap();
        assert_eq!(
            workspace.execution_decision().budgeted_workspace_bytes(),
            checked
        );
        NativeBundleAdjuster::new().solve(&problem, config).unwrap();
    }
}
