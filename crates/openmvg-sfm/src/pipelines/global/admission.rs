// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Final validation of a tentatively admitted global core.

use crate::{
    Result, SfmWorkspace,
    events::{EventEmitter, SfmEventBranch, SfmEventPhase, SfmEventTransition},
};

use crate::ops::reconstruction::{
    refresh_primary_component, retain_posed_landmark_support, retain_primary_bundle_component,
};
use crate::ops::track_scale::{TrackScaleValidationReport, validate_track_scale_consistency};

use super::{
    GlobalRuntime,
    candidate::is_candidate_failure,
    config::{GlobalSfmConfig, GlobalTrackValidationConfig},
    report::{
        GlobalCandidateAttemptReport, GlobalCandidatePostAdmissionFailure, GlobalCandidateStatus,
        GlobalNoReconstructionReason, GlobalTrackValidationReport,
    },
};

pub(super) struct GlobalAcceptedResult {
    pub(super) selected_attempt: usize,
    pub(super) workspace: SfmWorkspace,
    pub(super) registered_view_count: usize,
    pub(super) input_view_count: usize,
    pub(super) track_validation: Option<Box<GlobalTrackValidationReport>>,
}

pub(super) enum PostAdmissionResult {
    Accepted {
        attempt: GlobalCandidateAttemptReport,
        result: Box<GlobalAcceptedResult>,
    },
    Retry {
        attempt: GlobalCandidateAttemptReport,
        reason: GlobalNoReconstructionReason,
    },
}

pub(super) fn validate_admitted_candidate(
    mut workspace: SfmWorkspace,
    attempt: GlobalCandidateAttemptReport,
    selected_attempt: usize,
    config: &GlobalSfmConfig,
    runtime: GlobalRuntime<'_>,
    branch: SfmEventBranch,
    events: &mut EventEmitter<'_>,
) -> Result<PostAdmissionResult> {
    let track_validation = match config.independent_track_validation {
        Some(validation_config) => match validate_track_scale_consistency(
            &workspace,
            runtime.robust_triangulator,
            validation_config.validation(),
        ) {
            Ok(report) if validation_config.core_is_rejected(&report) => {
                match peel_tail(
                    &mut workspace,
                    &attempt,
                    &report,
                    validation_config,
                    runtime,
                )? {
                    Some(peeled) => Some(Box::new(peeled)),
                    None => {
                        let report = GlobalTrackValidationReport::new(report, Vec::new());
                        discard_admitted_candidate(events, branch, &workspace);
                        return Ok(independent_validation_retry(
                            attempt,
                            selected_attempt,
                            Some(report),
                            None,
                        ));
                    }
                }
            }
            Ok(report) => Some(Box::new(GlobalTrackValidationReport::new(
                report,
                Vec::new(),
            ))),
            Err(error) if is_candidate_failure(&error) => {
                discard_admitted_candidate(events, branch, &workspace);
                return Ok(independent_validation_retry(
                    attempt,
                    selected_attempt,
                    None,
                    Some(error.to_string()),
                ));
            }
            Err(error) => return Err(error),
        },
        None => None,
    };

    Ok(PostAdmissionResult::Accepted {
        attempt,
        result: Box::new(GlobalAcceptedResult {
            selected_attempt,
            registered_view_count: workspace.registered_view_count(),
            input_view_count: workspace.views().len(),
            workspace,
            track_validation,
        }),
    })
}

/// Remove the inconsistent cameras of a rejected core and validate what is left, once.
///
/// [`GlobalTrackValidationConfig::peelable_views`] decides whether the inconsistent cameras are a
/// tail of a sound core; a core that is wrong as a whole is left to the cascade. The tail is
/// dropped together with the cameras only it tied to the core, and landmarks left without two
/// posed observations are rejected. Returns the validation of the peeled core, or `None` if
/// nothing was peeled or the rest still fails.
///
/// # Errors
///
/// The error of a peeling step, or of the validation when it is not a candidate failure.
fn peel_tail(
    workspace: &mut SfmWorkspace,
    attempt: &GlobalCandidateAttemptReport,
    rejected: &TrackScaleValidationReport,
    config: GlobalTrackValidationConfig,
    runtime: GlobalRuntime<'_>,
) -> Result<Option<GlobalTrackValidationReport>> {
    let GlobalCandidateStatus::Accepted { evidence, .. } = &attempt.outcome else {
        return Ok(None);
    };
    let graph = evidence.post_fit_trust;
    let Some(mut peeled) = config.peelable_views(
        rejected,
        graph.all_verified_camera_count,
        graph.all_verified_inconsistent_camera_count,
    ) else {
        return Ok(None);
    };
    workspace.clear_poses_for_views(&peeled)?;
    // Landmarks keep only their posed observations, so none lists a peeled view as support.
    retain_posed_landmark_support(workspace)?;
    // Cameras that only the peeled ones tied to the core go with them.
    peeled.extend(retain_primary_bundle_component(workspace)?.removed_views);
    // The stragglers removed above may have supported landmarks too.
    retain_posed_landmark_support(workspace)?;
    peeled.sort_unstable();
    peeled.dedup();
    refresh_primary_component(workspace);
    workspace.validate()?;
    let report = match validate_track_scale_consistency(
        workspace,
        runtime.robust_triangulator,
        config.validation(),
    ) {
        Ok(report) => report,
        Err(error) if is_candidate_failure(&error) => return Ok(None),
        Err(error) => return Err(error),
    };
    Ok((!config.core_is_rejected(&report))
        .then(|| GlobalTrackValidationReport::new(report, peeled)))
}

fn discard_admitted_candidate(
    events: &mut EventEmitter<'_>,
    branch: SfmEventBranch,
    workspace: &SfmWorkspace,
) {
    events.emit(
        branch,
        SfmEventPhase::GlobalCandidateAdmission,
        SfmEventTransition::Discarded,
        workspace,
    );
}

/// The no-reconstruction reason of attempt `index` when it repeats `attempt`, a failed
/// post-admission validation included.
pub(super) fn repeated_post_admission_reason(
    attempt: &GlobalCandidateAttemptReport,
    index: usize,
) -> Option<GlobalNoReconstructionReason> {
    attempt.post_admission_failure.as_ref().map(
        |GlobalCandidatePostAdmissionFailure::IndependentTrackValidation { report, error }| {
            GlobalNoReconstructionReason::IndependentTrackValidation {
                selected_attempt: index,
                report: report.clone(),
                error: error.clone(),
            }
        },
    )
}

fn independent_validation_retry(
    mut attempt: GlobalCandidateAttemptReport,
    selected_attempt: usize,
    report: Option<GlobalTrackValidationReport>,
    error: Option<String>,
) -> PostAdmissionResult {
    let report = report.map(Box::new);
    attempt.post_admission_failure = Some(
        GlobalCandidatePostAdmissionFailure::IndependentTrackValidation {
            report: report.clone(),
            error: error.clone(),
        },
    );
    PostAdmissionResult::Retry {
        attempt,
        reason: GlobalNoReconstructionReason::IndependentTrackValidation {
            selected_attempt,
            report,
            error,
        },
    }
}
