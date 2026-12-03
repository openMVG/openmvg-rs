// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The signature a sparse workspace checks each solve against, and the coordinate layout of its
//! reduced system.

use super::super::super::BundleAdjustmentBlock;
use crate::kernel::multi_view::schur::VariableLayout;
use crate::kernel::multi_view::{
    CameraPoseVariables, FixedVariableBlocks, MultiViewBundleAdjustmentError, ScaleGauge,
};

/// The distinct poses each point's track observes, in first-observation order, which the
/// elimination caches index; the observation rows keep one row per observation. Stored only when
/// a track observes a pose more than once, as rows that name views of one pose do.
struct PointPoseIncidence {
    offsets: Vec<usize>,
    poses: Vec<u32>,
}

pub(in crate::kernel::multi_view::sparse) struct SparseProblemSignature {
    camera_count: usize,
    point_count: usize,
    observation_cameras: Vec<u32>,
    point_offsets: Vec<usize>,
    point_pose_incidence: Option<PointPoseIncidence>,
    gauge: ScaleGauge,
    pose_variables: CameraPoseVariables,
    fixed_camera_poses: Vec<bool>,
    pose_masks: Vec<crate::PoseVariables>,
    explicit_pose_masks: bool,
    model_identity: Option<crate::kernel::multi_view::model::ObservationModelIdentity>,
    fixed_points: Vec<bool>,
    /// The sensor of each view, and whether each sensor is free; empty without sensors.
    view_sensors: Vec<usize>,
    free_sensors: Vec<bool>,
}

impl SparseProblemSignature {
    pub(in crate::kernel::multi_view::sparse) fn try_new(
        camera_count: usize,
        point_offsets: &[usize],
        observation_cameras: impl Iterator<Item = usize>,
        gauge: ScaleGauge,
        pose_variables: CameraPoseVariables,
        fixed: FixedVariableBlocks<'_>,
    ) -> Result<Self, MultiViewBundleAdjustmentError> {
        let observation_cameras: Vec<u32> = observation_cameras
            .map(|camera| {
                u32::try_from(camera)
                    .map_err(|_| MultiViewBundleAdjustmentError::CameraCapacityOverflow)
            })
            .collect::<Result<_, _>>()?;
        let point_count = point_offsets.len().saturating_sub(1);
        let point_pose_incidence =
            unique_point_poses(camera_count, point_offsets, &observation_cameras)?;
        Ok(Self {
            camera_count,
            point_count,
            observation_cameras,
            point_offsets: point_offsets.to_vec(),
            point_pose_incidence,
            gauge,
            pose_variables,
            fixed_camera_poses: canonical_pose_mask(fixed.camera_poses, camera_count),
            fixed_points: canonical_mask(fixed.points, point_count),
            pose_masks: anchored_pose_masks(camera_count, pose_variables, fixed.camera_poses),
            explicit_pose_masks: false,
            model_identity: None,
            view_sensors: Vec::new(),
            free_sensors: Vec::new(),
        })
    }

    /// The same signature with views seen through the sensors `view_sensors` names, the ones
    /// `free_sensors` marks free.
    pub(in crate::kernel::multi_view::sparse) fn with_sensors(
        mut self,
        view_sensors: &[usize],
        free_sensors: &[bool],
    ) -> Self {
        self.view_sensors = view_sensors.to_vec();
        self.free_sensors = free_sensors.to_vec();
        self
    }

    /// Whether views are seen through the sensors of `view_sensors`, as this signature's.
    pub(in crate::kernel::multi_view::sparse) fn sensors_match(
        &self,
        view_sensors: &[usize],
    ) -> bool {
        self.view_sensors == view_sensors
    }

    /// Whether each sensor is free; empty without free sensors.
    pub(in crate::kernel::multi_view::sparse) fn free_sensors(&self) -> &[bool] {
        &self.free_sensors
    }

    pub(in crate::kernel::multi_view::sparse) fn with_pose_masks(
        mut self,
        pose_masks: &[crate::PoseVariables],
        fixed: FixedVariableBlocks<'_>,
    ) -> Self {
        self.pose_masks.clear();
        self.pose_masks.extend_from_slice(pose_masks);
        for (camera, mask) in self.pose_masks.iter_mut().enumerate() {
            if !fixed.camera_poses.is_empty() && fixed.camera_poses[camera] {
                *mask = crate::PoseVariables::FIXED;
            }
        }
        self.fixed_camera_poses = canonical_mask(fixed.camera_poses, self.camera_count);
        self.explicit_pose_masks = true;
        self
    }

    pub(in crate::kernel::multi_view::sparse) fn point_pose_offsets(&self) -> &[usize] {
        self.point_pose_incidence
            .as_ref()
            .map_or(&self.point_offsets, |incidence| &incidence.offsets)
    }

    pub(in crate::kernel::multi_view::sparse) fn point_poses(&self) -> &[u32] {
        self.point_pose_incidence
            .as_ref()
            .map_or(&self.observation_cameras, |incidence| &incidence.poses)
    }

    pub(in crate::kernel::multi_view::sparse) fn with_model_identity(
        mut self,
        identity: crate::kernel::multi_view::model::ObservationModelIdentity,
    ) -> Self {
        self.model_identity = Some(identity);
        self
    }

    pub(in crate::kernel::multi_view::sparse) fn model_identity_matches(
        &self,
        identity: crate::kernel::multi_view::model::ObservationModelIdentity,
    ) -> bool {
        self.model_identity == Some(identity)
    }

    pub(in crate::kernel::multi_view::sparse) fn pose_masks(&self) -> &[crate::PoseVariables] {
        &self.pose_masks
    }

    pub(in crate::kernel::multi_view::sparse) const fn explicit_pose_masks(&self) -> bool {
        self.explicit_pose_masks
    }

    pub(in crate::kernel::multi_view::sparse) fn matches(
        &self,
        camera_count: usize,
        point_offsets: &[usize],
        observation_cameras: impl Iterator<Item = usize>,
        gauge: ScaleGauge,
        pose_variables: CameraPoseVariables,
        fixed: FixedVariableBlocks<'_>,
    ) -> bool {
        camera_count == self.camera_count
            && gauge == self.gauge
            && pose_variables == self.pose_variables
            && point_offsets == self.point_offsets()
            && observation_cameras.eq(self
                .observation_cameras()
                .iter()
                .map(|&camera| camera as usize))
            && if self.explicit_pose_masks {
                mask_matches(fixed.camera_poses, &self.fixed_camera_poses)
            } else {
                pose_mask_matches(fixed.camera_poses, &self.fixed_camera_poses)
            }
            && mask_matches(fixed.points, &self.fixed_points)
    }

    pub(in crate::kernel::multi_view::sparse) const fn camera_count(&self) -> usize {
        self.camera_count
    }

    pub(in crate::kernel::multi_view::sparse) const fn point_count(&self) -> usize {
        self.point_count
    }

    pub(in crate::kernel::multi_view::sparse) fn observation_cameras(&self) -> &[u32] {
        &self.observation_cameras
    }

    pub(in crate::kernel::multi_view::sparse) fn point_offsets(&self) -> &[usize] {
        &self.point_offsets
    }

    pub(in crate::kernel::multi_view::sparse) fn fixed_points(&self) -> &[bool] {
        &self.fixed_points
    }

    pub(in crate::kernel::multi_view::sparse) const fn pose_variables(
        &self,
    ) -> CameraPoseVariables {
        self.pose_variables
    }
}

/// The intrinsic grouping of a self-calibrating topology.
///
/// Rows name cameras, each seen through its group, or views ([`SelfCalibratingMeasurements::
/// with_view_poses`](crate::kernel::multi_view::self_calibration::SelfCalibratingMeasurements::with_view_poses)),
/// each seen through its own group from its camera: then `camera_to_group` holds one group per
/// view, and a camera can couple with several groups.
pub(in crate::kernel::multi_view::sparse) struct SelfCalibrationSignature {
    intrinsic_group_count: usize,
    camera_to_group: Vec<usize>,
    intrinsic_dimensions: Vec<usize>,
    /// The view each row names, when rows name views; empty when they name cameras.
    observation_views: Vec<u32>,
    /// The `(camera, group)` pairs rows see through, ascending: every camera with its group when
    /// rows name cameras, else the distinct pairs of the rows.
    camera_group_pairs: Vec<(usize, usize)>,
}

impl SelfCalibrationSignature {
    /// The grouping of `camera_count` cameras into `intrinsic_group_count` groups by
    /// `camera_to_group`, one entry per camera, or per view of `view_poses` when the rows of
    /// `observations` name views.
    pub(in crate::kernel::multi_view::sparse) fn try_new(
        camera_count: usize,
        intrinsic_group_count: usize,
        camera_to_group: &[usize],
        observations: &[crate::kernel::multi_view::PixelObservation],
        view_poses: &[usize],
        fixed: FixedVariableBlocks<'_>,
    ) -> Result<Self, MultiViewBundleAdjustmentError> {
        let fixed_intrinsics = fixed.intrinsics;
        let named_count = if view_poses.is_empty() {
            camera_count
        } else {
            view_poses.len()
        };
        validate_group_topology(named_count, intrinsic_group_count, camera_to_group)?;
        let (observation_views, camera_group_pairs) = if view_poses.is_empty() {
            let pairs = camera_to_group.iter().copied().enumerate().collect();
            (Vec::new(), pairs)
        } else {
            let mut views = Vec::with_capacity(observations.len());
            let mut pairs = std::collections::BTreeSet::new();
            for (index, observation) in observations.iter().enumerate() {
                let view = observation.camera;
                let camera = view_poses
                    .get(view)
                    .copied()
                    .filter(|&camera| camera < camera_count);
                let (Some(camera), Ok(named)) = (camera, u32::try_from(view)) else {
                    return Err(MultiViewBundleAdjustmentError::InvalidObservationCamera {
                        observation: index,
                        camera: view,
                    });
                };
                views.push(named);
                pairs.insert((camera, camera_to_group[view]));
            }
            (views, pairs.into_iter().collect())
        };
        if !fixed_intrinsics.is_empty() && fixed_intrinsics.len() != intrinsic_group_count {
            return Err(MultiViewBundleAdjustmentError::FixedBlockCountMismatch {
                block: BundleAdjustmentBlock::RadialIntrinsics,
                expected: intrinsic_group_count,
                actual: fixed_intrinsics.len(),
            });
        }
        if !fixed.intrinsic_dimensions.is_empty()
            && fixed.intrinsic_dimensions.len() != intrinsic_group_count
        {
            return Err(MultiViewBundleAdjustmentError::FixedBlockCountMismatch {
                block: BundleAdjustmentBlock::RadialIntrinsics,
                expected: intrinsic_group_count,
                actual: fixed.intrinsic_dimensions.len(),
            });
        }
        Ok(Self {
            intrinsic_group_count,
            camera_to_group: camera_to_group.to_owned(),
            intrinsic_dimensions: intrinsic_dimensions(fixed, intrinsic_group_count),
            observation_views,
            camera_group_pairs,
        })
    }

    /// Whether this grouping is the one of `camera_to_group` and `fixed`, with rows that name the
    /// views `observations` names when `views` holds, else cameras.
    pub(in crate::kernel::multi_view::sparse) fn matches(
        &self,
        intrinsic_group_count: usize,
        camera_to_group: &[usize],
        observations: &[crate::kernel::multi_view::PixelObservation],
        views: bool,
        fixed: FixedVariableBlocks<'_>,
    ) -> bool {
        let views_match = if views {
            self.observation_views.len() == observations.len()
                && observations
                    .iter()
                    .zip(&self.observation_views)
                    .all(|(observation, &view)| observation.camera == view as usize)
        } else {
            self.observation_views.is_empty()
        };
        views_match
            && self.intrinsic_group_count == intrinsic_group_count
            && self.camera_to_group == camera_to_group
            && (fixed.intrinsics.is_empty() || fixed.intrinsics.len() == intrinsic_group_count)
            && (fixed.intrinsic_dimensions.is_empty()
                || fixed.intrinsic_dimensions.len() == intrinsic_group_count)
            && (0..intrinsic_group_count).all(|group| {
                fixed.intrinsic_dimension(group)
                    == self.intrinsic_dimensions.get(group).copied().unwrap_or(3)
            })
    }

    #[cfg(feature = "unstable-internals")]
    pub(in crate::kernel::multi_view::sparse) const fn intrinsic_group_count(&self) -> usize {
        self.intrinsic_group_count
    }

    /// The `(camera, group)` pairs rows see through, ascending.
    pub(in crate::kernel::multi_view::sparse) fn camera_group_pairs(&self) -> &[(usize, usize)] {
        &self.camera_group_pairs
    }

    /// The groups of the rows: each camera's, or, when rows name views, each row's.
    pub(in crate::kernel::multi_view::sparse) fn row_groups(&self) -> RowGroups<'_> {
        if self.observation_views.is_empty() {
            RowGroups::PerCamera(&self.camera_to_group)
        } else {
            RowGroups::PerView {
                observation_views: &self.observation_views,
                view_groups: &self.camera_to_group,
            }
        }
    }
}

/// How the rows of a self-calibrating topology find their intrinsic group.
#[derive(Clone, Copy)]
pub(in crate::kernel::multi_view::sparse) enum RowGroups<'a> {
    /// Each row sees through its camera's group.
    PerCamera(&'a [usize]),
    /// Each row sees through the group of the view it names.
    PerView {
        observation_views: &'a [u32],
        view_groups: &'a [usize],
    },
}

pub(in crate::kernel::multi_view::sparse) struct ReducedLayout {
    camera_offsets: Vec<usize>,
    camera_dimensions: Vec<usize>,
    /// The global blocks: the intrinsic groups, then the sensors.
    global_offsets: Vec<usize>,
    global_dimensions: Vec<usize>,
    group_count: usize,
    dimension: usize,
}

impl ReducedLayout {
    /// The reduced system's coordinates: each camera's free pose coordinates in `masks` order,
    /// three for a free rotation and three for a free translation, two on the baseline sphere for
    /// the gauge camera's, then the free leading parameters of each of the
    /// `intrinsic_group_count` intrinsic groups, then the rotation and the translation of each
    /// sensor `free_sensors` marks.
    pub(in crate::kernel::multi_view::sparse) fn try_new(
        masks: &[crate::PoseVariables],
        gauge: ScaleGauge,
        intrinsic_group_count: usize,
        fixed: FixedVariableBlocks<'_>,
        free_sensors: &[bool],
    ) -> Result<Self, MultiViewBundleAdjustmentError> {
        let camera_count = masks.len();
        let global_count = intrinsic_group_count + free_sensors.len();
        let mut layout = Self {
            camera_offsets: vec![0; camera_count],
            camera_dimensions: vec![0; camera_count],
            global_offsets: vec![0; global_count],
            global_dimensions: vec![0; global_count],
            group_count: intrinsic_group_count,
            dimension: 0,
        };
        for (camera, &mask) in masks.iter().enumerate() {
            let constrained_translation = matches!(gauge,
                ScaleGauge::FixedBaseline { camera: selected } if camera == selected);
            let translation = if constrained_translation { 2 } else { 3 };
            let dimension =
                3 * usize::from(mask.rotation()) + translation * usize::from(mask.translation());
            layout.camera_offsets[camera] = layout.dimension;
            layout.camera_dimensions[camera] = dimension;
            layout.dimension = layout
                .dimension
                .checked_add(dimension)
                .ok_or(MultiViewBundleAdjustmentError::CameraCapacityOverflow)?;
        }
        let global_dimensions = (0..intrinsic_group_count)
            .map(|group| fixed.intrinsic_dimension(group))
            .chain(free_sensors.iter().map(|&free| 6 * usize::from(free)));
        for (global, dimension) in global_dimensions.enumerate() {
            layout.global_offsets[global] = layout.dimension;
            layout.global_dimensions[global] = dimension;
            layout.dimension = layout
                .dimension
                .checked_add(dimension)
                .ok_or(MultiViewBundleAdjustmentError::CameraCapacityOverflow)?;
        }
        Ok(layout)
    }

    pub(in crate::kernel::multi_view::sparse) const fn dimension(&self) -> usize {
        self.dimension
    }

    /// The reduced system's blocks: one pose block per camera, with the pose chart `signature`
    /// gives it, then the intrinsic-group blocks and the sensor blocks.
    pub(in crate::kernel::multi_view::sparse) fn variable_layout<'a>(
        &'a self,
        signature: &'a SparseProblemSignature,
    ) -> VariableLayout<'a> {
        VariableLayout {
            offsets: &self.camera_offsets,
            pose_dimensions: &self.camera_dimensions,
            intrinsic_offsets: self.intrinsic_offsets(),
            intrinsic_dimensions: self.intrinsic_dimensions(),
            sensor_offsets: self.sensor_offsets(),
            sensor_dimensions: self.sensor_dimensions(),
            pose_masks: signature.pose_masks(),
            pose_variables: signature.pose_variables(),
        }
    }

    pub(in crate::kernel::multi_view::sparse) fn camera_offsets(&self) -> &[usize] {
        &self.camera_offsets
    }

    pub(in crate::kernel::multi_view::sparse) fn camera_dimensions(&self) -> &[usize] {
        &self.camera_dimensions
    }

    pub(in crate::kernel::multi_view::sparse) fn intrinsic_offsets(&self) -> &[usize] {
        &self.global_offsets[..self.group_count]
    }

    pub(in crate::kernel::multi_view::sparse) fn intrinsic_dimensions(&self) -> &[usize] {
        &self.global_dimensions[..self.group_count]
    }

    pub(in crate::kernel::multi_view::sparse) fn sensor_offsets(&self) -> &[usize] {
        &self.global_offsets[self.group_count..]
    }

    pub(in crate::kernel::multi_view::sparse) fn sensor_dimensions(&self) -> &[usize] {
        &self.global_dimensions[self.group_count..]
    }

    /// The global blocks' first coordinates: the intrinsic groups', then the sensors'.
    pub(in crate::kernel::multi_view::sparse) fn global_offsets(&self) -> &[usize] {
        &self.global_offsets
    }

    /// The global blocks' coordinate counts, in [`Self::global_offsets`] order.
    pub(in crate::kernel::multi_view::sparse) fn global_dimensions(&self) -> &[usize] {
        &self.global_dimensions
    }

    /// Each block's first coordinate, in block order: the cameras, then the global blocks.
    pub(in crate::kernel::multi_view::sparse) fn block_offsets(&self) -> Vec<usize> {
        [&self.camera_offsets[..], &self.global_offsets].concat()
    }

    /// Each block's coordinate count, in [`Self::block_offsets`] order.
    pub(in crate::kernel::multi_view::sparse) fn block_dimensions(&self) -> Vec<usize> {
        [&self.camera_dimensions[..], &self.global_dimensions].concat()
    }

    /// Whether some sensor has free coordinates.
    pub(in crate::kernel::multi_view::sparse) fn has_free_sensors(&self) -> bool {
        self.sensor_dimensions()
            .iter()
            .any(|&dimension| dimension > 0)
    }
}

/// Free parameters per radial intrinsic block, empty when every block frees all three.
fn intrinsic_dimensions(fixed: FixedVariableBlocks<'_>, count: usize) -> Vec<usize> {
    let dimensions = (0..count)
        .map(|group| fixed.intrinsic_dimension(group))
        .collect::<Vec<_>>();
    if dimensions.iter().all(|&dimension| dimension == 3) {
        Vec::new()
    } else {
        dimensions
    }
}

fn canonical_mask(mask: &[bool], count: usize) -> Vec<bool> {
    if mask.is_empty() || mask.iter().all(|&value| !value) {
        Vec::new()
    } else {
        debug_assert_eq!(mask.len(), count);
        mask.to_vec()
    }
}

fn canonical_pose_mask(mask: &[bool], count: usize) -> Vec<bool> {
    if mask.is_empty() || mask.iter().skip(1).all(|&value| !value) {
        return Vec::new();
    }
    debug_assert_eq!(mask.len(), count);
    let mut canonical = mask.to_vec();
    canonical[0] = false;
    canonical
}

fn mask_matches(mask: &[bool], expected: &[bool]) -> bool {
    mask == expected || (mask.iter().all(|&value| !value) && expected.iter().all(|&value| !value))
}

fn pose_mask_matches(mask: &[bool], expected: &[bool]) -> bool {
    if expected.is_empty() {
        mask.is_empty() || mask.iter().skip(1).all(|&value| !value)
    } else {
        mask.len() == expected.len()
            && mask
                .iter()
                .enumerate()
                .all(|(index, &value)| expected[index] == (index != 0 && value))
    }
}

fn validate_group_topology(
    camera_count: usize,
    intrinsic_group_count: usize,
    camera_to_group: &[usize],
) -> Result<(), MultiViewBundleAdjustmentError> {
    if camera_to_group.len() != camera_count {
        return Err(
            MultiViewBundleAdjustmentError::IntrinsicGroupMapCountMismatch {
                expected: camera_count,
                actual: camera_to_group.len(),
            },
        );
    }
    if intrinsic_group_count == 0 || intrinsic_group_count > camera_count {
        return Err(MultiViewBundleAdjustmentError::InvalidIntrinsicGroupCount {
            cameras: camera_count,
            groups: intrinsic_group_count,
        });
    }
    let mut used = vec![false; intrinsic_group_count];
    for (camera, &group) in camera_to_group.iter().enumerate() {
        let Some(slot) = used.get_mut(group) else {
            return Err(MultiViewBundleAdjustmentError::InvalidIntrinsicGroup {
                camera,
                group,
                groups: intrinsic_group_count,
            });
        };
        *slot = true;
    }
    if let Some(group) = used.iter().position(|&is_used| !is_used) {
        return Err(MultiViewBundleAdjustmentError::UnusedIntrinsicGroup { group });
    }
    Ok(())
}

fn anchored_pose_masks(
    camera_count: usize,
    variables: CameraPoseVariables,
    fixed: &[bool],
) -> Vec<crate::PoseVariables> {
    let free = match variables {
        CameraPoseVariables::RotationAndTranslation => crate::PoseVariables::FREE,
        CameraPoseVariables::TranslationOnly => crate::PoseVariables::FREE.with_rotation(false),
    };
    (0..camera_count)
        .map(|camera| {
            if camera == 0 || (!fixed.is_empty() && fixed[camera]) {
                crate::PoseVariables::FIXED
            } else {
                free
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::mask_matches;

    #[test]
    fn empty_and_explicit_all_free_masks_are_equivalent() {
        assert!(mask_matches(&[], &[]));
        assert!(mask_matches(&[false, false], &[]));
        assert!(mask_matches(&[], &[false, false]));
        assert!(!mask_matches(&[false, true], &[]));
        assert!(!mask_matches(&[false, true], &[false, false]));
    }
}

fn unique_point_poses(
    camera_count: usize,
    offsets: &[usize],
    cameras: &[u32],
) -> Result<Option<PointPoseIncidence>, MultiViewBundleAdjustmentError> {
    let mut marked = vec![false; camera_count];
    let mut touched = Vec::new();
    let mut repeated = false;
    for track in offsets.windows(2) {
        touched.clear();
        let observations = cameras
            .get(track[0]..track[1])
            .ok_or(MultiViewBundleAdjustmentError::InvalidTrackOffsets)?;
        for &camera in observations {
            let camera = camera as usize;
            let Some(mark) = marked.get_mut(camera) else {
                return Err(MultiViewBundleAdjustmentError::InvalidObservationCamera {
                    observation: track[0],
                    camera,
                });
            };
            if *mark {
                repeated = true;
            } else {
                *mark = true;
                touched.push(camera);
            }
        }
        for &camera in &touched {
            marked[camera] = false;
        }
        if repeated {
            break;
        }
    }
    if !repeated {
        return Ok(None);
    }
    let mut incidence = PointPoseIncidence {
        offsets: vec![0],
        poses: Vec::new(),
    };
    for track in offsets.windows(2) {
        touched.clear();
        let observations = cameras
            .get(track[0]..track[1])
            .ok_or(MultiViewBundleAdjustmentError::InvalidTrackOffsets)?;
        for &pose in observations {
            let camera = pose as usize;
            let Some(mark) = marked.get_mut(camera) else {
                return Err(MultiViewBundleAdjustmentError::InvalidObservationCamera {
                    observation: track[0],
                    camera,
                });
            };
            if !*mark {
                *mark = true;
                touched.push(camera);
                // First-observation order, in which the point linearization registers its
                // cross rows.
                incidence.poses.push(pose);
            }
        }
        for &camera in &touched {
            marked[camera] = false;
        }
        incidence.offsets.push(incidence.poses.len());
    }
    Ok(Some(incidence))
}

#[cfg(test)]
mod shared_incidence_tests {
    use super::*;

    #[test]
    fn repeated_rows_keep_exposure_identity_and_unique_pose_first_order() {
        let signature = SparseProblemSignature::try_new(
            3,
            &[0, 4, 6],
            [2, 0, 2, 1, 1, 1].into_iter(),
            ScaleGauge::Free,
            CameraPoseVariables::RotationAndTranslation,
            FixedVariableBlocks::NONE,
        )
        .unwrap();
        assert_eq!(signature.point_offsets(), &[0, 4, 6]);
        assert_eq!(signature.observation_cameras(), &[2, 0, 2, 1, 1, 1]);
        assert_eq!(signature.point_pose_offsets(), &[0, 3, 4]);
        assert_eq!(signature.point_poses(), &[2, 0, 1, 1]);
    }
}
