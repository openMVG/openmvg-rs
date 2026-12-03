// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The block runs of each point's cached cross rows.
//!
//! A free point caches one cross row per reduced coordinate it touches, block by block:
//!
//! ```text
//! point p, unique cameras c0 c1 c2 in first-sighting order, intrinsic groups g(c)
//!
//!   rows  | pose c0 | group g(c0) | pose c1 | pose c2 | group g(c2) |
//!                     first sight             g(c1) = g(c0): no run
//! ```
//!
//! The pose blocks come in the order the point first sees each camera. After a camera's pose
//! block come the global blocks (free sensors and intrinsic groups) that the point first sees
//! through that camera, a row's sensor before its group. Fixed blocks have no run.
//!
//! The camera runs follow from the point's unique cameras, so a calibrated index without free
//! sensors stores nothing. The others store each point's global blocks in first-sighting order,
//! one `u32` per block: an intrinsic group `g` as `g`, a sensor `s` as `G + s` with `G` groups.
//! When rows name cameras, a group run follows the first camera whose group is the next one
//! stored. When rows name views, a camera can be seen through several groups and sensors, so each
//! stored block also stores the incidence slot of the camera it follows.

use crate::kernel::multi_view::MultiViewBundleAdjustmentError;
use crate::kernel::multi_view::model::ObservationModel;
use crate::kernel::multi_view::sparse::workspace::RowGroups;

/// The free global blocks, intrinsic groups and sensors, each point's cross rows run over; empty
/// for calibrated cameras without free sensors.
#[derive(Default)]
pub(in crate::kernel::multi_view::sparse) struct GroupRuns {
    /// The intrinsic group of each camera; empty when rows name views.
    camera_groups: Vec<usize>,
    /// Where each point's global blocks start in `groups`.
    offsets: Vec<usize>,
    /// Each point's free global blocks, in the order it first sees them: a group `g` as `g`, a
    /// sensor `s` as `G + s`.
    groups: Vec<u32>,
    /// When rows name views, the incidence slot of `point_pose_offsets` of the camera each stored
    /// block follows; empty when rows name cameras.
    attachments: Vec<u32>,
}

impl GroupRuns {
    /// Index the global-block runs of `model`'s free points.
    ///
    /// Rows see through the groups of `row_groups` (none for calibrated cameras) and the sensors
    /// of `model`; `point_pose_offsets` counts each point's unique cameras, in first-sighting
    /// order. Groups and sensors without free coordinates in `intrinsic_dimensions` and
    /// `sensor_dimensions` have no run.
    pub(in crate::kernel::multi_view::sparse) fn try_new(
        model: ObservationModel<'_>,
        row_groups: Option<RowGroups<'_>>,
        point_pose_offsets: &[usize],
        intrinsic_dimensions: &[usize],
        sensor_dimensions: &[usize],
        fixed_points: &[bool],
    ) -> Result<Self, MultiViewBundleAdjustmentError> {
        let views = matches!(row_groups, Some(RowGroups::PerView { .. })) || model.has_sensors();
        let group_count = intrinsic_dimensions.len();
        let point_count = model.offsets().len().saturating_sub(1);
        let mut offsets = Vec::with_capacity(point_count + 1);
        let mut groups = Vec::new();
        let mut attachments = Vec::new();
        let mut marks = vec![false; group_count + sensor_dimensions.len()];
        // The cameras the current point has seen, when rows name views.
        let mut seen_cameras = Vec::new();
        let mut camera_marks = Vec::new();
        offsets.push(0);
        let overflow = |_| MultiViewBundleAdjustmentError::CameraCapacityOverflow;
        for point in 0..point_count {
            let start = groups.len();
            if fixed_points.is_empty() || !fixed_points[point] {
                for observation in model.offsets()[point]..model.offsets()[point + 1] {
                    if views {
                        let camera = model.camera(observation);
                        if camera >= camera_marks.len() {
                            camera_marks.resize(camera + 1, false);
                        }
                        if !camera_marks[camera] {
                            camera_marks[camera] = true;
                            seen_cameras.push(camera);
                        }
                    }
                    // A row's sensor, then its group: the order the linearization registers them.
                    let sensor = model
                        .sensor_index(observation)
                        .filter(|&sensor| sensor_dimensions.get(sensor).is_some_and(|&d| d > 0))
                        .map(|sensor| group_count + sensor);
                    let group = match row_groups {
                        Some(_) => Some(
                            model
                                .observation_group(observation)
                                .ok_or(MultiViewBundleAdjustmentError::CameraCapacityOverflow)?,
                        )
                        .filter(|&group| intrinsic_dimensions[group] > 0),
                        None => None,
                    };
                    for block in [sensor, group].into_iter().flatten() {
                        if marks[block] {
                            continue;
                        }
                        marks[block] = true;
                        groups.push(u32::try_from(block).map_err(overflow)?);
                        if views {
                            let slot = point_pose_offsets[point] + seen_cameras.len() - 1;
                            attachments.push(u32::try_from(slot).map_err(overflow)?);
                        }
                    }
                }
                if views
                    && seen_cameras.len()
                        != point_pose_offsets[point + 1] - point_pose_offsets[point]
                {
                    return Err(MultiViewBundleAdjustmentError::InvalidTrackOffsets);
                }
            }
            for &group in &groups[start..] {
                marks[group as usize] = false;
            }
            for &camera in &seen_cameras {
                camera_marks[camera] = false;
            }
            seen_cameras.clear();
            offsets.push(groups.len());
        }
        Ok(Self {
            camera_groups: match row_groups {
                Some(RowGroups::PerCamera(camera_to_group)) if !views => camera_to_group.to_vec(),
                _ => Vec::new(),
            },
            offsets,
            groups,
            attachments,
        })
    }

    /// Build group runs from their parts: each camera's group, and each point's groups.
    #[cfg(test)]
    pub(in crate::kernel::multi_view::sparse) fn from_parts(
        camera_groups: Vec<usize>,
        offsets: Vec<usize>,
        groups: Vec<u32>,
    ) -> Self {
        Self {
            camera_groups,
            offsets,
            groups,
            attachments: Vec::new(),
        }
    }

    /// Return where each point's global blocks start, and the blocks: a group `g` as `g`, a
    /// sensor `s` as `G + s`.
    pub(in crate::kernel::multi_view::sparse) fn global_blocks(&self) -> (&[usize], &[u32]) {
        (&self.offsets, &self.groups)
    }

    pub(in crate::kernel::multi_view::sparse) fn capacity_bytes(&self) -> usize {
        self.camera_groups.capacity() * std::mem::size_of::<usize>()
            + self.offsets.capacity() * std::mem::size_of::<usize>()
            + (self.groups.capacity() + self.attachments.capacity()) * std::mem::size_of::<u32>()
    }

    /// Return the runs of every point, over the pose blocks in `camera_offsets` and
    /// `camera_dimensions` of the cameras in `point_poses`, and the global blocks (the intrinsic
    /// groups, then the sensors) in `global_offsets` and `global_dimensions`.
    pub(in crate::kernel::multi_view::sparse) fn runs<'a>(
        &'a self,
        point_pose_offsets: &'a [usize],
        point_poses: &'a [u32],
        camera_offsets: &'a [usize],
        camera_dimensions: &'a [usize],
        global_offsets: &'a [usize],
        global_dimensions: &'a [usize],
    ) -> BlockRuns<'a> {
        BlockRuns {
            point_pose_offsets,
            point_poses,
            camera_offsets,
            camera_dimensions,
            camera_groups: &self.camera_groups,
            global_offsets,
            global_dimensions,
            group_offsets: &self.offsets,
            groups: &self.groups,
            attachments: &self.attachments,
        }
    }
}

/// One block of a point's cross rows: the block's index (pose blocks first, then the groups,
/// then the sensors), and its first coordinate and coordinate count in the reduced system.
#[derive(Clone, Copy)]
pub(in crate::kernel::multi_view::sparse) struct BlockRun {
    pub(in crate::kernel::multi_view::sparse) block: usize,
    pub(in crate::kernel::multi_view::sparse) offset: usize,
    pub(in crate::kernel::multi_view::sparse) dimension: usize,
}

/// The block runs of every point's cross rows.
#[derive(Clone, Copy)]
pub(in crate::kernel::multi_view::sparse) struct BlockRuns<'a> {
    point_pose_offsets: &'a [usize],
    point_poses: &'a [u32],
    camera_offsets: &'a [usize],
    camera_dimensions: &'a [usize],
    camera_groups: &'a [usize],
    global_offsets: &'a [usize],
    global_dimensions: &'a [usize],
    group_offsets: &'a [usize],
    groups: &'a [u32],
    attachments: &'a [u32],
}

impl BlockRuns<'_> {
    /// Return whether rows name views, whose groups [`Self::for_each_with`] visits with `VIEWS`.
    #[inline(always)]
    pub(in crate::kernel::multi_view::sparse) fn names_views(&self) -> bool {
        !self.attachments.is_empty()
    }

    /// Call `visit` with each run of `point`'s cross rows, in row order. A fixed point caches
    /// no row, so callers skip points whose cross-row range is empty.
    #[inline(always)]
    pub(in crate::kernel::multi_view::sparse) fn for_each(
        &self,
        point: usize,
        visit: impl FnMut(BlockRun),
    ) {
        if self.names_views() {
            self.for_each_with::<true>(point, visit);
        } else {
            self.for_each_with::<false>(point, visit);
        }
    }

    /// [`Self::for_each`] where rows name views (`VIEWS`, [`Self::names_views`]) or cameras: a
    /// caller that picks `VIEWS` once keeps the camera loop free of view work.
    #[inline(always)]
    pub(in crate::kernel::multi_view::sparse) fn for_each_with<const VIEWS: bool>(
        &self,
        point: usize,
        mut visit: impl FnMut(BlockRun),
    ) {
        let (mut next_group, groups_end) = match self.group_offsets.get(point..point + 2) {
            Some(&[start, end]) => (start, end),
            _ => (0, 0),
        };
        let camera_count = self.camera_offsets.len();
        let slots = self.point_pose_offsets[point]..self.point_pose_offsets[point + 1];
        if !VIEWS {
            // Rows name cameras: a stored group follows the first camera whose group it is.
            for &camera in &self.point_poses[slots] {
                let camera = camera as usize;
                let dimension = self.camera_dimensions[camera];
                if dimension > 0 {
                    visit(BlockRun {
                        block: camera,
                        offset: self.camera_offsets[camera],
                        dimension,
                    });
                }
                if next_group < groups_end
                    && self.groups[next_group] as usize == self.camera_groups[camera]
                {
                    let group = self.camera_groups[camera];
                    visit(BlockRun {
                        block: camera_count + group,
                        offset: self.global_offsets[group],
                        dimension: self.global_dimensions[group],
                    });
                    next_group += 1;
                }
            }
            return;
        }
        // Rows name views: a camera can be seen through several groups and sensors, each
        // following the incidence slot its attachment names.
        for slot in slots {
            let camera = self.point_poses[slot] as usize;
            let dimension = self.camera_dimensions[camera];
            if dimension > 0 {
                visit(BlockRun {
                    block: camera,
                    offset: self.camera_offsets[camera],
                    dimension,
                });
            }
            while next_group < groups_end && self.attachments[next_group] as usize == slot {
                let global = self.groups[next_group] as usize;
                visit(BlockRun {
                    block: camera_count + global,
                    offset: self.global_offsets[global],
                    dimension: self.global_dimensions[global],
                });
                next_group += 1;
            }
        }
    }
}
