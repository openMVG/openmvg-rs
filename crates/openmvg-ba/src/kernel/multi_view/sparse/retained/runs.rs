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
//! Each camera's pose block comes in the order the point first sees the camera, followed by its
//! intrinsic group's block the first time the point sees that group; fixed blocks have no run.
//! The camera runs follow from the point's unique cameras, so a calibrated index stores nothing.
//! A self-calibrating one stores each point's free groups in first-sighting order, one `u32`
//! per group: a group run follows the first camera whose group is the next one stored.

use crate::kernel::multi_view::MultiViewBundleAdjustmentError;
use crate::kernel::multi_view::model::ObservationModel;

/// The free intrinsic groups each point's cross rows run over; empty for calibrated cameras.
#[derive(Default)]
pub(in crate::kernel::multi_view::sparse) struct GroupRuns {
    /// The intrinsic group of each camera.
    camera_groups: Vec<usize>,
    /// Where each point's groups start in `groups`.
    offsets: Vec<usize>,
    /// Each point's free groups, in the order it first sees them.
    groups: Vec<u32>,
}

impl GroupRuns {
    /// The group runs of `model`'s free points, whose cameras belong to `camera_to_group`;
    /// groups without free coordinates in `intrinsic_dimensions` have no run.
    pub(in crate::kernel::multi_view::sparse) fn try_new(
        model: ObservationModel<'_>,
        camera_to_group: &[usize],
        intrinsic_dimensions: &[usize],
        fixed_points: &[bool],
    ) -> Result<Self, MultiViewBundleAdjustmentError> {
        let point_count = model.offsets().len().saturating_sub(1);
        let mut offsets = Vec::with_capacity(point_count + 1);
        let mut groups = Vec::new();
        let mut marks = vec![false; intrinsic_dimensions.len()];
        offsets.push(0);
        for point in 0..point_count {
            let start = groups.len();
            if fixed_points.is_empty() || !fixed_points[point] {
                for observation in model.offsets()[point]..model.offsets()[point + 1] {
                    let group = camera_to_group[model.camera(observation)];
                    if intrinsic_dimensions[group] > 0 && !marks[group] {
                        marks[group] = true;
                        groups.push(
                            u32::try_from(group).map_err(|_| {
                                MultiViewBundleAdjustmentError::CameraCapacityOverflow
                            })?,
                        );
                    }
                }
            }
            for &group in &groups[start..] {
                marks[group as usize] = false;
            }
            offsets.push(groups.len());
        }
        Ok(Self {
            camera_groups: camera_to_group.to_vec(),
            offsets,
            groups,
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
        }
    }

    pub(in crate::kernel::multi_view::sparse) fn capacity_bytes(&self) -> usize {
        self.camera_groups.capacity() * std::mem::size_of::<usize>()
            + self.offsets.capacity() * std::mem::size_of::<usize>()
            + self.groups.capacity() * std::mem::size_of::<u32>()
    }

    /// The runs of every point, over the pose blocks in `camera_offsets` and
    /// `camera_dimensions` of the cameras in `point_poses`, and the intrinsic-group blocks.
    pub(in crate::kernel::multi_view::sparse) fn runs<'a>(
        &'a self,
        point_pose_offsets: &'a [usize],
        point_poses: &'a [u32],
        camera_offsets: &'a [usize],
        camera_dimensions: &'a [usize],
        intrinsic_offsets: &'a [usize],
        intrinsic_dimensions: &'a [usize],
    ) -> BlockRuns<'a> {
        BlockRuns {
            point_pose_offsets,
            point_poses,
            camera_offsets,
            camera_dimensions,
            camera_groups: &self.camera_groups,
            intrinsic_offsets,
            intrinsic_dimensions,
            group_offsets: &self.offsets,
            groups: &self.groups,
        }
    }
}

/// One block of a point's cross rows: the block's index (pose blocks first, then the groups),
/// and its first coordinate and coordinate count in the reduced system.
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
    intrinsic_offsets: &'a [usize],
    intrinsic_dimensions: &'a [usize],
    group_offsets: &'a [usize],
    groups: &'a [u32],
}

impl BlockRuns<'_> {
    /// Call `visit` with each run of `point`'s cross rows, in row order. A fixed point caches
    /// no row, so callers skip points whose cross-row range is empty.
    #[inline(always)]
    pub(in crate::kernel::multi_view::sparse) fn for_each(
        &self,
        point: usize,
        mut visit: impl FnMut(BlockRun),
    ) {
        let (mut next_group, groups_end) = match self.group_offsets.get(point..point + 2) {
            Some(&[start, end]) => (start, end),
            _ => (0, 0),
        };
        let camera_count = self.camera_offsets.len();
        for &camera in
            &self.point_poses[self.point_pose_offsets[point]..self.point_pose_offsets[point + 1]]
        {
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
                    offset: self.intrinsic_offsets[group],
                    dimension: self.intrinsic_dimensions[group],
                });
                next_group += 1;
            }
        }
    }
}
