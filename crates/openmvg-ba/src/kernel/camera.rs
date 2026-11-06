// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The world-to-camera pose that the bundle-adjustment kernels take.

use crate::numerics::manifold::{Mat3, Pose3, Pose3Error};

/// Calibrated world-to-camera pose: `x_camera = rotation * x_world + translation`.
///
/// The kernels store one value per camera, and camera 0 is the identity world frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RelativePose {
    /// World-to-camera rotation in `SO(3)`.
    pub rotation: Mat3,
    /// World-to-camera translation.
    pub translation: [f64; 3],
}

impl RelativePose {
    /// Construct a world-to-camera pose without validating its components.
    ///
    /// Refinement entry points validate this compatibility representation
    /// before use. Prefer [`try_from_parts`](Self::try_from_parts), or use
    /// [`Pose3`] directly, when invalid states should be unrepresentable.
    pub const fn new(rotation: Mat3, translation: [f64; 3]) -> Self {
        Self {
            rotation,
            translation,
        }
    }

    /// Validate the rotation and translation before constructing a pose.
    pub fn try_from_parts(rotation: Mat3, translation: [f64; 3]) -> Result<Self, Pose3Error> {
        Pose3::try_from_parts(rotation, translation).map(Into::into)
    }

    /// Convert this compatibility representation into a checked [`Pose3`].
    pub fn try_as_pose3(self) -> Result<Pose3, Pose3Error> {
        self.try_into()
    }
}

impl TryFrom<RelativePose> for Pose3 {
    type Error = Pose3Error;

    fn try_from(pose: RelativePose) -> Result<Self, Self::Error> {
        Self::try_from_parts(pose.rotation, pose.translation)
    }
}

impl From<Pose3> for RelativePose {
    fn from(pose: Pose3) -> Self {
        Self {
            rotation: pose.rotation().into_matrix(),
            translation: pose.translation(),
        }
    }
}
