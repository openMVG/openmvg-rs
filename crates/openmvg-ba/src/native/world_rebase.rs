// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The similarity between the world and the frame the kernels solve in.

use crate::SolveError;
use crate::kernel::RelativePose;
use crate::numerics::manifold::{Pose3 as NativePose3, Rotation3 as NativeRotation3};
use nalgebra::{Matrix3, Point3, Rotation3, Vector3};
use openmvg_core::model::WorldToCameraPose;

/// The world in the anchor camera's frame, scaled by `scale`: a world point `X` becomes
/// `s R_a (X − C_a)`, and a pose `(R, C)` becomes `(R R_aᵀ, s R (C_a − C))`, for the anchor's
/// rotation `R_a` and center `C_a`. The way back undoes the rotation and the translation but not
/// the scale, which is the physical scale the problem requests.
pub(super) struct WorldRebase {
    anchor_rotation: Rotation3<f64>,
    anchor_center: Point3<f64>,
    scale: f64,
}

impl WorldRebase {
    pub(super) fn try_new(anchor: &WorldToCameraPose, scale: f64) -> Result<Self, SolveError> {
        anchor
            .validate()
            .map_err(|error| SolveError::Internal(error.to_string()))?;
        if !scale.is_finite() || scale <= 0.0 {
            return Err(SolveError::Unsupported(
                "world scale must be finite and positive".to_owned(),
            ));
        }
        Ok(Self {
            anchor_rotation: *anchor.rotation(),
            anchor_center: *anchor.center(),
            scale,
        })
    }

    /// The world-to-camera `pose` in the native frame; the anchor maps to the identity exactly.
    pub(super) fn pose_to_native(
        &self,
        pose: &WorldToCameraPose,
    ) -> Result<RelativePose, SolveError> {
        if *pose.rotation() == self.anchor_rotation && *pose.center() == self.anchor_center {
            return Ok(RelativePose::from(NativePose3::IDENTITY));
        }
        let rotation = *pose.rotation() * self.anchor_rotation.inverse();
        let translation = *pose.rotation() * (self.anchor_center - pose.center()) * self.scale;
        NativePose3::try_new(
            NativeRotation3::try_from_matrix(rows_from_matrix(rotation.matrix()))
                .map_err(|error| SolveError::Internal(error.to_string()))?,
            [translation.x, translation.y, translation.z],
        )
        .map(RelativePose::from)
        .map_err(|error| SolveError::Internal(error.to_string()))
    }

    /// A body-to-sensor transform in the native frame: the body moves with the world, so the
    /// rotation stays as it is, and the lever arm takes `scale`, the requested rescale for a
    /// sensor free in the problem and 1 for a fixed one, which the solution returns unchanged (the
    /// gauge plan refuses a rescale that would move a fixed lever arm).
    pub(super) fn sensor_to_native(
        body_to_sensor: &WorldToCameraPose,
        scale: f64,
    ) -> Result<RelativePose, SolveError> {
        let translation = body_to_sensor.translation();
        let translation = if scale == 1.0 {
            translation
        } else {
            translation * scale
        };
        NativePose3::try_new(
            NativeRotation3::try_from_matrix(rows_from_matrix(body_to_sensor.rotation().matrix()))
                .map_err(|error| SolveError::Internal(error.to_string()))?,
            [translation.x, translation.y, translation.z],
        )
        .map(RelativePose::from)
        .map_err(|error| SolveError::Internal(error.to_string()))
    }

    /// A refined body-to-sensor transform back from the native frame, where it is as it is.
    pub(super) fn sensor_from_native(
        sensor: RelativePose,
    ) -> Result<WorldToCameraPose, SolveError> {
        let rotation = Rotation3::from_matrix_unchecked(matrix_from_rows(&sensor.rotation));
        let translation = Vector3::from(sensor.translation);
        WorldToCameraPose::from_rotation_center(
            rotation,
            Point3::from(-(rotation.inverse() * translation)),
        )
        .map_err(|error| SolveError::Numerical(error.to_string()))
    }

    /// The requested physical scale of the native frame.
    pub(super) const fn scale(&self) -> f64 {
        self.scale
    }

    /// A world point in the native frame; refuse a non-finite one.
    pub(super) fn point_to_native(&self, point: &Point3<f64>) -> Result<[f64; 3], SolveError> {
        if !point.coords.iter().all(|coordinate| coordinate.is_finite()) {
            return Err(SolveError::Internal("non-finite world point".to_owned()));
        }
        let transformed = self.anchor_rotation * (point - self.anchor_center) * self.scale;
        Ok([transformed.x, transformed.y, transformed.z])
    }

    /// A native pose back in the world frame, at the requested scale.
    pub(super) fn pose_from_native(
        &self,
        pose: RelativePose,
    ) -> Result<WorldToCameraPose, SolveError> {
        let pose =
            NativePose3::try_from(pose).map_err(|error| SolveError::Internal(error.to_string()))?;
        let relative_rotation = matrix_from_rows(pose.rotation().as_matrix());
        let rotation =
            Rotation3::from_matrix_unchecked(relative_rotation * self.anchor_rotation.matrix());
        let translation = Vector3::from(pose.translation());
        let relative_center = -(relative_rotation.transpose() * translation);
        let center = self.anchor_center + self.anchor_rotation.inverse() * relative_center;
        WorldToCameraPose::from_rotation_center(rotation, center)
            .map_err(|error| SolveError::Internal(error.to_string()))
    }

    /// A native point back in the world frame, at the requested scale; refuse a non-finite one.
    pub(super) fn point_from_native(&self, point: [f64; 3]) -> Result<Point3<f64>, SolveError> {
        if !point.iter().all(|coordinate| coordinate.is_finite()) {
            return Err(SolveError::Numerical(
                "native BA returned a non-finite point".to_owned(),
            ));
        }
        Ok(self.anchor_center + self.anchor_rotation.inverse() * Vector3::from(point))
    }
}

pub(super) fn rows_from_matrix(matrix: &Matrix3<f64>) -> [[f64; 3]; 3] {
    std::array::from_fn(|row| std::array::from_fn(|column| matrix[(row, column)]))
}

fn matrix_from_rows(matrix: &[[f64; 3]; 3]) -> Matrix3<f64> {
    Matrix3::from_fn(|row, column| matrix[row][column])
}
