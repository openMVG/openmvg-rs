// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The retained Schur operator a policy selects, resolved once at workspace construction.

use super::super::api::{RetainedSchurMatvec, SparseBundleAdjustmentError};
use super::parallel::{auto_parallel_threads, deterministic_point_major_shards};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::kernel::multi_view::sparse) enum RetainedMatvecPlan {
    Fused,
    Recomputed,
    RecomputedParallel {
        threads: usize,
        logical_shards: usize,
    },
    PointMajorParallel {
        threads: usize,
        logical_shards: usize,
    },
}

impl RetainedMatvecPlan {
    /// Validate `requested` and resolve it for `observation_count` observations and shards of
    /// `shard_bytes` each, before any operator allocates its index or scratch.
    ///
    /// Every parallel operator runs the topology's shards, so its arithmetic does not depend on
    /// `threads`, which sets only the executor width.
    pub(in crate::kernel::multi_view::sparse) fn compile(
        requested: RetainedSchurMatvec,
        observation_count: usize,
        shard_bytes: usize,
    ) -> Result<Self, SparseBundleAdjustmentError> {
        let logical_shards =
            || deterministic_point_major_shards(observation_count, shard_bytes).unwrap_or(1);
        match requested {
            RetainedSchurMatvec::Fused => Ok(Self::Fused),
            RetainedSchurMatvec::Recomputed => Ok(Self::Recomputed),
            RetainedSchurMatvec::RecomputedParallel { threads: 0 }
            | RetainedSchurMatvec::PointMajorParallel { threads: 0 } => {
                Err(SparseBundleAdjustmentError::RetainedSchurThreadsMustBePositive)
            }
            RetainedSchurMatvec::RecomputedParallel { threads } => Ok(Self::RecomputedParallel {
                threads,
                logical_shards: logical_shards(),
            }),
            RetainedSchurMatvec::PointMajorParallel { threads } => Ok(Self::PointMajorParallel {
                threads,
                logical_shards: logical_shards(),
            }),
            RetainedSchurMatvec::Auto => Ok(auto_parallel_threads(observation_count, shard_bytes)
                .map_or(Self::Fused, |threads| Self::PointMajorParallel {
                    threads,
                    logical_shards: logical_shards(),
                })),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn explicit_policy_compilation_is_validated_once() {
        let compile = |requested| RetainedMatvecPlan::compile(requested, 0, 0);
        assert_eq!(
            compile(RetainedSchurMatvec::Fused),
            Ok(RetainedMatvecPlan::Fused)
        );
        assert_eq!(
            compile(RetainedSchurMatvec::PointMajorParallel { threads: 4 }),
            Ok(RetainedMatvecPlan::PointMajorParallel {
                threads: 4,
                logical_shards: 1,
            })
        );
        assert_eq!(
            compile(RetainedSchurMatvec::RecomputedParallel { threads: 4 }),
            Ok(RetainedMatvecPlan::RecomputedParallel {
                threads: 4,
                logical_shards: 1,
            })
        );
        assert_eq!(
            compile(RetainedSchurMatvec::PointMajorParallel { threads: 0 }),
            Err(SparseBundleAdjustmentError::RetainedSchurThreadsMustBePositive)
        );
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn auto_keeps_point_major_at_every_executor_width() {
        for threads in [1, 2, 4, 8] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .expect("test pool is constructible");
            let plan = pool
                .install(|| {
                    RetainedMatvecPlan::compile(
                        RetainedSchurMatvec::Auto,
                        65_536,
                        std::mem::size_of::<f64>(),
                    )
                })
                .expect("the Auto policy is valid");
            assert_eq!(
                plan,
                RetainedMatvecPlan::PointMajorParallel {
                    threads,
                    logical_shards: 8,
                }
            );
        }
    }
}
