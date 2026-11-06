// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Worker-pool construction and topology-based parallel scheduling.

#[cfg(feature = "parallel")]
use super::super::api::SparseBundleAdjustmentError;

/// Run `left` and `right`, in parallel on the current pool with the `parallel` feature and one
/// after the other without it.
#[cfg(feature = "parallel")]
pub(super) use rayon::join;

#[cfg(not(feature = "parallel"))]
pub(super) fn join<A, B>(left: impl FnOnce() -> A, right: impl FnOnce() -> B) -> (A, B) {
    (left(), right())
}

#[cfg(feature = "parallel")]
const AUTO_PARALLEL_MINIMUM_OBSERVATIONS: usize = 32_768;
const AUTO_OBSERVATIONS_PER_THREAD: usize = 8_192;
pub(crate) const AUTO_MAXIMUM_THREADS: usize = 32;
pub(crate) const AUTO_MAXIMUM_PARALLEL_AUXILIARY_BYTES: usize = 128 * 1024 * 1024;

/// Return the shard count of the point-major reductions, from the topology alone.
///
/// The pool width does not enter: a different shard count would group the floating-point
/// additions differently and change the bits.
pub(crate) fn deterministic_point_major_shards(
    observation_count: usize,
    shard_bytes: usize,
) -> Option<usize> {
    let memory_limited = AUTO_MAXIMUM_PARALLEL_AUXILIARY_BYTES
        .checked_div(shard_bytes)
        .unwrap_or(AUTO_MAXIMUM_THREADS);
    let useful = observation_count
        .div_ceil(AUTO_OBSERVATIONS_PER_THREAD)
        .clamp(1, AUTO_MAXIMUM_THREADS)
        .min(memory_limited);
    (useful >= 1).then_some(useful)
}

#[cfg(feature = "parallel")]
pub(crate) fn try_build_retained_schur_pool(
    threads: usize,
) -> Result<rayon::ThreadPool, SparseBundleAdjustmentError> {
    super::super::parallel::try_build_pool(threads, "openmvg-ba-schur")
        .map_err(|_| SparseBundleAdjustmentError::RetainedSchurThreadPoolBuild)
}

/// Return the threads Auto runs for `observation_count` observations and workers of
/// `worker_bytes` each; `None` below the parallel observation minimum, when the topology admits
/// fewer than two shards, or without the `parallel` feature.
pub(crate) fn auto_parallel_threads(
    observation_count: usize,
    worker_bytes: usize,
) -> Option<usize> {
    #[cfg(feature = "parallel")]
    {
        if observation_count < AUTO_PARALLEL_MINIMUM_OBSERVATIONS {
            return None;
        }
        let shards = deterministic_point_major_shards(observation_count, worker_bytes)?;
        if shards < 2 {
            return None;
        }
        Some(shards.min(auto_available_threads()).max(1))
    }
    #[cfg(not(feature = "parallel"))]
    {
        let _ = (observation_count, worker_bytes);
        None
    }
}

/// Return the current pool width. It caps the threads Auto runs, never the shard counts that
/// the workspace estimates and budget decisions read.
#[cfg(feature = "parallel")]
pub(crate) fn auto_available_threads() -> usize {
    rayon::current_num_threads()
}

/// Split the entities of the prefix sum `offsets` into at most `requested_threads` nonempty
/// contiguous ranges of about equal work, and return the range boundaries.
///
/// Contiguous ranges keep the output slices disjoint; balancing on work rather than entity count
/// handles uneven track lengths and per-camera observation counts.
pub(crate) fn balanced_contiguous_ranges(
    offsets: &[usize],
    requested_threads: usize,
) -> Vec<usize> {
    let entity_count = offsets.len().saturating_sub(1);
    if entity_count == 0 {
        return vec![0];
    }
    let workers = requested_threads.max(1).min(entity_count);
    let total = offsets.last().copied().unwrap_or(0);
    let mut ranges = Vec::with_capacity(workers + 1);
    ranges.push(0);
    let mut previous = 0;
    for partition in 1..workers {
        let minimum = previous + 1;
        let maximum = entity_count - (workers - partition);
        let boundary = if total == 0 {
            entity_count * partition / workers
        } else {
            let target = ((total as u128 * partition as u128) / workers as u128) as usize;
            offsets.partition_point(|&offset| offset < target)
        }
        .clamp(minimum, maximum);
        ranges.push(boundary);
        previous = boundary;
    }
    ranges.push(entity_count);
    ranges
}
