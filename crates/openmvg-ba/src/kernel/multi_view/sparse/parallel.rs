// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The persistent worker pools of sparse workspaces.

/// Run `left` and `right`, in parallel on the current pool with the `parallel` feature and one
/// after the other without it.
#[cfg(feature = "parallel")]
pub(super) use rayon::join;

#[cfg(not(feature = "parallel"))]
pub(super) fn join<A, B>(left: impl FnOnce() -> A, right: impl FnOnce() -> B) -> (A, B) {
    (left(), right())
}

/// A worker pool that the executors of one workspace share; nothing without `parallel`.
#[cfg(feature = "parallel")]
pub(super) type SharedPool = std::sync::Arc<rayon::ThreadPool>;
#[cfg(not(feature = "parallel"))]
pub(super) type SharedPool = ();

/// Build a pool of `threads` workers named `name-<index>`, and return once every worker has run
/// a job, so the pool is fully started before the first solve.
#[cfg(feature = "parallel")]
pub(super) fn try_build_pool(
    threads: usize,
    name: &'static str,
) -> Result<rayon::ThreadPool, rayon::ThreadPoolBuildError> {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .thread_name(move |worker| format!("{name}-{worker}"))
        .build()?;
    pool.broadcast(|_| {});
    Ok(pool)
}
