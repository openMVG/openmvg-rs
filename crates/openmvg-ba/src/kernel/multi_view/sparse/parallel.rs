// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The persistent worker pools of sparse workspaces.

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
