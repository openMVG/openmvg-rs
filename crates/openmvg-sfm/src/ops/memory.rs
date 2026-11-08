// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Memory the process may still allocate, which bounds the workers of memory-hungry stages.
//!
//! Two limits apply on Linux, and the smaller one wins:
//! - the system: `MemAvailable` in `/proc/meminfo`;
//! - the control groups of the process (containers, systemd units): for each group from the
//!   process's own up to the root that sets a limit (cgroup v2 `memory.max`, v1
//!   `memory.limit_in_bytes`), the limit minus the group's usage that is not reclaimable page
//!   cache (v2 `memory.current` minus `inactive_file`, v1 `memory.usage_in_bytes` minus
//!   `total_inactive_file`).
//!
//! A container sees the host's `MemAvailable`, so without the second limit a stage would size
//! itself for the host and the kernel would kill it at the container's limit. Platforms without
//! these files report no limit.

use std::path::{Component, Path, PathBuf};

const GIB: f64 = 1024.0 * 1024.0 * 1024.0;

/// Available memory in GiB, the smaller of the system's and the control groups' headroom; `None`
/// when neither is readable (e.g. macOS).
pub(super) fn available_memory_gib() -> Option<f64> {
    let system = std::fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|meminfo| meminfo_available_bytes(&meminfo));
    let cgroup = std::fs::read_to_string("/proc/self/cgroup")
        .ok()
        .and_then(|groups| cgroup_headroom_bytes(&groups, Path::new("/sys/fs/cgroup")));
    let bytes = match (system, cgroup) {
        (Some(system), Some(cgroup)) => system.min(cgroup),
        (system, cgroup) => system.or(cgroup)?,
    };
    Some(bytes as f64 / GIB)
}

/// `MemAvailable` of a `/proc/meminfo` text, in bytes.
fn meminfo_available_bytes(meminfo: &str) -> Option<u64> {
    let rest = meminfo
        .lines()
        .find_map(|line| line.strip_prefix("MemAvailable:"))?;
    let kib: u64 = rest.trim().trim_end_matches("kB").trim().parse().ok()?;
    Some(kib.saturating_mul(1024))
}

/// The files of one cgroup hierarchy version.
struct Hierarchy {
    limit: &'static str,
    usage: &'static str,
    inactive_file: &'static str,
}

const V2: Hierarchy = Hierarchy {
    limit: "memory.max",
    usage: "memory.current",
    inactive_file: "inactive_file",
};

const V1: Hierarchy = Hierarchy {
    limit: "memory.limit_in_bytes",
    usage: "memory.usage_in_bytes",
    inactive_file: "total_inactive_file",
};

/// Smallest headroom under a memory limit along the groups of a `/proc/self/cgroup` text, read
/// from a cgroup file system mounted at `root`; `None` when no group sets a limit.
fn cgroup_headroom_bytes(proc_self_cgroup: &str, root: &Path) -> Option<u64> {
    let mut headroom: Option<u64> = None;
    for line in proc_self_cgroup.lines() {
        let mut fields = line.splitn(3, ':');
        let (Some(hierarchy_id), Some(controllers), Some(path)) =
            (fields.next(), fields.next(), fields.next())
        else {
            continue;
        };
        let (mount, hierarchy) = if hierarchy_id == "0" && controllers.is_empty() {
            (root.to_path_buf(), &V2)
        } else if controllers
            .split(',')
            .any(|controller| controller == "memory")
        {
            (root.join("memory"), &V1)
        } else {
            continue;
        };
        for group in group_and_ancestors(&mount, path) {
            if let Some(group_headroom) = group_headroom_bytes(&group, hierarchy) {
                headroom = Some(headroom.map_or(group_headroom, |h| h.min(group_headroom)));
            }
        }
    }
    headroom
}

/// The directory of a group's path under `mount`, then each ancestor up to `mount`.
///
/// A path that leaves the cgroup namespace (`..` components) or that the mount does not show (a
/// container's mount holds only its own group) still reaches `mount` itself, the closest group
/// visible.
fn group_and_ancestors(mount: &Path, path: &str) -> Vec<PathBuf> {
    let components: Option<Vec<_>> = Path::new(path)
        .components()
        .filter(|component| !matches!(component, Component::RootDir | Component::CurDir))
        .map(|component| match component {
            Component::Normal(name) => Some(name),
            _ => None,
        })
        .collect();
    let components = components.unwrap_or_default();
    (0..=components.len())
        .rev()
        .map(|depth| {
            components[..depth]
                .iter()
                .fold(mount.to_path_buf(), |dir, name| dir.join(name))
        })
        .collect()
}

/// Limit minus non-reclaimable usage of one group; `None` without a numeric limit (`max`).
fn group_headroom_bytes(group: &Path, hierarchy: &Hierarchy) -> Option<u64> {
    let limit: u64 = std::fs::read_to_string(group.join(hierarchy.limit))
        .ok()?
        .trim()
        .parse()
        .ok()?;
    let usage = std::fs::read_to_string(group.join(hierarchy.usage))
        .ok()
        .and_then(|usage| usage.trim().parse::<u64>().ok())
        .unwrap_or(0);
    let inactive_file = std::fs::read_to_string(group.join("memory.stat"))
        .ok()
        .and_then(|stat| {
            stat.lines().find_map(|line| {
                let (key, value) = line.split_once(' ')?;
                (key == hierarchy.inactive_file).then(|| value.trim().parse::<u64>().ok())?
            })
        })
        .unwrap_or(0);
    Some(limit.saturating_sub(usage.saturating_sub(inactive_file)))
}

#[cfg(test)]
mod tests {
    use super::{cgroup_headroom_bytes, meminfo_available_bytes};
    use std::path::Path;

    const GIB: u64 = 1 << 30;
    const MIB: u64 = 1 << 20;

    fn write_group(dir: &Path, files: &[(&str, String)]) {
        std::fs::create_dir_all(dir).unwrap();
        for (name, contents) in files {
            std::fs::write(dir.join(name), contents).unwrap();
        }
    }

    #[test]
    fn meminfo_available_is_read_in_bytes() {
        let meminfo = "MemTotal:       131072000 kB\nMemAvailable:    2097152 kB\n";
        assert_eq!(meminfo_available_bytes(meminfo), Some(2 * GIB));
        assert_eq!(meminfo_available_bytes("MemTotal: 1 kB\n"), None);
    }

    #[test]
    fn cgroup_v2_headroom_is_the_tightest_limit_minus_working_set() {
        let root = tempfile::tempdir().unwrap();
        // The root group has no memory.max; the parent sets 4 GiB and uses 1 GiB of which
        // 256 MiB is reclaimable page cache; the leaf sets no limit.
        write_group(root.path(), &[("memory.stat", "inactive_file 0\n".into())]);
        write_group(
            &root.path().join("pod"),
            &[
                ("memory.max", format!("{}\n", 4 * GIB)),
                ("memory.current", format!("{}\n", GIB)),
                (
                    "memory.stat",
                    format!("anon 1\nactive_file 2\ninactive_file {}\n", 256 * MIB),
                ),
            ],
        );
        write_group(
            &root.path().join("pod/job"),
            &[
                ("memory.max", "max\n".into()),
                ("memory.current", format!("{}\n", GIB)),
            ],
        );
        let groups = "0::/pod/job\n";
        assert_eq!(
            cgroup_headroom_bytes(groups, root.path()),
            Some(4 * GIB - (GIB - 256 * MIB))
        );

        // A tighter limit lower in the tree wins.
        std::fs::write(
            root.path().join("pod/job/memory.max"),
            format!("{}", 2 * GIB),
        )
        .unwrap();
        assert_eq!(cgroup_headroom_bytes(groups, root.path()), Some(GIB));
    }

    #[test]
    fn cgroup_v1_container_limit_is_read_from_the_memory_mount() {
        let root = tempfile::tempdir().unwrap();
        // Without a cgroup namespace the process names its host path, but the container mounts
        // only its own group at the memory root.
        write_group(
            &root.path().join("memory"),
            &[
                ("memory.limit_in_bytes", format!("{}\n", 2 * GIB)),
                ("memory.usage_in_bytes", format!("{}\n", 768 * MIB)),
                (
                    "memory.stat",
                    format!("inactive_file 1\ntotal_inactive_file {}\n", 256 * MIB),
                ),
            ],
        );
        let groups = "12:cpu,cpuacct:/docker/abc\n4:memory:/docker/abc\n0::/docker/abc\n";
        assert_eq!(
            cgroup_headroom_bytes(groups, root.path()),
            Some(2 * GIB - 512 * MIB)
        );
    }

    #[test]
    fn missing_or_unlimited_groups_report_no_limit() {
        let root = tempfile::tempdir().unwrap();
        assert_eq!(cgroup_headroom_bytes("0::/\n", root.path()), None);
        write_group(
            &root.path().join("user.slice"),
            &[("memory.max", "max\n".into())],
        );
        assert_eq!(cgroup_headroom_bytes("0::/user.slice\n", root.path()), None);
        assert_eq!(cgroup_headroom_bytes("", root.path()), None);
    }

    #[test]
    fn usage_above_the_limit_leaves_no_headroom() {
        let root = tempfile::tempdir().unwrap();
        write_group(
            root.path(),
            &[
                ("memory.max", format!("{}\n", GIB)),
                ("memory.current", format!("{}\n", 2 * GIB)),
            ],
        );
        assert_eq!(
            cgroup_headroom_bytes("0::/../../outside.scope\n", root.path()),
            Some(0)
        );
    }
}
