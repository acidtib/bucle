use std::cmp::Reverse;
#[cfg(target_os = "linux")]
use std::path::{Component, Path};

pub(super) const GIB: u64 = 1 << 30;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct HostMemory {
    pub total: u64,
    pub available: u64,
}

#[cfg(feature = "cuda")]
impl HostMemory {
    #[cfg(target_os = "linux")]
    pub fn read() -> anyhow::Result<Self> {
        use anyhow::Context;
        use std::fs;

        let meminfo = fs::read_to_string("/proc/meminfo").context("read /proc/meminfo")?;
        let mut memory =
            parse_meminfo(&meminfo).context("invalid MemTotal or MemAvailable in /proc/meminfo")?;
        let read = |path: &Path| fs::read_to_string(path).ok();
        if let Ok(membership) = fs::read_to_string("/proc/self/cgroup") {
            if let Some(path) = cgroup_path(&membership) {
                memory = cgroup_memory(memory, path, read);
            }
            if let Ok(mountinfo) = fs::read_to_string("/proc/self/mountinfo")
                && let Some((mount, path)) = cgroup_v1_scope(&membership, &mountinfo)
            {
                memory = cgroup_v1_memory(memory, mount, path, read);
            }
        }
        Ok(memory)
    }

    #[cfg(windows)]
    pub fn read() -> anyhow::Result<Self> {
        use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};

        let mut status = MEMORYSTATUSEX {
            dwLength: size_of::<MEMORYSTATUSEX>() as u32,
            dwMemoryLoad: 0,
            ullTotalPhys: 0,
            ullAvailPhys: 0,
            ullTotalPageFile: 0,
            ullAvailPageFile: 0,
            ullTotalVirtual: 0,
            ullAvailVirtual: 0,
            ullAvailExtendedVirtual: 0,
        };
        // SAFETY: status is a valid, writable MEMORYSTATUSEX with its length set.
        // GlobalMemoryStatusEx writes within that struct and does not retain the pointer.
        if unsafe { GlobalMemoryStatusEx(&mut status) } == 0 {
            return Err(anyhow::Error::new(std::io::Error::last_os_error())
                .context("GlobalMemoryStatusEx failed"));
        }
        Ok(Self {
            total: status.ullTotalPhys,
            available: status.ullAvailPhys,
        })
    }

    #[cfg(not(any(target_os = "linux", windows)))]
    pub fn read() -> anyhow::Result<Self> {
        anyhow::bail!(
            "host memory query is unsupported on {}",
            std::env::consts::OS
        )
    }
}

#[cfg(target_os = "linux")]
fn parse_meminfo(input: &str) -> Option<HostMemory> {
    let bytes = |key| {
        let mut fields = input
            .lines()
            .find_map(|line| line.strip_prefix(key))?
            .split_whitespace();
        let kib = fields.next()?.parse::<u64>().ok()?;
        if fields.next()? != "kB" || fields.next().is_some() {
            return None;
        }
        kib.checked_mul(1024)
    };
    Some(HostMemory {
        total: bytes("MemTotal:")?,
        available: bytes("MemAvailable:")?,
    })
}

#[cfg(target_os = "linux")]
fn cgroup_path(input: &str) -> Option<&Path> {
    let path = Path::new(input.lines().find_map(|line| line.strip_prefix("0::"))?);
    let relative = path.strip_prefix("/").ok()?;
    relative
        .components()
        .all(|part| matches!(part, Component::Normal(_)))
        .then_some(relative)
}

#[cfg(target_os = "linux")]
fn cgroup_memory(
    mut memory: HostMemory,
    path: &Path,
    read: impl Fn(&Path) -> Option<String>,
) -> HostMemory {
    for scope in path.ancestors() {
        let scope = Path::new("/sys/fs/cgroup").join(scope);
        let limit = || -> Option<HostMemory> {
            // "max" and missing or malformed files leave this scope unconstrained.
            let total = read(&scope.join("memory.max"))?
                .trim()
                .parse::<u64>()
                .ok()?;
            let current = read(&scope.join("memory.current"))?
                .trim()
                .parse::<u64>()
                .ok()?;
            let stat = read(&scope.join("memory.stat"))?;
            let stat_value = |key: &str| {
                stat.lines()
                    .filter_map(|line| line.split_once(char::is_whitespace))
                    .find_map(|(name, value)| (name == key).then_some(value))
            };
            let file = stat_value("file")?.trim().parse::<u64>().ok()?;
            let shmem = match stat_value("shmem") {
                Some(value) => value.trim().parse::<u64>().ok()?,
                None => 0,
            };
            // File pages are reclaimable, even when current is above the limit.
            let available =
                total.saturating_sub(current.saturating_sub(file.saturating_sub(shmem)));
            Some(HostMemory { total, available })
        };
        if let Some(limit) = limit() {
            memory.total = memory.total.min(limit.total);
            memory.available = memory.available.min(limit.available);
        }
    }
    memory
}

#[cfg(target_os = "linux")]
fn normal_path(path: &Path) -> bool {
    path.components()
        .all(|part| matches!(part, Component::Normal(_)))
}

#[cfg(target_os = "linux")]
fn cgroup_v1_scope<'a>(membership: &'a str, mountinfo: &'a str) -> Option<(&'a Path, &'a Path)> {
    let path = membership.lines().find_map(|line| {
        let mut fields = line.splitn(3, ':');
        fields.next()?;
        let controllers = fields.next()?;
        let path = fields.next()?;
        controllers
            .split(',')
            .any(|controller| controller == "memory")
            .then_some(Path::new(path))
    })?;
    let relative = path.strip_prefix("/").ok()?;
    if !normal_path(relative) {
        return None;
    }
    let mounts = || {
        mountinfo.lines().filter_map(|line| {
            let (mount, filesystem) = line.split_once(" - ")?;
            let mut filesystem = filesystem.split_whitespace();
            if filesystem.next()? != "cgroup" {
                return None;
            }
            filesystem.next()?;
            if !filesystem
                .next()?
                .split(',')
                .any(|option| option == "memory")
            {
                return None;
            }
            let mut fields = mount.split_whitespace();
            let root = fields.nth(3)?;
            let mount = fields.next()?;
            if root.contains('\\') || mount.contains('\\') {
                return None;
            }
            Some((Path::new(mount), Path::new(root)))
        })
    };
    let usable = |mount: &Path| mount.strip_prefix("/").is_ok_and(normal_path);
    let matched = mounts().find_map(|(mount, root)| {
        if !usable(mount) {
            return None;
        }
        let relative = path.strip_prefix(root).ok()?;
        normal_path(relative).then_some((mount, relative))
    });
    if matched.is_some() {
        return matched;
    }
    let above = |root: &Path| {
        root.components()
            .nth(1)
            .is_some_and(|part| part == Component::ParentDir)
    };
    mounts()
        .find(|(mount, root)| usable(mount) && (relative.as_os_str().is_empty() || above(root)))
        .map(|(mount, _)| (mount, Path::new("")))
}

#[cfg(target_os = "linux")]
fn cgroup_v1_memory(
    mut memory: HostMemory,
    mount: &Path,
    path: &Path,
    read: impl Fn(&Path) -> Option<String>,
) -> HostMemory {
    for scope in path.ancestors() {
        let scope = mount.join(scope);
        let limit = || -> Option<HostMemory> {
            let number = |name| read(&scope.join(name))?.trim().parse::<u64>().ok();
            let stat = read(&scope.join("memory.stat"))?;
            let stat_value = |key: &str| {
                stat.lines()
                    .filter_map(|line| line.split_once(char::is_whitespace))
                    .find_map(|(name, value)| (name == key).then_some(value))?
                    .trim()
                    .parse::<u64>()
                    .ok()
            };
            let total = number("memory.limit_in_bytes")?
                .min(stat_value("hierarchical_memory_limit").unwrap_or(u64::MAX));
            let usage = number("memory.usage_in_bytes")?;
            let reclaimable = match stat_value("total_cache") {
                Some(cache) => cache.saturating_sub(stat_value("total_shmem").unwrap_or(0)),
                None => stat_value("cache")?.saturating_sub(stat_value("shmem").unwrap_or(0)),
            };
            let available = total.saturating_sub(usage.saturating_sub(reclaimable));
            Some(HostMemory { total, available })
        };
        if let Some(limit) = limit() {
            memory.total = memory.total.min(limit.total);
            memory.available = memory.available.min(limit.available);
        }
    }
    memory
}

pub(super) struct MirrorPlan {
    pub layers: Vec<bool>,
    pub budget: u64,
    pub cached: usize,
    pub mirrored: usize,
}

/// Room left for the process's other host buffers after the pin and the page cache.
pub(super) const HEADROOM: u64 = 2 * GIB;

pub(super) fn pin_budget(memory: HostMemory, mapped_bytes: u64, reserved_kv: u64) -> u64 {
    memory
        .available
        .saturating_sub(mapped_bytes)
        .saturating_sub(HEADROOM)
        .saturating_sub(reserved_kv)
}

/// `mapped_bytes` is the part of the GGUF the CPU keeps reading: the file minus the
/// experts the GPU caches hold. It must stay in the page cache next to the pin.
/// Available memory already counts the file's cached pages, so the pin gets what
/// is left after them. `layers` is in physical layer order: (mirror bytes if
/// cached, number of visits).
pub(super) fn plan_mirror(
    memory: HostMemory,
    mapped_bytes: u64,
    reserved_kv: u64,
    layers: impl IntoIterator<Item = (Option<u64>, usize)>,
) -> MirrorPlan {
    let budget = pin_budget(memory, mapped_bytes, reserved_kv);
    let layers: Vec<_> = layers.into_iter().collect();
    let mut selected = vec![false; layers.len()];
    let mut candidates: Vec<_> = layers
        .into_iter()
        .zip(&mut selected)
        .enumerate()
        .filter_map(|(index, ((bytes, visits), select))| {
            Some((Reverse(visits), index, bytes?, select))
        })
        .collect();
    let cached = candidates.len();
    candidates.sort_unstable_by_key(|&(visits, index, _, _)| (visits, index));
    let mut remaining = budget;
    let mut mirrored = 0;
    for (_, _, bytes, select) in candidates {
        if let Some(rest) = remaining.checked_sub(bytes) {
            *select = true;
            remaining = rest;
            mirrored += 1;
        }
    }
    MirrorPlan {
        layers: selected,
        budget,
        cached,
        mirrored,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: u64 = 1 << 20;
    const MODEL_BYTES: u64 = 17_629_760_736;

    fn reference_layers() -> impl Iterator<Item = (Option<u64>, usize)> {
        (0..24).map(|layer| {
            let bytes = (layer < 20).then_some((755 + u64::from(layer < 11)) * MIB);
            (bytes, if (6..18).contains(&layer) { 3 } else { 1 })
        })
    }

    #[test]
    fn reference_host_mirrors_all_cached_layers() {
        let memory = HostMemory {
            total: 627 * GIB / 10,
            available: 51 * GIB,
        };
        let plan = plan_mirror(memory, MODEL_BYTES, 0, reference_layers());
        assert_eq!((plan.mirrored, plan.cached), (20, 20));
        assert!(plan.layers[..20].iter().all(|&selected| selected));
        assert!(plan.layers[20..].iter().all(|&selected| !selected));
        assert_eq!(plan.budget, memory.available - MODEL_BYTES - HEADROOM);
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn host_kv_reaches_model_context_and_has_priority_over_mirror() -> anyhow::Result<()> {
        use super::super::{KvDevice, KvLocation, plan_kv};
        const ROW_BYTES: usize = 8 * 2 * 8 * 128 * size_of::<u16>();
        const CONTEXT: usize = 262_144;
        let memory = HostMemory {
            total: 627 * GIB / 10,
            available: MODEL_BYTES + HEADROOM + 6 * GIB,
        };
        let plan = plan_kv(
            &[KvDevice {
                available_bytes: 4524 * MIB as usize,
                bandwidth: 320,
            }],
            Some(KvDevice {
                available_bytes: pin_budget(memory, MODEL_BYTES, 0) as usize,
                bandwidth: 10,
            }),
            ROW_BYTES,
            CONTEXT,
            None,
        )?;
        assert_eq!(plan.limit, CONTEXT);
        assert_eq!(
            plan.page_devices
                .iter()
                .filter(|&&loc| loc == KvLocation::Host)
                .count(),
            15
        );
        let reserved_kv = plan.host_bytes_from_page(1, ROW_BYTES)?;
        assert_eq!(reserved_kv, 15 * GIB / 4);
        let mirror = plan_mirror(memory, MODEL_BYTES, reserved_kv, reference_layers());
        assert_eq!(mirror.budget + reserved_kv, 6 * GIB);
        assert!(mirror.mirrored < plan_mirror(memory, MODEL_BYTES, 0, reference_layers()).mirrored);
        Ok(())
    }

    #[test]
    fn smaller_host_prioritizes_core_visits() {
        let plan = plan_mirror(
            HostMemory {
                total: 32 * GIB,
                available: 32 * GIB,
            },
            MODEL_BYTES + 2 * GIB,
            0,
            reference_layers(),
        );
        assert_eq!(plan.budget, 28 * GIB - MODEL_BYTES);
        assert_eq!((plan.mirrored, plan.cached), (15, 20));
        assert!(plan.layers[..3].iter().all(|&selected| selected));
        assert!(plan.layers[3..6].iter().all(|&selected| !selected));
        assert!(plan.layers[6..18].iter().all(|&selected| selected));
    }

    #[test]
    fn available_memory_can_turn_mirror_off() {
        let memory = HostMemory {
            total: 32 * GIB,
            available: MODEL_BYTES + 2 * GIB + 754 * MIB,
        };
        let plan = plan_mirror(memory, MODEL_BYTES, 0, reference_layers());
        assert_eq!(
            (plan.budget, plan.mirrored, plan.cached),
            (754 * MIB, 0, 20)
        );
        assert!(plan.layers.iter().all(|&selected| !selected));
        assert_eq!(
            plan_mirror(memory, 33 * GIB, 0, reference_layers()).budget,
            0
        );
        assert_eq!(
            plan_mirror(
                HostMemory {
                    available: 1,
                    ..memory
                },
                MODEL_BYTES,
                0,
                reference_layers()
            )
            .budget,
            0
        );
    }

    #[test]
    fn skips_large_layers_and_breaks_ties_by_physical_layer() {
        let plan = plan_mirror(
            HostMemory {
                total: 8 * GIB,
                available: 3 * GIB + 10,
            },
            GIB,
            0,
            [
                (Some(11), 5),
                (Some(6), 3),
                (Some(6), 3),
                (None, 4),
                (Some(4), 1),
            ],
        );
        assert_eq!((plan.budget, plan.mirrored, plan.cached), (10, 2, 4));
        assert_eq!(plan.layers, [false, true, false, false, true]);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn parses_meminfo_bytes_and_rejects_invalid_fields() {
        assert_eq!(
            parse_meminfo("MemTotal: 65536 kB\nMemFree: 12 kB\nMemAvailable: 32768 kB\n"),
            Some(HostMemory {
                total: 64 * MIB,
                available: 32 * MIB,
            })
        );
        for invalid in [
            "MemTotal: 100 kB\nMemFree: 12 kB\n",
            "MemTotal: 100 MB\nMemAvailable: 12 kB\n",
            "MemTotal: 100 kB\nMemAvailable: invalid kB\n",
            "MemTotal: 18446744073709551615 kB\nMemAvailable: 1 kB\n",
        ] {
            assert_eq!(parse_meminfo(invalid), None);
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn cgroup_v2_uses_tightest_total_and_available_across_ancestors() {
        let path = cgroup_path("2:memory:/legacy\n0::/slice/unit.scope/process\n").unwrap();
        assert_eq!(path, Path::new("slice/unit.scope/process"));
        assert_eq!(cgroup_path("2:memory:/legacy\n"), None);
        assert_eq!(cgroup_path("0::/../../outside\n"), None);
        assert_eq!(cgroup_path("0::/\n"), Some(Path::new("")));
        let host = HostMemory {
            total: 100,
            available: 90,
        };
        let read = |path: &Path| {
            let relative = path.strip_prefix("/sys/fs/cgroup").ok()?.to_str()?;
            let contents = match relative {
                "slice/unit.scope/process/memory.max" | "memory.max" => "max\n",
                "slice/unit.scope/memory.max" => "32\n",
                "slice/unit.scope/memory.current" => "35\n",
                "slice/unit.scope/memory.stat" => "anon 11\nfile_mapped 99\nfile 24\n",
                "slice/memory.max" => "48\n",
                "slice/memory.current" => "47\n",
                "slice/memory.stat" => "file 4\n",
                _ => return None,
            };
            Some(contents.to_owned())
        };
        assert_eq!(
            cgroup_memory(host, path, read),
            HostMemory {
                total: 32,
                available: 5
            }
        );
        let unit_only = cgroup_memory(host, path, |path| {
            path.starts_with("/sys/fs/cgroup/slice/unit.scope")
                .then(|| read(path))
                .flatten()
        });
        assert_eq!(unit_only.available, 21);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn cgroup_v2_excludes_shmem_from_reclaimable_file_cache() {
        let host = HostMemory {
            total: 156 << 30,
            available: 147 << 30,
        };
        let actual = cgroup_memory(host, Path::new(""), |path| {
            let name = path.file_name()?.to_str()?;
            let contents = match name {
                "memory.max" => "8589934592",
                "memory.current" => "7516192768",
                "memory.stat" => "file 6442450944\nshmem 6442450944\n",
                _ => return None,
            };
            Some(contents.to_owned())
        });
        assert_eq!(
            actual,
            HostMemory {
                total: 8 << 30,
                available: 1 << 30,
            }
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn cgroup_v2_without_shmem_counts_file_as_reclaimable() {
        let host = HostMemory {
            total: 156 << 30,
            available: 147 << 30,
        };
        let actual = cgroup_memory(host, Path::new(""), |path| {
            let name = path.file_name()?.to_str()?;
            let contents = match name {
                "memory.max" => "8589934592",
                "memory.current" => "7516192768",
                "memory.stat" => "file 6442450944\n",
                _ => return None,
            };
            Some(contents.to_owned())
        });
        assert_eq!(
            actual,
            HostMemory {
                total: 8 << 30,
                available: 7 << 30,
            }
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn cgroup_v1_scope_maps_membership_through_the_memory_mount() {
        let membership = "13:freezer:/docker/abc\n4:cpu,memory:/docker/abc\n0::/docker/abc\n";
        let mountinfo = "\
            1 0 0:1 / / rw - overlay overlay rw\n\
            2 1 0:2 /docker/abc /sys/fs/cgroup/cpu rw,nosuid - cgroup cgroup rw,cpu,cpuacct\n\
            3 1 0:3 /docker/abc /sys/fs/cgroup/memory rw,nosuid master:9 - cgroup cgroup rw,memory\n";
        assert_eq!(
            cgroup_v1_scope(membership, mountinfo),
            Some((Path::new("/sys/fs/cgroup/memory"), Path::new("")))
        );
        let namespaced = "3 1 0:3 / /sys/fs/cgroup/memory rw - cgroup cgroup rw,memory\n";
        assert_eq!(
            cgroup_v1_scope("4:memory:/user/session\n", namespaced),
            Some((
                Path::new("/sys/fs/cgroup/memory"),
                Path::new("user/session")
            ))
        );
        assert_eq!(cgroup_v1_scope("0::/docker/abc\n", mountinfo), None);
        assert_eq!(cgroup_v1_scope("4:memory:/other\n", mountinfo), None);
        let other_first = "\
            2 1 0:3 /docker/other /mnt/other rw - cgroup cgroup rw,memory\n\
            3 1 0:3 /docker/abc /sys/fs/cgroup/memory rw - cgroup cgroup rw,memory\n";
        assert_eq!(
            cgroup_v1_scope(membership, other_first),
            Some((Path::new("/sys/fs/cgroup/memory"), Path::new("")))
        );
        assert_eq!(cgroup_v1_scope("4:memory:/../x\n", namespaced), None);
        assert_eq!(
            cgroup_v1_scope(
                membership,
                "3 1 0:3 / /sys/fs/cgroup/memory rw - cgroup2 cgroup2 rw\n"
            ),
            None
        );
        assert_eq!(
            cgroup_v1_scope(
                "4:memory:/a\n",
                "3 1 0:3 / /sys/fs/cgroup/mem\\040ory rw - cgroup cgroup rw,memory\n"
            ),
            None
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn cgroup_v1_scope_reads_the_mount_root_in_a_private_cgroup_namespace() {
        let membership = "4:memory:/\n0::/\n";
        let parent_root = "3 1 0:3 /.. /sys/fs/cgroup/memory rw,nosuid - cgroup cgroup rw,memory\n";
        assert_eq!(
            cgroup_v1_scope(membership, parent_root),
            Some((Path::new("/sys/fs/cgroup/memory"), Path::new("")))
        );
        let ancestor_root =
            "3 1 0:3 /../.. /sys/fs/cgroup/memory rw,nosuid - cgroup cgroup rw,memory\n";
        assert_eq!(
            cgroup_v1_scope(membership, ancestor_root),
            Some((Path::new("/sys/fs/cgroup/memory"), Path::new("")))
        );
        let host_root =
            "3 1 0:3 /docker/abc /sys/fs/cgroup/memory rw,nosuid - cgroup cgroup rw,memory\n";
        assert_eq!(
            cgroup_v1_scope(membership, host_root),
            Some((Path::new("/sys/fs/cgroup/memory"), Path::new("")))
        );
        let reachable_second = "\
            3 1 0:3 /../.. /sys/fs/cgroup/memory rw - cgroup cgroup rw,memory\n\
            4 1 0:4 / /mnt/memory rw - cgroup cgroup rw,memory\n";
        assert_eq!(
            cgroup_v1_scope("4:memory:/job\n", reachable_second),
            Some((Path::new("/mnt/memory"), Path::new("job")))
        );
        assert_eq!(
            cgroup_v1_scope(
                membership,
                "3 1 0:3 /.. /sys/fs/cgroup/mem\\040ory rw - cgroup cgroup rw,memory\n"
            ),
            None
        );
        assert_eq!(
            cgroup_v1_scope(
                "4:memory:/job\n",
                "3 1 0:3 /.. /sys/fs/cgroup/memory rw - cgroup cgroup rw,memory\n"
            ),
            Some((Path::new("/sys/fs/cgroup/memory"), Path::new("")))
        );
        assert_eq!(
            cgroup_v1_scope(
                "4:memory:/job\n",
                "3 1 0:3 /docker/abc /sys/fs/cgroup/memory rw - cgroup cgroup rw,memory\n"
            ),
            None
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn cgroup_v1_uses_tightest_limit_and_reclaimable_cache() {
        let host = HostMemory {
            total: 156 << 30,
            available: 147 << 30,
        };
        let mount = Path::new("/sys/fs/cgroup/memory");
        let read = |path: &Path| {
            let relative = path.strip_prefix(mount).ok()?.to_str()?;
            let contents = match relative {
                "memory.limit_in_bytes" => "113724358656\n",
                "memory.usage_in_bytes" => "10737418240\n",
                "memory.stat" => {
                    "cache 1\nshmem 1\nhierarchical_memory_limit 9223372036854771712\ntotal_cache 8589934592\ntotal_shmem 1073741824\n"
                }
                "job/memory.limit_in_bytes" => "9223372036854771712\n",
                "job/memory.usage_in_bytes" => "100\n",
                "job/memory.stat" => "cache 60\nshmem 20\nhierarchical_memory_limit 1000\n",
                _ => return None,
            };
            Some(contents.to_owned())
        };
        assert_eq!(
            cgroup_v1_memory(host, mount, Path::new(""), read),
            HostMemory {
                total: 113_724_358_656,
                available: 113_724_358_656 - (3 << 30),
            }
        );
        assert_eq!(
            cgroup_v1_memory(host, mount, Path::new("job"), read),
            HostMemory {
                total: 1000,
                available: 940,
            }
        );
        let tmpfs = cgroup_v1_memory(host, mount, Path::new(""), |path| {
            let name = path.file_name()?.to_str()?;
            let contents = match name {
                "memory.limit_in_bytes" => "8589934592",
                "memory.usage_in_bytes" => "7516192768",
                "memory.stat" => "total_cache 6442450944\ntotal_shmem 6442450944\n",
                _ => return None,
            };
            Some(contents.to_owned())
        });
        assert_eq!(
            tmpfs,
            HostMemory {
                total: 8 << 30,
                available: 1 << 30,
            }
        );
        let unlimited = cgroup_v1_memory(host, mount, Path::new(""), |path| {
            let name = path.file_name()?.to_str()?;
            let contents = match name {
                "memory.limit_in_bytes" => "9223372036854771712",
                "memory.usage_in_bytes" => "4096",
                "memory.stat" => "cache 0\n",
                _ => return None,
            };
            Some(contents.to_owned())
        });
        assert_eq!(unlimited, host);
        let broken = cgroup_v1_memory(host, mount, Path::new(""), |path| {
            let name = path.file_name()?.to_str()?;
            let contents = match name {
                "memory.limit_in_bytes" => "12",
                "memory.usage_in_bytes" => "bad",
                "memory.stat" => "cache 0\n",
                _ => return None,
            };
            Some(contents.to_owned())
        });
        assert_eq!(broken, host);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn cgroup_invalid_or_missing_files_do_not_constrain_host_memory() {
        let host = HostMemory {
            total: 64,
            available: 40,
        };
        assert_eq!(
            cgroup_memory(host, Path::new("slice/scope"), |path| {
                let relative = path.strip_prefix("/sys/fs/cgroup").ok()?.to_str()?;
                let contents = match relative {
                    "slice/scope/memory.max" => "12",
                    "slice/scope/memory.current" => "bad",
                    "slice/memory.max" => "10",
                    "slice/memory.current" => "5",
                    "slice/memory.stat" => "file_mapped 2\n",
                    "memory.max" => "invalid",
                    _ => return None,
                };
                Some(contents.to_owned())
            }),
            host
        );
    }
}
