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
        if let Ok(membership) = fs::read_to_string("/proc/self/cgroup")
            && let Some(path) = cgroup_path(&membership)
        {
            memory = cgroup_memory(memory, path, |path| fs::read_to_string(path).ok());
        }
        Ok(memory)
    }

    #[cfg(windows)]
    pub fn read() -> anyhow::Result<Self> {
        // Win32 MEMORYSTATUSEX, in field order.
        #[repr(C)]
        #[derive(Default)]
        struct MemoryStatusEx {
            length: u32,
            memory_load: u32,
            total_phys: u64,
            avail_phys: u64,
            total_page_file: u64,
            avail_page_file: u64,
            total_virtual: u64,
            avail_virtual: u64,
            avail_extended_virtual: u64,
        }

        #[link(name = "kernel32")]
        unsafe extern "system" {
            #[link_name = "GlobalMemoryStatusEx"]
            fn global_memory_status_ex(status: *mut MemoryStatusEx) -> i32;
        }

        let mut status = MemoryStatusEx {
            length: size_of::<MemoryStatusEx>() as u32,
            ..MemoryStatusEx::default()
        };
        // SAFETY: status is a valid, writable MEMORYSTATUSEX with its length set.
        // GlobalMemoryStatusEx writes within that struct and does not retain the pointer.
        if unsafe { global_memory_status_ex(&mut status) } == 0 {
            return Err(anyhow::Error::new(std::io::Error::last_os_error())
                .context("GlobalMemoryStatusEx failed"));
        }
        Ok(Self {
            total: status.total_phys,
            available: status.avail_phys,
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
            let file = stat
                .lines()
                .filter_map(|line| line.split_once(char::is_whitespace))
                .find_map(|(key, value)| (key == "file").then_some(value))?
                .trim()
                .parse()
                .ok()?;
            // File pages are reclaimable, even when current is above the limit.
            let available = total.saturating_sub(current.saturating_sub(file));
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
const HEADROOM: u64 = 2 * GIB;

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
