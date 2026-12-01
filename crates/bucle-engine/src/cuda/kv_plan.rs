//! Full-attention K/V placement, independent of CUDA allocation.

use anyhow::{Context, Result, bail, ensure};

use super::KV_PAGE;

const AUTO_ALIGNMENT: usize = 1024;

#[derive(Clone, Copy, Debug)]
pub struct KvDevice {
    /// Bytes shared by full-attention K/V and expert slots.
    pub available_bytes: usize,
    /// Relative memory bandwidth, in the same units for all devices.
    pub bandwidth: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvLocation {
    Gpu(usize),
    Host,
}

#[derive(Debug, PartialEq, Eq)]
pub struct KvPlan {
    pub limit: usize,
    /// Device ordinal for each page, in order of increasing position.
    pub page_devices: Vec<KvLocation>,
    pub(super) page_rows: usize,
    pub(super) sliding_rows: Option<usize>,
}

impl KvPlan {
    pub fn new(limit: usize, ordinals: Vec<usize>) -> Self {
        Self::with_locations(limit, ordinals.into_iter().map(KvLocation::Gpu).collect())
    }

    pub(super) fn with_locations(limit: usize, page_devices: Vec<KvLocation>) -> Self {
        Self {
            limit,
            page_devices,
            page_rows: KV_PAGE,
            sliding_rows: None,
        }
    }

    #[cfg(test)]
    pub(super) fn with_page_rows(limit: usize, ordinals: Vec<usize>, page_rows: usize) -> Self {
        Self {
            page_rows,
            ..Self::new(limit, ordinals)
        }
    }

    /// Per-device K/V footprint of pages at or after `first_page`, in bytes.
    /// Page and device counts are independent, including devices without pages.
    pub fn bytes_from_page(
        &self,
        first_page: usize,
        device_count: usize,
        bytes_per_token: usize,
    ) -> Result<Vec<usize>> {
        let mut bytes = vec![0usize; device_count];
        for (page, &location) in self.page_devices.iter().enumerate().skip(first_page) {
            let KvLocation::Gpu(ordinal) = location else {
                continue;
            };
            let held = bytes.get_mut(ordinal).context("invalid K/V page device")?;
            *held = held
                .checked_add(self.page_bytes(page, bytes_per_token)?)
                .context("K/V page byte count overflow")?;
        }
        Ok(bytes)
    }

    pub(super) fn host_bytes_from_page(&self, first: usize, bytes_per_token: usize) -> Result<u64> {
        self.page_devices
            .iter()
            .enumerate()
            .skip(first)
            .filter(|(_, location)| **location == KvLocation::Host)
            .try_fold(0u64, |total, (page, _)| {
                total
                    .checked_add(u64::try_from(self.page_bytes(page, bytes_per_token)?)?)
                    .context("host K/V byte count overflow")
            })
    }

    fn page_bytes(&self, page: usize, bytes_per_token: usize) -> Result<usize> {
        self.limit
            .saturating_sub(page.saturating_mul(self.page_rows))
            .min(self.page_rows)
            .checked_mul(bytes_per_token)
            .context("K/V page byte count overflow")
    }
}

/// Place pages in a pool ordered by CUDA device ordinal, with an optional host budget.
/// A fixed context must fit exactly; automatic sizing can finish with a shorter, aligned page.
pub fn plan_kv(
    devices: &[KvDevice],
    host: Option<KvDevice>,
    bytes_per_token: usize,
    model_context: usize,
    fixed_limit: Option<usize>,
) -> Result<KvPlan> {
    ensure!(!devices.is_empty(), "K/V placement requires GPU 0");
    ensure!(
        devices
            .iter()
            .chain(host.iter())
            .all(|device| device.bandwidth > 0),
        "K/V device bandwidth must be positive"
    );
    let cap = if let Some(limit) = fixed_limit {
        ensure!(
            (1..=model_context).contains(&limit),
            "context limit {limit} must be between 1 and the model context ({model_context})"
        );
        limit
    } else {
        model_context / AUTO_ALIGNMENT * AUTO_ALIGNMENT
    };
    ensure!(
        cap <= i32::MAX as usize,
        "K/V plan exceeds the CUDA context limit"
    );
    // Cap the effective host bandwidth to model the cost of activating a CPU
    // visit (transfers, synchronization and attention). Even on an unusually
    // slow GPU, a full context of GPU pages is cheaper than activating the host.
    let max_pages = cap.div_ceil(KV_PAGE);
    let slowest_gpu = devices
        .iter()
        .map(|d| d.bandwidth)
        .min()
        .context("GPU bandwidth")?;
    let factor = max_pages as u128 + 1;
    let mut pool: Vec<_> = devices
        .iter()
        .enumerate()
        .map(|(ordinal, d)| {
            (
                KvLocation::Gpu(ordinal),
                d.available_bytes,
                u128::from(d.bandwidth) * factor,
            )
        })
        .collect();
    if let Some(d) = host {
        let bandwidth = (u128::from(d.bandwidth) * factor).min(u128::from(slowest_gpu));
        pool.push((KvLocation::Host, d.available_bytes, bandwidth));
    }
    let mut plan = KvPlan::with_locations(0, Vec::new());
    let mut held = vec![0usize; pool.len()];
    while plan.limit < cap {
        let candidates = pool
            .iter()
            .zip(&held)
            .enumerate()
            .take(if plan.page_devices.is_empty() {
                1
            } else {
                pool.len()
            });
        let fitting = |available: usize, used: usize| {
            (available - used)
                .checked_div(bytes_per_token)
                .unwrap_or(usize::MAX)
        };
        let mut rows = (cap - plan.limit).min(KV_PAGE);
        let max_rows = candidates
            .clone()
            .map(|(_, ((_, available, _), used))| fitting(*available, *used))
            .max()
            .unwrap_or(0);
        if max_rows < rows {
            if let Some(limit) = fixed_limit {
                let available = pool
                    .iter()
                    .map(|&(location, bytes, _)| match location {
                        KvLocation::Gpu(ordinal) => format!("GPU {ordinal}: {bytes} bytes"),
                        KvLocation::Host => format!("host: {bytes} bytes"),
                    })
                    .collect::<Vec<_>>()
                    .join(", ");
                let page = plan.page_devices.len();
                bail!(
                    "context limit {limit} does not fit: K/V page {page} needs {rows} rows \
                     (GPU 0 is required for page 0); device budgets: {available}"
                );
            }
            rows = max_rows / AUTO_ALIGNMENT * AUTO_ALIGNMENT;
            if rows == 0 {
                break;
            }
        }
        let bytes = rows
            .checked_mul(bytes_per_token)
            .context("K/V page byte count overflow")?;
        // Compare the ratios exactly, including the fixed cost of a short final
        // page. Earlier pages are all full. Pool order breaks ties.
        let pages_after = |used: usize| {
            used.checked_div(KV_PAGE.saturating_mul(bytes_per_token))
                .unwrap_or(0) as u128
                + 1
        };
        let (ordinal, ((location, _, _), _)) = candidates
            .filter(|(_, ((_, available, _), used))| fitting(*available, **used) >= rows)
            .min_by(|(a, ((_, _, bw_a), used_a)), (b, ((_, _, bw_b), used_b))| {
                (pages_after(**used_a) * bw_b)
                    .cmp(&(pages_after(**used_b) * bw_a))
                    .then_with(|| a.cmp(b))
            })
            .context("no fitting K/V page device")?;
        *held.get_mut(ordinal).context("K/V placement device")? += bytes;
        plan.limit += rows;
        plan.page_devices.push(*location);
        if rows < KV_PAGE {
            break;
        }
    }
    ensure!(
        plan.limit > 0,
        "too little K/V capacity for an automatic context of at least {AUTO_ALIGNMENT} tokens on GPU 0"
    );
    Ok(plan)
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: usize = 1024 * 1024 * 1024;
    const MIB: usize = 1024 * 1024;
    const MODEL_CONTEXT: usize = 262_144;
    // Inkling 2 Mini: eight full-attention visits; K and V, eight heads, 128 channels.
    const F16_ROW: usize = 8 * 2 * 8 * 128 * size_of::<u16>();

    fn device(available_bytes: usize, bandwidth: u64) -> KvDevice {
        KvDevice {
            available_bytes,
            bandwidth,
        }
    }

    #[test]
    fn two_equal_cards_reach_model_context_deterministically() -> Result<()> {
        // Two 8 GiB devices, after the respective primary and peer reserves.
        let devices = [device(4524 * MIB, 2), device(7 * GIB, 2)];
        let plan = plan_kv(&devices, None, F16_ROW, MODEL_CONTEXT, None)?;
        assert_eq!(plan.limit, MODEL_CONTEXT);
        assert_eq!(plan.page_devices, [0, 1].map(KvLocation::Gpu).repeat(16));
        assert_eq!(plan, plan_kv(&devices, None, F16_ROW, MODEL_CONTEXT, None)?);
        Ok(())
    }

    #[test]
    fn one_card_uses_largest_aligned_final_page() -> Result<()> {
        let capacity = 4524 * MIB;
        let plan = plan_kv(&[device(capacity, 1)], None, F16_ROW, MODEL_CONTEXT, None)?;
        assert_eq!(
            plan.limit,
            capacity / F16_ROW / AUTO_ALIGNMENT * AUTO_ALIGNMENT
        );
        assert_eq!(plan.page_devices, [KvLocation::Gpu(0); 18]);
        assert_eq!(plan.bytes_from_page(17, 1, F16_ROW)?, [160 * MIB]);
        Ok(())
    }

    #[test]
    fn slower_device_gets_fewer_pages() -> Result<()> {
        let devices = [device(8 * GIB, 2), device(8 * GIB, 2), device(8 * GIB, 1)];
        let plan = plan_kv(&devices, None, F16_ROW, MODEL_CONTEXT, None)?;
        let counts = |ordinal| {
            plan.page_devices
                .iter()
                .filter(|&&d| d == KvLocation::Gpu(ordinal))
                .count()
        };
        assert_eq!([counts(0), counts(1), counts(2)], [13, 13, 6]);
        Ok(())
    }

    #[test]
    fn fixed_limit_that_does_not_fit_names_devices() {
        let devices = [device(KV_PAGE * F16_ROW, 1), device(0, 1)];
        let error = plan_kv(&devices, None, F16_ROW, MODEL_CONTEXT, Some(KV_PAGE + 1))
            .expect_err("the final row cannot fit")
            .to_string();
        assert!(error.contains("page 1"));
        assert!(error.contains("GPU 0") && error.contains("GPU 1"));
    }

    #[test]
    fn loans_account_for_unallocated_pages_including_short_tail() -> Result<()> {
        let devices = [device(GIB, 1), device(GIB, 1)];
        let limit = 2 * KV_PAGE + 275;
        let plan = plan_kv(&devices, None, F16_ROW, MODEL_CONTEXT, Some(limit))?;
        assert_eq!(plan.limit, limit);
        assert_eq!(plan.page_devices, [0, 1, 0].map(KvLocation::Gpu));
        let loans = plan.bytes_from_page(1, devices.len(), F16_ROW)?;
        assert_eq!(loans, [275 * F16_ROW, KV_PAGE * F16_ROW]);
        assert_eq!(loans.iter().sum::<usize>(), (limit - KV_PAGE) * F16_ROW);
        Ok(())
    }

    #[test]
    fn first_page_stays_on_gpu_zero_even_if_peers_have_room() -> Result<()> {
        let devices = [device(2000 * F16_ROW, 1), device(8 * GIB, 2)];
        let plan = plan_kv(&devices, None, F16_ROW, MODEL_CONTEXT, None)?;
        assert_eq!(plan.limit, AUTO_ALIGNMENT);
        assert_eq!(plan.page_devices, [KvLocation::Gpu(0)]);
        Ok(())
    }

    #[test]
    fn host_spills_only_after_all_fitting_gpu_pages() -> Result<()> {
        use KvLocation::{Gpu, Host};
        let page = KV_PAGE * F16_ROW;
        let devices = [device(page * 2, 320), device(page * 2, 160)];
        let host = Some(device(page * 2, 10));
        let plan = plan_kv(&devices, host, F16_ROW, MODEL_CONTEXT, None)?;
        assert_eq!(plan.limit, 6 * KV_PAGE);
        assert_eq!(
            plan.page_devices,
            [Gpu(0), Gpu(0), Gpu(1), Gpu(1), Host, Host]
        );
        assert_eq!(plan.bytes_from_page(0, 2, F16_ROW)?, [page * 2; 2]);
        assert_eq!(plan.host_bytes_from_page(5, F16_ROW)?, page as u64);
        let tail = plan_kv(
            &devices,
            host,
            F16_ROW,
            MODEL_CONTEXT,
            Some(3 * KV_PAGE + 1),
        )?;
        assert_eq!(tail.page_devices.last(), Some(&Gpu(1)));
        Ok(())
    }
}
