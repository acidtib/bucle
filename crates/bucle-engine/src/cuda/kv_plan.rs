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

#[derive(Debug, PartialEq, Eq)]
pub struct KvPlan {
    pub limit: usize,
    /// Device ordinal for each page, in order of increasing position.
    pub page_devices: Vec<usize>,
    pub(super) page_rows: usize,
}

impl KvPlan {
    pub fn new(limit: usize, page_devices: Vec<usize>) -> Self {
        Self {
            limit,
            page_devices,
            page_rows: KV_PAGE,
        }
    }

    #[cfg(test)]
    pub(super) fn with_page_rows(limit: usize, page_devices: Vec<usize>, page_rows: usize) -> Self {
        Self {
            page_rows,
            ..Self::new(limit, page_devices)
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
        for (page, &ordinal) in self.page_devices.iter().enumerate().skip(first_page) {
            let rows = self
                .limit
                .saturating_sub(page.saturating_mul(self.page_rows))
                .min(self.page_rows);
            let held = bytes.get_mut(ordinal).context("invalid K/V page device")?;
            *held = rows
                .checked_mul(bytes_per_token)
                .and_then(|page_bytes| held.checked_add(page_bytes))
                .context("K/V page byte count overflow")?;
        }
        Ok(bytes)
    }
}

/// Place pages in a pool ordered by CUDA device ordinal. A fixed context must fit
/// exactly; automatic sizing can finish with one shorter, aligned page.
pub fn plan_kv(
    devices: &[KvDevice],
    bytes_per_token: usize,
    model_context: usize,
    fixed_limit: Option<usize>,
) -> Result<KvPlan> {
    ensure!(!devices.is_empty(), "K/V placement requires GPU 0");
    ensure!(
        devices.iter().all(|device| device.bandwidth > 0),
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
    let mut plan = KvPlan::new(0, Vec::new());
    let mut held = vec![0usize; devices.len()];
    while plan.limit < cap {
        let candidates =
            devices
                .iter()
                .zip(&held)
                .enumerate()
                .take(if plan.page_devices.is_empty() {
                    1
                } else {
                    devices.len()
                });
        let fitting = |(device, used): (&KvDevice, &usize)| {
            (device.available_bytes - used)
                .checked_div(bytes_per_token)
                .unwrap_or(usize::MAX)
        };
        let mut rows = (cap - plan.limit).min(KV_PAGE);
        let max_rows = candidates
            .clone()
            .map(|(_, (device, used))| fitting((device, used)))
            .max()
            .unwrap_or(0);
        if max_rows < rows {
            if let Some(limit) = fixed_limit {
                let available = devices
                    .iter()
                    .enumerate()
                    .map(|(ordinal, device)| {
                        format!("GPU {ordinal}: {} bytes", device.available_bytes)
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
        let bytes = rows * bytes_per_token;
        // Compare the ratios exactly. The ordinal breaks ties in ascending order.
        let (ordinal, _) = candidates
            .filter(|(_, (device, used))| fitting((device, used)) >= rows)
            .min_by(|(a, (device_a, used_a)), (b, (device_b, used_b))| {
                (((**used_a + bytes) as u128) * u128::from(device_b.bandwidth))
                    .cmp(&(((**used_b + bytes) as u128) * u128::from(device_a.bandwidth)))
                    .then_with(|| a.cmp(b))
            })
            .context("no fitting K/V page device")?;
        *held.get_mut(ordinal).context("K/V placement device")? += bytes;
        plan.limit += rows;
        plan.page_devices.push(ordinal);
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
        let plan = plan_kv(&devices, F16_ROW, MODEL_CONTEXT, None)?;
        assert_eq!(plan.limit, MODEL_CONTEXT);
        assert_eq!(plan.page_devices, [0, 1].repeat(16));
        assert_eq!(plan, plan_kv(&devices, F16_ROW, MODEL_CONTEXT, None)?);
        Ok(())
    }

    #[test]
    fn one_card_uses_largest_aligned_final_page() -> Result<()> {
        let capacity = 4524 * MIB;
        let plan = plan_kv(&[device(capacity, 1)], F16_ROW, MODEL_CONTEXT, None)?;
        assert_eq!(
            plan.limit,
            capacity / F16_ROW / AUTO_ALIGNMENT * AUTO_ALIGNMENT
        );
        assert_eq!(plan.page_devices, [0; 18]);
        assert_eq!(plan.bytes_from_page(17, 1, F16_ROW)?, [160 * MIB]);
        Ok(())
    }

    #[test]
    fn slower_device_gets_fewer_pages() -> Result<()> {
        let devices = [device(8 * GIB, 2), device(8 * GIB, 2), device(8 * GIB, 1)];
        let plan = plan_kv(&devices, F16_ROW, MODEL_CONTEXT, None)?;
        let counts = |ordinal| plan.page_devices.iter().filter(|&&d| d == ordinal).count();
        assert_eq!([counts(0), counts(1), counts(2)], [13, 13, 6]);
        Ok(())
    }

    #[test]
    fn fixed_limit_that_does_not_fit_names_devices() {
        let devices = [device(KV_PAGE * F16_ROW, 1), device(0, 1)];
        let error = plan_kv(&devices, F16_ROW, MODEL_CONTEXT, Some(KV_PAGE + 1))
            .expect_err("the final row cannot fit")
            .to_string();
        assert!(error.contains("page 1"));
        assert!(error.contains("GPU 0") && error.contains("GPU 1"));
    }

    #[test]
    fn loans_account_for_unallocated_pages_including_short_tail() -> Result<()> {
        let devices = [device(GIB, 1), device(GIB, 1)];
        let limit = 2 * KV_PAGE + 275;
        let plan = plan_kv(&devices, F16_ROW, MODEL_CONTEXT, Some(limit))?;
        assert_eq!(plan.limit, limit);
        assert_eq!(plan.page_devices, [0, 1, 0]);
        let loans = plan.bytes_from_page(1, devices.len(), F16_ROW)?;
        assert_eq!(loans, [275 * F16_ROW, KV_PAGE * F16_ROW]);
        assert_eq!(loans.iter().sum::<usize>(), (limit - KV_PAGE) * F16_ROW);
        Ok(())
    }

    #[test]
    fn first_page_stays_on_gpu_zero_even_if_peers_have_room() -> Result<()> {
        let devices = [device(2000 * F16_ROW, 1), device(8 * GIB, 2)];
        let plan = plan_kv(&devices, F16_ROW, MODEL_CONTEXT, None)?;
        assert_eq!(plan.limit, AUTO_ALIGNMENT);
        assert_eq!(plan.page_devices, [0]);
        Ok(())
    }
}
