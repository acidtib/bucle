use anyhow::{Result, ensure};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Visit {
    pub layer: usize,
    pub pass: usize,
    pub slot: usize,
}

#[derive(Debug)]
pub struct Schedule {
    visits: Vec<Visit>,
    physical_by_slot: Vec<usize>,
    pub(crate) start: usize,
    end: usize,
    layers: usize,
    passes: usize,
}

impl Schedule {
    pub fn new(start: usize, end: usize, passes: usize, layers: usize) -> Result<Self> {
        ensure!(
            start > 0 && start < end && end <= layers && passes > 0,
            "invalid loop schedule"
        );
        let core = end - start;
        // Same layer limit as llama.cpp, including extra slots.
        ensure!(
            layers <= 512 && passes - 1 <= (512 - layers) / core,
            "loop schedule exceeds 512 cache slots"
        );
        let mut visits = Vec::with_capacity(layers + (passes - 1) * core);
        let mut physical_by_slot: Vec<_> = (0..layers).collect();
        visits.extend((0..start).map(|layer| Visit {
            layer,
            pass: 0,
            slot: layer,
        }));
        for pass in 0..passes {
            for layer in start..end {
                let slot = if pass == 0 {
                    layer
                } else {
                    let slot = physical_by_slot.len();
                    physical_by_slot.push(layer);
                    slot
                };
                visits.push(Visit { layer, pass, slot });
            }
        }
        visits.extend((end..layers).map(|layer| Visit {
            layer,
            pass: 0,
            slot: layer,
        }));
        Ok(Self {
            visits,
            physical_by_slot,
            start,
            end,
            layers,
            passes,
        })
    }

    pub fn passes(&self) -> usize {
        self.passes
    }

    pub fn with_passes(&self, passes: usize) -> Result<Self> {
        Self::new(self.start, self.end, passes, self.layers)
    }

    pub fn visits(&self) -> &[Visit] {
        &self.visits
    }

    pub fn physical_by_slot(&self) -> &[usize] {
        &self.physical_by_slot
    }

    /// Most completed AttnRes blocks alive at once when a block starts every `block`
    /// layers. Each pass after the first resets the list to the prelude's blocks, so
    /// this is far below the number of block starts (4 for Inkling 2 Mini, not 9).
    pub fn attn_res_blocks(&self, block: usize) -> usize {
        let (mut alive, mut most, mut prelude) = (0, 0, 0);
        for visit in &self.visits {
            if visit.layer == self.start {
                if visit.pass == 0 {
                    prelude = alive;
                } else {
                    alive = prelude;
                }
            }
            if block != 0 && visit.layer.is_multiple_of(block) {
                alive += 1;
                most = most.max(alive);
            }
        }
        most
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn with_passes_matches_a_fresh_schedule() {
        let base = Schedule::new(6, 18, 3, 24).unwrap();
        for passes in [1, 2, 5] {
            let fresh = Schedule::new(6, 18, passes, 24).unwrap();
            let changed = base.with_passes(passes).unwrap();
            assert_eq!(changed.visits(), fresh.visits());
            assert_eq!(changed.physical_by_slot(), fresh.physical_by_slot());
            assert_eq!(changed.passes(), passes);
        }
        assert!(base.with_passes(0).is_err());
        assert!(base.with_passes(100).is_err());
    }

    #[test]
    fn attn_res_blocks_reset_each_pass() {
        // Inkling 2 Mini: block 0 at layer 0, two core blocks per pass, one coda block.
        for passes in [1, 3, 5] {
            assert_eq!(
                Schedule::new(6, 18, passes, 24).unwrap().attn_res_blocks(6),
                4
            );
        }
        // Without a reset, a 2-layer block on a 3-pass loop would count 1 + 3 * 2 + 1.
        assert_eq!(Schedule::new(2, 6, 3, 8).unwrap().attn_res_blocks(2), 4);
    }

    #[test]
    fn fixed_and_variable_loops() {
        for passes in [1, 3, 5] {
            let schedule = Schedule::new(6, 18, passes, 24).unwrap();
            let expected_layers: Vec<_> = (0..6)
                .chain((0..passes).flat_map(|_| 6..18))
                .chain(18..24)
                .collect();
            let expected_slots: Vec<_> = (0..18)
                .chain(24..24 + 12 * (passes - 1))
                .chain(18..24)
                .collect();
            assert_eq!(
                schedule.visits.iter().map(|v| v.layer).collect::<Vec<_>>(),
                expected_layers
            );
            assert_eq!(
                schedule.visits.iter().map(|v| v.slot).collect::<Vec<_>>(),
                expected_slots
            );
            for (index, visit) in schedule.visits.iter().enumerate() {
                assert_eq!(schedule.physical_by_slot[visit.slot], visit.layer);
                assert_eq!(
                    visit.pass,
                    if (6..6 + 12 * passes).contains(&index) {
                        (index - 6) / 12
                    } else {
                        0
                    }
                );
            }
        }
        assert!(Schedule::new(6, 18, usize::MAX, 24).is_err());
    }
}
