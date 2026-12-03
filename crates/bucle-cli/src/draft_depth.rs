const VERIFY_TOKENS: usize = 64;

/// Adjusts speculation using acceptance counts rather than timings.
pub struct DraftDepth {
    max: usize,
    depth: usize,
    idle: usize,
}

impl DraftDepth {
    pub const MAX_DEPTH: usize = VERIFY_TOKENS - 1;

    pub fn new(max: usize) -> Self {
        let max = max.min(Self::MAX_DEPTH);
        Self {
            max,
            depth: max,
            idle: 0,
        }
    }

    /// `remaining` is the token budget after the anchor.
    pub fn want(&self, remaining: usize) -> usize {
        self.depth.min(remaining)
    }

    /// Counts only draft tokens, not the anchor. Record plain steps as `(0, 0)`.
    pub fn record(&mut self, drafted: usize, accepted: usize) {
        if self.depth == 0 {
            if self.max > 0 {
                self.idle += 1;
                if self.idle == 4 {
                    (self.depth, self.idle) = (1, 0);
                }
            }
        } else if accepted == drafted {
            // A pass with no drafts (for example, no prompt lookup match) is fully accepted.
            self.depth = self.depth.saturating_add(1).min(self.max);
        } else if accepted == 0 {
            self.depth -= 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::DraftDepth;

    #[test]
    fn backs_off_retries_and_recovers() {
        let mut depth = DraftDepth::new(3);
        for (want, accepted) in [
            (3, 0),
            (2, 1),
            (2, 0),
            (1, 0),
            (0, 0),
            (0, 0),
            (0, 0),
            (0, 0),
            (1, 1),
            (2, 2),
            (3, 3),
        ] {
            assert_eq!(depth.want(10), want);
            depth.record(want, accepted);
        }
        assert_eq!(depth.want(10), 3);
    }

    #[test]
    fn remaining_caps_draft_without_changing_depth() {
        let depth = DraftDepth::new(3);
        assert_eq!(depth.want(0), 0);
        assert_eq!(depth.want(1), 1);
        assert_eq!(depth.want(2), 2);
        assert_eq!(depth.want(4), 3);
    }

    #[test]
    fn empty_proposal_at_nonzero_depth_counts_as_full_acceptance() {
        let mut depth = DraftDepth::new(3);
        depth.record(3, 0);
        assert_eq!(depth.want(10), 2);
        depth.record(0, 0);
        assert_eq!(depth.want(10), 3);
    }

    #[test]
    fn caps_depth_below_verify_limit() {
        let mut depth = DraftDepth::new(usize::MAX);
        assert_eq!(depth.want(usize::MAX), DraftDepth::MAX_DEPTH);
        depth.record(DraftDepth::MAX_DEPTH, DraftDepth::MAX_DEPTH);
        assert_eq!(depth.want(usize::MAX), DraftDepth::MAX_DEPTH);
    }

    #[test]
    fn zero_max_disables_retries() {
        let mut depth = DraftDepth::new(0);
        for _ in 0..5 {
            depth.record(0, 0);
            assert_eq!(depth.want(10), 0);
        }
    }
}
