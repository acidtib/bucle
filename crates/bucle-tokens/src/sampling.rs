use anyhow::{Context, Result, ensure};

#[derive(Clone, Copy)]
pub struct Sampling {
    pub temperature: f64,
    pub top_k: usize,
    pub top_p: f64,
    pub min_p: f64,
    pub seed: u64,
}

impl Default for Sampling {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            seed: 0,
        }
    }
}

pub struct Sampler {
    options: Sampling,
    state: u64,
    candidates: Vec<(usize, f64)>,
}

impl Sampler {
    pub fn new(options: Sampling) -> Result<Self> {
        ensure!(
            options.temperature.is_finite() && options.temperature >= 0.0,
            "temperature must be finite and nonnegative"
        );
        ensure!(
            options.top_p > 0.0 && options.top_p <= 1.0,
            "top_p must be in (0, 1]"
        );
        ensure!(
            (0.0..=1.0).contains(&options.min_p),
            "min_p must be in [0, 1]"
        );
        Ok(Self {
            options,
            state: options.seed,
            candidates: Vec::new(),
        })
    }

    pub fn greedy(&self) -> bool {
        self.options.temperature == 0.0
    }

    pub fn argmax(logits: &[f32]) -> Result<usize> {
        ensure!(
            logits.iter().all(|value| value.is_finite()),
            "non-finite logits"
        );
        Ok(logits
            .iter()
            .enumerate()
            .max_by(|(left_id, left), (right_id, right)| {
                left.total_cmp(right).then(right_id.cmp(left_id))
            })
            .context("empty logits")?
            .0)
    }

    pub fn sample(&mut self, logits: &[f32]) -> Result<usize> {
        if self.greedy() {
            return Self::argmax(logits);
        }
        let total = self.weights(logits)?;
        let mut draw = self.uniform() * total;
        for &(id, weight) in &self.candidates {
            if draw < weight {
                return Ok(id);
            }
            draw -= weight;
        }
        self.candidates
            .last()
            .map(|&(id, _)| id)
            .context("empty sampling distribution")
    }

    fn weights(&mut self, logits: &[f32]) -> Result<f64> {
        ensure!(
            logits.iter().all(|value| value.is_finite()),
            "non-finite logits"
        );
        self.candidates.clear();
        self.candidates
            .extend(logits.iter().copied().map(f64::from).enumerate());
        let order = |left: &(usize, f64), right: &(usize, f64)| {
            right.1.total_cmp(&left.1).then(left.0.cmp(&right.0))
        };
        if self.options.top_k > 0 && self.options.top_k < self.candidates.len() {
            self.candidates
                .select_nth_unstable_by(self.options.top_k, order);
            self.candidates.truncate(self.options.top_k);
        }
        self.candidates.sort_unstable_by(order);
        let &(_, max) = self.candidates.first().context("empty logits")?;
        for (_, weight) in &mut self.candidates {
            *weight = ((*weight - max) / self.options.temperature).exp();
        }
        let mut total: f64 = self.candidates.iter().map(|(_, weight)| weight).sum();
        if self.options.top_p < 1.0 {
            let cutoff = self.options.top_p * total;
            let mut sum = 0.0;
            let keep = self
                .candidates
                .iter()
                .take_while(|(_, weight)| {
                    let include = sum < cutoff;
                    if include {
                        sum += weight;
                    }
                    include
                })
                .count();
            self.candidates.truncate(keep);
            total = sum;
        }
        if self.options.min_p > 0.0 {
            // The peak weight is 1, so min-p is a direct cutoff.
            self.candidates.truncate(
                self.candidates
                    .partition_point(|&(_, weight)| weight >= self.options.min_p),
            );
            total = self.candidates.iter().map(|(_, weight)| weight).sum();
        }
        Ok(total)
    }

    fn uniform(&mut self) -> f64 {
        self.state = self.state.wrapping_add(0x9e3779b97f4a7c15);
        let mut bits = self.state;
        bits = (bits ^ (bits >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        bits = (bits ^ (bits >> 27)).wrapping_mul(0x94d049bb133111eb);
        ((bits ^ (bits >> 31)) >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filters_expected_candidates() -> Result<()> {
        let logits = [0.25f32.ln(), 1f32.ln(), 0.5f32.ln(), 0.125f32.ln()];
        for (top_k, top_p, min_p, expected) in [
            (2, 1.0, 0.0, vec![1, 2]),
            (0, 0.7, 0.0, vec![1, 2]),
            (0, 1.0, 0.4, vec![1, 2]),
        ] {
            let mut sampler = Sampler::new(Sampling {
                temperature: 1.0,
                top_k,
                top_p,
                min_p,
                seed: 0,
            })?;
            assert!((sampler.weights(&logits)? - 1.5).abs() < 1e-7);
            assert_eq!(
                sampler
                    .candidates
                    .iter()
                    .map(|&(id, _)| id)
                    .collect::<Vec<_>>(),
                expected
            );
        }
        Ok(())
    }

    #[test]
    fn seed_repeats_and_greedy_prefers_lower_id() -> Result<()> {
        let logits = [1.0, 0.0, 1.0];
        assert_eq!(Sampler::new(Sampling::default())?.sample(&logits)?, 0);
        let options = Sampling {
            temperature: 1.0,
            seed: 42,
            ..Sampling::default()
        };
        let draw = || -> Result<Vec<_>> {
            let mut sampler = Sampler::new(options)?;
            (0..32).map(|_| sampler.sample(&logits)).collect()
        };
        let first = draw()?;
        assert_eq!(first, draw()?);
        assert!(first.contains(&0) && first.contains(&2));
        Ok(())
    }
}
