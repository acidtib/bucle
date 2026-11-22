use std::collections::VecDeque;

use crate::model::Model;

pub struct State<'a> {
    pub(crate) model: &'a Model,
    pub(crate) position: usize,
    pub(crate) slots: Vec<Slot>,
    /// Test-only expert IDs, [absolute position][visit in execution order][expert].
    pub(crate) forced_routes: Option<Routes>,
    pub(crate) recorded_routes: Option<Vec<Vec<usize>>>,
}

pub(crate) type Routes = Vec<Vec<Vec<usize>>>;

pub(crate) struct Slot {
    pub kv: VecDeque<(Vec<f32>, Vec<f32>)>,
    pub conv: [Conv; 4],
}

impl Slot {
    pub fn append(&mut self, k: Vec<f32>, v: Vec<f32>, window: Option<usize>) {
        if window == Some(self.kv.len()) {
            self.kv.pop_front();
        }
        self.kv.push_back((k, v));
    }
}

pub(crate) struct Conv {
    history: Vec<Vec<f32>>,
    oldest: usize,
}

impl State<'_> {
    pub(crate) fn new(model: &Model) -> State<'_> {
        let slots = model
            .schedule
            .physical_by_slot()
            .iter()
            .filter_map(|&layer| model.layers.get(layer))
            .map(|layer| {
                let kv_width = layer.kv_width();
                let width = model.config.width;
                Slot {
                    kv: VecDeque::new(),
                    conv: [kv_width, kv_width, width, width].map(|channels| Conv {
                        history: vec![vec![0.0; channels]; model.config.kernel - 1],
                        oldest: 0,
                    }),
                }
            })
            .collect();
        State {
            model,
            position: 0,
            slots,
            forced_routes: None,
            recorded_routes: None,
        }
    }
}

impl Conv {
    pub fn apply(
        &mut self,
        input: Vec<f32>,
        weights: &[f32],
        dynamic: Option<(&[f32], usize)>,
    ) -> Vec<f32> {
        let past = self.history.len();
        let kernel = past + 1;
        let scale = ((if dynamic.is_some() { 2 } else { 1 } * kernel + 1) as f32)
            .sqrt()
            .recip();
        let samples: Vec<_> = self
            .history
            .iter()
            .cycle()
            .skip(self.oldest)
            .take(past)
            .map(Vec::as_slice)
            .chain(std::iter::once(input.as_slice()))
            .collect();
        let output = input
            .iter()
            .zip(weights.chunks_exact(kernel))
            .enumerate()
            .map(|(channel, (&current, taps))| {
                let mut conv: f32 = taps
                    .iter()
                    .zip(&samples)
                    .filter_map(|(&tap, sample)| sample.get(channel).map(|value| tap * value))
                    .sum();
                if let Some((dynamic, head_width)) = dynamic
                    && let Some(taps) = dynamic.chunks_exact(kernel).nth(channel / head_width)
                {
                    for (&tap, sample) in taps.iter().zip(samples.iter().rev()) {
                        if let Some(value) = sample.get(channel) {
                            conv += tap * value;
                        }
                    }
                }
                (current + conv) * scale
            })
            .collect();
        if let Some(oldest) = self.history.get_mut(self.oldest) {
            *oldest = input;
            self.oldest = (self.oldest + 1) % past;
        }
        output
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn conv_static_is_oldest_first_dynamic_is_newest_first() {
        let mut conv = Conv {
            history: vec![vec![0.]; 2],
            oldest: 0,
        };
        for (input, expected) in [(1., 13.), (2., 34.), (4., 72.), (8., 144.)] {
            let result = conv.apply(vec![input], &[1., 2., 4.], Some((&[8., 6., 3.], 1)));
            assert!((result[0] * 7f32.sqrt() - expected).abs() < 1e-5);
        }
    }

    #[test]
    fn only_sliding_slots_drop_old_tokens() {
        let conv = || Conv {
            history: vec![vec![0.]],
            oldest: 0,
        };
        for window in [Some(2), None] {
            let mut slot = Slot {
                kv: VecDeque::new(),
                conv: std::array::from_fn(|_| conv()),
            };
            for position in 0..5 {
                slot.append(vec![position as f32], vec![position as f32], window);
            }
            let retained: Vec<_> = slot.kv.iter().map(|(k, _)| k[0]).collect();
            assert_eq!(
                retained,
                if window.is_some() {
                    vec![3., 4.]
                } else {
                    vec![0., 1., 2., 3., 4.]
                }
            );
        }
    }
}
