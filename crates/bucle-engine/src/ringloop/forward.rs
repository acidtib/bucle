use anyhow::{Context, Result, ensure};
use rayon::prelude::*;

use super::{Controller, Ffn, Layer, LoopWeights, Projection, RingLoopConfig, RingLoopModel};

const LOOP_EPSILON: f32 = 1e-6;

pub struct RingLoopState<'a> {
    model: &'a RingLoopModel,
    position: usize,
    slots: Vec<Slot>,
    rope_frequencies: Vec<f32>,
}

#[derive(Default)]
pub(crate) struct Slot {
    pub(crate) keys: Vec<f32>,
    pub(crate) values: Vec<f32>,
}

#[derive(Default)]
pub(crate) struct Bank {
    values: Vec<Vec<f32>>,
    keys: Vec<Vec<f32>>,
}

impl RingLoopModel {
    pub fn state(&self) -> RingLoopState<'_> {
        let config = &self.config;
        RingLoopState {
            model: self,
            position: 0,
            slots: (0..self.schedule.physical_by_slot().len())
                .map(|_| Slot::default())
                .collect(),
            rope_frequencies: (0..config.rope_width / 2)
                .map(|i| {
                    config
                        .rope_base
                        .powf(-2.0 * i as f32 / config.rope_width as f32)
                })
                .collect(),
        }
    }

    fn logits(&self, mut hidden: Vec<f32>) -> Result<Vec<f32>> {
        let weights = &self.weights;
        rms_norm(
            &mut hidden,
            &weights.output_norm.row(&weights.map, 0)?,
            self.config.epsilon,
        );
        weights.head.matvec(&weights.map, &hidden)
    }
}

impl RingLoopState<'_> {
    pub fn prefill(&mut self, ids: &[usize]) -> Result<Vec<Vec<f32>>> {
        self.run(ids, |state, id, position, _| {
            let hidden = state.token(id, position, |_| {})?;
            state.model.logits(hidden)
        })
    }

    pub fn prefill_last(&mut self, ids: &[usize]) -> Result<Vec<f32>> {
        let last = ids.len().checked_sub(1).context("empty prefill")?;
        self.run(ids, |state, id, position, index| {
            let hidden = state.token(id, position, |_| {})?;
            (index == last)
                .then(|| state.model.logits(hidden))
                .transpose()
        })?
        .pop()
        .flatten()
        .context("missing final prefill logits")
    }

    pub fn decode(&mut self, id: usize) -> Result<Vec<f32>> {
        self.prefill_last(&[id])
    }

    pub fn reset(&mut self) {
        self.truncate(0);
    }

    pub fn trace(&mut self, ids: &[usize]) -> Result<Vec<Vec<Vec<f32>>>> {
        self.run(ids, |state, id, position, _| {
            let mut trace = Vec::with_capacity(state.model.schedule.visits().len());
            state.token(id, position, |hidden| trace.push(hidden.to_vec()))?;
            Ok(trace)
        })
    }

    fn truncate(&mut self, position: usize) {
        let config = &self.model.config;
        let len = position * config.kv_heads * config.head_width;
        for slot in &mut self.slots {
            slot.keys.truncate(len);
            slot.values.truncate(len);
        }
        self.position = position;
    }

    fn run<T>(
        &mut self,
        ids: &[usize],
        mut step: impl FnMut(&mut Self, usize, usize, usize) -> Result<T>,
    ) -> Result<Vec<T>> {
        let config = &self.model.config;
        let start = self.position;
        ensure!(
            ids.len() <= config.context - start,
            "context length exceeded"
        );
        ensure!(
            ids.iter().all(|&id| id < config.vocab),
            "token ID outside vocabulary 0..{}",
            config.vocab
        );
        let result = ids
            .iter()
            .enumerate()
            .map(|(index, &id)| step(self, id, start + index, index))
            .collect::<Result<Vec<_>>>();
        if result.is_ok() {
            self.position += ids.len();
        } else {
            self.truncate(start);
        }
        result
    }

    fn token(
        &mut self,
        id: usize,
        position: usize,
        mut capture: impl FnMut(&[f32]),
    ) -> Result<Vec<f32>> {
        let model = self.model;
        let config = &model.config;
        let weights = &model.weights;
        let rope: Vec<_> = self
            .rope_frequencies
            .iter()
            .map(|frequency| (position as f32 * frequency).sin_cos())
            .collect();
        let mut hidden = weights.embedding.row(&weights.map, id)?;
        let mut prelude = Vec::new();
        let mut bank = Bank::default();
        let mut next_bank = Bank::default();
        for visit in model.schedule.visits() {
            if visit.layer == config.loop_start {
                if visit.pass == 0 {
                    prelude.clone_from(&hidden);
                } else {
                    hidden.clone_from(&prelude);
                    bank = std::mem::take(&mut next_bank);
                }
            }
            let layer = weights
                .layers
                .get(visit.layer)
                .context("invalid physical layer")?;
            let slot = self
                .slots
                .get_mut(visit.slot)
                .context("invalid cache slot")?;
            let previous_bank = (visit.pass > 0).then_some(&bank);
            layer.visit(model, &mut hidden, slot, &rope, previous_bank)?;
            if layer.loop_weights.is_some() && visit.pass + 1 < config.passes {
                next_bank.push(&hidden);
            }
            capture(&hidden);
        }
        Ok(hidden)
    }
}

impl Layer {
    fn visit(
        &self,
        model: &RingLoopModel,
        hidden: &mut [f32],
        slot: &mut Slot,
        rope: &[(f32, f32)],
        bank: Option<&Bank>,
    ) -> Result<()> {
        let map = &model.weights.map;
        let epsilon = model.config.epsilon;
        let adapted = bank.zip(self.loop_weights.as_ref());
        let mut attention_input = match adapted {
            Some((bank, weights)) => weights.prepare(map, hidden, bank, 0, &weights.attention)?,
            None => hidden.to_vec(),
        };
        rms_norm(
            &mut attention_input,
            &self.attention_norm.row(map, 0)?,
            epsilon,
        );
        let attention = self.attention(model, &attention_input, slot, rope)?;
        add_scaled(hidden, &attention, 1.0);

        let mut ffn_input = match adapted {
            Some((bank, weights)) => weights.prepare(map, hidden, bank, 1, &weights.ffn)?,
            None => hidden.to_vec(),
        };
        rms_norm(&mut ffn_input, &self.ffn_norm.row(map, 0)?, epsilon);
        let ffn = self.ffn.forward(model, &ffn_input)?;
        add_scaled(hidden, &ffn, 1.0);
        Ok(())
    }

    pub(crate) fn attention(
        &self,
        model: &RingLoopModel,
        input: &[f32],
        slot: &mut Slot,
        rope: &[(f32, f32)],
    ) -> Result<Vec<f32>> {
        let config = &model.config;
        let map = &model.weights.map;
        let width = config.head_width;
        let kv_width = config.kv_heads * width;
        let mut qkv = self.qkv.matvec(map, input)?;
        let (queries, kv) = qkv
            .split_at_mut_checked(config.width)
            .context("missing queries")?;
        let (keys, values) = kv.split_at_mut_checked(kv_width).context("missing keys")?;
        for (heads, norm) in [(&mut *queries, self.q_norm), (&mut *keys, self.k_norm)] {
            let weight = norm.row(map, 0)?;
            for head in heads.chunks_exact_mut(width) {
                rms_norm(head, &weight, config.epsilon);
                rotate(head, rope);
            }
        }
        slot.keys.extend_from_slice(keys);
        slot.values.extend_from_slice(values);
        let mut output = vec![0.0; config.width];
        let scale = (width as f32).sqrt().recip();
        let queries_per_kv = config.heads / config.kv_heads;
        for (head, (query, output)) in queries
            .chunks_exact(width)
            .zip(output.chunks_exact_mut(width))
            .enumerate()
        {
            let start = head / queries_per_kv * width;
            let channels = start..start + width;
            let mut scores = slot
                .keys
                .chunks_exact(kv_width)
                .map(|row| {
                    let key = row.get(channels.clone()).context("missing key head")?;
                    Ok(dot(query, key) * scale)
                })
                .collect::<Result<Vec<_>>>()?;
            softmax(&mut scores);
            for (row, score) in slot.values.chunks_exact(kv_width).zip(scores) {
                let value = row.get(channels.clone()).context("missing value head")?;
                add_scaled(output, value, score);
            }
        }
        self.attention_output.matvec(map, &output)
    }
}

impl Ffn {
    fn forward(&self, model: &RingLoopModel, input: &[f32]) -> Result<Vec<f32>> {
        let map = &model.weights.map;
        let config = &model.config;
        match self {
            Self::Dense(projection) => projection.swiglu(map, input, config.dense_width, 0),
            Self::Moe {
                router,
                expert_bias,
                routed,
                shared,
            } => {
                let scores = router.matvec(map, input)?.into_iter().map(sigmoid);
                let bias = expert_bias.row(map, 0)?;
                let selected = route(config, scores, &bias);
                let outputs = selected
                    .par_iter()
                    .map(|&(expert, weight)| {
                        Ok((
                            routed.swiglu(map, input, config.expert_width, expert)?,
                            weight,
                        ))
                    })
                    .collect::<Result<Vec<_>>>()?;
                let mut output = vec![0.0; config.width];
                for (expert, weight) in outputs {
                    add_scaled(&mut output, &expert, weight);
                }
                add_scaled(
                    &mut output,
                    &shared.swiglu(map, input, config.shared_width, 0)?,
                    1.0,
                );
                Ok(output)
            }
        }
    }
}

impl Projection {
    pub(crate) fn swiglu(
        &self,
        map: &[u8],
        input: &[f32],
        width: usize,
        expert: usize,
    ) -> Result<Vec<f32>> {
        let rows = expert * width..(expert + 1) * width;
        let mut gate = self.gate.project(map, input, rows.clone())?;
        let up = self.up.project(map, input, rows)?;
        for (gate, up) in gate.iter_mut().zip(up) {
            *gate = (*gate * sigmoid(*gate)) * up;
        }
        let width = input.len();
        self.down
            .project(map, &gate, expert * width..(expert + 1) * width)
    }
}

fn route(
    config: &RingLoopConfig,
    scores: impl Iterator<Item = f32>,
    bias: &[f32],
) -> Vec<(usize, f32)> {
    let per_group = config.experts / config.expert_groups;
    let experts: Vec<_> = scores
        .zip(bias)
        .enumerate()
        .map(|(id, (score, bias))| (id, score, score + bias))
        .collect();
    let mut groups: Vec<_> = experts
        .chunks_exact(per_group)
        .enumerate()
        .map(|(id, group)| {
            let (first, second) = group.iter().fold(
                (f32::NEG_INFINITY, f32::NEG_INFINITY),
                |(first, second), &(_, _, score)| (first.max(score), second.max(first.min(score))),
            );
            (id, group, first + second)
        })
        .collect();
    groups.sort_unstable_by(|a, b| b.2.total_cmp(&a.2).then(a.0.cmp(&b.0)));
    let mut selected: Vec<_> = groups
        .iter()
        .take(config.expert_groups_used)
        .flat_map(|(_, group, _)| group.iter().copied())
        .collect();
    selected.sort_unstable_by(|a, b| b.2.total_cmp(&a.2).then(a.0.cmp(&b.0)));
    selected.truncate(config.experts_used);
    let denominator = if config.experts_used > 1 {
        selected.iter().map(|&(_, score, _)| score).sum::<f32>() + 1e-20
    } else {
        1.0
    };
    selected
        .into_iter()
        .map(|(id, score, _)| (id, (score / denominator) * config.expert_scale))
        .collect()
}

impl Bank {
    pub(crate) fn push(&mut self, hidden: &[f32]) {
        self.values.push(hidden.to_vec());
        self.keys.push(loop_norm(hidden).collect());
    }

    pub(crate) fn read(&self, query: &[f32]) -> Vec<f32> {
        let scale = (query.len() as f32).sqrt().recip();
        let mut scores: Vec<_> = self
            .keys
            .iter()
            .map(|key| dot(query, key) * scale)
            .collect();
        softmax(&mut scores);
        let mut message = vec![0.0; query.len()];
        for (row, score) in self.values.iter().zip(scores) {
            add_scaled(&mut message, row, score);
        }
        message
    }
}

impl LoopWeights {
    fn prepare(
        &self,
        map: &[u8],
        input: &[f32],
        bank: &Bank,
        query_row: usize,
        controller: &Controller,
    ) -> Result<Vec<f32>> {
        let query = self.message_queries.row(map, query_row)?;
        controller.apply(map, input, &bank.read(&query))
    }
}

impl Controller {
    pub(crate) fn apply(&self, map: &[u8], input: &[f32], message: &[f32]) -> Result<Vec<f32>> {
        let pair: Vec<_> = loop_norm(input).chain(loop_norm(message)).collect();
        let rank = self.down.matvec(map, &pair)?;
        let forget = self.forget.matvec(map, &rank)?;
        let gain = self.gain.matvec(map, &rank)?;
        Ok(input
            .iter()
            .zip(message)
            .zip(forget.into_iter().zip(gain))
            .map(|((&x, &msg), (forget, gain))| {
                let delta = -forget.tanh() * x + gain.tanh() * msg;
                x + delta
            })
            .collect())
    }
}

pub(crate) fn rotate(head: &mut [f32], phases: &[(f32, f32)]) {
    let (left, right) = head.split_at_mut(head.len().min(phases.len()));
    for ((left, right), &(sin, cos)) in left.iter_mut().zip(right).zip(phases) {
        let (x, y) = (*left, *right);
        *left = x * cos - y * sin;
        *right = y * cos + x * sin;
    }
}

fn dot(left: &[f32], right: &[f32]) -> f32 {
    left.iter().zip(right).map(|(x, y)| x * y).sum()
}

fn add_scaled(output: &mut [f32], input: &[f32], scale: f32) {
    for (out, value) in output.iter_mut().zip(input) {
        *out += scale * value;
    }
}

fn rms_scale(input: &[f32], epsilon: f32) -> f32 {
    (dot(input, input) / input.len() as f32 + epsilon)
        .sqrt()
        .recip()
}

pub(crate) fn rms_norm(input: &mut [f32], weight: &[f32], epsilon: f32) {
    let scale = rms_scale(input, epsilon);
    for (value, weight) in input.iter_mut().zip(weight) {
        *value = (*value * scale) * weight;
    }
}

pub(crate) fn loop_norm(input: &[f32]) -> impl Iterator<Item = f32> {
    let scale = rms_scale(input, LOOP_EPSILON);
    input.iter().map(move |value| value * scale)
}

fn sigmoid(value: f32) -> f32 {
    (1.0 + (-value).exp()).recip()
}

fn softmax(scores: &mut [f32]) {
    let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0;
    for score in scores.iter_mut() {
        *score = (*score - max).exp();
        sum += *score;
    }
    for score in scores {
        *score /= sum;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        ringloop::{Metadata, tests::metadata},
        tensor::{Kind, Tensor},
    };

    fn close(actual: f32, expected: f32) {
        assert!((actual - expected).abs() < 1e-6, "{actual} != {expected}");
    }

    #[test]
    fn rope_rotates_split_halves_and_leaves_suffix_untouched() {
        let mut head = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let root = std::f32::consts::FRAC_1_SQRT_2;
        rotate(&mut head, &[(1.0, 0.0), (root, root)]);
        for (actual, expected) in
            head.into_iter()
                .zip([-3.0, -2.0 * root, 1.0, 6.0 * root, 5.0, 6.0])
        {
            close(actual, expected);
        }
    }

    #[test]
    fn routing_limits_groups_breaks_ties_and_weights_unbiased_scores() {
        let (mut config, _) = RingLoopConfig::read(Metadata(&metadata())).unwrap();
        config.experts = 12;
        config.expert_groups = 3;
        config.expert_groups_used = 1;
        config.experts_used = 2;
        let scores = [
            0.25, 0.5, 0.25, 0.125, 0.875, 0.125, 0.125, 0.125, 0.75, 0.75, 0.25, 0.125,
        ];
        let bias = [0.5, 0.25, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let result = route(&config, scores.into_iter(), &bias);
        let [(first, first_weight), (second, second_weight)] = result.as_slice() else {
            panic!("expected two experts: {result:?}");
        };
        assert_eq!((*first, *second), (0, 1));
        close(*first_weight, 2.5 / 3.0);
        close(*second_weight, 5.0 / 3.0);
        close(first_weight + second_weight, 2.5);

        config.experts_used = 1;
        assert_eq!(route(&config, scores.into_iter(), &bias), [(0, 0.625)]);
    }

    #[test]
    fn bank_reads_normalized_keys_and_raw_values() {
        let mut bank = Bank::default();
        bank.push(&[3.0, 0.0]);
        bank.push(&[0.0, 4.0]);
        let weight = sigmoid(3.0 / (9.0 + 2.0 * LOOP_EPSILON).sqrt());
        let message = bank.read(&[1.0, 0.0]);
        close(message[0], 3.0 * weight);
        close(message[1], 4.0 * (1.0 - weight));
    }

    #[test]
    fn controller_normalizes_inputs_separately_and_adds_combined_delta() {
        let map: Vec<_> = [0.5f32, 0.0, 0.25, 0.0, 2.0, -1.0, 1.0, 0.0]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        let tensor = |shape: &[usize], offset| {
            let mut tensor = Tensor::new(Kind::F32, shape, offset).unwrap();
            tensor.locate(0, map.len()).unwrap();
            tensor
        };
        let controller = Controller {
            down: tensor(&[4, 1], 0),
            forget: tensor(&[1, 2], 16),
            gain: tensor(&[1, 2], 24),
        };
        let output = controller.apply(&map, &[3.0, 4.0], &[-2.0, 0.0]).unwrap();
        let rank = 1.5 / (12.5 + LOOP_EPSILON).sqrt() - 0.5 / (2.0 + LOOP_EPSILON).sqrt();
        close(
            output[0],
            3.0 + (-3.0 * (2.0 * rank).tanh() - 2.0 * rank.tanh()),
        );
        close(output[1], 4.0 + 4.0 * rank.tanh());
    }
}
