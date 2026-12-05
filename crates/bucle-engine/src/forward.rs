use anyhow::{Context, Result, ensure};

use crate::{
    model::{Config, Layer, LoopWeights, Model},
    schedule::Visit,
    state::{Routes, Slot, State},
    vision::{ImageRows, check_image_rows},
};

const MIX_EPSILON: f32 = 1e-6;

struct Token {
    cur: Vec<f32>,
    blocks: Vec<Vec<f32>>,
    prelude: Option<(Vec<f32>, usize)>,
    bank: Vec<Vec<f32>>,
    trace: Vec<Vec<f32>>,
}

impl State<'_> {
    /// Process a causal chunk, returning logits for each input token in order.
    pub fn prefill(&mut self, ids: &[usize]) -> Result<Vec<Vec<f32>>> {
        self.prefill_with_images(ids, &[])
    }

    pub fn prefill_with_images(
        &mut self,
        ids: &[usize],
        images: &[ImageRows],
    ) -> Result<Vec<Vec<f32>>> {
        self.run(ids, images, false)?
            .iter()
            .map(|token| self.model.logits(token))
            .collect()
    }

    /// Append one token to the same request, returning the next-token logits.
    pub fn decode(&mut self, id: usize) -> Result<Vec<f32>> {
        let mut tokens = self.run(&[id], &[], false)?;
        self.model
            .logits(&tokens.pop().context("missing decoded token")?)
    }

    /// Return hidden states as [token][visit in execution order][channel].
    pub fn trace(&mut self, ids: &[usize]) -> Result<Vec<Vec<Vec<f32>>>> {
        Ok(self
            .run(ids, &[], true)?
            .into_iter()
            .map(|token| token.trace)
            .collect())
    }

    /// Replace the router's top-k choice with reference expert IDs, so a comparison
    /// against another engine is not derailed by a near-tie in the router. Mixture
    /// weights still come from Bucle's own router scores for the forced experts.
    ///
    /// `ids` is `[token][visit in execution order][expert]` flattened, as written by
    /// `tools/compare/llama_route.cpp`, starting at absolute position 0.
    pub fn force_routes(&mut self, ids: &[i32]) -> Result<()> {
        self.forced_routes = Some(self.model.parse_routes(ids)?);
        Ok(())
    }

    pub fn record_routes(&mut self) {
        self.recorded_routes = Some(Vec::new());
    }

    pub fn take_routes(&mut self) -> Vec<usize> {
        self.recorded_routes
            .take()
            .into_iter()
            .flatten()
            .flatten()
            .collect()
    }

    fn run(&mut self, ids: &[usize], images: &[ImageRows], trace: bool) -> Result<Vec<Token>> {
        let model = self.model;
        ensure!(
            ids.len() <= model.config.context - self.position,
            "context length exceeded"
        );
        ensure!(
            ids.iter().all(|&id| id < model.config.vocab),
            "token ID outside unpadded vocabulary 0..{}",
            model.config.vocab
        );
        check_image_rows(ids.len(), model.config.width, images)?;
        check_route_coverage(self.forced_routes.as_ref(), self.position + ids.len())?;
        let mut recorded = self
            .recorded_routes
            .as_ref()
            .map(|_| vec![Vec::new(); ids.len()]);
        let mut tokens = ids
            .iter()
            .enumerate()
            .map(|(index, &id)| {
                let image = images
                    .iter()
                    .find_map(|image| image.within(index, 1, model.config.width));
                let cur = match image {
                    Some((_, row)) => row.to_vec(),
                    None => {
                        let mut cur = model.embedding.row(&model.map, id)?;
                        rms(&mut cur, Some(&model.embedding_norm), model.config.epsilon);
                        cur
                    }
                };
                Ok(Token {
                    cur,
                    blocks: Vec::new(),
                    prelude: None,
                    bank: Vec::new(),
                    trace: Vec::new(),
                })
            })
            .collect::<Result<Vec<_>>>()?;

        for (visit_index, &visit) in model.schedule.visits().iter().enumerate() {
            let layer = model
                .layers
                .get(visit.layer)
                .context("invalid physical layer")?;
            let slot = self
                .slots
                .get_mut(visit.slot)
                .context("invalid cache slot")?;
            for (index, token) in tokens.iter_mut().enumerate() {
                let position = self.position + index;
                let forced = self
                    .forced_routes
                    .as_ref()
                    .map(|routes| {
                        routes
                            .get(position)
                            .and_then(|token| token.get(visit_index))
                            .map(Vec::as_slice)
                            .with_context(|| {
                                format!("route file has no entry for position {position}")
                            })
                    })
                    .transpose()?;
                if visit.layer == model.schedule.start {
                    if visit.pass == 0 {
                        token.prelude = Some((token.cur.clone(), token.blocks.len()));
                    } else {
                        let (prelude, count) = token.prelude.as_ref().context("missing prelude")?;
                        token.bank = token.blocks.drain(*count..).skip(1).collect();
                        token
                            .bank
                            .push(std::mem::replace(&mut token.cur, prelude.clone()));
                    }
                }
                let selected = recorded.as_mut().and_then(|rows| rows.get_mut(index));
                model.visit(token, layer, slot, (visit, position), forced, selected)?;
                if trace {
                    token.trace.push(token.cur.clone());
                }
            }
        }
        self.position += ids.len();
        if let (Some(dest), Some(rows)) = (&mut self.recorded_routes, recorded) {
            dest.extend(rows);
        }
        Ok(tokens)
    }
}

pub(crate) fn check_route_coverage(routes: Option<&Routes>, end: usize) -> Result<()> {
    if let Some(routes) = routes {
        ensure!(
            end <= routes.len(),
            "route file has no entry for position {}",
            routes.len()
        );
    }
    Ok(())
}

impl Model {
    pub(crate) fn parse_routes(&self, ids: &[i32]) -> Result<Routes> {
        let layers = self
            .schedule
            .visits()
            .iter()
            .map(|visit| {
                self.layers
                    .get(visit.layer)
                    .context("invalid physical layer")
            })
            .collect::<Result<Vec<_>>>()?;
        let per_token: usize = layers.iter().map(|layer| layer.experts_used).sum();
        ensure!(
            !ids.is_empty() && ids.len().is_multiple_of(per_token),
            "route file holds {} IDs, not a multiple of {per_token} per token",
            ids.len()
        );
        ids.chunks_exact(per_token)
            .map(|token| {
                let mut rest = token;
                layers
                    .iter()
                    .map(|layer| {
                        let (chosen, tail) = rest
                            .split_at_checked(layer.experts_used)
                            .context("route file row is too short")?;
                        rest = tail;
                        let chosen = chosen
                            .iter()
                            .map(|&id| {
                                let id = usize::try_from(id).context("negative expert ID")?;
                                ensure!(id < layer.router.rows(), "expert ID {id} out of bounds");
                                Ok(id)
                            })
                            .collect::<Result<Vec<_>>>()?;
                        let mut sorted = chosen.clone();
                        sorted.sort_unstable();
                        sorted.dedup();
                        ensure!(
                            sorted.len() == layer.experts_used,
                            "duplicate expert ID in route file"
                        );
                        Ok(chosen)
                    })
                    .collect()
            })
            .collect()
    }

    fn visit(
        &self,
        token: &mut Token,
        layer: &Layer,
        slot: &mut Slot,
        (visit, position): (Visit, usize),
        forced: Option<&[usize]>,
        selected: Option<&mut Vec<usize>>,
    ) -> Result<()> {
        let map = &self.map;
        let config = &self.config;
        let loop_weights = (visit.pass > 0)
            .then_some(layer.loop_weights.as_ref())
            .flatten();
        let messages = loop_weights
            .map(|weights| -> Result<_> {
                let sources = mix_sources(&token.bank, None);
                (0..4)
                    .map(|stream| Ok(mix(&sources, &weights.queries.row(map, stream)?)))
                    .collect::<Result<Vec<_>>>()
            })
            .transpose()?;

        let sources = mix_sources(&token.blocks, Some(&token.cur));
        let mut inputs = [Vec::new(), Vec::new(), Vec::new()];
        let shared_input = if layer.sliding {
            layer
                .attention_query
                .map(|query| -> Result<_> { Ok(mix(&sources, &query.row(map, 0)?)) })
                .transpose()?
        } else {
            None
        };
        for (stream, (input, norm)) in inputs.iter_mut().zip(&layer.attention_norm).enumerate() {
            *input = if let Some(input) = &shared_input {
                input.clone()
            } else if let Some(query) = layer.attention_query {
                mix(&sources, &query.row(map, stream)?)
            } else {
                token.cur.clone()
            };
            if let (Some(weights), Some(messages)) = (loop_weights, &messages) {
                let message = messages.get(stream).context("missing attention message")?;
                control(map, weights, stream, input, message)?;
            }
            rms(input, Some(norm), config.epsilon);
        }

        let [in_q, in_k, in_v] = &inputs;
        let [conv_k, conv_v, ..] = &mut slot.conv;
        let dynamic = layer
            .dynamic
            .map(|[k, v]| -> Result<_> { Ok((k.matvec(map, in_k)?, v.matvec(map, in_v)?)) })
            .transpose()?;
        let mut q = layer.q.matvec(map, in_q)?;
        let mut k = conv_k.apply(
            layer.k.matvec(map, in_k)?,
            &layer.conv[0],
            dynamic
                .as_ref()
                .map(|(taps, _)| (taps.as_slice(), layer.head_width)),
        );
        let mut v = conv_v.apply(
            layer.v.matvec(map, in_v)?,
            &layer.conv[1],
            dynamic
                .as_ref()
                .map(|(_, taps)| (taps.as_slice(), layer.head_width)),
        );
        let mut relative = layer.relative.matvec(map, in_q)?;
        clip(
            &mut q,
            Some(&layer.q_scale),
            layer.head_width,
            config.qk_clip,
        );
        clip(&mut k, None, layer.head_width, config.qk_clip);
        clip(
            &mut relative,
            Some(&layer.relative_scale),
            config.rel_width,
            config.rel_clip,
        );
        for head in v.chunks_exact_mut(layer.head_width) {
            rms(head, None, config.epsilon);
        }
        if !layer.sliding {
            let tau =
                1.0 + config.log_alpha * (((position + 1) as f32) / config.log_floor).max(1.0).ln();
            for value in q.iter_mut().chain(&mut relative) {
                *value *= tau;
            }
        }
        slot.append(k, v, layer.sliding.then_some(config.window));
        let sinks = layer.sink.matvec(map, in_q)?;
        let mut attention = attention(config, layer, &slot.kv, &q, &relative, &sinks)?;
        let [.., conv_attention, conv_mlp] = &mut slot.conv;
        for (value, gate) in attention.iter_mut().zip(layer.gate.matvec(map, in_q)?) {
            *value *= sigmoid(gate);
        }
        let attention = conv_attention.apply(
            layer.attention_out.matvec(map, &attention)?,
            &layer.conv[2],
            None,
        );
        if visit.layer.is_multiple_of(config.block) {
            token
                .blocks
                .push(std::mem::replace(&mut token.cur, attention));
        } else {
            add(&mut token.cur, attention);
        }

        let mut mlp = mix(
            &mix_sources(&token.blocks, Some(&token.cur)),
            &layer.mlp_query,
        );
        if let (Some(weights), Some(messages)) = (loop_weights, &messages) {
            control(
                map,
                weights,
                3,
                &mut mlp,
                messages.last().context("missing MLP message")?,
            )?;
        }
        rms(&mut mlp, Some(&layer.mlp_norm), config.epsilon);
        let mlp = moe(
            map,
            self.expert_map(),
            config,
            layer,
            &mlp,
            forced,
            selected,
        )?;
        add(&mut token.cur, conv_mlp.apply(mlp, &layer.conv[3], None));
        Ok(())
    }

    fn logits(&self, token: &Token) -> Result<Vec<f32>> {
        let mut output = mix(
            &mix_sources(&token.blocks, Some(&token.cur)),
            &self.output_query,
        );
        rms(&mut output, Some(&self.output_norm), self.config.epsilon);
        let mut logits = self
            .output
            .project(&self.map, &output, 0..self.config.vocab)?;
        let cap = self.config.softcap;
        if cap != 0.0 {
            for logit in &mut logits {
                *logit = cap * (*logit / cap).tanh();
            }
        }
        Ok(logits)
    }
}

fn dot(left: &[f32], right: &[f32]) -> f32 {
    left.iter().zip(right).map(|(a, b)| a * b).sum()
}

fn add(dest: &mut [f32], src: Vec<f32>) {
    for (dest, src) in dest.iter_mut().zip(src) {
        *dest += src;
    }
}

fn rms(values: &mut [f32], weight: Option<&[f32]>, epsilon: f32) {
    let factor = (dot(values, values) / values.len() as f32 + epsilon)
        .sqrt()
        .recip();
    for (index, value) in values.iter_mut().enumerate() {
        *value *= factor;
        if let Some(weight) = weight.and_then(|weight| weight.get(index)) {
            *value *= weight;
        }
    }
}

fn clip(values: &mut [f32], scale: Option<&[f32]>, width: usize, limit: f32) {
    if let Some(scale) = scale {
        for (value, scale) in values.iter_mut().zip(scale) {
            *value *= scale;
        }
    }
    for row in values.chunks_exact_mut(width) {
        let factor = (limit / (dot(row, row).sqrt() + 1e-6)).min(1.0);
        for value in row {
            *value *= factor;
        }
    }
}

fn sigmoid(value: f32) -> f32 {
    1.0 / (1.0 + (-value).exp())
}

fn mix_sources(blocks: &[Vec<f32>], partial: Option<&[f32]>) -> Vec<Vec<f32>> {
    // llama.cpp prepends each block to the stack, so accumulate newest block first.
    blocks
        .iter()
        .rev()
        .map(Vec::as_slice)
        .chain(partial)
        .map(|source| {
            let mut source = source.to_vec();
            rms(&mut source, None, MIX_EPSILON);
            source
        })
        .collect()
}

fn mix(sources: &[Vec<f32>], query: &[f32]) -> Vec<f32> {
    let scale = (query.len() as f32).sqrt().recip();
    let scores: Vec<_> = sources
        .iter()
        .map(|source| dot(query, source) * scale)
        .collect();
    let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let weights: Vec<_> = scores
        .into_iter()
        .map(|score| (score - max).exp())
        .collect();
    let sum: f32 = weights.iter().sum();
    let mut mix = vec![0.0; query.len()];
    for (source, weight) in sources.iter().zip(weights) {
        let weight = weight / sum;
        for (value, source) in mix.iter_mut().zip(source) {
            *value += weight * source;
        }
    }
    mix
}

fn control(
    map: &[u8],
    weights: &LoopWeights,
    stream: usize,
    dest: &mut [f32],
    message: &[f32],
) -> Result<()> {
    let &(down, gain, forget) = weights
        .controllers
        .get(stream)
        .context("unknown controller")?;
    let mut pair = dest.to_vec();
    let mut normalized = message.to_vec();
    rms(&mut pair, None, MIX_EPSILON);
    rms(&mut normalized, None, MIX_EPSILON);
    pair.extend(normalized);
    let hidden = down.matvec(map, &pair)?;
    let gain = gain.matvec(map, &hidden)?;
    let forget = forget.matvec(map, &hidden)?;
    for (((dest, &message), gain), forget) in dest.iter_mut().zip(message).zip(gain).zip(forget) {
        *dest = (*dest - forget.tanh() * *dest) + gain.tanh() * message;
    }
    Ok(())
}

fn attention(
    config: &Config,
    layer: &Layer,
    kv: &std::collections::VecDeque<(Vec<f32>, Vec<f32>)>,
    q: &[f32],
    relative: &[f32],
    sinks: &[f32],
) -> Result<Vec<f32>> {
    let width = layer.head_width;
    let scale = (width as f32).sqrt().recip();
    let group = layer.heads / layer.kv_heads;
    let mut output = Vec::with_capacity(q.len());
    for (head, ((q, relative), sink)) in q
        .chunks_exact(width)
        .zip(relative.chunks_exact(config.rel_width))
        .zip(sinks)
        .enumerate()
    {
        let start = (head / group) * width;
        let range = start..start + width;
        let table: Vec<_> = layer
            .relative_bias
            .chunks_exact(config.rel_width)
            .take(kv.len())
            .map(|row| dot(relative, row) - sink)
            .collect();
        let mut scores = Vec::with_capacity(kv.len());
        for (distance, (k, _)) in kv.iter().rev().enumerate() {
            let bias = table.get(distance).copied().unwrap_or(-sink);
            scores.push(dot(q, k.get(range.clone()).context("invalid KV head")?) * scale + bias);
        }
        // The learned sink is subtracted from the bias, so its shifted logit is zero.
        let max = scores.iter().copied().fold(0.0, f32::max);
        let weights: Vec<_> = scores
            .into_iter()
            .map(|score| (score - max).exp())
            .collect();
        let sum = (-max).exp() + weights.iter().sum::<f32>();
        let mut head_out = vec![0.0; width];
        for ((_, v), weight) in kv.iter().rev().zip(weights) {
            let weight = weight / sum;
            for (output, v) in head_out
                .iter_mut()
                .zip(v.get(range.clone()).context("invalid KV head")?)
            {
                *output += weight * v;
            }
        }
        output.extend(head_out);
    }
    Ok(output)
}

fn moe(
    map: &[u8],
    experts_map: &[u8],
    config: &Config,
    layer: &Layer,
    input: &[f32],
    forced: Option<&[usize]>,
    selected: Option<&mut Vec<usize>>,
) -> Result<Vec<f32>> {
    let probs: Vec<_> = layer
        .router
        .matvec(map, input)?
        .into_iter()
        .map(sigmoid)
        .collect();
    let experts: Vec<_> = if let Some(forced) = forced {
        forced
            .iter()
            .map(|&index| {
                let prob = probs
                    .get(index)
                    .copied()
                    .with_context(|| format!("forced expert {index} outside 0..{}", probs.len()))?;
                Ok((index, prob, prob))
            })
            .collect::<Result<_>>()?
    } else {
        let mut experts: Vec<_> = probs
            .into_iter()
            .enumerate()
            .map(|(index, prob)| {
                let bias = layer
                    .router_bias
                    .as_ref()
                    .and_then(|bias| bias.get(index))
                    .copied()
                    .unwrap_or(0.0);
                (index, prob, prob + bias)
            })
            .collect();
        experts.sort_unstable_by(|a, b| b.2.total_cmp(&a.2).then(a.0.cmp(&b.0)));
        experts.truncate(layer.experts_used);
        experts
    };
    if let Some(selected) = selected {
        selected.extend(experts.iter().map(|&(id, _, _)| id));
    }
    let sum = experts.iter().map(|(_, prob, _)| prob).sum::<f32>() + 1e-20;
    let scale = if config.expert_scale == 0.0 {
        1.0
    } else {
        config.expert_scale
    };
    let mut output = vec![0.0; config.width];
    let width = layer.expert_width;
    for (expert, prob, _) in experts {
        let start = expert * 2 * width;
        let gate_up = layer
            .gate_up
            .project(experts_map, input, start..start + 2 * width)?;
        let active = situ(config, &gate_up, width);
        let start = expert * config.width;
        let down = layer
            .down
            .project(experts_map, &active, start..start + config.width)?;
        let weight = (prob / sum) * scale;
        for (output, down) in output.iter_mut().zip(down) {
            *output += down * weight;
        }
    }
    Ok(output)
}

pub(crate) fn situ(config: &Config, gate_up: &[f32], width: usize) -> Vec<f32> {
    let (gate, up) = gate_up.split_at(width);
    gate.iter()
        .zip(up)
        .map(|(&gate, &up)| situ_value(config, gate, up))
        .collect()
}

pub(crate) fn situ_value(config: &Config, gate: f32, up: f32) -> f32 {
    let gate_tanh = config.beta * (gate / config.beta).tanh();
    let up_tanh = config.linear_beta * (up / config.linear_beta).tanh();
    gate_tanh * sigmoid(gate) * up_tanh
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn attention_residuals_normalize_values_and_scale_queries() {
        let blocks = [vec![3., 3.]];
        let sources = mix_sources(&blocks, Some(&[-7., 7.]));
        let result = mix(&sources, &[1., 0.]);
        assert!((result[0] - (0.5_f32.sqrt()).tanh()).abs() < 1e-6);
        assert!((result[1] - 1.).abs() < 1e-6);
    }

    #[test]
    fn clip_scales_channels_before_limiting_each_head() {
        let mut values = [2., 2., 0., -2.];
        clip(&mut values, Some(&[1.5, 2., 1., 0.25]), 2, 1.);
        for (actual, expected) in values.into_iter().zip([0.6, 0.8, 0., -0.5]) {
            assert!((actual - expected).abs() < 1e-6);
        }
    }
}
