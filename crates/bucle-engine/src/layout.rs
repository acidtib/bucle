use anyhow::{Context, Result, ensure};

use crate::{
    KvFormat,
    gguf::{Gguf, Reader, Value},
    model::{Metadata, kv_bytes_per_token},
    schedule::Schedule,
    tensor::Kind,
};

fn repacked_expert_bytes(kind: Kind, raw: usize, rows: usize) -> u64 {
    let factors = matches!(
        kind,
        Kind::GgmlNv4 | Kind::Iq2Xxs | Kind::Iq2Xs | Kind::Iq2S | Kind::Iq3Xxs
    );
    raw as u64 + if factors { 4 * rows as u64 } else { 0 }
}

#[derive(Clone, Debug, PartialEq)]
pub struct LayerExperts {
    pub experts: usize,
    pub used: usize,
    pub visits: usize,
    pub gate_up: String,
    pub down: String,
    pub expert_bytes: u64,
    pub cuda: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ExpertLayout {
    pub file_bytes: u64,
    pub expert_bytes: u64,
    pub expert_values: u64,
    pub dense_gpu_bytes: u64,
    pub layers: Vec<LayerExperts>,
    pub visit_layers: Vec<usize>,
    pub sliding_row_bytes: u64,
    pub kv_bytes_per_token: u64,
}

impl ExpertLayout {
    pub fn read(header: &[u8], file_bytes: u64) -> Result<Self> {
        let file_len = usize::try_from(file_bytes).context("GGUF too large")?;
        let gguf = Gguf::parse_header(header, file_len, "inkling2_loop")?;
        let metadata = Metadata(&gguf);
        let count = metadata.count("block_count")?;
        let schedule = Schedule::new(
            metadata.count("loop.start")?,
            metadata.count("loop.end")?,
            metadata.count("loop.count")?,
            count,
        )?;
        let experts = metadata.count("expert_count")?;
        ensure!(
            (1..=1024).contains(&experts),
            "invalid expert count: {experts}"
        );
        let used = metadata.counts("expert_used_count", count, None)?;
        let mut visits = vec![0; count];
        for visit in schedule.visits() {
            *visits.get_mut(visit.layer).context("visit layer")? += 1;
        }
        let mut layers = Vec::with_capacity(count);
        let (mut expert_bytes, mut raw_expert_bytes, mut expert_values) = (0u64, 0u64, 0u64);
        for (layer, (used, visits)) in used.into_iter().zip(visits).enumerate() {
            let tensor = |name: &str| {
                let name = format!("blk.{layer}.{name}.weight");
                gguf.tensors
                    .get(name.as_str())
                    .map(|(dims, tensor)| (dims.iter().product::<usize>(), *tensor))
                    .with_context(|| format!("missing tensor {name}"))
            };
            let (gate_values, gate) = tensor("ffn_gate_up_exps")?;
            let (down_values, down) = tensor("ffn_down_exps")?;
            let raw = (gate.range().len() + down.range().len()) as u64;
            ensure!(
                gate.range().len().is_multiple_of(experts)
                    && down.range().len().is_multiple_of(experts),
                "layer {layer}: expert tensors do not split into {experts} experts"
            );
            let (gate_kind, down_kind) = (gate.kind(), down.kind());
            let bytes = repacked_expert_bytes(
                gate_kind,
                gate.range().len() / experts,
                gate.rows() / experts,
            ) + repacked_expert_bytes(
                down_kind,
                down.range().len() / experts,
                down.rows() / experts,
            );
            raw_expert_bytes += raw;
            expert_bytes += bytes * experts as u64;
            expert_values += (gate_values + down_values) as u64;
            layers.push(LayerExperts {
                experts,
                used,
                visits,
                gate_up: format!("{gate_kind:?}"),
                down: format!("{down_kind:?}"),
                expert_bytes: bytes,
                cuda: gate_kind.cuda_expert() && down_kind.cuda_expert(),
            });
        }
        ensure!(
            raw_expert_bytes <= file_bytes,
            "expert tensors exceed the file"
        );
        let dense_gpu_bytes = gguf
            .tensors
            .iter()
            .filter(|(name, _)| !name.ends_with("_exps.weight"))
            .map(|(_, (dims, tensor))| {
                if tensor.kind().dense_cuda_f32() {
                    dims.iter().product::<usize>() as u64 * 4
                } else {
                    tensor.range().len() as u64
                }
            })
            .sum();
        let sliding = match metadata.get("attention.sliding_window_pattern") {
            Some(Value::List(7, length, bytes)) if *length == count => {
                let mut reader = Reader(bytes);
                (0..count)
                    .map(|_| reader.boolean())
                    .collect::<Result<Vec<_>>>()?
            }
            _ => anyhow::bail!("invalid sliding-window pattern"),
        };
        let width = metadata.count("embedding_length")?;
        let heads = metadata.counts("attention.head_count", count, None)?;
        let kv_heads = metadata.counts("attention.head_count_kv", count, None)?;
        let mut slots = Vec::new();
        for &layer in schedule.physical_by_slot() {
            let heads = *heads.get(layer).context("slot layer")?;
            ensure!(heads > 0, "layer {layer}: no attention heads");
            let key = metadata.count_or("attention.key_length", Some(width / heads))?;
            let sliding = sliding.get(layer).copied().context("slot layer")?;
            let head_width = if sliding {
                metadata.count_or("attention.key_length_swa", Some(key))?
            } else {
                key
            };
            slots.push((
                sliding,
                kv_heads.get(layer).context("slot layer")? * head_width,
            ));
        }
        let sliding_row_bytes = slots
            .iter()
            .filter(|(sliding, _)| *sliding)
            .map(|&(_, width)| 2 * KvFormat::F16.row_bytes(width) as u64)
            .sum();
        let kv_bytes_per_token = kv_bytes_per_token(slots, KvFormat::F16)? as u64;
        Ok(Self {
            file_bytes,
            expert_bytes,
            expert_values,
            dense_gpu_bytes,
            layers,
            visit_layers: schedule.visits().iter().map(|visit| visit.layer).collect(),
            sliding_row_bytes,
            kv_bytes_per_token,
        })
    }

    pub fn bits_per_expert_weight(&self) -> f64 {
        8.0 * self.expert_bytes as f64 / self.expert_values.max(1) as f64
    }

    pub fn dense_bytes(&self) -> u64 {
        self.dense_gpu_bytes
    }

    pub fn cuda(&self) -> bool {
        self.layers.iter().all(|layer| layer.cuda)
    }
}

#[cfg(test)]
mod tests {
    use std::io::Read;

    use super::*;
    use crate::Model;

    fn text(bytes: &mut Vec<u8>, value: &str) {
        bytes.extend((value.len() as u64).to_le_bytes());
        bytes.extend(value.as_bytes());
    }

    fn key(bytes: &mut Vec<u8>, name: &str, kind: u32) {
        text(bytes, name);
        bytes.extend(kind.to_le_bytes());
    }

    fn u32_value(bytes: &mut Vec<u8>, name: &str, value: u32) {
        key(bytes, name, 4);
        bytes.extend(value.to_le_bytes());
    }

    fn u32_list(bytes: &mut Vec<u8>, name: &str, values: &[u32]) {
        key(bytes, name, 9);
        bytes.extend(4u32.to_le_bytes());
        bytes.extend((values.len() as u64).to_le_bytes());
        for value in values {
            bytes.extend(value.to_le_bytes());
        }
    }

    fn bool_list(bytes: &mut Vec<u8>, name: &str, values: &[bool]) {
        key(bytes, name, 9);
        bytes.extend(7u32.to_le_bytes());
        bytes.extend((values.len() as u64).to_le_bytes());
        bytes.extend(values.iter().map(|&value| u8::from(value)));
    }

    fn tensor(bytes: &mut Vec<u8>, name: &str, dims: &[u64], kind: u32, offset: u64) {
        text(bytes, name);
        bytes.extend((dims.len() as u32).to_le_bytes());
        for dim in dims {
            bytes.extend(dim.to_le_bytes());
        }
        bytes.extend(kind.to_le_bytes());
        bytes.extend(offset.to_le_bytes());
    }

    fn nv4_header() -> Vec<u8> {
        let mut bytes = b"GGUF".to_vec();
        bytes.extend(3u32.to_le_bytes());
        bytes.extend(4u64.to_le_bytes());
        bytes.extend(11u64.to_le_bytes());
        key(&mut bytes, "general.architecture", 8);
        text(&mut bytes, "inkling2_loop");
        u32_value(&mut bytes, "inkling2_loop.block_count", 2);
        u32_value(&mut bytes, "inkling2_loop.loop.start", 1);
        u32_value(&mut bytes, "inkling2_loop.loop.end", 2);
        u32_value(&mut bytes, "inkling2_loop.loop.count", 2);
        u32_value(&mut bytes, "inkling2_loop.expert_count", 2);
        u32_value(&mut bytes, "inkling2_loop.expert_used_count", 1);
        bool_list(
            &mut bytes,
            "inkling2_loop.attention.sliding_window_pattern",
            &[false, false],
        );
        u32_value(&mut bytes, "inkling2_loop.embedding_length", 64);
        u32_list(&mut bytes, "inkling2_loop.attention.head_count", &[8, 8]);
        u32_list(&mut bytes, "inkling2_loop.attention.head_count_kv", &[2, 2]);
        tensor(
            &mut bytes,
            "blk.0.ffn_gate_up_exps.weight",
            &[64, 128, 2],
            40,
            0,
        );
        tensor(
            &mut bytes,
            "blk.0.ffn_down_exps.weight",
            &[64, 64, 2],
            40,
            9216,
        );
        tensor(
            &mut bytes,
            "blk.1.ffn_gate_up_exps.weight",
            &[64, 128, 2],
            40,
            13824,
        );
        tensor(
            &mut bytes,
            "blk.1.ffn_down_exps.weight",
            &[64, 64, 2],
            40,
            23040,
        );
        bytes
    }

    fn nv4_layout() -> Result<ExpertLayout> {
        let header = nv4_header();
        let data_start = header.len().next_multiple_of(32) as u64;
        ExpertLayout::read(&header, data_start + 27648)
    }

    #[test]
    fn nvfp4_experts_count_the_repacked_factor_bytes() -> Result<()> {
        let layout = nv4_layout()?;
        let gate = 128 * 36 + 4 * 128;
        let down = 64 * 36 + 4 * 64;
        assert_eq!(layout.layers[0].expert_bytes, gate + down);
        assert_eq!(layout.expert_bytes, 2 * 2 * (gate + down));
        assert_eq!(layout.expert_values, 2 * (64 * 128 * 2 + 64 * 64 * 2));
        Ok(())
    }

    #[test]
    fn repacked_expert_sizes_add_a_factor_per_row_only_where_the_cache_does() {
        for kind in [
            Kind::GgmlNv4,
            Kind::Iq2Xxs,
            Kind::Iq2Xs,
            Kind::Iq2S,
            Kind::Iq3Xxs,
        ] {
            assert_eq!(repacked_expert_bytes(kind, 1000, 7), 1028);
        }
        for kind in [Kind::Q8, Kind::Nv4, Kind::Mx8, Kind::Iq4Nl, Kind::Q5K] {
            assert_eq!(repacked_expert_bytes(kind, 1000, 7), 1000);
        }
    }

    #[test]
    #[ignore = "requires the Inkling 2 Mini GGUF"]
    fn header_layout_matches_the_loaded_model() -> Result<()> {
        let path =
            std::env::var_os("BUCLE_TEST_MODEL").context("set BUCLE_TEST_MODEL to the GGUF")?;
        let file_bytes = std::fs::metadata(&path)?.len();
        let mut header = Vec::new();
        std::fs::File::open(&path)?
            .take(16 << 20)
            .read_to_end(&mut header)?;
        assert!(ExpertLayout::read(header.get(..4096).context("header")?, file_bytes).is_err());
        let layout = ExpertLayout::read(&header, file_bytes)?;
        let model = Model::load(&path)?;
        assert_eq!(layout.layers.len(), model.layers.len());
        let mut expert_bytes = 0;
        for (header, layer) in layout.layers.iter().zip(&model.layers) {
            let bytes = repacked_expert_bytes(
                layer.gate_up.kind(),
                layer.gate_up.range().len() / header.experts,
                layer.gate_up.rows() / header.experts,
            ) + repacked_expert_bytes(
                layer.down.kind(),
                layer.down.range().len() / header.experts,
                layer.down.rows() / header.experts,
            );
            assert_eq!(header.expert_bytes, bytes);
            assert_eq!(header.used, layer.experts_used);
            expert_bytes += bytes * header.experts as u64;
        }
        assert_eq!(layout.expert_bytes, expert_bytes);
        assert_eq!(
            layout.kv_bytes_per_token as usize,
            model.context_bytes_per_token(KvFormat::F16)?
        );
        #[cfg(feature = "cuda")]
        assert_eq!(
            layout.sliding_row_bytes as usize * crate::cuda::LARGE_CHUNK_GROWTH,
            crate::cuda::CudaState::large_chunk_ring_bytes(&model, KvFormat::F16)?
        );
        Ok(())
    }
}
