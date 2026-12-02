use anyhow::{Context, Result, ensure};

use crate::{
    KvFormat,
    gguf::{Gguf, Reader, Value},
    model::{Metadata, kv_bytes_per_token},
    schedule::Schedule,
};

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
        let (mut expert_bytes, mut expert_values) = (0u64, 0u64);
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
            let bytes = (gate.range().len() + down.range().len()) as u64;
            ensure!(
                bytes.is_multiple_of(experts as u64),
                "layer {layer}: expert tensors do not split into {experts} experts"
            );
            expert_bytes += bytes;
            expert_values += (gate_values + down_values) as u64;
            let (gate_kind, down_kind) = (gate.kind(), down.kind());
            layers.push(LayerExperts {
                experts,
                used,
                visits,
                gate_up: format!("{gate_kind:?}"),
                down: format!("{down_kind:?}"),
                expert_bytes: bytes / experts as u64,
                cuda: gate_kind.cuda_expert() && down_kind.cuda_expert(),
            });
        }
        ensure!(expert_bytes <= file_bytes, "expert tensors exceed the file");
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
            let bytes = (layer.gate_up.range().len() + layer.down.range().len()) as u64;
            assert_eq!(header.expert_bytes * header.experts as u64, bytes);
            assert_eq!(header.used, layer.experts_used);
            expert_bytes += bytes;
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
