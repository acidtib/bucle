//! A sequence prefix's state in host memory, for the disk prefix cache (#71).
//!
//! The state is everything later tokens read: every visit's full-attention K/V rows
//! below the prefix end, each sliding-window ring whole, each visit's short-convolution
//! histories and, with a drafter, its context state and K/V rows. Full-attention rows
//! are stored by global page in position order, whichever device or host page held
//! them, so a prefix saved with one K/V placement loads with another. The expert cache
//! only affects speed and is not saved.

use anyhow::{Context, Result, ensure};
use cudarc::driver::{CudaSlice, DeviceRepr};

use super::{CudaState, Device, KvBuffer, KvFormat, KvPages};

/// Bump when the blob layout changes.
const SHAPE_VERSION: u64 = 2;

/// A prefix's state, as plain bytes in a fixed order that `CudaState::prefix_shape`
/// describes.
pub struct PrefixState {
    pub position: usize,
    pub shape: Vec<u64>,
    pub blobs: Vec<Vec<u8>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefixSize {
    pub blobs: usize,
    pub bytes: u64,
}

#[derive(Debug)]
pub struct InvalidPrefix(pub(super) &'static str);

impl std::fmt::Display for InvalidPrefix {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.0)
    }
}

impl std::error::Error for InvalidPrefix {}

/// Values stored little-endian in prefix blobs.
pub(super) trait Plain: Copy + Sized {
    fn encode(values: &[Self]) -> Vec<u8>;
    fn decode(bytes: &[u8]) -> Result<Vec<Self>>;
}

macro_rules! plain {
    ($($t:ty),*) => {$(
        impl Plain for $t {
            fn encode(values: &[Self]) -> Vec<u8> {
                values.iter().flat_map(|value| value.to_le_bytes()).collect()
            }

            fn decode(bytes: &[u8]) -> Result<Vec<Self>> {
                let (words, rest) = bytes.as_chunks::<{ size_of::<$t>() }>();
                ensure!(
                    rest.is_empty(),
                    InvalidPrefix("saved prefix: a blob is not whole values")
                );
                Ok(words.iter().map(|word| <$t>::from_le_bytes(*word)).collect())
            }
        }
    )*};
}

plain!(f32, u16, i8, u8);

fn format_code(format: KvFormat) -> u64 {
    match format {
        KvFormat::F32 => 0,
        KvFormat::F16 => 1,
        KvFormat::Q8 => 2,
        KvFormat::Q4 => 3,
        KvFormat::Q6 => 4,
    }
}

/// Data bytes and scale bytes of `elements` stored elements.
fn split_bytes(format: KvFormat, elements: usize) -> (usize, usize) {
    match format {
        KvFormat::F32 => (4 * elements, 0),
        KvFormat::F16 => (2 * elements, 0),
        KvFormat::Q8 => (elements, elements / KvFormat::Q8_BLOCK * 2),
        KvFormat::Q4 => (elements / 2, elements / KvFormat::Q4_BLOCK * 2),
        KvFormat::Q6 => (elements / 4 * 3, elements / KvFormat::Q6_HEAD_WIDTH * 4),
    }
}

fn read<T: DeviceRepr + Plain>(
    device: &Device,
    buffer: &CudaSlice<T>,
    len: usize,
) -> Result<Vec<u8>> {
    let view = buffer.try_slice(0..len).context("saved prefix: K/V rows")?;
    Ok(T::encode(&device.stream.clone_dtoh(&view)?))
}

fn write<T: DeviceRepr + Plain>(
    device: &Device,
    buffer: &mut CudaSlice<T>,
    bytes: &[u8],
) -> Result<()> {
    let values = T::decode(bytes)?;
    let mut view = buffer
        .try_slice_mut(0..values.len())
        .context("saved prefix: K/V rows")?;
    device.stream.memcpy_htod(&values, &mut view)?;
    // The pageable source is freed on return.
    device.stream.synchronize()?;
    Ok(())
}

impl KvBuffer {
    /// The first `elements` stored elements: data bytes, then scale bytes. The caller
    /// has synchronized every stream that writes the buffer.
    fn read_prefix(&self, device: &Device, format: KvFormat, elements: usize) -> Result<Vec<u8>> {
        let (data, scales) = split_bytes(format, elements);
        Ok(match self {
            Self::Mapped(buffer) => {
                // SAFETY: The caller synchronized all streams, and `&self` keeps appends out.
                let bytes = unsafe { buffer.bytes() };
                let start = buffer.data_bytes();
                let mut out = bytes
                    .get(..data)
                    .context("saved prefix: host rows")?
                    .to_vec();
                out.extend_from_slice(
                    bytes
                        .get(start..start + scales)
                        .context("saved prefix: host scales")?,
                );
                out
            }
            Self::F32(values) => read(device, values, elements)?,
            Self::F16(values) => read(device, values, elements)?,
            Self::Q8 { codes, scales: s } => {
                let mut out = read(device, codes, elements)?;
                out.extend(read(device, s, elements / KvFormat::Q8_BLOCK)?);
                out
            }
            Self::Q4 { codes, scales: s } => {
                let mut out = read(device, codes, elements / 2)?;
                out.extend(read(device, s, elements / KvFormat::Q4_BLOCK)?);
                out
            }
            Self::Q6 { codes, scales: s } => {
                let mut out = read(device, codes, data)?;
                out.extend(read(device, s, elements / KvFormat::Q6_HEAD_WIDTH)?);
                out
            }
        })
    }

    fn write_prefix(
        &mut self,
        device: &Device,
        format: KvFormat,
        elements: usize,
        bytes: &[u8],
    ) -> Result<()> {
        let (data, scales) = split_bytes(format, elements);
        ensure!(
            bytes.len() == data + scales,
            InvalidPrefix("saved prefix: wrong K/V blob size")
        );
        let (codes_bytes, scale_bytes) = bytes.split_at(data);
        match self {
            Self::Mapped(buffer) => {
                let start = buffer.data_bytes();
                // SAFETY: Nothing runs on the GPU while a prefix loads (the caller
                // synchronized), and `&mut self` excludes other host views.
                let target = unsafe { buffer.bytes_mut() };
                target
                    .get_mut(..data)
                    .context("saved prefix: host rows")?
                    .copy_from_slice(codes_bytes);
                target
                    .get_mut(start..start + scales)
                    .context("saved prefix: host scales")?
                    .copy_from_slice(scale_bytes);
            }
            Self::F32(values) => write(device, values, bytes)?,
            Self::F16(values) => write(device, values, bytes)?,
            Self::Q8 { codes, scales: s } => {
                write(device, codes, codes_bytes)?;
                write(device, s, scale_bytes)?;
            }
            Self::Q4 { codes, scales: s } => {
                write(device, codes, codes_bytes)?;
                write(device, s, scale_bytes)?;
            }
            Self::Q6 { codes, scales: s } => {
                write(device, codes, codes_bytes)?;
                write(device, s, scale_bytes)?;
            }
        }
        Ok(())
    }
}

impl KvPages {
    /// Rows of global page `global` below `position`.
    fn prefix_rows(&self, global: usize, position: usize) -> usize {
        let start = global * self.page_rows as usize;
        position.saturating_sub(start).min(self.page_rows as usize)
    }

    fn global(&self, local: usize) -> Result<usize> {
        Ok(match &self.indices {
            Some(indices) => *indices.get(local).context("K/V page index")? as usize,
            None => local,
        })
    }
}

fn kv_prefix_size(
    sliding: bool,
    format: KvFormat,
    width: usize,
    capacity: usize,
    page_rows: usize,
    position: usize,
) -> PrefixSize {
    if sliding {
        let rows = position.min(capacity);
        let (data, scales) = split_bytes(format, rows * width);
        PrefixSize {
            blobs: 2,
            bytes: 2 * (data + scales) as u64,
        }
    } else {
        let full = position / page_rows;
        let rem = position % page_rows;
        let (full_data, full_scales) = split_bytes(format, page_rows * width);
        let (rem_data, rem_scales) = split_bytes(format, rem * width);
        let pages = full + usize::from(rem != 0);
        let bytes =
            (full as u64 * (full_data + full_scales) as u64 + (rem_data + rem_scales) as u64) * 2;
        PrefixSize {
            blobs: 2 * pages,
            bytes,
        }
    }
}

pub(super) fn dspark_prefix_size(
    layers: usize,
    kv_width: u32,
    feature_len: usize,
    written: usize,
    context: usize,
) -> PrefixSize {
    let rows = written.min(context) as u64;
    let head = 16 + 4 * feature_len as u64;
    let caches = 2 * layers as u64 * 4 * rows * u64::from(kv_width);
    PrefixSize {
        blobs: 1 + 2 * layers,
        bytes: head + caches,
    }
}

impl CudaState<'_> {
    /// Describes the blobs a prefix of `position` tokens has in this state: their
    /// order, formats and sizes. A saved prefix loads only into a state whose shape is
    /// equal.
    pub fn prefix_shape(&self, position: usize) -> Vec<u64> {
        let stage = &self.stage;
        let page_rows = self.kv_plan.page_rows as u64;
        let mut shape = vec![
            SHAPE_VERSION,
            position as u64,
            page_rows,
            stage.slots.len() as u64,
        ];
        for slot in &stage.slots {
            shape.extend([
                u64::from(slot.sliding),
                format_code(slot.kv.format),
                slot.kv.width as u64,
                if slot.sliding {
                    u64::from(slot.kv.capacity)
                } else {
                    0
                },
            ]);
            shape.extend(slot.conv.iter().map(|history| history.len() as u64));
        }
        match &self.drafter {
            Some(drafter) => {
                shape.push(1);
                shape.extend(drafter.prefix_shape());
            }
            None => shape.push(0),
        }
        shape
    }

    pub fn prefix_size(&self) -> PrefixSize {
        let position = self.position;
        let mut blobs = 0usize;
        let mut bytes = 0u64;
        for slot in &self.stage.slots {
            let kv = kv_prefix_size(
                slot.sliding,
                slot.kv.format,
                slot.kv.width,
                slot.kv.capacity as usize,
                self.kv_plan.page_rows,
                position,
            );
            blobs += kv.blobs;
            bytes += kv.bytes;
            for history in slot.conv.iter().filter(|history| !history.is_empty()) {
                blobs += 1;
                bytes += 4 * history.len() as u64;
            }
        }
        if let Some(drafter) = &self.drafter {
            let draft = drafter.prefix_size();
            blobs += draft.blobs;
            bytes += draft.bytes;
        }
        PrefixSize { blobs, bytes }
    }

    fn synchronize_all(&self) -> Result<()> {
        self.stage.pool.primary().stream.synchronize()?;
        for (_, device) in self.stage.pool.peers() {
            device.stream.synchronize()?;
        }
        self.stage.peer_attention.synchronize()
    }

    /// Copies the state of the sequence so far to host memory.
    pub fn save_prefix(&self) -> Result<PrefixState> {
        ensure!(self.pending.is_none(), "save a prefix while verifying");
        let position = self.position;
        ensure!(position > 0, "save an empty prefix");
        self.synchronize_all()?;
        let stage = &self.stage;
        let primary = stage.pool.primary();
        let mut blobs = Vec::new();
        for slot in &stage.slots {
            if slot.sliding {
                let page = slot.kv.pages.first().context("sliding K/V ring")?;
                let elements = position.min(slot.kv.capacity as usize) * slot.kv.width;
                for buffer in [&page.keys, &page.values] {
                    blobs.push(buffer.read_prefix(primary, slot.kv.format, elements)?);
                }
            } else {
                let sets = std::iter::once((&slot.kv, primary))
                    .chain(stage.peer_attention.slot_pages(&slot.peers))
                    .chain(slot.host.as_ref().map(|host| (host, primary)));
                let mut pages = Vec::new();
                for (kv, device) in sets {
                    for (local, page) in kv.pages.iter().enumerate() {
                        let global = kv.global(local)?;
                        let rows = kv.prefix_rows(global, position);
                        if rows != 0 {
                            let elements = rows * kv.width;
                            pages.push((
                                global,
                                page.keys.read_prefix(device, kv.format, elements)?,
                                page.values.read_prefix(device, kv.format, elements)?,
                            ));
                        }
                    }
                }
                pages.sort_by_key(|(global, _, _)| *global);
                let expected = position.div_ceil(self.kv_plan.page_rows);
                ensure!(
                    pages.iter().map(|(global, _, _)| *global).eq(0..expected),
                    "saved prefix: K/V pages below position {position} are missing"
                );
                for (_, keys, values) in pages {
                    blobs.push(keys);
                    blobs.push(values);
                }
            }
            for history in slot.conv.iter().filter(|history| !history.is_empty()) {
                blobs.push(f32::encode(&primary.stream.clone_dtoh(history)?));
            }
        }
        if let Some(drafter) = &self.drafter {
            blobs.extend(drafter.save_prefix(primary)?);
        }
        Ok(PrefixState {
            position,
            shape: self.prefix_shape(position),
            blobs,
        })
    }

    /// Replaces the sequence with a saved prefix. On failure the state is reset, so it
    /// never runs on a partly loaded prefix.
    pub fn load_prefix(&mut self, prefix: &PrefixState) -> Result<()> {
        ensure!(
            self.recorded_routes.is_none(),
            "load a prefix while recording routes"
        );
        self.reset()?;
        let loaded = self.load_prefix_blobs(prefix);
        if loaded.is_err() {
            self.reset()?;
        }
        loaded
    }

    fn load_prefix_blobs(&mut self, prefix: &PrefixState) -> Result<()> {
        let position = prefix.position;
        ensure!(position > 0, InvalidPrefix("load an empty prefix"));
        ensure!(
            prefix.shape == self.prefix_shape(position),
            InvalidPrefix("saved prefix does not match this model, K/V format or context size")
        );
        let pages = self.context.for_call(0, position)?;
        if pages > self.context.pages {
            self.grow_kv(pages)?;
        }
        self.synchronize_all()?;
        let page_rows = self.kv_plan.page_rows;
        let stage = &mut self.stage;
        let primary = stage.pool.primary();
        let mut used = 0;
        let mut next = || {
            used += 1;
            prefix
                .blobs
                .get(used - 1)
                .ok_or(InvalidPrefix("saved prefix: too few blobs"))
        };
        for slot in &mut stage.slots {
            if slot.sliding {
                let elements = position.min(slot.kv.capacity as usize) * slot.kv.width;
                let format = slot.kv.format;
                let page = slot.kv.pages.first_mut().context("sliding K/V ring")?;
                page.keys.write_prefix(primary, format, elements, next()?)?;
                page.values
                    .write_prefix(primary, format, elements, next()?)?;
            } else {
                let mut targets = Vec::new();
                let sets = std::iter::once((&mut slot.kv, primary))
                    .chain(stage.peer_attention.slot_pages_mut(&mut slot.peers))
                    .chain(slot.host.as_mut().map(|host| (host, primary)));
                for (kv, device) in sets {
                    let (format, width) = (kv.format, kv.width);
                    let globals = (0..kv.pages.len())
                        .map(|local| kv.global(local))
                        .collect::<Result<Vec<_>>>()?;
                    for (global, page) in globals.into_iter().zip(&mut kv.pages) {
                        let start = global * page_rows;
                        let rows = position.saturating_sub(start).min(page_rows);
                        if rows != 0 {
                            targets.push((global, page, device, format, rows * width));
                        }
                    }
                }
                targets.sort_by_key(|(global, ..)| *global);
                ensure!(
                    targets
                        .iter()
                        .map(|(global, ..)| *global)
                        .eq(0..position.div_ceil(page_rows)),
                    "K/V pages below position {position} are missing"
                );
                for (_, page, device, format, elements) in targets {
                    page.keys.write_prefix(device, format, elements, next()?)?;
                    page.values
                        .write_prefix(device, format, elements, next()?)?;
                }
            }
            for history in slot.conv.iter_mut().filter(|history| !history.is_empty()) {
                let values = f32::decode(next()?)?;
                ensure!(
                    values.len() == history.len(),
                    InvalidPrefix("saved prefix: wrong convolution history size")
                );
                primary.stream.memcpy_htod(&values, history)?;
                primary.stream.synchronize()?;
            }
        }
        let rest = prefix.blobs.get(used..).unwrap_or_default();
        match &mut self.drafter {
            Some(drafter) => drafter.load_prefix(primary, position, rest)?,
            None => ensure!(
                rest.is_empty(),
                InvalidPrefix("saved prefix: too many blobs")
            ),
        }
        if let Some(cache) = stage.expert_cache.as_mut() {
            cache.restart_at(position);
        }
        self.position = position;
        self.pending = None;
        self.features = None;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::{AttentionFormat, KvLocation, KvPlan, PrefillActivations};
    use super::*;
    use crate::Model;

    /// A prompt of varied token IDs, so routes and attention are not degenerate.
    fn prompt(len: usize, vocab: usize) -> Vec<usize> {
        (0..len)
            .map(|i| (i * 7919 + 13) % vocab.min(30_000))
            .collect()
    }

    /// K/V pages of `page_rows` rows at `locations`, so short prompts cross pages.
    fn state<'a>(
        model: &'a Model,
        format: KvFormat,
        locations: Vec<KvLocation>,
        budgets: &[usize],
    ) -> Result<CudaState<'a>> {
        let page_rows = 64;
        let mut plan = KvPlan::with_locations(locations.len() * page_rows, locations);
        plan.page_rows = page_rows;
        let loans = if budgets.iter().any(|&budget| budget != 0) {
            plan.bytes_from_page(1, budgets.len(), model.context_bytes_per_token(format)?)?
        } else {
            vec![0; budgets.len()]
        };
        let mut state = CudaState::with_page_plan(
            model,
            plan,
            1,
            false,
            (budgets, &loans),
            format,
            (AttentionFormat::Q8, PrefillActivations::F32),
        )?;
        if let Some(path) = std::env::var_os("BUCLE_TEST_DRAFTER") {
            state.attach_drafter(std::path::Path::new(&path))?;
        }
        Ok(state)
    }

    fn bits(rows: Vec<Vec<f32>>) -> Vec<u32> {
        rows.into_iter().flatten().map(f32::to_bits).collect()
    }

    /// Prefills `ids[..split]`, then the rest and two decoded tokens.
    fn continue_from(state: &mut CudaState, ids: &[usize]) -> Result<Vec<u32>> {
        let mut out = bits(state.prefill(ids)?);
        for token in [198, 47] {
            out.extend(bits(vec![state.decode(token)?]));
        }
        Ok(out)
    }

    /// Saving after `split` tokens and loading into a fresh state gives the same logit
    /// bits as continuing the state that computed the prefix. The expert cache stays
    /// off: with it on, which device computes an expert depends on the cache's history,
    /// and an unrelated sequence before the same prompt, with no load at all, moved
    /// logits by 7e-3 (F16 K/V) to 1.7e-2 (Q8) relative L2. Loads with the cache on are
    /// checked against the CPU oracle through `bucle serve` instead.
    fn round_trip(
        model: &Model,
        format: KvFormat,
        (save, load): (Vec<KvLocation>, Vec<KvLocation>),
    ) -> Result<()> {
        let ids = prompt(150, model.config.vocab);
        let split = 133; // past two 64-row pages, inside the third
        let budgets = [0; 2];
        let devices = |locations: &[KvLocation]| {
            if locations.contains(&KvLocation::Gpu(1)) {
                2
            } else {
                1
            }
        };
        let mut first = state(model, format, save.clone(), &budgets[..devices(&save)])?;
        first.prefill_last(&ids[..split])?;
        let expected_size = first.prefix_size();
        let saved = first.save_prefix()?;
        assert_eq!(
            expected_size,
            PrefixSize {
                blobs: saved.blobs.len(),
                bytes: saved.blobs.iter().map(|blob| blob.len() as u64).sum(),
            }
        );
        let expected = continue_from(&mut first, &ids[split..])?;
        drop(first);
        let mut second = state(model, format, load.clone(), &budgets[..devices(&load)])?;
        // Run something else first, so the load must replace a live sequence.
        second.prefill_last(&ids[7..40])?;
        second.load_prefix(&saved)?;
        assert_eq!(
            second.save_prefix()?.blobs,
            saved.blobs,
            "{format:?}: reload"
        );
        let actual = continue_from(&mut second, &ids[split..])?;
        assert!(
            expected == actual,
            "{format:?}: logits after a loaded prefix differ from a computed one"
        );
        Ok(())
    }

    fn model() -> Result<Option<Model>> {
        let Some(path) = std::env::var_os("BUCLE_TEST_MODEL") else {
            return Ok(None);
        };
        Ok(Some(Model::load(path)?))
    }

    #[test]
    #[ignore = "requires BUCLE_TEST_MODEL and one CUDA device"]
    fn loaded_prefix_matches_computed_prefix() -> Result<()> {
        use KvLocation::{Gpu, Host};
        let Some(model) = model()? else {
            return Ok(());
        };
        for format in [KvFormat::F16, KvFormat::Q8, KvFormat::Q4, KvFormat::Q6] {
            round_trip(&model, format, (vec![Gpu(0); 4], vec![Gpu(0); 4]))?;
        }
        let host = vec![Gpu(0), Host, Gpu(0), Host];
        for format in [KvFormat::Q8, KvFormat::Q6] {
            round_trip(&model, format, (host.clone(), host.clone()))?;
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires BUCLE_TEST_MODEL and one CUDA device"]
    fn saved_prefix_holds_only_this_sequence() -> Result<()> {
        let Some(model) = model()? else {
            return Ok(());
        };
        let vocab = model.config.vocab.min(30_000);
        let gpu = || vec![KvLocation::Gpu(0); 4];
        let fresh_state = |format| -> Result<CudaState> {
            let mut state = state(&model, format, gpu(), &[0])?;
            if let Some(drafter) = state.drafter.as_mut() {
                drafter.cap_context(160);
            }
            Ok(state)
        };
        let probe = fresh_state(KvFormat::F16)?;
        let usable = probe.drafter_context().unwrap_or(150);
        drop(probe);
        assert!(
            usable + 4 <= 256,
            "drafter context {usable} leaves no room past it"
        );
        let earlier: Vec<usize> = prompt(usable, model.config.vocab)
            .into_iter()
            .map(|id| (id + 101) % vocab)
            .collect();
        let ids = prompt(usable + 4, model.config.vocab);
        let short = usable / 2;
        let shapes: [&[usize]; 2] = [&[short], &[64, usable + 4 - 64]];
        for format in [KvFormat::F16, KvFormat::Q8] {
            for chunks in shapes {
                let run = |state: &mut CudaState| -> Result<PrefixState> {
                    let mut start = 0;
                    for &len in chunks {
                        state.prefill_last(&ids[start..start + len])?;
                        start += len;
                    }
                    state.save_prefix()
                };
                let mut fresh = fresh_state(format)?;
                let expected = run(&mut fresh)?;
                drop(fresh);
                let mut dirty = fresh_state(format)?;
                dirty.prefill_last(&earlier)?;
                dirty.reset()?;
                let actual = run(&mut dirty)?;
                assert_eq!(actual.shape, expected.shape, "{format:?} {chunks:?}");
                for (index, (left, right)) in actual.blobs.iter().zip(&expected.blobs).enumerate() {
                    assert!(
                        left == right,
                        "{format:?} {chunks:?}: blob {index} holds rows of the earlier sequence"
                    );
                }
                assert_eq!(actual.blobs.len(), expected.blobs.len());
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires BUCLE_TEST_MODEL and one CUDA device"]
    fn invalid_commit_keeps_the_verification() -> Result<()> {
        let Some(model) = model()? else {
            return Ok(());
        };
        let ids = prompt(48, model.config.vocab);
        let mut state = state(&model, KvFormat::F16, vec![KvLocation::Gpu(0); 4], &[0])?;
        state.prefill_last(&ids[..40])?;
        state.verify(&ids[40..42])?;
        assert!(state.commit(3).is_err());
        assert!(state.commit(0).is_err());
        assert!(state.decode(ids[42]).is_err());
        assert!(state.prefill_last(&ids[42..44]).is_err());
        assert!(state.save_prefix().is_err());
        state.commit(2)?;
        assert_eq!(state.position, 42);
        assert!(state.commit(1).is_err());
        state.decode(ids[42])?;
        assert_eq!(state.save_prefix()?.position, 43);
        Ok(())
    }

    #[test]
    #[ignore = "requires BUCLE_TEST_MODEL and one CUDA device"]
    fn bad_prefix_data_is_invalid_and_resets() -> Result<()> {
        let Some(model) = model()? else {
            return Ok(());
        };
        let ids = prompt(100, model.config.vocab);
        let mut state = state(&model, KvFormat::F16, vec![KvLocation::Gpu(0); 4], &[0])?;
        state.prefill_last(&ids[..80])?;
        let saved = state.save_prefix()?;
        let invalid = |error: anyhow::Error| error.chain().any(|cause| cause.is::<InvalidPrefix>());
        let mut short = PrefixState {
            position: saved.position,
            shape: saved.shape.clone(),
            blobs: saved.blobs.clone(),
        };
        if let Some(blob) = short.blobs.first_mut() {
            blob.pop();
        }
        let mut fewer = PrefixState {
            position: saved.position,
            shape: saved.shape.clone(),
            blobs: saved.blobs.clone(),
        };
        fewer.blobs.pop();
        let mut extra = PrefixState {
            position: saved.position,
            shape: saved.shape.clone(),
            blobs: saved.blobs.clone(),
        };
        extra.blobs.push(Vec::new());
        let moved = PrefixState {
            position: saved.position - 1,
            shape: saved.shape.clone(),
            blobs: saved.blobs.clone(),
        };
        for bad in [short, fewer, extra, moved] {
            let error = state.load_prefix(&bad).err().context("bad prefix loaded")?;
            assert!(invalid(error));
            assert_eq!(state.position, 0);
        }
        state.load_prefix(&saved)?;
        assert_eq!(state.position, 80);
        Ok(())
    }

    #[test]
    #[ignore = "requires BUCLE_TEST_MODEL and two CUDA devices"]
    fn prefix_saved_on_two_devices_loads_on_one() -> Result<()> {
        use KvLocation::Gpu;
        let Some(model) = model()? else {
            return Ok(());
        };
        // Peer pages keep logit bits (`peer_page_placement_preserves_logits`), so the
        // prefix computed across two GPUs continues bit for bit on one.
        round_trip(
            &model,
            KvFormat::F16,
            (vec![Gpu(0), Gpu(1), Gpu(0), Gpu(1)], vec![Gpu(0); 4]),
        )
    }

    /// Not a gate: reports whether prefilling in two calls changes logit bits, which
    /// decides how strictly the server's cached prefixes can match one-shot prefill.
    #[test]
    #[ignore = "report; requires BUCLE_TEST_MODEL and one CUDA device"]
    fn split_prefill_bits_report() -> Result<()> {
        let Some(model) = model()? else {
            return Ok(());
        };
        let ids = prompt(600, model.config.vocab);
        let gpu = || vec![KvLocation::Gpu(0); 16];
        let mut whole = state(&model, KvFormat::F16, gpu(), &[0])?;
        let one_shot = bits(vec![whole.prefill_last(&ids)?]);
        for split in [64, 133, 256, 300, 590] {
            let mut parts = state(&model, KvFormat::F16, gpu(), &[0])?;
            parts.prefill_last(&ids[..split])?;
            let logits = parts.prefill_last(&ids[split..])?;
            let same = bits(vec![logits.clone()]) == one_shot;
            let max = logits
                .iter()
                .zip(&one_shot)
                .map(|(a, b)| (a - f32::from_bits(*b)).abs())
                .fold(0.0f32, f32::max);
            println!("split at {split}: identical {same}, max |diff| {max:e}");
        }
        Ok(())
    }

    #[test]
    fn prefix_size_counts_kv_pages_and_dspark_blobs() {
        let sliding = kv_prefix_size(true, KvFormat::F16, 1024, 1024, 64, 1500);
        assert_eq!(
            sliding,
            PrefixSize {
                blobs: 2,
                bytes: 2 * 2 * 1024 * 1024,
            }
        );
        let paged = kv_prefix_size(false, KvFormat::Q8, 1024, 0, 64, 133);
        let (data, scales) = split_bytes(KvFormat::Q8, 133 * 1024);
        assert_eq!(
            paged,
            PrefixSize {
                blobs: 6,
                bytes: 2 * (data + scales) as u64,
            }
        );
        let empty = kv_prefix_size(false, KvFormat::F32, 1024, 0, 64, 0);
        assert_eq!(empty, PrefixSize { blobs: 0, bytes: 0 });
        let draft = dspark_prefix_size(2, 512, 2048, 128, 133);
        assert_eq!(
            draft,
            PrefixSize {
                blobs: 5,
                bytes: 16 + 4 * 2048 + 2 * 2 * 4 * 128 * 512,
            }
        );
        let capped = dspark_prefix_size(2, 512, 2048, 200, 100);
        assert_eq!(
            capped,
            PrefixSize {
                blobs: 5,
                bytes: 16 + 4 * 2048 + 2 * 2 * 4 * 100 * 512,
            }
        );
    }
}
