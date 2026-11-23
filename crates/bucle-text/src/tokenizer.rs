use std::{
    cmp::Reverse,
    collections::{BinaryHeap, HashMap},
    path::Path,
};

use anyhow::{Context, Result, ensure};
use fancy_regex::Regex;

use crate::gguf::{Value, map, tokenizer_metadata};

// The pinned llama.cpp maps inkling2 to GPT4O, with ASCII case classes
// inside the Unicode letter/mark look-aheads.
const PRETOKENIZER: &str = concat!(
    r"[^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])[^a-z])*",
    r"((?=[\p{L}\p{M}])[^A-Z])+(?:'(?i:s|t|re|ve|m|ll|d))?",
    r"|[^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])[^a-z])+",
    r"((?=[\p{L}\p{M}])[^A-Z])*(?:'(?i:s|t|re|ve|m|ll|d))?",
    r"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
);

#[derive(Clone, Copy)]
struct Merge {
    rank: usize,
    id: usize,
}

pub struct Tokenizer {
    pieces: Vec<Vec<u8>>,
    special: Vec<(String, usize)>,
    byte_ids: [usize; 256],
    merges: HashMap<(usize, usize), Merge>,
    split: Regex,
    end_of_turn: usize,
    template: String,
}

fn byte_alphabet() -> HashMap<char, u8> {
    let mut extra = 256;
    (0u8..=255)
        .map(|byte| {
            let code = if matches!(byte, 33..=126 | 161..=172 | 174..=255) {
                u32::from(byte)
            } else {
                let code = extra;
                extra += 1;
                code
            };
            (char::from_u32(code).unwrap_or_default(), byte)
        })
        .collect()
}

impl Tokenizer {
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        Self::from_gguf(&map(path.as_ref())?)
    }

    fn from_gguf(bytes: &[u8]) -> Result<Self> {
        let metadata = tokenizer_metadata(bytes)?;
        let string = |key| match metadata.get(key) {
            Some(Value::String(value)) => Ok(*value),
            _ => anyhow::bail!("missing or invalid GGUF {key}"),
        };
        let strings = |key| match metadata.get(key) {
            Some(Value::Strings(values)) => Ok(values.as_slice()),
            _ => anyhow::bail!("missing or invalid GGUF {key}"),
        };
        let number = |key| match metadata.get(key) {
            Some(Value::U32(value)) => Ok(*value as usize),
            _ => anyhow::bail!("missing or invalid GGUF {key}"),
        };
        ensure!(
            string("tokenizer.ggml.model")? == "gpt2"
                && string("tokenizer.ggml.pre")? == "inkling2",
            "expected the Inkling 2 GPT-2 tokenizer"
        );
        let tokens = strings("tokenizer.ggml.tokens")?;
        let Some(Value::Integers(types)) = metadata.get("tokenizer.ggml.token_type") else {
            anyhow::bail!("missing or invalid GGUF tokenizer.ggml.token_type");
        };
        ensure!(
            types.len().is_multiple_of(4) && types.len() / 4 == tokens.len(),
            "token and token type counts differ"
        );
        let alphabet = byte_alphabet();
        let mut pieces = Vec::with_capacity(tokens.len());
        let mut special = Vec::new();
        let mut byte_ids = [None; 256];
        let mut ids = HashMap::with_capacity(tokens.len());
        for (id, (&token, &kind)) in tokens.iter().zip(types.as_chunks::<4>().0).enumerate() {
            ensure!(!token.is_empty(), "empty token {id}");
            ensure!(ids.insert(token, id).is_none(), "duplicate token {id}");
            let piece = match u32::from_le_bytes(kind) {
                1 => {
                    let piece = token
                        .chars()
                        .map(|ch| alphabet.get(&ch).copied().context("invalid GPT-2 byte"))
                        .collect::<Result<Vec<_>>>()?;
                    if let [byte] = piece.as_slice()
                        && let Some(entry) = byte_ids.get_mut(usize::from(*byte))
                    {
                        *entry = Some(id);
                    }
                    piece
                }
                3 | 4 => {
                    ensure!(
                        token.starts_with("<|"),
                        "invalid Inkling 2 special token {token:?}"
                    );
                    special.push((token.to_owned(), id));
                    token.as_bytes().to_vec()
                }
                _ => anyhow::bail!("unsupported Inkling 2 token type at ID {id}"),
            };
            pieces.push(piece);
        }
        let byte_ids = byte_ids
            .into_iter()
            .collect::<Option<Vec<_>>>()
            .context("tokenizer does not cover all 256 bytes")?
            .try_into()
            .map_err(|_| anyhow::anyhow!("invalid tokenizer byte table"))?;
        special.sort_by_key(|(token, _)| Reverse(token.len()));
        let end_of_turn = number("tokenizer.ggml.eot_token_id")?;
        ensure!(
            special.iter().any(|(_, id)| *id == end_of_turn),
            "end-of-turn ID must be a special token"
        );
        let merge_strings = strings("tokenizer.ggml.merges")?;
        let mut merges = HashMap::with_capacity(merge_strings.len());
        let mut joined = String::new();
        for (rank, pair) in merge_strings.iter().enumerate() {
            let (left, right) = pair.split_once(' ').context("invalid GPT-2 merge pair")?;
            let left_id = *ids.get(left).context("unknown left merge token")?;
            let right_id = *ids.get(right).context("unknown right merge token")?;
            joined.clear();
            joined.push_str(left);
            joined.push_str(right);
            let id = *ids.get(joined.as_str()).context("unknown merged token")?;
            ensure!(
                merges
                    .insert((left_id, right_id), Merge { rank, id })
                    .is_none(),
                "duplicate GPT-2 merge at rank {rank}"
            );
        }
        Ok(Self {
            pieces,
            special,
            byte_ids,
            merges,
            split: Regex::new(PRETOKENIZER)?,
            end_of_turn,
            template: string("tokenizer.chat_template")?.to_owned(),
        })
    }

    pub fn end_of_turn(&self) -> usize {
        self.end_of_turn
    }

    pub fn chat_template(&self) -> &str {
        &self.template
    }

    pub fn special_tokens(&self) -> impl Iterator<Item = (&str, usize)> {
        self.special.iter().map(|(text, id)| (text.as_str(), *id))
    }

    pub fn piece(&self, id: usize) -> Result<&[u8]> {
        self.pieces
            .get(id)
            .map(Vec::as_slice)
            .with_context(|| format!("unknown token ID {id}"))
    }

    pub fn decode(&self, ids: &[usize]) -> Result<String> {
        let mut bytes = Vec::new();
        for &id in ids {
            bytes.extend_from_slice(self.piece(id)?);
        }
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }

    pub fn encode(&self, text: &str, parse_special: bool) -> Result<Vec<usize>> {
        let mut ids = Vec::new();
        let mut start = 0;
        if parse_special {
            for (offset, _) in text.match_indices("<|") {
                if offset < start {
                    continue;
                }
                let rest = text.get(offset..).context("invalid special token offset")?;
                if let Some((special, id)) = self
                    .special
                    .iter()
                    .find(|(token, _)| rest.starts_with(token))
                {
                    self.encode_text(
                        text.get(start..offset).context("invalid text range")?,
                        &mut ids,
                    )?;
                    ids.push(*id);
                    start = offset + special.len();
                }
            }
        }
        self.encode_text(text.get(start..).context("invalid text offset")?, &mut ids)?;
        Ok(ids)
    }

    fn encode_text(&self, text: &str, ids: &mut Vec<usize>) -> Result<()> {
        let mut end = 0;
        for fragment in self.split.find_iter(text) {
            let fragment = fragment.context("Inkling 2 pre-tokenizer")?;
            ensure!(fragment.start() == end, "pre-tokenizer skipped input");
            self.encode_piece(fragment.as_str().as_bytes(), ids)?;
            end = fragment.end();
        }
        ensure!(end == text.len(), "pre-tokenizer skipped trailing input");
        Ok(())
    }

    fn encode_piece(&self, piece: &[u8], output: &mut Vec<usize>) -> Result<()> {
        if let [byte] = piece {
            output.extend(self.byte_ids.get(usize::from(*byte)).copied());
            return Ok(());
        }
        struct Symbol {
            id: usize,
            previous: Option<usize>,
            next: Option<usize>,
        }
        let mut symbols: Vec<_> = piece
            .iter()
            .enumerate()
            .map(|(index, &byte)| {
                Ok(Symbol {
                    id: *self
                        .byte_ids
                        .get(usize::from(byte))
                        .context("missing byte token")?,
                    previous: index.checked_sub(1),
                    next: (index + 1 < piece.len()).then_some(index + 1),
                })
            })
            .collect::<Result<_>>()?;
        let mut queue = BinaryHeap::new();
        let offer = |symbols: &[Symbol], queue: &mut BinaryHeap<_>, left: usize| {
            let first = symbols.get(left)?;
            let right = first.next?;
            let second = symbols.get(right)?;
            let merge = self.merges.get(&(first.id, second.id))?;
            queue.push(Reverse((
                merge.rank, left, right, first.id, second.id, merge.id,
            )));
            Some(())
        };
        for left in 0..symbols.len().saturating_sub(1) {
            offer(&symbols, &mut queue, left);
        }
        while let Some(Reverse((_, left, right, first_id, second_id, merged))) = queue.pop() {
            let first = symbols.get(left).context("left BPE symbol")?;
            let second = symbols.get(right).context("right BPE symbol")?;
            if first.next != Some(right) || first.id != first_id || second.id != second_id {
                continue;
            }
            let (previous, next) = (first.previous, second.next);
            let first = symbols.get_mut(left).context("left BPE symbol")?;
            first.id = merged;
            first.next = next;
            symbols.get_mut(right).context("right BPE symbol")?.next = None;
            if let Some(next) = next {
                symbols.get_mut(next).context("next BPE symbol")?.previous = Some(left);
            }
            if let Some(previous) = previous {
                offer(&symbols, &mut queue, previous);
            }
            offer(&symbols, &mut queue, left);
        }
        let mut cursor = (!symbols.is_empty()).then_some(0);
        while let Some(index) = cursor {
            let symbol = symbols.get(index).context("BPE output symbol")?;
            output.push(symbol.id);
            cursor = symbol.next;
        }
        Ok(())
    }
}
