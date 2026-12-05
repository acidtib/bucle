use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use bucle_engine::vision::{ImageRows, Pixels};
use sha2::{Digest, Sha256};

pub const PLACEHOLDER: &str = "<|unused_200054|>";
const IMAGE_KEY: u64 = 1 << 63;

#[derive(Clone)]
pub struct PromptImage {
    rows: Arc<[f32]>,
    width: usize,
    tokens: usize,
    hash: u64,
}

impl PromptImage {
    pub fn new(pixels: &Pixels, rows: Vec<f32>, width: usize) -> Result<Self> {
        ensure!(
            width > 0 && !rows.is_empty() && rows.len().is_multiple_of(width),
            "image embeddings must be a positive multiple of the model width {width}"
        );
        let mut hasher = Sha256::new();
        hasher.update((pixels.width() as u64).to_le_bytes());
        hasher.update((pixels.height() as u64).to_le_bytes());
        for value in pixels.data() {
            hasher.update(value.to_le_bytes());
        }
        let digest = hasher.finalize();
        let hash = digest
            .first_chunk::<8>()
            .map(|bytes| u64::from_le_bytes(*bytes))
            .context("SHA-256 digest is too short")?;
        Ok(Self {
            tokens: rows.len() / width,
            rows: rows.into(),
            width,
            hash,
        })
    }

    pub fn tokens(&self) -> usize {
        self.tokens
    }

    fn key(&self, index: usize) -> u64 {
        IMAGE_KEY | (self.hash.wrapping_add(index as u64) & !IMAGE_KEY)
    }
}

#[derive(Clone, Default)]
pub struct Expanded {
    pub ids: Vec<usize>,
    pub keys: Vec<u64>,
    spans: Vec<(usize, PromptImage)>,
}

impl Expanded {
    pub fn text(ids: Vec<usize>) -> Self {
        Self {
            keys: ids.iter().map(|&id| id as u64).collect(),
            ids,
            spans: Vec::new(),
        }
    }

    pub fn expand(ids: &[usize], placeholder: usize, images: &[PromptImage]) -> Result<Self> {
        let found = ids.iter().filter(|&&id| id == placeholder).count();
        ensure!(
            found == images.len(),
            "the prompt has {found} image placeholders for {} images",
            images.len()
        );
        let mut expanded = Self::default();
        let mut images = images.iter();
        for &id in ids {
            if id != placeholder {
                expanded.ids.push(id);
                expanded.keys.push(id as u64);
                continue;
            }
            let image = images.next().context("missing image for a placeholder")?;
            expanded.spans.push((expanded.ids.len(), image.clone()));
            for index in 0..image.tokens {
                expanded.ids.push(placeholder);
                expanded.keys.push(image.key(index));
            }
        }
        Ok(expanded)
    }

    pub fn first_image(&self) -> Option<usize> {
        self.spans.first().map(|(position, _)| *position)
    }

    pub fn rows_from(&self, start: usize) -> Vec<ImageRows<'_>> {
        self.spans
            .iter()
            .filter_map(|(position, image)| {
                let end = position + image.tokens;
                if end <= start {
                    return None;
                }
                let first = (*position).max(start);
                let rows = image.rows.get((first - position) * image.width..)?;
                Some(ImageRows {
                    position: first - start,
                    rows,
                })
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bucle_engine::vision::{RgbImage, preprocess};

    const WIDTH: usize = 4;
    const PLACE: usize = 9;

    fn image(seed: u8, tokens: usize) -> PromptImage {
        let pixels = preprocess(&RgbImage {
            width: 40,
            height: 40,
            data: vec![seed; 40 * 40 * 3],
        })
        .unwrap();
        let rows = (0..tokens * WIDTH).map(|value| value as f32).collect();
        PromptImage::new(&pixels, rows, WIDTH).unwrap()
    }

    #[test]
    fn expands_each_placeholder_to_its_image_tokens() {
        let (a, b) = (image(1, 2), image(2, 3));
        let expanded = Expanded::expand(&[1, PLACE, 2, PLACE, 3], PLACE, &[a, b]).unwrap();
        assert_eq!(expanded.ids, [1, PLACE, PLACE, 2, PLACE, PLACE, PLACE, 3]);
        assert_eq!(expanded.keys.len(), expanded.ids.len());
        assert_eq!(expanded.keys[0], 1);
        assert_eq!(expanded.keys[3], 2);
        assert!(expanded.keys[1] >= IMAGE_KEY && expanded.keys[1] != expanded.keys[2]);
        assert_eq!(expanded.first_image(), Some(1));
        let rows = expanded.rows_from(0);
        assert_eq!(rows.len(), 2);
        assert_eq!((rows[0].position, rows[0].rows.len()), (1, 2 * WIDTH));
        assert_eq!((rows[1].position, rows[1].rows.len()), (4, 3 * WIDTH));
    }

    #[test]
    fn placeholder_count_must_match_images() {
        assert!(Expanded::expand(&[1, PLACE], PLACE, &[]).is_err());
        assert!(Expanded::expand(&[1, 2], PLACE, &[image(1, 1)]).is_err());
        assert!(PromptImage::new(&preprocess_tiny(), vec![0.0; WIDTH + 1], WIDTH).is_err());
    }

    fn preprocess_tiny() -> Pixels {
        preprocess(&RgbImage {
            width: 1,
            height: 1,
            data: vec![0; 3],
        })
        .unwrap()
    }

    #[test]
    fn keys_depend_on_the_image_not_only_its_length() {
        let same = Expanded::expand(&[1, PLACE, 2], PLACE, &[image(1, 2)]).unwrap();
        let again = Expanded::expand(&[1, PLACE, 2], PLACE, &[image(1, 2)]).unwrap();
        let other = Expanded::expand(&[1, PLACE, 2], PLACE, &[image(2, 2)]).unwrap();
        assert_eq!(same.ids, other.ids);
        assert_eq!(same.keys, again.keys);
        assert_ne!(same.keys[1], other.keys[1]);
        assert_ne!(same.keys[2], other.keys[2]);
    }

    #[test]
    fn rows_from_clips_spans_before_the_start() {
        let expanded =
            Expanded::expand(&[1, PLACE, 2, PLACE], PLACE, &[image(1, 3), image(2, 2)]).unwrap();
        let rows = expanded.rows_from(2);
        assert_eq!(rows.len(), 2);
        assert_eq!((rows[0].position, rows[0].rows.len()), (0, 2 * WIDTH));
        assert_eq!(rows[0].rows[0], WIDTH as f32);
        assert_eq!((rows[1].position, rows[1].rows.len()), (3, 2 * WIDTH));
        assert!(expanded.rows_from(7).is_empty());
        assert!(Expanded::text(vec![1, 2]).rows_from(0).is_empty());
    }
}
