use std::sync::Arc;

use anyhow::{Context, Result, bail, ensure};
use bucle_engine::vision::{ImageRows, Pixels};
use sha2::{Digest, Sha256};

pub const PLACEHOLDER: &str = "<|unused_200054|>";
const IMAGE_KEY: u64 = 1 << 63;

#[derive(Clone)]
enum Content {
    Rows(Arc<[f32]>),
    Pixels(Arc<Pixels>),
}

#[derive(Clone)]
pub struct PromptImage {
    content: Content,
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
        Ok(Self {
            tokens: rows.len() / width,
            content: Content::Rows(rows.into()),
            width,
            hash: pixel_hash(pixels)?,
        })
    }

    pub fn pending(pixels: Pixels, width: usize) -> Result<Self> {
        let tokens = pixels.tokens();
        ensure!(
            width > 0 && tokens > 0,
            "image must have tokens and the model a width"
        );
        Ok(Self {
            hash: pixel_hash(&pixels)?,
            content: Content::Pixels(Arc::new(pixels)),
            width,
            tokens,
        })
    }

    pub fn tokens(&self) -> usize {
        self.tokens
    }

    fn key(&self, index: usize) -> u64 {
        IMAGE_KEY | (self.hash.wrapping_add(index as u64) & !IMAGE_KEY)
    }

    fn encode(&mut self, encode: &mut impl FnMut(&Pixels) -> Result<Vec<f32>>) -> Result<()> {
        let Content::Pixels(pixels) = &self.content else {
            return Ok(());
        };
        let rows = encode(pixels)?;
        ensure!(
            Some(rows.len()) == self.tokens.checked_mul(self.width),
            "the vision encoder returned {} values for {} image tokens of width {}",
            rows.len(),
            self.tokens,
            self.width
        );
        self.content = Content::Rows(rows.into());
        Ok(())
    }
}

fn pixel_hash(pixels: &Pixels) -> Result<u64> {
    let mut hasher = Sha256::new();
    hasher.update((pixels.width() as u64).to_le_bytes());
    hasher.update((pixels.height() as u64).to_le_bytes());
    for value in pixels.data() {
        hasher.update(value.to_le_bytes());
    }
    let digest = hasher.finalize();
    digest
        .first_chunk::<8>()
        .map(|bytes| u64::from_le_bytes(*bytes))
        .context("SHA-256 digest is too short")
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

    pub fn image_tokens(&self) -> usize {
        self.spans.iter().map(|(_, image)| image.tokens).sum()
    }

    pub fn pending_from(&self, start: usize) -> usize {
        self.spans
            .iter()
            .filter(|(position, image)| {
                position + image.tokens > start && matches!(image.content, Content::Pixels(_))
            })
            .count()
    }

    pub fn encode_from(
        &mut self,
        start: usize,
        mut encode: impl FnMut(&Pixels) -> Result<Vec<f32>>,
    ) -> Result<()> {
        for (position, image) in &mut self.spans {
            if *position + image.tokens > start {
                image.encode(&mut encode)?;
            }
        }
        Ok(())
    }

    pub fn rows_from(&self, start: usize) -> Result<Vec<ImageRows<'_>>> {
        let mut spans = Vec::new();
        for (position, image) in &self.spans {
            let end = position + image.tokens;
            if end <= start {
                continue;
            }
            let Content::Rows(rows) = &image.content else {
                bail!("image at position {position} was not encoded");
            };
            let first = (*position).max(start);
            let rows = rows
                .get((first - position) * image.width..)
                .context("image rows are shorter than the image")?;
            spans.push(ImageRows {
                position: first - start,
                rows,
            });
        }
        Ok(spans)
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
        let rows = expanded.rows_from(0).unwrap();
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
        let rows = expanded.rows_from(2).unwrap();
        assert_eq!(rows.len(), 2);
        assert_eq!((rows[0].position, rows[0].rows.len()), (0, 2 * WIDTH));
        assert_eq!(rows[0].rows[0], WIDTH as f32);
        assert_eq!((rows[1].position, rows[1].rows.len()), (3, 2 * WIDTH));
        assert!(expanded.rows_from(7).unwrap().is_empty());
        assert!(Expanded::text(vec![1, 2]).rows_from(0).unwrap().is_empty());
    }

    #[test]
    fn pending_images_encode_only_past_the_reused_prefix() {
        let pixels = |seed: u8| {
            preprocess(&RgbImage {
                width: 60,
                height: 30,
                data: vec![seed; 60 * 30 * 3],
            })
            .unwrap()
        };
        let first = PromptImage::pending(pixels(1), WIDTH).unwrap();
        let second = PromptImage::pending(pixels(2), WIDTH).unwrap();
        let tokens = first.tokens();
        assert_eq!(tokens, pixels(1).tokens());
        assert_eq!(
            first.key(0),
            PromptImage::new(&pixels(1), vec![0.0; tokens * WIDTH], WIDTH)
                .unwrap()
                .key(0)
        );
        let mut expanded =
            Expanded::expand(&[1, PLACE, 2, PLACE, 3], PLACE, &[first, second]).unwrap();
        assert_eq!(expanded.image_tokens(), 2 * tokens);
        assert!(expanded.rows_from(0).is_err());
        let second_start = 2 + tokens;
        assert_eq!(expanded.pending_from(0), 2);
        assert_eq!(expanded.pending_from(second_start), 1);
        let mut seen = Vec::new();
        expanded
            .encode_from(second_start, |pixels| {
                seen.push(pixels.data()[0]);
                Ok(vec![7.0; pixels.tokens() * WIDTH])
            })
            .unwrap();
        assert_eq!(seen.len(), 1);
        assert_eq!(expanded.pending_from(second_start), 0);
        assert_eq!(expanded.pending_from(0), 1);
        let rows = expanded.rows_from(second_start).unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!((rows[0].position, rows[0].rows.len()), (0, tokens * WIDTH));
        assert!(expanded.rows_from(0).is_err());
        assert!(expanded.encode_from(0, |_| Ok(vec![0.0; WIDTH])).is_err());
    }
}
