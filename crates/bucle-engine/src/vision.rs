pub(crate) mod encoder;
mod image_input;
pub(crate) mod weights;

pub use image_input::{Pixels, RgbImage, decode, preprocess, tokens};
pub use weights::Projector;

use anyhow::{Result, ensure};

#[derive(Clone, Copy)]
pub struct ImageRows<'a> {
    pub position: usize,
    pub rows: &'a [f32],
}

impl ImageRows<'_> {
    pub fn tokens(&self, width: usize) -> usize {
        self.rows.len() / width
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn shifted(self, offset: usize) -> Self {
        Self {
            position: self.position + offset,
            rows: self.rows,
        }
    }

    pub(crate) fn within(&self, start: usize, len: usize, width: usize) -> Option<(usize, &[f32])> {
        let first = self.position.max(start);
        let end = (self.position + self.tokens(width)).min(start + len);
        if first >= end {
            return None;
        }
        let rows = self
            .rows
            .get((first - self.position) * width..(end - self.position) * width)?;
        Some((first - start, rows))
    }
}

pub(crate) fn check_image_rows(len: usize, width: usize, images: &[ImageRows]) -> Result<()> {
    let mut end = 0;
    for image in images {
        ensure!(
            !image.rows.is_empty() && image.rows.len().is_multiple_of(width),
            "image rows must be a positive multiple of the model width {width}"
        );
        ensure!(
            image.position >= end,
            "image spans must be sorted and must not overlap"
        );
        end = image.position + image.tokens(width);
        ensure!(
            end <= len,
            "image span ends at {end}, past the {len} prompt tokens"
        );
        ensure!(
            image.rows.iter().all(|value| value.is_finite()),
            "image rows must be finite"
        );
    }
    Ok(())
}

const CHANNELS: usize = 3;
const IMAGE_SIZE: usize = 640;
pub(crate) const PATCH: usize = 20;
pub(crate) const MERGE: usize = 2;
const TOKEN_EDGE: usize = PATCH * MERGE;
pub const MAX_TOKENS: usize = 4096;
pub(crate) const WIDTH: usize = 1024;
pub(crate) const FFN_WIDTH: usize = 4096;
pub(crate) const BLOCKS: usize = 23;
pub(crate) const HEADS: usize = 16;
pub(crate) const HEAD_WIDTH: usize = WIDTH / HEADS;
pub(crate) const OUTPUT_WIDTH: usize = 2304;
pub(crate) const POSITION_EDGE: usize = IMAGE_SIZE / PATCH;
pub(crate) const PATCH_WIDTH: usize = PATCH * PATCH * CHANNELS;
pub(crate) const MERGED_WIDTH: usize = WIDTH * MERGE * MERGE;
pub(crate) const NORM_EPSILON: f32 = 1e-5;
const IMAGE_MEAN: f32 = 0.5;
const IMAGE_STD: f32 = 0.5;

#[cfg(test)]
mod tests {
    use super::*;
    use std::{path::Path, time::Instant};

    #[test]
    #[ignore = "requires compare-output/mmproj"]
    fn load_and_encode() {
        let directory = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../compare-output/mmproj");
        for file in [
            "mmproj-F32.gguf",
            "mmproj-F16.gguf",
            "mmproj-Inkling-2-Mini-Q8_0.gguf",
        ] {
            let model = Projector::load(directory.join(file)).unwrap();
            assert_eq!(model.output_width(), OUTPUT_WIDTH);
            assert!(model.check_output_width(OUTPUT_WIDTH).is_ok());
            assert!(model.check_output_width(OUTPUT_WIDTH - 1).is_err());
            for (width, height) in [(40, 40), (80, 120)] {
                check_encoding(&model, width, height);
            }
            if file == "mmproj-F32.gguf" {
                check_encoding(&model, 640, 640);
            }
        }
    }

    fn check_encoding(model: &Projector, width: usize, height: usize) {
        let rgb = RgbImage {
            width,
            height,
            data: (0..width * height * CHANNELS)
                .map(|index| (index.wrapping_mul(37) ^ (index >> 3)) as u8)
                .collect(),
        };
        let pixels = preprocess(&rgb).unwrap();
        let start = Instant::now();
        let embeddings = model.encode(&pixels);
        eprintln!("vision {width}x{height}: {:?}", start.elapsed());
        assert_eq!(
            embeddings.len(),
            tokens(width, height).unwrap() * model.output_width()
        );
        assert!(embeddings.iter().all(|value| value.is_finite()));
    }
}
