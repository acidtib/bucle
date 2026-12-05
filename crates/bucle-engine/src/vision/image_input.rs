use std::{borrow::Cow, io::Cursor};

use anyhow::{Context, Result, ensure};
use image::{DynamicImage, ImageDecoder, ImageFormat, ImageReader};
use rayon::prelude::*;

use super::{CHANNELS, IMAGE_MEAN, IMAGE_STD, MAX_TOKENS, TOKEN_EDGE};

const MAX_DECODED_PIXELS: usize = 32 * 1024 * 1024;
const MAX_IMAGE_EDGE: usize = 65536;
const MAX_MODEL_PIXELS: usize = MAX_TOKENS * TOKEN_EDGE * TOKEN_EDGE;
const PRECISION_BITS: u32 = 22;
const ROUNDING_BIAS: i32 = 1 << (PRECISION_BITS - 1);

pub struct RgbImage {
    pub width: usize,
    pub height: usize,
    pub data: Vec<u8>,
}

pub struct Pixels {
    width: usize,
    height: usize,
    data: Vec<f32>,
}

impl Pixels {
    pub fn width(&self) -> usize {
        self.width
    }

    pub fn height(&self) -> usize {
        self.height
    }

    pub fn data(&self) -> &[f32] {
        &self.data
    }

    pub fn tokens(&self) -> usize {
        (self.width / TOKEN_EDGE) * (self.height / TOKEN_EDGE)
    }
}

pub fn decode(bytes: &[u8]) -> Result<RgbImage> {
    let reader = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .context("detect vision image format")?;
    ensure!(
        matches!(
            reader.format(),
            Some(ImageFormat::Png | ImageFormat::Jpeg | ImageFormat::WebP)
        ),
        "vision image must be PNG, JPEG or WebP"
    );
    let decoder = reader.into_decoder().context("read vision image header")?;
    let (width, height) = decoder.dimensions();
    let (width, height) = (width as usize, height as usize);
    check_input_size(width, height)?;
    let image = DynamicImage::from_decoder(decoder).context("decode vision image")?;
    let data = image.into_rgb8().into_raw();
    Ok(RgbImage {
        width,
        height,
        data,
    })
}

pub fn tokens(width: usize, height: usize) -> Result<usize> {
    let (_, _, width, height) = sizes(width, height)?;
    Ok((width / TOKEN_EDGE) * (height / TOKEN_EDGE))
}

pub fn preprocess(rgb: &RgbImage) -> Result<Pixels> {
    let (width, height, padded_width, padded_height) = sizes(rgb.width, rgb.height)?;
    ensure!(
        rgb.data.len() == rgb.width * rgb.height * CHANNELS,
        "expected {} RGB bytes for {}x{}, got {}",
        rgb.width * rgb.height * CHANNELS,
        rgb.width,
        rgb.height,
        rgb.data.len()
    );
    let source = resize(rgb, width, height);
    let mean = IMAGE_MEAN * 255.0;
    let std = IMAGE_STD * 255.0;
    let mut data = vec![(-1.0 - mean) / std; padded_width * padded_height * CHANNELS];
    data.par_chunks_mut(padded_width * CHANNELS)
        .zip(source.par_chunks_exact(width * CHANNELS))
        .for_each(|(dst, src)| {
            for (pixel, &value) in dst.iter_mut().zip(src) {
                *pixel = (f32::from(value) - mean) / std;
            }
        });
    Ok(Pixels {
        width: padded_width,
        height: padded_height,
        data,
    })
}

fn check_input_size(width: usize, height: usize) -> Result<()> {
    ensure!(
        width > 0 && height > 0,
        "vision image dimensions must be positive"
    );
    ensure!(
        width
            .checked_mul(height)
            .is_some_and(|area| area <= MAX_DECODED_PIXELS),
        "vision image {width}x{height} exceeds the {MAX_DECODED_PIXELS}-pixel decode cap"
    );
    ensure!(
        width <= MAX_IMAGE_EDGE && height <= MAX_IMAGE_EDGE,
        "vision image {width}x{height} exceeds the {MAX_IMAGE_EDGE}-pixel edge limit"
    );
    Ok(())
}

fn sizes(width: usize, height: usize) -> Result<(usize, usize, usize, usize)> {
    check_input_size(width, height)?;
    let padded_width = width.next_multiple_of(TOKEN_EDGE);
    let padded_height = height.next_multiple_of(TOKEN_EDGE);
    if padded_width * padded_height <= MAX_MODEL_PIXELS {
        return Ok((width, height, padded_width, padded_height));
    }
    let (width, height) = resize_size(width, height);
    Ok((width, height, width, height))
}

fn resize_size(width: usize, height: usize) -> (usize, usize) {
    let align = TOKEN_EDGE as f32;
    let width = width as f32;
    let height = height as f32;
    let round = |edge: f32| TOKEN_EDGE * ((edge / align).round() as usize).max(1);
    let (rounded_width, rounded_height) = (round(width), round(height));
    if rounded_width * rounded_height <= MAX_MODEL_PIXELS {
        return (rounded_width, rounded_height);
    }
    let beta = (height * width / MAX_MODEL_PIXELS as f32).sqrt();
    let floor = |edge: f32| TOKEN_EDGE * ((edge / beta / align).floor() as usize).max(1);
    (floor(width), floor(height))
}

fn bicubic_filter(distance: f64) -> f64 {
    let x = distance.abs();
    let a = -0.5;
    if x < 1.0 {
        ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * a
    } else {
        0.0
    }
}

fn coefficients(input: usize, output: usize) -> Vec<(usize, Vec<i32>)> {
    let scale = input as f64 / output as f64;
    let filter_scale = scale.max(1.0);
    let support = filter_scale * 2.0;
    let inverse = filter_scale.recip();
    (0..output)
        .map(|pixel| {
            let center = (pixel as f64 + 0.5) * scale;
            let start = (center - support + 0.5) as usize;
            let end = ((center + support + 0.5) as usize).min(input);
            let weights: Vec<_> = (start..end)
                .map(|x| bicubic_filter((x as f64 - center + 0.5) * inverse))
                .collect();
            let sum: f64 = weights.iter().sum();
            let fixed = weights
                .into_iter()
                .map(|weight| {
                    let weight = if sum != 0.0 { weight / sum } else { weight };
                    let bias = if weight < 0.0 { -0.5 } else { 0.5 };
                    (weight * f64::from(1 << PRECISION_BITS) + bias) as i32
                })
                .collect();
            (start, fixed)
        })
        .collect()
}

fn clip(accumulator: i32) -> u8 {
    (accumulator >> PRECISION_BITS).clamp(0, 255) as u8
}

fn resize(rgb: &RgbImage, width: usize, height: usize) -> Cow<'_, [u8]> {
    let stride = width * CHANNELS;
    let horizontal = if width == rgb.width {
        Cow::Borrowed(rgb.data.as_slice())
    } else {
        let weights = coefficients(rgb.width, width);
        let mut output = vec![0; rgb.height * stride];
        output
            .par_chunks_exact_mut(stride)
            .zip(rgb.data.par_chunks_exact(rgb.width * CHANNELS))
            .for_each(|(dst, src)| {
                for (pixel, (start, filter)) in
                    dst.as_chunks_mut::<CHANNELS>().0.iter_mut().zip(&weights)
                {
                    let mut sum = [ROUNDING_BIAS; CHANNELS];
                    for (value, &weight) in src
                        .as_chunks::<CHANNELS>()
                        .0
                        .iter()
                        .skip(*start)
                        .zip(filter)
                    {
                        for (accumulator, &channel) in sum.iter_mut().zip(value) {
                            *accumulator += i32::from(channel) * weight;
                        }
                    }
                    *pixel = sum.map(clip);
                }
            });
        Cow::Owned(output)
    };
    if height == rgb.height {
        return horizontal;
    }
    let weights = coefficients(rgb.height, height);
    let mut output = vec![0; height * stride];
    output
        .par_chunks_exact_mut(stride)
        .zip(weights)
        .for_each_init(
            || vec![ROUNDING_BIAS; stride],
            |sum, (dst, (start, filter))| {
                sum.fill(ROUNDING_BIAS);
                for (src, weight) in horizontal.chunks_exact(stride).skip(start).zip(filter) {
                    for (accumulator, &channel) in sum.iter_mut().zip(src) {
                        *accumulator += i32::from(channel) * weight;
                    }
                }
                for (channel, &accumulator) in dst.iter_mut().zip(sum.iter()) {
                    *channel = clip(accumulator);
                }
            },
        );
    Cow::Owned(output)
}

#[cfg(test)]
mod tests {
    use image::{ExtendedColorType, ImageEncoder, codecs::png::PngEncoder};

    use super::*;

    #[test]
    fn tiny_image_padding_and_normalization() {
        let image = RgbImage {
            width: 2,
            height: 1,
            data: vec![0, 127, 255, 255, 128, 0],
        };
        let pixels = preprocess(&image).unwrap();
        assert_eq!((pixels.width(), pixels.height()), (40, 40));
        assert_eq!(
            &pixels.data()[..6],
            &[-1.0, -1.0 / 255.0, 1.0, 1.0, 1.0 / 255.0, -1.0]
        );
        assert!(
            pixels.data()[6..]
                .iter()
                .all(|&value| value == -257.0 / 255.0)
        );
        assert_eq!(tokens(image.width, image.height).unwrap(), 1);
    }

    #[test]
    fn resize_size_at_token_cap() {
        assert_eq!(sizes(2560, 2560).unwrap(), (2560, 2560, 2560, 2560));
        assert_eq!(sizes(2561, 2561).unwrap(), (2560, 2560, 2560, 2560));
        assert_eq!(resize_size(5120, 2560), (3600, 1800));
        assert_eq!(resize_size(2560, 5120), (1800, 3600));
        assert_eq!(tokens(5120, 2560).unwrap(), 4050);
    }

    #[test]
    fn decode_rejects_garbage() {
        assert!(decode(b"not an image").is_err());
        assert!(decode(b"\x89PNG\r\n\x1a\n").is_err());
        assert!(tokens(0, 5).is_err());
        assert!(tokens(8192, 8192).is_err());
    }

    #[test]
    fn decode_drops_alpha() {
        let mut png = Vec::new();
        PngEncoder::new(&mut png)
            .write_image(&[11, 22, 33, 0], 1, 1, ExtendedColorType::Rgba8)
            .unwrap();
        let rgb = decode(&png).unwrap();
        assert_eq!((rgb.width, rgb.height, rgb.data), (1, 1, vec![11, 22, 33]));
    }
}
