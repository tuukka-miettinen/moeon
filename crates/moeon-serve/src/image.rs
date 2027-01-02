//! Local data only. Image decoding runs on the blocking pool with its own
//! bounded cache, independently of text tokenization and the HIP worker.
use anyhow::{Context, Result, bail, ensure};
use base64::{
    Engine as _,
    engine::general_purpose::{STANDARD, STANDARD_NO_PAD},
};
use image::{DynamicImage, ImageDecoder, ImageReader, Limits, metadata::Orientation};
use moeon_core::engine::{BetweenLayers, Embedding, Engine, ImageFormat, ImageGrid, Patches};
use serde_json::Value;
use std::{
    collections::VecDeque,
    io::Cursor,
    sync::{Arc, Mutex, OnceLock},
};

const WIDTH: usize = 3072;
const MAX_INPUT: usize = 10 << 20;
const MAX_PIXELS: u64 = 16_777_216;
const MAX_CACHE: usize = 256 << 20;
const MAX_IMAGES: usize = 16;
const MAX_TOKENS: usize = 8192;

pub(crate) fn is_image(part: &Value) -> bool {
    matches!(
        part["type"].as_str(),
        Some("image_url" | "input_image" | "image")
    )
}

fn bytes(part: &Value) -> Result<(Vec<u8>, image::ImageFormat)> {
    let source = &part["source"];
    let url = ["image_url", "image", "url"]
        .into_iter()
        .find_map(|k| part[k].as_str().or_else(|| part[k]["url"].as_str()));
    let (kind, encoded) = if let Some(url) = url {
        let (prefix, data) = url
            .strip_prefix("data:")
            .and_then(|s| s.split_once(','))
            .context("use a base64 image data URL, remote URLs and files are disabled")?;
        (
            prefix
                .strip_suffix(";base64")
                .context("image data URL must be base64")?,
            data,
        )
    } else if source["type"] == "base64" {
        (
            source["media_type"]
                .as_str()
                .context("missing image media_type")?,
            source["data"]
                .as_str()
                .context("missing base64 image data")?,
        )
    } else if part["type"] == "image" && part["data"].is_string() {
        (
            part["mimeType"]
                .as_str()
                .context("missing image mimeType")?,
            part["data"].as_str().unwrap(),
        )
    } else {
        bail!("missing inline image data")
    };
    let format = match kind {
        "image/png" => image::ImageFormat::Png,
        "image/jpeg" | "image/jpg" => image::ImageFormat::Jpeg,
        "image/webp" => image::ImageFormat::WebP,
        _ => bail!("only JPEG, PNG and WebP images are supported"),
    };
    ensure!(
        !encoded.is_empty() && encoded.len() <= MAX_INPUT.div_ceil(3) * 4,
        "image is empty or over 10 MiB"
    );
    let raw = STANDARD
        .decode(encoded)
        .or_else(|_| STANDARD_NO_PAD.decode(encoded))
        .context("invalid base64 image")?;
    ensure!(raw.len() <= MAX_INPUT, "image exceeds 10 MiB");
    ensure!(
        image::guess_format(&raw).ok() == Some(format),
        "image data does not match media type"
    );
    Ok((raw, format))
}

fn decoder(data: &[u8], kind: image::ImageFormat) -> Result<(impl ImageDecoder + '_, Orientation)> {
    let mut reader = ImageReader::with_format(Cursor::new(data), kind);
    let mut limits = Limits::default();
    limits.max_image_width = Some(16384);
    limits.max_image_height = Some(16384);
    limits.max_alloc = Some(192 << 20);
    reader.limits(limits);
    let mut decoder = reader
        .into_decoder()
        .context("invalid or oversized image header")?;
    let (w, h) = decoder.dimensions();
    ensure!(
        w != 0 && h != 0 && u64::from(w) * u64::from(h) <= MAX_PIXELS,
        "image exceeds 16 megapixels"
    );
    let orientation = decoder.orientation().context("invalid image orientation")?;
    Ok((decoder, orientation))
}

fn oriented_grid((w, h): (u32, u32), orientation: Orientation) -> ImageGrid {
    use Orientation::*;
    let (w, h) = match orientation {
        Rotate90 | Rotate270 | Rotate90FlipH | Rotate270FlipH => (h, w),
        _ => (w, h),
    };
    ImageGrid::new(w as usize, h as usize)
}

struct Input {
    raw: Vec<u8>,
    kind: image::ImageFormat,
    native: ImageGrid,
}

fn decode(input: &Input, grid: ImageGrid, format: ImageFormat) -> Result<Patches> {
    let (decoder, orientation) = decoder(&input.raw, input.kind)?;
    let mut pixels = DynamicImage::from_decoder(decoder).context("cannot decode image")?;
    pixels.apply_orientation(orientation);
    let w = pixels.width() as usize;
    let h = pixels.height() as usize;
    ensure!(
        ImageGrid::new(w, h) == input.native,
        "image dimensions changed during decode"
    );
    let rgb = opaque(pixels);
    format.patches_for(&rgb, grid)
}

fn opaque(pixels: DynamicImage) -> Vec<u8> {
    let (w, h) = (pixels.width() as usize, pixels.height() as usize);
    if pixels.color().has_alpha() {
        let rgba = pixels.into_rgba8();
        let mut out = Vec::with_capacity(w * h * 3);
        for p in rgba.pixels() {
            let alpha = p[3] as u32;
            for k in 0..3 {
                out.push(((p[k] as u32 * alpha + 255 * (255 - alpha) + 127) / 255) as u8);
            }
        }
        out
    } else {
        pixels.into_rgb8().into_raw()
    }
}
pub(crate) struct Picture {
    pub key: u32,
    pub tokens: usize,
    patches: Mutex<Option<Patches>>,
    output: OnceLock<Vec<f32>>,
}

// Group small pictures that would spend most of their time waiting
// for the same weights. A large image already hides the transfers.
// Bound activations to 32 MiB for each group of small pictures.
pub(crate) fn pending(images: &[Placement], cache_hit: usize) -> Vec<Vec<&Picture>> {
    const SMALL: usize = 320;
    const GROUP: usize = 1024;
    let mut groups = Vec::<Vec<_>>::new();
    let mut seen = Vec::new();
    let mut left = 0;
    for p in images {
        if p.ready(cache_hit) || seen.contains(&p.picture.key) {
            continue;
        }
        seen.push(p.picture.key);
        let positions = p.picture.tokens + 1;
        if positions > SMALL || positions > left {
            groups.push(Vec::new());
            left = if positions > SMALL { positions } else { GROUP };
        }
        groups.last_mut().unwrap().push(p.picture.as_ref());
        left -= positions;
    }
    groups
}

// Only the GPU worker projects pictures. A nested request cannot
// wait for an in-flight projection on that same worker.
pub(crate) fn prepare(
    model: &mut Engine,
    pictures: &[&Picture],
    hook: Option<&mut dyn BetweenLayers>,
) -> Result<()> {
    let mut pending = pictures
        .iter()
        .map(|p| {
            p.patches
                .try_lock()
                .map_err(|_| anyhow::anyhow!("image projection in progress"))
        })
        .collect::<Result<Vec<_>>>()?;
    let images = pending
        .iter()
        .map(|g| g.as_ref().context("missing image patches"))
        .collect::<Result<Vec<_>>>()?;
    let batch = model.project_images_with(&images, hook)?;
    ensure!(
        batch.len() == pictures.len(),
        "projector returned an invalid batch"
    );
    for ((p, patches), rows) in pictures.iter().zip(&mut pending).zip(batch) {
        ensure!(
            rows.len() == p.tokens * WIDTH,
            "projector returned an invalid shape"
        );
        ensure!(p.output.set(rows).is_ok(), "image was already projected");
        **patches = None;
    }
    Ok(())
}

pub(crate) struct Placement {
    pub start: usize,
    pub picture: Arc<Picture>,
}
impl std::fmt::Debug for Placement {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Placement")
            .field("start", &self.start)
            .field("tokens", &self.picture.tokens)
            .finish()
    }
}
impl Placement {
    pub fn ready(&self, cache_hit: usize) -> bool {
        self.start + self.picture.tokens <= cache_hit || self.picture.output.get().is_some()
    }
    pub fn slice(&self, from: usize, to: usize, base: usize) -> Result<Option<Embedding<'_>>> {
        let start = from.max(self.start);
        let end = to.min(self.start + self.picture.tokens);
        if start >= end {
            return Ok(None);
        }
        let values = self
            .picture
            .output
            .get()
            .context("missing projected image")?;
        let data = &values[(start - self.start) * WIDTH..(end - self.start) * WIDTH];
        Ok(Some(Embedding {
            offset: base + (start - from),
            data,
        }))
    }
}

struct Entry {
    input: Input,
    grid: ImageGrid,
    picture: Arc<Picture>,
    charge: usize,
}
pub(crate) struct Album {
    format: ImageFormat,
    entries: VecDeque<Entry>,
    used: usize,
    next: u32,
}

impl Album {
    pub fn new(format: ImageFormat) -> Self {
        Self {
            format,
            entries: VecDeque::new(),
            used: 0,
            next: 1 << 31,
        }
    }

    fn inspect(&self, part: &Value) -> Result<Input> {
        let (raw, kind) = bytes(part)?;
        let native = if let Some(hit) = self.entries.iter().find(|e| e.input.raw == raw) {
            hit.input.native
        } else {
            let (decoder, orientation) = decoder(&raw, kind)?;
            oriented_grid(decoder.dimensions(), orientation)
        };
        Ok(Input { raw, kind, native })
    }

    fn get(&mut self, input: Input, limit: usize) -> Result<Arc<Picture>> {
        let grid = input.native.fit(limit)?;
        // A resolution change needs both a new projection and a new prefix key.
        if let Some(i) = self
            .entries
            .iter()
            .position(|e| e.grid == grid && e.input.raw == input.raw)
        {
            let hit = self.entries.remove(i).unwrap();
            let picture = hit.picture.clone();
            self.entries.push_back(hit);
            return Ok(picture);
        }
        let patches = decode(&input, grid, self.format)?;
        let tokens = patches.tokens();
        // One projected row is larger than its four input patches. The
        // new embedding replaces the patches on the single GPU worker.
        let charge = input.raw.len() + tokens * WIDTH * 4;
        while self.used + charge > MAX_CACHE || self.entries.len() >= 64 {
            let at = self
                .entries
                .iter()
                .position(|e| Arc::strong_count(&e.picture) == 1)
                .context("image budget is in use, try again after active requests finish")?;
            self.used -= self.entries.remove(at).unwrap().charge;
        }
        // Never reuse a key after eviction. A prefix can outlive its image.
        let key = self.next;
        self.next = self
            .next
            .checked_add(1)
            .context("image identifier limit reached")?;
        let picture = Arc::new(Picture {
            key,
            tokens,
            patches: Mutex::new(Some(patches)),
            output: OnceLock::new(),
        });
        self.entries.push_back(Entry {
            input,
            grid,
            picture: picture.clone(),
            charge,
        });
        self.used += charge;
        Ok(picture)
    }
}

// Reserve the native size of small images first. Share the remaining
// positions evenly among larger images, independent of message order.
fn image_limit(mut sizes: Vec<usize>) -> usize {
    sizes.sort_unstable();
    let mut remaining = MAX_TOKENS;
    for (i, &size) in sizes.iter().enumerate() {
        let share = remaining / (sizes.len() - i);
        if size > share {
            return share;
        }
        remaining -= size;
    }
    MAX_TOKENS
}

fn parts(body: &Value) -> Result<Vec<&Value>> {
    let mut parts = Vec::new();
    for m in body["messages"].as_array().context("missing messages")? {
        let Some(content) = m["content"].as_array() else {
            continue;
        };
        for part in content.iter().filter(|v| is_image(v)) {
            ensure!(
                matches!(m["role"].as_str(), Some("user" | "tool")),
                "images require a user or tool message"
            );
            ensure!(parts.len() < MAX_IMAGES, "at most 16 images per request");
            parts.push(part);
        }
    }
    Ok(parts)
}

pub(crate) fn collect(
    body: &Value,
    album: Option<&Mutex<Album>>,
) -> Result<VecDeque<Arc<Picture>>> {
    let parts = parts(body)?;
    if parts.is_empty() {
        return Ok(VecDeque::new());
    }
    let cache = album.context("image input disabled, start the server with --mmproj FILE")?;
    // Plan from headers. Decode only one image at a time and resample once.
    let inputs = parts
        .into_iter()
        .map(|part| cache.lock().unwrap().inspect(part))
        .collect::<Result<Vec<_>>>()?;
    let limit = image_limit(
        inputs
            .iter()
            .map(|input| input.native.positions())
            .collect(),
    );
    inputs
        .into_iter()
        .map(|input| cache.lock().unwrap().get(input, limit))
        .collect()
}

// Two-by-two 16px patches per image token. Match the encoder's
// whole-cell rounding, then share the request budget across screenshots.
fn qwen_grid(w: u32, h: u32, limit: usize) -> Result<(usize, usize)> {
    ensure!(
        w.min(h) > 0 && w.max(h) <= 200 * w.min(h),
        "unsupported Qwen4 image aspect ratio"
    );
    let (x, y) = (w as f64 / 32., h as f64 / 32.);
    let (a, b) = (
        x.round_ties_even().max(1.) as usize,
        y.round_ties_even().max(1.) as usize,
    );
    if a * b > limit {
        let scale = (limit as f64 / (x * y)).sqrt();
        let cols = ((x * scale).floor() as usize).clamp(1, limit);
        Ok((cols, ((y * scale).floor() as usize).clamp(1, limit / cols)))
    } else if a * b < 64 {
        let scale = (64. / (x * y)).sqrt();
        Ok(((x * scale).ceil() as usize, (y * scale).ceil() as usize))
    } else {
        Ok((a, b))
    }
}

pub(crate) fn qwen_images(
    body: &Value,
    vision: bool,
) -> Result<VecDeque<moeon_core::flash::qwen4::Image>> {
    use moeon_core::flash::qwen4::{Image, MAX_CELLS, MAX_VISUAL_TOKENS};
    const _: () = assert!(MAX_VISUAL_TOKENS == MAX_TOKENS);
    let list = parts(body)?;
    ensure!(
        list.is_empty() || vision,
        "image input disabled, start Qwen4 with --mmproj FILE"
    );
    let mut inputs = Vec::new();
    let mut sizes = Vec::new();
    for part in list {
        let (raw, kind) = bytes(part)?;
        let (w, h) = decoder(&raw, kind)?.0.dimensions();
        let (a, b) = qwen_grid(w, h, MAX_CELLS)?;
        sizes.push(a * b);
        inputs.push((raw, kind));
    }
    let limit = image_limit(sizes).min(MAX_CELLS);
    inputs
        .into_iter()
        .map(|(raw, kind)| {
            let (decoder, orientation) = decoder(&raw, kind)?;
            let mut pixels = DynamicImage::from_decoder(decoder).context("cannot decode image")?;
            pixels.apply_orientation(orientation);
            let (w, h) = (pixels.width(), pixels.height());
            let (cols, rows) = qwen_grid(w, h, limit)?;
            let rgb = image::RgbImage::from_raw(w, h, opaque(pixels))
                .context("invalid image dimensions")?;
            let dst = image::imageops::resize(
                &rgb,
                (cols * 32) as u32,
                (rows * 32) as u32,
                image::imageops::FilterType::CatmullRom,
            );
            Image::new(0, cols, rows, dst.into_raw())
        })
        .collect()
}

#[cfg(test)]
mod tests {
    #[test]
    fn qwen_grid_matches_cells_and_request_budget() {
        assert_eq!(qwen_grid(1920, 1080, 4096).unwrap(), (60, 34));
        assert_eq!(qwen_grid(4000, 3000, 4096).unwrap(), (73, 55));
        assert_eq!(qwen_grid(10, 10, 4096).unwrap(), (8, 8));
        assert!(qwen_grid(2010, 10, 4096).is_err());
        let limit = image_limit(vec![4096; 16]);
        for (w, h) in [(4000, 3000), (3840, 2160), (8000, 40), (40, 8000)] {
            let (cols, rows) = qwen_grid(w, h, limit).unwrap();
            assert!(cols * rows * 16 <= 8192);
        }
    }

    use super::*;
    use serde_json::json;

    #[test]
    fn image_budget_preserves_small_pictures_and_counts_repeated_images() -> Result<()> {
        let square = ImageGrid::new(1540, 1540);
        assert_eq!(image_limit(vec![3080, 3080, 2032]), MAX_TOKENS);
        assert_eq!(
            image_limit(vec![3080, 72, 3080, 3080]),
            (MAX_TOKENS - 72) / 3
        );
        assert_eq!(
            image_limit(vec![3080, 3080, 3080, 72]),
            (MAX_TOKENS - 72) / 3
        );
        for count in 1..=MAX_IMAGES {
            let limit = image_limit(vec![square.positions(); count]);
            let sized = square.fit(limit)?;
            assert!(sized.positions() * count <= MAX_TOKENS);
            assert_eq!(sized == square, count <= 2);
            if count == 4 {
                assert_eq!(sized.positions() * count, 7920);
            }
        }
        Ok(())
    }

    #[test]
    fn orientation_changes_the_number_of_row_breaks() {
        use Orientation::*;
        for orientation in [Rotate90, Rotate270, Rotate90FlipH, Rotate270FlipH] {
            assert_eq!(oriented_grid((112, 56), orientation).positions(), 12);
        }
        for orientation in [NoTransforms, FlipHorizontal, FlipVertical, Rotate180] {
            assert_eq!(oriented_grid((112, 56), orientation).positions(), 10);
        }
    }

    #[test]
    fn image_count_is_checked_across_messages_before_decoding() {
        let parts = vec![json!({"type": "image"}); MAX_IMAGES];
        let b = json!({"messages": [
            {"role": "user", "content": parts},
            {"role": "tool", "content": [{"type": "input_image"}]}
        ]});
        assert_eq!(
            collect(&b, None).err().unwrap().to_string(),
            "at most 16 images per request"
        );
    }

    #[test]
    fn inline_only_and_no_content_type_confusion() {
        for url in [
            "file:///tmp/test.png",
            "http://localhost/",
            "https://example.com/image.jpg",
            "data:image/svg+xml;base64,YQ==",
            "data:image/png;base64,abc!",
            "data:image/jpeg;base64,iVBORw0KGgo=",
        ] {
            assert!(bytes(&json!({"image_url":{"url":url}})).is_err());
        }
        for part in [
            json!({"image_url":{"url":"data:image/png;base64,iVBORw0KGgo="}}),
            json!({"image_url":"data:image/png;base64,iVBORw0KGgo"}),
            json!({"type":"image","source":{"type":"base64","media_type":"image/png","data":"iVBORw0KGgo="}}),
            json!({"type":"image","mimeType":"image/png","data":"iVBORw0KGgo="}),
        ] {
            assert_eq!(bytes(&part).unwrap().1, image::ImageFormat::Png);
        }
    }
    #[test]
    fn disabled_or_wrong_role_is_rejected_before_decode() {
        for role in ["user", "system", "assistant", "tool"] {
            let b = json!({"messages":[{"role":role,"content":[{"type":"input_image"}]}]});
            assert!(collect(&b, None).is_err());
        }
        assert!(
            collect(&json!({"messages":[{"content":"hi"}]}), None)
                .unwrap()
                .is_empty()
        );
    }
    #[test]
    fn image_groups_skip_hits_and_keep_large_pictures_separate() {
        let pic = |key, tokens| {
            Arc::new(Picture {
                key,
                tokens,
                patches: Mutex::new(None),
                output: OnceLock::new(),
            })
        };
        let small = pic(1, 63);
        let images = [
            small.clone(),
            pic(2, 255),
            small.clone(),
            small,
            pic(3, 1100),
            pic(4, 255),
            pic(5, 255),
            pic(6, 255),
            pic(7, 255),
            pic(8, 63),
            pic(9, 31),
        ]
        .into_iter()
        .enumerate()
        .map(|(i, picture)| Placement {
            start: i * 1500,
            picture,
        })
        .collect::<Vec<_>>();
        images[10].picture.output.set(vec![]).unwrap();
        let groups = pending(&images, 63)
            .into_iter()
            .map(|g| g.iter().map(|p| p.key).collect::<Vec<_>>())
            .collect::<Vec<_>>();
        assert_eq!(groups, [vec![2, 1], vec![3], vec![4, 5, 6, 7], vec![8]]);
    }

    #[test]
    fn pending_projection_needs_a_complete_prefix() {
        let picture = Arc::new(Picture {
            key: 1 << 31,
            tokens: 5,
            patches: Mutex::new(None),
            output: OnceLock::new(),
        });
        let p = Placement { start: 7, picture };
        let _held = p.picture.patches.lock().unwrap();
        assert!(!p.ready(0));
        assert!(!p.ready(11));
        assert!(p.ready(12));
        p.picture.output.set(vec![1.; 5 * WIDTH]).unwrap();
        assert!(p.ready(0));
    }

    #[test]
    fn partial_image_at_a_packed_batch_boundary() -> Result<()> {
        let rows = vec![1.; WIDTH * 5];
        let picture = Arc::new(Picture {
            key: 1 << 31,
            tokens: 5,
            patches: Mutex::new(None),
            output: OnceLock::from(rows),
        });
        let p = Placement { start: 7, picture };
        assert!(p.slice(0, 7, 0)?.is_none());
        let a = p.slice(5, 9, 10)?.unwrap();
        assert_eq!((a.offset, a.data.len()), (12, 2 * WIDTH));
        let b = p.slice(9, 20, 2)?.unwrap();
        assert_eq!((b.offset, b.data.len()), (2, 3 * WIDTH));
        assert!(p.slice(12, 20, 0)?.is_none());
        Ok(())
    }
}
