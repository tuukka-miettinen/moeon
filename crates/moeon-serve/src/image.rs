//! Local data only. Image decoding runs on the blocking pool with its own
//! bounded cache, independently of text tokenization and the HIP worker.
use anyhow::{Context, Result, bail, ensure};
use base64::{
    Engine as _,
    engine::general_purpose::{STANDARD, STANDARD_NO_PAD},
};
use image::{DynamicImage, ImageDecoder, ImageReader, Limits};
use moeon_core::engine::{BetweenLayers, Embedding, Engine, ImageFormat, Patches};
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

fn decode(data: &[u8], kind: image::ImageFormat, format: ImageFormat) -> Result<Patches> {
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
    let mut pixels = DynamicImage::from_decoder(decoder).context("cannot decode image")?;
    pixels.apply_orientation(orientation);
    let w = pixels.width() as usize;
    let h = pixels.height() as usize;
    let rgb = if pixels.color().has_alpha() {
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
    };
    format.patches(&rgb, w, h)
}

pub(crate) struct Picture {
    pub key: u32,
    pub tokens: usize,
    patches: Mutex<Option<Patches>>,
    output: OnceLock<Vec<f32>>,
}

impl Picture {
    fn project(&self, model: &mut Engine, hook: Option<&mut dyn BetweenLayers>) -> Result<bool> {
        if self.output.get().is_some() {
            return Ok(false);
        }
        // Only the GPU worker projects pictures. A nested request must
        // never wait for the in-flight projection on that same worker.
        let mut pending = self
            .patches
            .try_lock()
            .map_err(|_| anyhow::anyhow!("image projection in progress"))?;
        let rows =
            model.project_image_with(pending.as_ref().context("missing image patches")?, hook)?;
        ensure!(
            rows.len() == self.tokens * WIDTH,
            "projector returned an invalid shape"
        );
        ensure!(self.output.set(rows).is_ok(), "image was already projected");
        *pending = None;
        Ok(true)
    }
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
    pub fn prepare(
        &self,
        model: &mut Engine,
        cache_hit: usize,
        hook: Option<&mut dyn BetweenLayers>,
    ) -> Result<bool> {
        if self.ready(cache_hit) {
            return Ok(false);
        }
        self.picture.project(model, hook)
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
    raw: Vec<u8>,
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

    fn get(&mut self, part: &Value) -> Result<Arc<Picture>> {
        let (data, kind) = bytes(part)?;
        if let Some(i) = self.entries.iter().position(|e| e.raw == data) {
            let hit = self.entries.remove(i).unwrap();
            let picture = hit.picture.clone();
            self.entries.push_back(hit);
            return Ok(picture);
        }
        let patches = decode(&data, kind, self.format)?;
        let tokens = patches.tokens();
        // One projected row is larger than its four input patches. The
        // new embedding replaces the patches on the single GPU worker.
        let charge = data.len() + tokens * WIDTH * 4;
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
            raw: data,
            picture: picture.clone(),
            charge,
        });
        self.used += charge;
        Ok(picture)
    }
}

pub(crate) fn collect(
    body: &Value,
    album: Option<&Mutex<Album>>,
) -> Result<VecDeque<Arc<Picture>>> {
    let mut images = VecDeque::new();
    let mut tokens = 0;
    for m in body["messages"].as_array().context("missing messages")? {
        let Some(parts) = m["content"].as_array() else {
            continue;
        };
        for part in parts.iter().filter(|v| is_image(v)) {
            ensure!(
                matches!(m["role"].as_str(), Some("user" | "tool")),
                "images require a user or tool message"
            );
            ensure!(images.len() < MAX_IMAGES, "at most 16 images per request");
            let cache =
                album.context("image input disabled, start the server with --mmproj FILE")?;
            let picture = cache.lock().unwrap().get(part)?;
            tokens += picture.tokens + 1;
            ensure!(
                tokens <= MAX_TOKENS,
                "more than 8192 image tokens in one request"
            );
            images.push_back(picture);
        }
    }
    Ok(images)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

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
