//! Cross-check the long-context attention paths on the same artificial
//! KV pages, including partial tiles and a non-contiguous set of positions.
mod kv;

use anyhow::{Result, ensure};
use moeon_core::thermal::Monitor;
use moeon_hip::{Device, Launch};
use std::time::Instant;

// Append across a page boundary in the ninth (draft) layer. Use inputs
// between adjacent FP16 values so an unintended cast is visible in FP32.
fn check_cache_write(dev: &Device) -> Result<()> {
    use moeon_core::state::{PAGE, PAGE_BYTES_WITH_DRAFT};

    let page = PAGE_BYTES_WITH_DRAFT;
    let mut expected = vec![0x5a_u8; 2 * page];
    let cache = dev.upload(&expected)?;
    let table = dev.upload(&[cache.addr() + page as u64, cache.addr()])?;
    let seq = dev.upload(&[0_u64, table.addr(), 2 << 32, (PAGE - 1) as u64])?;
    let rows = dev.upload(&[[0_u32, 0], [0, 1]])?;
    let input: Vec<_> = (0..1280).map(|i| 1.0 + i as f32 / 131072.).collect();
    let data = dev.upload(&input)?;
    let k = data.addr();
    let args = [seq.addr(), rows.addr(), k, k + 512 * 4, k + 1024 * 4];
    // SAFETY: two rows, each with a 256-wide key and value and a
    // 128-wide index key. Both pages have space for all nine layers.
    unsafe {
        dev.run("append_kv", [2, 1, 1], 256, Launch::args(&args, &[8]))?;
    }
    dev.sync()?;
    for (t, pos) in [2 * page - 640 * moeon_hip::KV_BYTES, page * 8 / 9]
        .into_iter()
        .enumerate()
    {
        let values = input[t * 256..][..256]
            .iter()
            .chain(&input[512 + t * 256..][..256])
            .chain(&input[1024 + t * 128..][..128]);
        let dst = &mut expected[pos..pos + 640 * moeon_hip::KV_BYTES];
        let (elements, _) = dst.as_chunks_mut::<{ moeon_hip::KV_BYTES }>();
        for (out, &x) in elements.iter_mut().zip(values) {
            if moeon_hip::FP32 {
                out.copy_from_slice(&x.to_ne_bytes());
            } else {
                out.copy_from_slice(&half::f16::from_f32(x).to_bits().to_ne_bytes());
            }
        }
    }
    let mut actual = vec![0_u8; expected.len()];
    cache.read(0, &mut actual)?;
    ensure!(
        actual == expected,
        "KV write changed a value or its neighbors"
    );

    // The fused decode path should store the same keys and values.
    // With a constant index input the centered value is exactly zero,
    // so the stored index key must equal the supplied bias.
    let constant = dev.upload(&[1_f32; 256])?;
    let bias = k + 1024 * 4;
    let fused = [
        seq.addr(),
        rows.addr(),
        k,
        k + 512 * 4,
        constant.addr(),
        constant.addr(),
        bias,
    ];
    actual.fill(0x5a);
    cache.write(0, &actual)?;
    // SAFETY: the two rows share 128-wide scale and bias vectors.
    // Input, output and page table layouts are the same as above.
    unsafe {
        dev.run("append_kv_norm", [2, 1, 1], 256, Launch::args(&fused, &[8]))?;
    }
    dev.sync()?;
    let index = 128 * moeon_hip::KV_BYTES;
    let end = page * 8 / 9 + 640 * moeon_hip::KV_BYTES;
    expected.copy_within(2 * page - index.., end - index);
    cache.read(0, &mut actual)?;
    ensure!(actual == expected, "fused KV write changed the cache");

    // Read the second write back as a one-token history. Its sole
    // attention probability is one, even with an all-zero query.
    let history = dev.upload(&[0_u64, table.addr() + 8, 1 << 32, 0])?;
    let query = dev.upload(&[0_f32; 4096])?;
    let out = dev.allocate(4096 * 4)?;
    let read = [history.addr(), rows.addr(), query.addr(), out.addr(), 0];
    // SAFETY: all 16 heads use the first position of the second page.
    // No selected-index buffer is read for a one-token history.
    unsafe {
        dev.run("attend", [16, 1, 1], 256, Launch::args(&read, &[8]))?;
    }
    dev.sync()?;
    let mut got = [0_f32; 4096];
    out.read(0, &mut got)?;
    for head in got.as_chunks::<256>().0 {
        for (&value, &x) in head.iter().zip(&input[768..1024]) {
            let want = if moeon_hip::FP32 {
                x
            } else {
                half::f16::from_f32(x).to_f32()
            };
            ensure!(value.to_bits() == want.to_bits(), "KV read lost precision");
        }
    }
    Ok(())
}

fn main() -> Result<()> {
    let dev = Device::open()?;
    let mut monitor = Monitor::new(&dev.info.pci)?;
    check_cache_write(&dev)?;
    let mut seed = 2147u32;
    let mut rng = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        seed
    };
    let page_bytes = 256 * 640 * moeon_hip::KV_BYTES as u64;
    let raw = (0..128 * 256 * 640)
        .map(|_| {
            let x = rng();
            ((x >> 16) as u16 & 0x8000) | (0x2a00 + (x % 5120) as u16)
        })
        .collect::<Vec<_>>();
    let pages = kv::upload(&dev, &raw)?;
    let table = dev.upload(
        &(0..128)
            .map(|i| pages.addr() + i * page_bytes)
            .collect::<Vec<_>>(),
    )?;
    for (count, history) in [
        (1usize, 2usize),
        (4, 127),
        (1, 30720),
        (17, 2031),
        (193, 64),
        (315, 0),
        (512, 1853),
        (512, 16000),
    ] {
        let seq = dev.upload(&[0u64, table.addr(), (count as u64) << 32, history as u64])?;
        let rows = dev.upload(&(0..count as u32).map(|i| [0u32, i]).collect::<Vec<_>>())?;
        let query = dev.upload(
            &(0..count * 4096)
                .map(|_| (rng() as i32 as f32) * 8e-10)
                .collect::<Vec<_>>(),
        )?;
        let top = dev.upload(
            &(0..count)
                .flat_map(|t| (0..2048).map(move |j| ((j * 2027 + 29) % (history + t + 1)) as u32))
                .collect::<Vec<_>>(),
        )?;
        let dest = dev.allocate(4 * 4096 * count)?;
        let scratch = dev.allocate(4 * 16 * 16 * 260 * count)?;
        let mut reference = vec![0f32; count * 4096];
        let mut p = vec![];
        let mut matrix = Vec::new();
        let mut scores = Vec::new();
        for kind in ["direct", "split", "matrix", "packed"] {
            if moeon_hip::FP32 && matches!(kind, "matrix" | "packed") {
                continue;
            }
            monitor.poll(&dev)?;
            let run = |key, x: usize, y: usize, args: &[u64]| unsafe {
                let threads = if key == "mqa_sum4" { 128 } else { 256 };
                dev.run(
                    key,
                    [x as u32, y as u32, 1],
                    threads,
                    Launch::args(args, &[0]),
                )
            };
            let s = seq.addr();
            let r = rows.addr();
            let q = query.addr();
            let a = top.addr();
            let z = scratch.addr();
            let d = dest.addr();
            let score = || -> Result<()> {
                let window = (history + count).min(2048);
                if kind == "packed" {
                    // The packed queries temporarily borrow the output.
                    run("pack_queries", count, 1, &[q, d])?;
                    run("mqa_packed", window.div_ceil(256), count, &[s, r, d, z, a])
                } else {
                    run("mqa_logits", window.div_ceil(128), count, &[s, r, q, z, a])
                }
            };
            if matches!(kind, "matrix" | "packed") {
                // Include padding in the comparison. A partial tile must
                // write the same values and leave the next tile untouched.
                let mut raw = vec![0u32; count * 16 * 2048];
                unsafe { dev.stream.zero(z, scratch.size())? };
                score()?;
                dev.sync()?;
                scratch.read(0, &mut raw)?;
                if kind == "matrix" {
                    scores = raw;
                } else {
                    ensure!(raw == scores, "packed attention scores changed");
                }
            }
            let launch = || -> Result<()> {
                match kind {
                    "direct" => run("attend", 16, count, &[s, r, q, d, a])?,
                    "split" => {
                        run(
                            "attend_part",
                            16 * (history + count).min(2048).div_ceil(128),
                            count,
                            &[s, r, q, z, a],
                        )?;
                        run("attend_reduce", 16, count, &[s, r, z, d])?;
                    }
                    _ => {
                        score()?;
                        run("mqa_prob", 16, count, &[s, r, z])?;
                        let sum = if kind == "packed" {
                            "mqa_sum4"
                        } else {
                            "mqa_sum"
                        };
                        run(sum, count, 1, &[s, r, z, d, a])?;
                    }
                }
                Ok(())
            };
            unsafe {
                dev.stream.zero(d, dest.size())?;
            }
            launch()?;
            dev.sync()?;
            let mut observed = vec![0f32; reference.len()];
            dest.read(0, &mut observed)?;
            if kind == "direct" {
                reference.copy_from_slice(&observed);
            } else if kind == "matrix" {
                matrix = observed.iter().map(|v| v.to_bits()).collect();
            } else if kind == "packed" {
                ensure!(
                    observed
                        .iter()
                        .map(|v| v.to_bits())
                        .eq(matrix.iter().copied()),
                    "packed attention output changed"
                );
            }
            let mut sq = 0.;
            let mut err = 0.;
            for (&a, &b) in reference.iter().zip(&observed) {
                sq += f64::from(a) * f64::from(a);
                err += f64::from(a - b) * f64::from(a - b);
            }
            let rel = (err / sq).sqrt();
            if !rel.is_finite() {
                let mut packed = vec![0u16; 16 * 4096];
                scratch.read(0, &mut packed)?;
                for (i, h) in observed.as_chunks::<256>().0.iter().take(16).enumerate() {
                    let bad = h.iter().position(|f| !f.is_finite());
                    eprintln!(
                        "head {i} bad={bad:?} alpha={:?}",
                        &packed[4096 * i..4096 * i + 16]
                    );
                }
            }
            ensure!(
                rel < 0.003,
                "{kind} history={history}, relative L2 {rel}, {:?} vs {:?}",
                &observed[..3],
                &reference[..3]
            );
            let iters = if count < 10 { 50 } else { 3 };
            let now = Instant::now();
            for _ in 0..iters {
                launch()?;
            }
            dev.sync()?;
            p.push(format!(
                "{kind} {:.1} µs ({rel:.6})",
                now.elapsed().as_secs_f64() * 1e6 / iters as f64
            ));
        }
        println!(
            "{count} queries, {history} earlier positions. {}",
            p.join(", ")
        );
    }
    Ok(())
}
