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
    if !moeon_hip::FP32 {
        check_probabilities(&dev)?;
        check_prefill(&dev)?;
    }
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
        (17, 2048),
        (258, 29892),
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
        // These pages were generated as FP16, so they have no residual.
        let residuals = dev.upload(&vec![0u16; (count + 1) * 512])?;
        let mut reference = vec![0f32; count * 4096];
        let mut p = vec![];
        let mut matrix = Vec::new();
        let mut scores = Vec::new();
        for kind in ["direct", "split", "matrix", "packed", "gathered"] {
            let tiled = matches!(kind, "matrix" | "packed" | "gathered");
            let gather = kind == "gathered";
            if (moeon_hip::FP32 && tiled)
                || (gather && (history < 2048 || !(17..=320).contains(&count)))
            {
                continue;
            }
            monitor.poll(&dev)?;
            let storage = gather
                .then(|| dev.allocate(count * 2048 * 512 * moeon_hip::KV_BYTES))
                .transpose()?;
            let packed_kv = storage.as_ref().map_or(0, |b| b.addr());
            let run_n = |key, x: usize, y: usize, args: &[u64], n: &[u32]| unsafe {
                let threads = if matches!(key, "mqa_sum4" | "mqa_sum4_gathered") {
                    128
                } else {
                    256
                };
                dev.run(key, [x as u32, y as u32, 1], threads, Launch::args(args, n))
            };
            let run = |key, x: usize, y: usize, args: &[u64]| run_n(key, x, y, args, &[0]);
            let s = seq.addr();
            let r = rows.addr();
            let q = query.addr();
            let a = top.addr();
            let z = scratch.addr();
            let d = dest.addr();
            let score = || -> Result<()> {
                let window = (history + count).min(2048);
                if gather {
                    run("attend_gather", 2048 / 8, count, &[s, r, a, packed_kv])?;
                }
                if kind == "packed" || gather {
                    // The packed queries temporarily borrow the output.
                    run("pack_queries", count, 1, &[q, d])?;
                    run_n(
                        if gather {
                            "mqa_packed_gathered"
                        } else {
                            "mqa_packed"
                        },
                        window.div_ceil(128),
                        count.div_ceil(8),
                        &[s, r, d, z, a, residuals.addr(), packed_kv],
                        &[0, count as u32],
                    )
                } else {
                    run(
                        "mqa_logits",
                        window.div_ceil(128),
                        count,
                        &[s, r, q, z, a, residuals.addr()],
                    )
                }
            };
            if tiled {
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
                    ensure!(raw == scores, "{kind} attention scores changed");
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
                        let sum = if gather {
                            "mqa_sum4_gathered"
                        } else if kind == "packed" {
                            "mqa_sum4"
                        } else {
                            "mqa_sum"
                        };
                        run(sum, count, 1, &[s, r, z, d, a, residuals.addr(), packed_kv])?;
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
            } else if kind == "packed" || gather {
                ensure!(
                    observed
                        .iter()
                        .map(|v| v.to_bits())
                        .eq(matrix.iter().copied()),
                    "{kind} attention output changed"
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
                rel < 0.00009,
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

// Isolate the in-place softmax from both matrix products. A score of
// -20 gives a nonzero probability that a single unscaled half would erase.
fn check_probabilities(dev: &Device) -> Result<()> {
    use half::f16;
    const WINDOW: usize = 2048;
    let lengths = [1_usize, 17, WINDOW];
    let seq = dev.upload(&lengths.map(|n| [0_u64, 0, 1 << 32, (n - 1) as u64]))?;
    let rows = dev.upload(&[[0_u32, 0], [1, 0], [2, 0]])?;
    let mut scores = vec![f32::NAN; lengths.len() * 16 * WINDOW];
    for (i, row) in scores.as_chunks_mut::<WINDOW>().0.iter_mut().enumerate() {
        let n = lengths[i / 16];
        row[..n].fill(-20.);
        row[0] = 0.;
        if n > 1 {
            row[1] = -0.5 - (i % 16) as f32 * 0.125;
        }
    }
    let work = dev.upload(&scores)?;
    // SAFETY: Each head owns WINDOW floats. The softmax only reads
    // sequence lengths and row offsets, with no KV page access.
    unsafe {
        dev.run(
            "mqa_prob",
            [16, lengths.len() as u32, 1],
            256,
            Launch::args(&[seq.addr(), rows.addr(), work.addr()], &[]),
        )?;
    }
    dev.sync()?;
    let mut halves = vec![0_u16; scores.len() * 2];
    work.read(0, &mut halves)?;
    let mut worst = 0_f64;
    let mut tiny = 0;
    for (i, row) in scores.as_chunks::<WINDOW>().0.iter().enumerate() {
        let n = lengths[i / 16];
        let mass: f64 = row[..n].iter().map(|&v| f64::from(v).exp()).sum();
        let (hi, lo) = halves[i * 2 * WINDOW..].split_at(WINDOW);
        for (j, &v) in row[..n].iter().enumerate() {
            let p = f64::from(v).exp() / mass;
            let actual =
                (f16::from_bits(hi[j]).to_f64() + f16::from_bits(lo[j]).to_f64() / 2048.) / 32768.;
            ensure!(
                actual.is_finite() && actual > 0.,
                "invalid probability {i}/{j}"
            );
            worst = worst.max((actual / p - 1.).abs());
            tiny += usize::from(f16::from_f64(p) == f16::ZERO);
        }
        for j in n..n.next_multiple_of(16) {
            ensure!(hi[j] == 0 && lo[j] == 0, "nonzero probability padding");
        }
    }
    println!("Preserved {tiny} tiny probabilities, maximum relative error {worst:.3e}");
    ensure!(tiny > 0 && worst < 5e-6, "softmax lost precision");
    Ok(())
}

// Packed sequences with different histories. The new KV rows have extra
// low bits, the already cached rows have only their FP16 values. Compare
// with an independent FP64 softmax using exactly those inputs.
fn check_prefill(dev: &Device) -> Result<()> {
    use half::f16;
    use moeon_core::state::PAGE_BYTES_WITH_DRAFT;
    const LANES: [(usize, usize); 2] = [(3, 29), (7, 32)];
    let n: usize = LANES.iter().map(|&(_, count)| count).sum();
    let cached = f16::from_f32(0.625);
    let words = 2 * PAGE_BYTES_WITH_DRAFT / size_of::<u16>();
    let pages = dev.upload(&vec![cached.to_bits(); words])?;
    let table = dev.upload(&[pages.addr(), pages.addr() + PAGE_BYTES_WITH_DRAFT as u64])?;
    let mut seqs = Vec::new();
    let mut positions = Vec::new();
    for (lane, &(history, count)) in LANES.iter().enumerate() {
        let start = positions.len() as u64;
        seqs.push([
            0_u64,
            table.addr() + 8 * lane as u64,
            start | ((count as u64) << 32),
            history as u64,
        ]);
        positions.extend((0..count).map(|i| [lane as u32, i as u32]));
    }
    let seq = dev.upload(&seqs)?;
    let rows = dev.upload(&positions)?;
    let mut seed = 59679_u32;
    let mut random = |len| {
        (0..len)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed as i32 as f32) * 8e-10
            })
            .collect::<Vec<_>>()
    };
    let q = random(n * 4096);
    let k = random(n * 256);
    let v = random(n * 256);
    let query = dev.upload(&q)?;
    let key = dev.upload(&k)?;
    let value = dev.upload(&v)?;
    let index = dev.upload(&vec![0_f32; n * 128])?;
    let scale = dev.upload(&[1_f32; 128])?;
    let bias: [f32; 128] = std::array::from_fn(|i| 1. + (i + 1) as f32 / 524288.);
    let offset = dev.upload(&bias)?;
    let tails = dev.upload(&vec![0x7e00u16; (n + 1) * 512])?;
    let scores = dev.allocate(n * 16 * 2048 * 4)?;
    let out = dev.allocate(n * 4096 * 4)?;
    let s = seq.addr();
    let r = rows.addr();
    let z = scores.addr();
    let d = out.addr();
    let t = tails.addr();
    // SAFETY: Each sequence fits one page. K and V are 256-wide and
    // have one residual pair per batch row plus a zero pair for history.
    // No index array is read below 2048 positions.
    unsafe {
        dev.run(
            "append_kv_split",
            [n as u32, 1, 1],
            256,
            Launch::args(
                &[
                    s,
                    r,
                    key.addr(),
                    value.addr(),
                    index.addr(),
                    scale.addr(),
                    offset.addr(),
                    t,
                ],
                &[0],
            ),
        )?;
        dev.run(
            "pack_queries",
            [n as u32, 1, 1],
            256,
            Launch::args(&[query.addr(), d], &[]),
        )?;
        dev.run(
            "mqa_packed",
            [1, n.div_ceil(8) as u32, 1],
            256,
            Launch::args(&[s, r, d, z, 0, t], &[0, n as u32]),
        )?;
        dev.run(
            "mqa_prob",
            [16, n as u32, 1],
            256,
            Launch::args(&[s, r, z], &[]),
        )?;
        dev.run(
            "mqa_sum4",
            [n as u32, 1, 1],
            128,
            Launch::args(&[s, r, z, d, 0, t], &[0]),
        )?;
    }
    dev.sync()?;
    // A constant index input normalizes to zero, leaving only the bias.
    let mut normalized = vec![0_f32; n * 128];
    index.read(0, &mut normalized)?;
    ensure!(
        normalized
            .as_chunks::<128>()
            .0
            .iter()
            .all(|row| row == &bias),
        "index key lost precision"
    );
    let mut low = vec![0_u16; (n + 1) * 512];
    tails.read(0, &mut low)?;
    ensure!(
        low[..512].iter().all(|&x| x == 0),
        "nonzero history residual"
    );
    for i in 0..n {
        for (index, &x) in k[i * 256..][..256]
            .iter()
            .chain(&v[i * 256..][..256])
            .enumerate()
        {
            let want = (x - f16::from_f32(x).to_f32()) * 2048.;
            ensure!(
                low[(i + 1) * 512 + index] == f16::from_f32(want).to_bits(),
                "KV residual at {i}/{index}"
            );
        }
    }
    let mut actual = vec![0_f32; q.len()];
    out.read(0, &mut actual)?;
    let (mut sq, mut err) = (0., 0.);
    for (row, &[lane, off]) in positions.iter().enumerate() {
        let start = row - off as usize;
        let history = LANES[lane as usize].0;
        for head in 0..16 {
            let at = (16 * row + head) * 256;
            let x = &q[at..at + 256];
            let old = cached.to_f64();
            let old_mass =
                history as f64 * (x.iter().map(|&a| f64::from(a) * old).sum::<f64>() / 16.).exp();
            let mut sum = [old * old_mass; 256];
            let mut mass = old_mass;
            for i in start..=row {
                let dot: f64 = x
                    .iter()
                    .zip(&k[i * 256..])
                    .map(|(&a, &b)| f64::from(a) * f64::from(b))
                    .sum();
                let weight = (dot / 16.).exp();
                mass += weight;
                for (y, &b) in sum.iter_mut().zip(&v[i * 256..]) {
                    *y += weight * f64::from(b);
                }
            }
            for (y, &got) in sum.into_iter().zip(&actual[at..]) {
                let want = y / mass;
                sq += want * want;
                err += (want - f64::from(got)).powi(2);
            }
        }
    }
    let rel = (err / sq).sqrt();
    println!("Packed prefill with current and cached rows, relative L2 {rel:.8}");
    ensure!(rel < 0.00002, "prefill lost precision");
    Ok(())
}
