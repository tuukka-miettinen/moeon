//! Exact sparse index comparison on artificial pages. The new selector
//! must reproduce both membership and ordering, including all-tie rows.
mod kv;
#[path = "index/screen.rs"]
mod screen;

use anyhow::{Result, ensure};
use moeon_core::thermal::Monitor;
use moeon_hip::{Device, Launch};
use std::time::Instant;

const SHARDS: usize = 8;

fn main() -> Result<()> {
    let dev = Device::open()?;
    let mut monitor = Monitor::new(&dev.info.pci)?;
    check_current(&dev)?;
    check_cutoff(&dev)?;
    check_padded_ties(&dev, "index_cached64", 32768, 65536)?;
    check_padded_ties(&dev, "index_cached96", 65536, 98304)?;
    check_padded_ties(&dev, "index_cached128", 98304, 131072)?;
    check_shards(&dev)?;
    let mut seed = 417u32;
    let mut rng = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        seed
    };
    const LEN: usize = 131072;
    let pages = kv::upload(
        &dev,
        &(0..LEN * 640)
            .map(|_| {
                let r = rng();
                ((r >> 16) as u16 & 0x8000) | (0x2600 + (r % 4096) as u16)
            })
            .collect::<Vec<_>>(),
    )?;
    // Repeat the shuffled pages at long lengths. This also creates
    // exact ties between distant positions for nonzero gate weights.
    let compact = dev.allocate(LEN * 128 * moeon_hip::KV_BYTES)?;
    // SAFETY: both buffers hold LEN rows of the indicated width. The
    // second half of the table alternates compact and ordinary pages.
    unsafe {
        dev.run(
            "index_copy",
            [LEN as u32, 1, 1],
            128,
            Launch::args(&[pages.addr(), compact.addr()], &[]),
        )?;
    }
    let offset = |i: u64| ((i * 13) % 512) * 256 * moeon_hip::KV_BYTES as u64;
    let mut list: Vec<_> = (0..4096).map(|i| pages.addr() + offset(i) * 640).collect();
    let index_offset = size_of_val(list.as_slice()) as u64;
    list.extend((0..4096).map(|i| {
        if i % 2 == 0 {
            compact.addr() + offset(i) * 128
        } else {
            0
        }
    }));
    let table = dev.upload(&list)?;
    let data = dev.upload(
        &(0..512 * 512)
            .map(|_| (rng() as i32 as f32) * 8e-10)
            .collect::<Vec<_>>(),
    )?;
    if !moeon_hip::FP32 {
        check_mixed(&dev, table.addr(), index_offset, data.addr())?;
    }
    screen::check(&dev, &mut monitor, &table, &data)?;
    for (count, len, tied) in [
        (7usize, 2052usize, false),
        (257, 2303, false),
        (319, 16360, true),
        (501, 16513, false),
        (3, 4096, false),
        (3, 4097, true),
        (3, 4168, false),
        (2, 5120, false),
        (2, 5121, true),
        (8, 8192, false),
        (2, 8193, true),
        (3, 12288, false),
        (2, 12289, true),
        (1, 16384, false),
        (3, 16381, false),
        (3, 16385, true),
        (3, 16730, false),
        (2, 18432, false),
        (3, 18433, true),
        (3, 24576, false),
        (64, 24577, true),
        (65, 24577, false),
        (3, 32769, false),
        (65, 32769, true),
        (1, 65536, false),
        (3, 65536, true),
        (2, 65537, false),
        (3, 98304, true),
        (3, 98305, false),
        (8, 131071, false),
        (1, LEN, false),
        (3, LEN, true),
        (3, LEN + 1, false),
        (33, LEN + 1, false),
        (3, 262144, true),
        (3, 262145, false),
        (3, 524288, true),
        (3, 524289, false),
        (3, 1048575, true),
        (1, 1048576, false),
        (12, 1048576, false),
        (5, 3281, true),
        (15, 32003, false),
        (16, 32768, false),
        (509, 4096, false),
        (256, 16384, false),
        (193, 16091, false),
        (507, 16384, false),
        (256, 65536, false),
        (128, 131072, false),
        (128, 32768, false),
        (32, LEN, false),
    ] {
        let seq = dev.upload(&[
            0u64,
            table.addr(),
            (count as u64) << 32,
            (len - count) as u64,
        ])?;
        let rows = dev.upload(&(0..count as u32).map(|t| [0, t]).collect::<Vec<_>>())?;
        let gate = dev.upload(
            &(0..count * 4)
                .map(|_| {
                    if tied {
                        0.
                    } else {
                        (rng() as i32 as f32) * 8e-10
                    }
                })
                .collect::<Vec<_>>(),
        )?;
        let scratch = dev.allocate(4 * count * len)?;
        let packed_queries = dev.allocate(4 * count * 512)?;
        let packed_keys = dev.allocate(4 * len * 128)?;
        let current = dev.allocate(4 * count * 128)?;
        let dst = dev.allocate(4 * 2048 * count)?;
        let aux = dev.allocate(4 * count * SHARDS * 2048)?;
        let mut times = std::collections::BTreeMap::<&str, Vec<u128>>::new();

        let mut reference = vec![];
        let mut chosen = vec![];
        // A single row can now span a million keys. Bound each burst
        // between thermal checks by its work, not only its row count.
        let large = count * len >= 1 << 20;
        let iterations = if count <= 16 && !large { 5 } else { 1 };
        let mut variants = vec![
            ("index_scores", 1, 1),
            ("index_scores_live", 1, 1),
            ("index_two", 2, 1),
            ("index_four", 4, 1),
            ("index_pair_keys", 12, 2),
            ("index_pair_live", 12, 2),
            ("index_packed", 10, 6),
            ("index_packed_compact", 10, 6),
            ("index_packed_live", 10, 6),
            ("index_choose", 0, 1),
            ("index_scan", 0, 1),
            ("index_banks", 0, 1),
            ("index_bank8", 0, 1),
            ("index_bank32", 0, 1),
        ];
        if count <= 16 && !moeon_hip::FP32 {
            variants.extend([
                ("index_decode", 1, 4),
                ("index_decode_live", 1, 4),
                ("index_verify", 16, 8),
                ("index_verify_live", 16, 8),
            ]);
        }
        if len > LEN {
            variants.push(("index_shard", 0, 1));
        }
        if let Some((_, name)) = [
            (4096, "index_cached4"),
            (5120, "index_cached5"),
            (8192, "index_cached8"),
            (12288, "index_cached12"),
            (16384, "index_cached16"),
            (18432, "index_cached18"),
            (24576, "index_cached24"),
            (32768, "index_cached32"),
            (65536, "index_cached64"),
            (98304, "index_cached96"),
            (131072, "index_cached128"),
        ]
        .into_iter()
        .find(|&(capacity, _)| len <= capacity)
        {
            variants.push((name, 0, 1));
        }
        // Establish bitwise agreement before timing. Vary launch order
        // so no variant is always first after a cooling pause.
        for round in 0..=11 {
            for i in 0..variants.len() {
                let (key, tile, cols) = variants[(i + round) % variants.len()];
                if round > 0 && matches!(key, "index_choose" | "index_scan" | "index_two") {
                    continue;
                }
                monitor.pace(&dev, large)?;
                let grid = len.div_ceil(8 * cols);
                let launch = || unsafe {
                    if key == "index_shard" {
                        let ptrs = [
                            seq.addr(),
                            rows.addr(),
                            scratch.addr(),
                            dst.addr(),
                            aux.addr(),
                        ];
                        run_shards(&dev, &ptrs, count, len)
                    } else if key.starts_with("index_packed") {
                        // Include packing all visible keys and queries.
                        // This example uses one sequence with shuffled pages.
                        dev.run(
                            if key == "index_packed" {
                                "index_pack"
                            } else if key == "index_packed_live" {
                                "index_pack_compact_live"
                            } else {
                                "index_pack_compact"
                            },
                            [len.div_ceil(8) as u32, 1, 1],
                            256,
                            Launch::args(
                                &[
                                    seq.addr(),
                                    data.addr(),
                                    packed_queries.addr(),
                                    packed_keys.addr(),
                                    0,
                                    current.addr(),
                                    index_offset,
                                ],
                                &[0, count as u32, len as u32],
                            ),
                        )?;
                        dev.run(
                            if key == "index_packed_live" {
                                "index_packed_compact"
                            } else {
                                key
                            },
                            [grid as u32, count.div_ceil(tile) as u32, 1],
                            128,
                            Launch::args(
                                &[
                                    packed_queries.addr(),
                                    packed_keys.addr(),
                                    gate.addr(),
                                    scratch.addr(),
                                    current.addr(),
                                ],
                                &[
                                    (len - count) as u32,
                                    count as u32,
                                    len as u32,
                                    (len - count) as u32,
                                ],
                            ),
                        )
                    } else if tile > 0 {
                        let decode =
                            key.starts_with("index_decode") || key.starts_with("index_verify");
                        let compressed = decode && key.ends_with("_live");
                        let grid = if decode { grid } else { grid.min(1024) };
                        dev.run(
                            if compressed {
                                key.trim_end_matches("_live")
                            } else {
                                key
                            },
                            [grid as u32, count.div_ceil(tile) as u32, 1],
                            if decode { 128 } else { 256 },
                            Launch::args(
                                &[
                                    seq.addr(),
                                    rows.addr(),
                                    data.addr(),
                                    gate.addr(),
                                    scratch.addr(),
                                    0,
                                    if decode && !compressed {
                                        0
                                    } else {
                                        index_offset
                                    },
                                ],
                                &[0, grid as u32, len as u32, count as u32],
                            ),
                        )
                    } else {
                        dev.run(
                            key,
                            [count as u32, 1, 1],
                            if key.starts_with("index_cached") {
                                1024
                            } else {
                                256
                            },
                            Launch::args(
                                &[seq.addr(), rows.addr(), scratch.addr(), dst.addr()],
                                &[len as u32],
                            ),
                        )
                    }
                };
                if round == 0 {
                    let output = if tile > 0 { &scratch } else { &dst };
                    unsafe {
                        dev.stream.zero(output.addr(), output.size())?;
                    }
                    launch()?;
                    dev.sync()?;
                    let mut observed = vec![0u32; output.size() / 4];
                    output.read(0, &mut observed)?;
                    let baseline = if tile > 0 {
                        &mut reference
                    } else {
                        &mut chosen
                    };
                    if baseline.is_empty() {
                        *baseline = observed;
                    } else if let Some((i, (a, b))) = observed
                        .iter()
                        .zip(baseline.iter())
                        .enumerate()
                        .find(|(_, (a, b))| a != b)
                    {
                        anyhow::bail!(
                            "{count} queries over {len}: {key} mismatch at {i}, {a} versus {b}"
                        );
                    }
                    if key == "index_choose" {
                        for (i, picks) in chosen.as_chunks::<2048>().0.iter().enumerate() {
                            let live = len - count + i + 1;
                            if live <= 2048 {
                                continue;
                            }
                            let scores = &reference[i * len..i * len + live];
                            let mut seen = vec![false; live];
                            let mut floor = u32::MAX;
                            for &p in picks {
                                let p = p as usize;
                                ensure!(p < live && !seen[p], "invalid position");
                                floor = floor.min(scores[p]);
                                seen[p] = true;
                            }
                            ensure!(
                                scores
                                    .iter()
                                    .zip(&seen)
                                    .all(|(&v, &used)| used || v <= floor),
                                "wrong top-k"
                            );
                        }
                    }

                    continue;
                }
                let start = Instant::now();
                for _ in 0..iterations {
                    launch()?;
                }
                dev.sync()?;
                times
                    .entry(key)
                    .or_default()
                    .push(start.elapsed().as_nanos() / iterations);
            }
        }
        let mut results = vec![];
        for (k, mut samples) in times {
            samples.sort();
            results.push(format!(
                "{} {:.1}",
                k.trim_start_matches("index_"),
                samples[samples.len() / 2] as f64 / 1000.
            ));
        }
        println!("{count}x{len} ties={tied} match, µs {}", results.join(" "));
    }
    Ok(())
}

// SAFETY: Each causal row must fit the given stride. The final two
// buffers have room for 2,048 and SHARDS * 2,048 positions per row.
unsafe fn run_shards(dev: &Device, ptrs: &[u64; 5], count: usize, stride: usize) -> Result<()> {
    let name = match stride {
        ..=262144 => "index_shard32",
        262145..=524288 => "index_shard64",
        _ => "index_shard128",
    };
    let args = Launch::args(ptrs, &[stride as u32]);
    unsafe {
        dev.run(name, [SHARDS as u32, count as u32, 1], 1024, args)?;
        dev.run("index_shard_merge", [count as u32, 1, 1], 1024, args)
    }
}

// Combine dense, direct and sharded rows. Use a CPU order statistic
// so the reference shares neither the radix scan nor the merge.
fn check_shards(dev: &Device) -> Result<()> {
    const STRIDE: usize = 1 << 20;
    let lengths = [
        2048, 2049, 16383, 16384, 16385, 65537, 131073, 262145, 524289, STRIDE,
    ];
    let count = lengths.len();
    let mut keys = vec![u32::MAX; STRIDE * count];
    let mut expected = vec![u32::MAX; 2048 * count];
    for (t, n) in lengths.into_iter().enumerate() {
        if n <= 2048 {
            continue;
        }
        let live = &mut keys[t * STRIDE..][..n];
        for (j, v) in live.iter_mut().enumerate() {
            *v = match n {
                STRIDE | 16385 => 0,
                // Concentrate all strict winners in the last shard.
                65537 => u32::from(j % 256 >= 224 && j / 256 < 64 && j != 224),
                // The global cutoff falls strictly above some local
                // cutoffs and equals others, with many ties in both.
                262145 => u32::from(j % 256 < 64 || j % 199 == 0),
                _ => (j as u32).wrapping_mul(0x9e37_79b9) >> (t % 3 * 12),
            };
        }
        let cutoff = *live.to_vec().select_nth_unstable(n - 2048).1;
        let order = (0..256).flat_map(|lane| (lane..n).step_by(256));
        let picks = order
            .clone()
            .filter(|&j| live[j] > cutoff)
            .chain(order.filter(|&j| live[j] == cutoff));
        for (out, j) in expected[t * 2048..][..2048].iter_mut().zip(picks) {
            *out = j as u32;
        }
    }
    let seq = dev.upload(&lengths.map(|n| [0u64, 0, 1 << 32, (n - 1) as u64]))?;
    let rows = dev.upload(&(0..count as u32).map(|i| [i, 0]).collect::<Vec<_>>())?;
    let scores = dev.upload(&keys)?;
    let mut actual = vec![u32::MAX; expected.len()];
    let dst = dev.upload(&actual)?;
    let aux = dev.allocate(4 * count * SHARDS * 2048)?;
    let ptrs = [
        seq.addr(),
        rows.addr(),
        scores.addr(),
        dst.addr(),
        aux.addr(),
    ];
    // SAFETY: Each sequence has one row backed by STRIDE scores and
    // independent destination and temporary position arrays.
    unsafe { run_shards(dev, &ptrs, count, STRIDE)? };
    dev.sync()?;
    dst.read(0, &mut actual)?;
    for (t, n) in lengths.into_iter().enumerate() {
        let r = t * 2048..(t + 1) * 2048;
        ensure!(actual[r.clone()] == expected[r], "wrong shard order at {n}");
    }
    Ok(())
}

// Make the 2,048th key unique on each successive byte. Position zero
// has nonzero low bytes and must follow every higher key in the output.
fn check_cutoff(dev: &Device) -> Result<()> {
    const STRIDE: usize = 4112;
    let seq = dev.upload(&[0u64, 0, 4 << 32, 4096])?;
    let rows = dev.upload(&[[0u32, 0], [0, 1], [0, 2], [0, 3]])?;
    let mut keys = vec![u32::MAX; 4 * STRIDE];
    let cutoff = 0x8080_8080;
    for (i, row) in keys.as_chunks_mut::<STRIDE>().0.iter_mut().enumerate() {
        let step = 1 << (24 - 8 * i);
        row[0] = cutoff;
        row[1..2048].fill(cutoff + step);
        row[2048..4097 + i].fill(cutoff - step);
    }
    let scores = dev.upload(&keys)?;
    let mut result = vec![u32::MAX; 4 * 2048];
    let dst = dev.upload(&result)?;
    // SAFETY: Each causal row fits the padded stride and has a full
    // output slice. Cached selection reads no page data.
    unsafe {
        dev.run(
            "index_cached5",
            [4, 1, 1],
            1024,
            Launch::args(
                &[seq.addr(), rows.addr(), scores.addr(), dst.addr()],
                &[STRIDE as u32],
            ),
        )?;
    }
    dev.sync()?;
    dst.read(0, &mut result)?;
    let mut expected: Vec<u32> = (1..2048).collect();
    expected.sort_by_key(|j| j % 256);
    expected.push(0);
    for (i, row) in result.as_chunks::<2048>().0.iter().enumerate() {
        ensure!(row.as_slice() == expected, "wrong cutoff order at byte {i}");
    }
    Ok(())
}

// The zero padding used by the selector can itself tie the cutoff.
// Cover partial mask words, 2,047 strict winners and an all-equal
// row long enough for the prefix of ties to exceed 16 bits.
fn check_padded_ties(dev: &Device, name: &'static str, prev: usize, stride: usize) -> Result<()> {
    let lengths = [prev + 1, prev + 8537, stride - 1, stride];
    let mut keys = vec![u32::MAX; stride * lengths.len()];
    let mut expected = Vec::new();
    for (i, n) in lengths.into_iter().enumerate() {
        let live = &mut keys[i * stride..][..n];
        live.fill(0);
        if n == stride - 1 {
            for v in live.iter_mut().rev().step_by(17).take(2047) {
                *v = 1;
            }
        } else if n < stride {
            for v in live.iter_mut().rev().step_by(97) {
                *v = 1;
            }
        }
        // All ones beat the cutoff. Fill the remaining slots with
        // live zeros, preserving lane order within each group.
        let order = (0..256).flat_map(|lane| (lane..n).step_by(256));
        let picks = order
            .clone()
            .filter(|&j| live[j] == 1)
            .chain(order.filter(|&j| live[j] == 0));
        expected.extend(picks.take(2048).map(|j| j as u32));
    }
    let seq = dev.upload(&lengths.map(|n| [0u64, 0, 1 << 32, (n - 1) as u64]))?;
    let rows = dev.upload(&[[0u32, 0], [1, 0], [2, 0], [3, 0]])?;
    let scores = dev.upload(&keys)?;
    let mut actual = vec![u32::MAX; expected.len()];
    let dst = dev.upload(&actual)?;
    // SAFETY: Each row has a padded stride, a valid sequence and
    // an independent destination for exactly 2048 positions.
    unsafe {
        dev.run(
            name,
            [lengths.len() as u32, 1, 1],
            1024,
            Launch::args(
                &[seq.addr(), rows.addr(), scores.addr(), dst.addr()],
                &[stride as u32],
            ),
        )?;
    }
    dev.sync()?;
    dst.read(0, &mut actual)?;
    ensure!(actual == expected, "{name} wrong zero-cutoff order");
    Ok(())
}

// Mix a dense row, a pair crossing the sparse threshold and a
// long history. Shift the table bases so ignoring a lane is visible.
fn check_mixed(dev: &Device, pages: u64, index: u64, query: u64) -> Result<()> {
    let seq = dev.upload(&[
        [0u64, pages, 1 << 32, 17],
        [0, pages + 8, (2 << 32) + 1, 2047],
        [0, pages + 16, (3 << 32) + 3, 65534],
    ])?;
    let rows = dev.upload(&[[0u32, 0], [1, 0], [1, 1], [2, 0], [2, 1], [2, 2]])?;
    let gates = dev.upload(&[1.0f32, -0.5, 0.1, 1.5].repeat(6))?;
    let len = 65537usize;
    let out = dev.allocate(6 * len * 4)?;
    let mut reference = Vec::new();
    for (name, offset, keys, threads) in [
        ("index_scores", 0, 8, 256),
        ("index_decode", 0, 32, 128),
        ("index_decode", index, 32, 128),
    ] {
        let grid = len.div_ceil(keys) as u32;
        // SAFETY: all six rows address initialized shuffled pages
        // and have room for the longest lane, including the padding.
        unsafe {
            dev.stream.zero(out.addr(), out.size())?;
            dev.run(
                name,
                [grid, 6, 1],
                threads,
                Launch::args(
                    &[
                        seq.addr(),
                        rows.addr(),
                        query,
                        gates.addr(),
                        out.addr(),
                        0,
                        offset,
                    ],
                    &[0, grid, len as u32, 6],
                ),
            )?;
        }
        dev.sync()?;
        let mut result = vec![0u32; len * 6];
        out.read(0, &mut result)?;
        if reference.is_empty() {
            reference = result;
        } else {
            ensure!(reference == result, "mixed sequence score mismatch");
        }
    }
    Ok(())
}

// Use a query that selects one component with unit weight. Each fresh
// key then has a distinct FP32 score that rounds to the same FP16 value.
// The historical positions still read the shuffled page table.
fn check_current(dev: &Device) -> Result<()> {
    const HISTORY: usize = 2047;
    const ROWS: usize = 19;
    const N: usize = HISTORY + ROWS;
    const FIRST: usize = 3;
    let cache = kv::upload(
        dev,
        &vec![half::f16::from_f32(0.5).to_bits(); 9 * 256 * 640],
    )?;
    let table = dev.upload(
        &(0..9_u64)
            .map(|i| cache.addr() + (8 - i) * 256 * 640 * moeon_hip::KV_BYTES as u64)
            .collect::<Vec<_>>(),
    )?;
    let seq = dev.upload(&[
        0_u64,
        table.addr(),
        ((ROWS as u64) << 32) | FIRST as u64,
        HISTORY as u64,
    ])?;
    let rows = dev.upload(&(0..ROWS as u32).map(|t| [0, t]).collect::<Vec<_>>())?;
    let mut keys = vec![0_f32; (FIRST + ROWS) * 128];
    let mut queries = vec![0_f32; ROWS * 512];
    for t in 0..ROWS {
        keys[(FIRST + t) * 128] = 1. + (t + 1) as f32 / 131072.;
        queries[t * 512] = 1.;
    }
    let fresh = dev.upload(&keys)?;
    let q = dev.upload(&queries)?;
    let gate = dev.upload(&[[1_f32, 0., 0., 0.]; ROWS])?;
    let pq = dev.allocate(4 * ROWS * 512)?;
    let pk = dev.allocate(4 * N * 128)?;
    let current = dev.allocate(4 * ROWS * 128)?;
    let scores = dev.allocate(4 * ROWS * N)?;
    for kind in [
        "index_scores",
        "index_pair_keys",
        "index_packed",
        "index_packed_compact",
    ] {
        // SAFETY: N keys and ROWS queries, each backed by the arrays
        // above. The three leading fresh rows test the sequence offset.
        unsafe {
            dev.stream.zero(scores.addr(), scores.size())?;
            if kind.starts_with("index_packed") {
                dev.run(
                    if kind == "index_packed" {
                        "index_pack"
                    } else {
                        "index_pack_compact"
                    },
                    [N.div_ceil(8) as u32, 1, 1],
                    256,
                    Launch::args(
                        &[
                            seq.addr(),
                            q.addr(),
                            pq.addr(),
                            pk.addr(),
                            fresh.addr(),
                            current.addr(),
                        ],
                        &[0, ROWS as u32, N as u32],
                    ),
                )?;
                dev.run(
                    kind,
                    [N.div_ceil(48) as u32, ROWS.div_ceil(10) as u32, 1],
                    128,
                    Launch::args(
                        &[
                            pq.addr(),
                            pk.addr(),
                            gate.addr(),
                            scores.addr(),
                            current.addr(),
                        ],
                        &[HISTORY as u32, ROWS as u32, N as u32, HISTORY as u32],
                    ),
                )?;
            } else {
                let (width, height) = if kind == "index_scores" {
                    (8, 1)
                } else {
                    (16, 12)
                };
                let grid = N.div_ceil(width) as u32;
                dev.run(
                    kind,
                    [grid, ROWS.div_ceil(height) as u32, 1],
                    256,
                    Launch::args(
                        &[
                            seq.addr(),
                            rows.addr(),
                            q.addr(),
                            gate.addr(),
                            scores.addr(),
                            fresh.addr(),
                        ],
                        &[0, grid, N as u32, ROWS as u32],
                    ),
                )?;
            }
        }
        dev.sync()?;
        let mut got = vec![0_u32; ROWS * N];
        scores.read(0, &mut got)?;
        for (r, row) in got.as_chunks::<N>().0.iter().enumerate() {
            for (i, &word) in row.iter().enumerate() {
                let expected = if HISTORY + r < 2048 || i > HISTORY + r {
                    0
                } else {
                    let score = if i < HISTORY {
                        0.5
                    } else {
                        keys[(FIRST + i - HISTORY) * 128]
                    };
                    score.to_bits() | 0x80000000
                };
                ensure!(word == expected, "{kind} current key, row {r}, column {i}");
            }
        }
    }
    Ok(())
}
