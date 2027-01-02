//! Check short GDP, MQA, FFN, and vocabulary projections on real Q8 weights.
use anyhow::{Result, ensure};
use moeon_core::{
    gguf::{Kind, Weights},
    thermal::Monitor,
};
use moeon_hip::{Buffer, Device, Launch};
use std::time::Instant;

fn check_short(dev: &Device, w: &Weights, x: &Buffer, monitor: &mut Monitor) -> Result<()> {
    let matrix = |name, width, height| {
        dev.upload(w.checked(&format!("blk.3.{name}.weight"), Kind::Q8, &[width, height])?)
    };
    let q = matrix("attn_q", 3072, 4096)?;
    let k = matrix("attn_k", 3072, 256)?;
    let v = matrix("attn_v", 3072, 256)?;
    let idx = matrix("indexer.attn_k", 3072, 128)?;
    let proj = matrix("indexer.proj", 3072, 4)?;
    let up = matrix("ffn_up_shexp", 3072, 4096)?;
    let down = matrix("ffn_down_shexp", 4096, 3072)?;
    let keys = [
        ("mqa_proj1", "q8_r1_1", "duo1"),
        ("mqa_proj2", "q8_r1_2", "duo2"),
        ("mqa_proj3", "q8_r1_3", "duo3"),
        ("mqa_proj4", "q8_r1_4", "duo4"),
    ];
    for (i, (mqa, expand, reduce)) in keys.into_iter().enumerate() {
        let rows = i + 1;
        let words = rows * (4740 + 4096 + 3072);
        let reference = dev.allocate(4 * words)?;
        let actual = dev.allocate(4 * words)?;
        let at = |offset: usize| actual.addr() + (4 * rows * offset) as u64;
        monitor.pace(dev, true)?;
        ensure!(x.size() >= 4 * rows * 4096);
        // SAFETY: Each output has a disjoint region of rows * height
        // words. The same random input supplies both FFN widths.
        unsafe {
            dev.stream.zero(actual.addr(), actual.size())?;
            dev.run(
                mqa,
                [593, 1, 1],
                256,
                Launch::args(
                    &[
                        q.addr(),
                        x.addr(),
                        k.addr(),
                        v.addr(),
                        idx.addr(),
                        proj.addr(),
                        at(0),
                        at(4096),
                        at(4352),
                        at(4608),
                        at(4736),
                    ],
                    &[4, 0, 0, 0, rows as u32],
                ),
            )?;
            let mut offset = 0;
            for (matrix, width, height, activation) in [
                (&q, 3072, 4096, 0),
                (&k, 3072, 256, 0),
                (&v, 3072, 256, 0),
                (&idx, 3072, 128, 0),
                (&proj, 3072, 4, 0),
                (&up, 3072, 4096, 1),
                (&down, 4096, 3072, 0),
            ] {
                let shape = [width, height, height, activation, rows as u32];
                let args = |p| Launch::args(&[matrix.addr(), x.addr(), p], &shape);
                let dst = reference.addr() + (4 * rows * offset) as u64;
                dev.run("mat8", [height.div_ceil(8), rows as u32, 1], 256, args(dst))?;
                if activation != 0 {
                    dev.run(expand, [height / 8, 1, 1], 256, args(at(offset)))?;
                } else if width == 4096 {
                    dev.run(reduce, [height / 16, 1, 1], 256, args(at(offset)))?;
                }
                offset += height as usize;
            }
        }
        dev.sync()?;
        let mut a = vec![0u32; words];
        let mut b = a.clone();
        actual.read(0, &mut a)?;
        reference.read(0, &mut b)?;
        if let Some(pos) = a.iter().zip(b).position(|(&a, b)| a != b) {
            anyhow::bail!("short projections differ at word {pos}, {rows} rows");
        }
        println!("MQA and shared FFN match {words} words at {rows} rows");
    }
    check_shared(dev, &down, x, monitor)
}

// Each short batch must produce the normal down projection and copy
// exactly the descriptor words supplied by the CPU, including the tail.
fn check_shared(dev: &Device, down: &Buffer, x: &Buffer, monitor: &mut Monitor) -> Result<()> {
    const D: usize = 3072;
    const ROWS: usize = 8;
    const WORDS: usize = 90 * ROWS;
    const KEYS: [&str; ROWS] = [
        "shared_down1",
        "shared_down2",
        "shared_down3",
        "shared_down4",
        "shared_down5",
        "shared_down6",
        "shared_down7",
        "shared_down8",
    ];
    ensure!(down.size() >= 4096 * D / 32 * 34 && x.size() >= 4 * 4096 * ROWS);
    let source = dev.mapped(4 * WORDS)?;
    let table = std::array::from_fn::<_, WORDS, _>(|i| 0x8765_1000u32 + i as u32);
    // SAFETY: this mapping holds the full table and has no GPU readers yet.
    unsafe {
        std::ptr::copy_nonoverlapping(table.as_ptr().cast::<u8>(), source.cpu(), 4 * WORDS);
    }
    let reference = dev.allocate(4 * ROWS * D)?;
    let actual = dev.allocate(4 * ROWS * D)?;
    let upload = dev.allocate(4 * (WORDS + 2))?;
    for (i, key) in KEYS.into_iter().enumerate() {
        monitor.pace(dev, false)?;
        let rows = i + 1;
        let words = 90 * rows;
        let mut copied = [u32::MAX; WORDS + 2];
        upload.write(0, &copied)?;
        // SAFETY: both kernels consume the same whole rows. Only the
        // fused dispatch gets the mapping and the guarded upload buffer.
        unsafe {
            dev.run(
                "mat8",
                [(D / 8) as u32, rows as u32, 1],
                256,
                Launch::args(
                    &[down.addr(), x.addr(), reference.addr()],
                    &[4096, D as u32, D as u32, 0, rows as u32],
                ),
            )?;
            dev.run(
                key,
                [(D / 16 + words.div_ceil(256)) as u32, 1, 1],
                256,
                Launch::args(
                    &[
                        down.addr(),
                        x.addr(),
                        actual.addr(),
                        source.addr(),
                        upload.addr() + 4,
                    ],
                    &[4096, D as u32, D as u32, 0, rows as u32, words as u32],
                ),
            )?;
        }
        dev.sync()?;
        upload.read(0, &mut copied)?;
        ensure!(
            copied[1..=words] == table[..words]
                && copied[0] == u32::MAX
                && copied[words + 1..].iter().all(|&v| v == u32::MAX),
            "{key} descriptor copy differs"
        );
        let mut want = vec![0u32; D * rows];
        let mut got = want.clone();
        reference.read(0, &mut want)?;
        actual.read(0, &mut got)?;
        ensure!(want == got, "{key} projection differs");
    }
    println!("Shared down projections and descriptor copies matched for 1 to 8 rows");
    Ok(())
}

// Check each possible tail of the eight-token tile, including the
// pitch between GDP outputs and the unused last rows of the allocation.
fn check_quad(dev: &Device, w: &Weights, x: &Buffer, monitor: &mut Monitor) -> Result<()> {
    for (name, width, height, stride, act) in [
        ("blk.0.attn_k.weight", 3072usize, 9216usize, 16896usize, 0),
        ("blk.3.ffn_up_shexp.weight", 3072, 4096, 4096, 1),
        ("blk.3.ffn_down_shexp.weight", 4096, 3072, 3072, 0),
        ("blk.3.ffn_latent_up.weight", 768, 3072, 3072, 0),
    ] {
        let matrix = dev.upload(w.checked(name, Kind::Q8, &[width, height])?)?;
        ensure!(x.size() >= 4 * 95 * width);
        let reference = dev.allocate(4 * 96 * stride)?;
        let actual = dev.allocate(reference.size())?;
        for rows in (9usize..=16).chain([17, 63, 64, 95]) {
            monitor.pace(dev, true)?;
            let shape = [width as u32, height as u32, stride as u32, act, rows as u32];
            let args = |dst| Launch::args(&[matrix.addr(), x.addr(), dst], &shape);
            // SAFETY: Each output has room for all rows, including the
            // last padded tile. The input has at least rows * width floats.
            unsafe {
                dev.stream.zero(reference.addr(), reference.size())?;
                dev.stream.zero(actual.addr(), actual.size())?;
                dev.run(
                    "mat8",
                    [(height / 8) as u32, rows as u32, 1],
                    256,
                    args(reference.addr()),
                )?;
                dev.run(
                    "quad8",
                    [(height / 32) as u32, rows.div_ceil(8) as u32, 1],
                    256,
                    args(actual.addr()),
                )?;
            }
            dev.sync()?;
            let mut a = vec![0u32; rows.next_multiple_of(8) * stride];
            let mut b = a.clone();
            actual.read(0, &mut a)?;
            reference.read(0, &mut b)?;
            if let Some(pos) = a.iter().zip(b).position(|(&a, b)| a != b) {
                anyhow::bail!("quad8 differs from mat8 for {name} at word {pos}, {rows} rows");
            }
        }
        println!("quad8 matches mat8 for {name} including tails");
    }
    Ok(())
}

// Compare the staged kernels against the four-input kernel that reads
// activations directly.
fn check_head(dev: &Device, w: &Weights, x: &Buffer, monitor: &mut Monitor) -> Result<()> {
    const VOCAB: usize = 262144;
    let weights = dev.upload(w.checked("output.weight", Kind::Q8, &[3072, VOCAB])?)?;
    let logits = dev.allocate(4 * VOCAB * 4)?;
    ensure!(x.size() >= 4 * 3072 * 4);
    let mut reference = vec![0_u32; 4 * VOCAB];
    let mut actual = vec![0_u32; 3 * VOCAB];
    let blank = vec![f32::NAN; 4 * VOCAB];
    // SAFETY: head_pack reorders each checked Q8 row in place. Four
    // complete rows of input and output are available for every launch.
    unsafe {
        dev.run(
            "head_pack",
            [VOCAB as u32, 1, 1],
            256,
            Launch::args(&[weights.addr()], &[]),
        )?;
    }
    for (name, n, rows) in [
        ("head4", 4, 16),
        ("head1", 1, 8),
        ("head2", 2, 8),
        ("head3", 3, 8),
    ] {
        monitor.pace(dev, true)?;
        logits.write(0, &blank[..n * VOCAB])?;
        // SAFETY: head4 writes 16 rows per group, the narrow kernels
        // write eight. The checked buffers cover all n inputs.
        unsafe {
            dev.run(
                name,
                [(VOCAB / rows) as u32, 1, 1],
                256,
                Launch::args(
                    &[weights.addr(), x.addr(), logits.addr()],
                    &[3072, VOCAB as u32, VOCAB as u32, 0, n as u32],
                ),
            )?;
        }
        dev.sync()?;
        if n == 4 {
            logits.read(0, &mut reference)?;
            ensure!(
                reference
                    .iter()
                    .all(|&bits| f32::from_bits(bits).is_finite())
            );
        } else {
            logits.read(0, &mut actual[..n * VOCAB])?;
            ensure!(
                actual[..n * VOCAB] == reference[..n * VOCAB],
                "{name} differs from head4"
            );
        }
    }
    println!("Narrow vocabulary projections matched");
    Ok(())
}

// Tiles share addresses, even across a partial last workgroup. Check the
// expanded buffer including moved weights, group metadata and both guards.
fn check_tiles(dev: &Device) -> Result<()> {
    for (singles, sizes) in [
        (0, &[6u32][..]),
        (13, &[16, 32, 63, 64][..]),
        (48, &[6, 32, 64, 7, 64, 11, 45][..]),
    ] {
        let single_words = (0..6 * singles)
            .map(|i| 0x8765_0000 + i)
            .collect::<Vec<_>>();
        let mut packed = single_words.clone();
        let mut expected = single_words;
        let mut pairs = Vec::new();
        let mut ranks = Vec::new();
        for (i, &n) in sizes.iter().enumerate() {
            let pair = [i as u32, 0xc0de_0000, i as u32 + 10, 0xdead_0000];
            packed.extend([singles + ranks.len() as u32, n]);
            pairs.extend(pair);
            for _ in 0..n {
                let rank = 40959 - (ranks.len() as u32 * 37);
                ranks.push(rank);
                expected.extend(pair);
                expected.extend([rank / 10, rank]);
            }
        }
        packed.extend((0..40960).map(|i| i ^ 0x0123_4567));
        expected.extend_from_slice(&packed[6 * singles as usize..]);
        let words = packed.len() as u32;
        packed.extend(pairs);
        packed.extend(&ranks);
        let source = dev.mapped(packed.len() * 4)?;
        let mut actual = vec![u32::MAX; expected.len() + 4];
        let dest = dev.upload(&actual)?;
        let tiles = sizes.len() as u32;
        // SAFETY: the complete mapping and expanded buffer are live until
        // sync. The two guard words at the front keep 64-bit alignment.
        unsafe {
            std::ptr::copy_nonoverlapping(
                packed.as_ptr().cast::<u8>(),
                source.cpu(),
                packed.len() * 4,
            );
            dev.run(
                "transfer_tiles",
                [words.div_ceil(256) + tiles.div_ceil(4), 1, 1],
                256,
                Launch::args(
                    &[source.addr(), dest.addr() + 8],
                    &[singles, tiles, ranks.len() as u32, words],
                ),
            )?;
        }
        dev.sync()?;
        dest.read(0, &mut actual)?;
        let end = expected.len() + 2;
        ensure!(
            actual[..2] == [u32::MAX; 2]
                && actual[end..] == [u32::MAX; 2]
                && actual[2..end] == expected,
            "{tiles} tile descriptors differ"
        );
    }
    Ok(())
}

fn main() -> Result<()> {
    let w = Weights::open(std::env::var("MOEON_MODEL")?.as_ref())?;
    let dev = Device::open()?;
    let mut monitor = Monitor::new(&dev.info.pci)?;
    check_tiles(&dev)?;
    let mut rng = 8571u32;
    const K: usize = 3072;
    const OUT: usize = 18528;
    let dims = [3072, 9216, 4608, 24, 72, 1536];
    let mut matrices = vec![];
    let mut args = vec![];
    for (name, n) in [
        "attn_q",
        "attn_k",
        "attn_v",
        "ssm_alpha",
        "ssm_beta",
        "attn_gate",
    ]
    .into_iter()
    .zip(dims)
    {
        let size = n * K / 32 * 34;
        let matrix = dev.upload(&w.data(&format!("blk.0.{name}.weight"))?[..size])?;
        args.push(matrix.addr());
        matrices.push(matrix);
    }
    let x = dev.upload(
        &(0..95 * 4096)
            .map(|_| {
                rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
                (rng as i32 as f32) * 8e-10
            })
            .collect::<Vec<_>>(),
    )?;
    check_short(&dev, &w, &x, &mut monitor)?;
    check_head(&dev, &w, &x, &mut monitor)?;
    check_quad(&dev, &w, &x, &mut monitor)?;
    let y = dev.allocate(16 * OUT * 4)?;
    args.push(x.addr());
    for rows in 1usize..=16 {
        args.truncate(7);
        for at in [0, 16896, 16920, 16992] {
            args.push(y.addr() + (rows * at * 4) as u64);
        }
        let mut reference = vec![0f32; OUT * rows];
        let mut observed = vec![0f32; OUT * rows];
        let key = ["gdp1", "gdp2", "gdp3", "gdp4", "gdp5", "gdp6", "gdp8"][(rows - 1).min(6)];
        let outputs = match rows {
            1..=3 => 8,
            4..=6 => 16,
            _ => 32,
        };
        let keys = ["mat8", key];
        let run = |id: usize| -> Result<()> {
            let key = keys[id];
            if id == 0 {
                for (i, n) in dims.into_iter().enumerate() {
                    let (p, stride) = if i < 3 {
                        (args[7] + 4 * [0, 3072, 12288][i], 16896)
                    } else {
                        (args[i + 5], n)
                    };
                    unsafe {
                        dev.run(
                            key,
                            [(n / 8) as u32, rows as u32, 1],
                            256,
                            Launch::args(
                                &[matrices[i].addr(), x.addr(), p],
                                &[K as u32, n as u32, stride as u32, 0, rows as u32],
                            ),
                        )?;
                    }
                }
            } else {
                unsafe {
                    dev.run(
                        key,
                        [(OUT / outputs) as u32, rows.div_ceil(8) as u32, 1],
                        256,
                        Launch::args(&args, &[0, 0, 0, 0, rows as u32]),
                    )?;
                }
            }
            Ok(())
        };
        for (i, label) in keys.iter().enumerate() {
            monitor.pace(&dev, true)?;
            unsafe {
                dev.stream.zero(y.addr(), y.size())?;
            }
            run(i)?;
            dev.sync()?;
            y.read(0, &mut observed)?;
            if i == 0 {
                reference.copy_from_slice(&observed);
            }
            let errors = reference
                .iter()
                .zip(&observed)
                .filter(|(a, b)| !a.is_finite() || a.to_bits() != b.to_bits())
                .count();
            ensure!(errors == 0, "{label} had {errors} errors at {rows} rows");
        }
        let mut sums = vec![vec![]; keys.len()];
        for r in 0..9 {
            for j in 0..keys.len() {
                let i = (j + r) % keys.len();
                monitor.pace(&dev, true)?;
                let start = Instant::now();
                for _ in 0..3 {
                    run(i)?;
                }
                dev.sync()?;
                sums[i].push(start.elapsed().as_nanos() / 3);
            }
        }
        let us = sums
            .iter_mut()
            .map(|t| {
                t.sort_unstable();
                t[t.len() / 2] as f64 / 1000.
            })
            .collect::<Vec<_>>();
        println!("{rows} {keys:?} µs {us:?}");
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    Ok(())
}
