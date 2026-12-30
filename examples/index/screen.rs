//! Exercise the long-prompt filter against the ordinary FP32 scorer.
//! Use the same shuffled page table as the full index tests.
use anyhow::{Result, ensure};
use moeon_core::thermal::Monitor;
use moeon_hip::{Buffer, Device, Launch};

pub(super) fn check(
    dev: &Device,
    monitor: &mut Monitor,
    table: &Buffer,
    queries: &Buffer,
) -> Result<()> {
    if moeon_hip::FP32 {
        return Ok(());
    }
    for transposed in [false, true] {
        check_layout(dev, monitor, table, queries, transposed)?;
    }
    Ok(())
}

fn check_layout(
    dev: &Device,
    monitor: &mut Monitor,
    table: &Buffer,
    queries: &Buffer,
    transposed: bool,
) -> Result<()> {
    const GRID: usize = 160;
    const CHUNK: usize = 32768;
    for (n, time, first, gate) in [
        (32usize, 262147usize, 0usize, [1.0_f32, -0.2, 0.5, -0.1]),
        (16, 1048576, 32, [1.0; 4]),
        (15, 786431, 16, [-0.5, 0.125, 0.75, 0.5]),
        (9, 524289, 16, [0.; 4]),
        (3, 196603, 0, [0., -65537., 0., 1.]),
        (1, 1048573, 32, [1.0, 0., 0., 0.]),
        // Deliberately keep too few candidates for certification.
        (4, 261877, 0, [0.25, 0.25, 0.25, 0.25]),
    ] {
        monitor.pace(dev, true)?;
        let total = first + n;
        let history = time - total;
        let padded = total.next_multiple_of(16);
        let width = time.next_multiple_of(CHUNK);
        // A nonzero start puts fresh keys after an unrelated request.
        // Include both successful certification and mandatory retries.
        let begin = if matches!(n, 32 | 9 | 4 | 3) { 41 } else { 0 };
        let lane = usize::from(begin != 0);
        let mut descriptors = vec![[0, table.addr(), (begin as u64) << 32, 0]; lane];
        descriptors.push([
            0,
            table.addr(),
            (total as u64) << 32 | begin as u64,
            history as u64,
        ]);
        let seq = dev.upload(&descriptors)?;
        let rows = dev.upload(
            &(0..total as u32)
                .map(|t| [lane as u32, t])
                .collect::<Vec<_>>(),
        )?;
        let gates = dev.upload(&vec![gate; total])?;
        // Fresh index values are read before the cache cast. A few differ
        // only in the low bits. Include very small and very large values.
        let mut keys = vec![0_f32; 128 * (begin + total)];
        for (i, row) in keys[begin * 128..]
            .as_chunks_mut::<128>()
            .0
            .iter_mut()
            .enumerate()
        {
            row[0] = 1. + (i + 1) as f32 / 131072.;
            row[12] = f32::MIN_POSITIVE;
            row[27] = if i % 3 == 0 { 65504. } else { -2. };
        }
        let fresh = dev.upload(&keys)?;
        let original = dev.allocate(4 * n * time)?;
        let expected = dev.allocate(4 * n * 2048)?;
        let target = dev.allocate(4 * total * 2048)?;
        let status = dev.allocate(4 * (1 + 3 * n))?;
        let q = dev.allocate(512 * padded)?;
        let k = dev.allocate(128 * width)?;
        let u = dev.allocate(16 * width)?;
        let v = dev.allocate(96 * padded)?;
        let stripe = 4096 + width / 32 + width / 128 + 2 * CHUNK;
        let scratch = dev.allocate(4 * (n * stripe).max(8 * time))?;
        let quads = transposed
            .then(|| dev.allocate(256 * history))
            .transpose()?;
        let ptrs = [
            seq.addr(),
            queries.addr(),
            gates.addr(),
            fresh.addr(),
            k.addr(),
            q.addr(),
            u.addr(),
            v.addr(),
            scratch.addr(),
            target.addr(),
            status.addr(),
            rows.addr(),
        ];
        // A second table in the upper half has compact copies for
        // alternating historical pages. Include direct and compact
        // lookups on both the accepting and retry paths.
        let offset = if time.is_multiple_of(2) {
            0
        } else {
            table.size() / 2
        };
        let keep = if n == 4 { 256 } else { 14336 };
        let dims = [
            0, time, total, history, first, n, width, keep, 0, offset, GRID,
        ]
        .map(|x| x as u32);
        let mut key_ptrs = ptrs;
        key_ptrs[0] += (size_of::<[u64; 4]>() * lane) as u64;
        let (quantize, rescore) = if let Some(keys) = &quads {
            key_ptrs[11] = keys.addr();
            ("index_quant_quads", "index_rescore_quads")
        } else {
            ("index_quant_keys", "index_rescore")
        };
        let launch = |name: &'static str, x: usize, y: usize, threads: u32, skip: usize| {
            let mut args = dims;
            args[8] = skip as u32;
            let inputs = if name == quantize || name == rescore {
                &key_ptrs
            } else {
                &ptrs
            };
            // SAFETY: padded inputs have complete 16-position tiles. The
            // score arena holds n candidate lists or eight full retry rows.
            unsafe {
                dev.run(
                    name,
                    [x as u32, y as u32, 1],
                    threads,
                    Launch::args(inputs, &args),
                )
            }
        };
        // SAFETY: The reference receives the same query slice and
        // causal offsets. Each of its n rows holds time scores.
        unsafe {
            let row = rows.addr() + (8 * first) as u64;
            dev.run(
                "index_scores",
                [1024, n as u32, 1],
                256,
                Launch::args(
                    &[
                        seq.addr(),
                        row,
                        queries.addr() + (512 * 4 * first) as u64,
                        gates.addr() + (4 * 4 * first) as u64,
                        original.addr(),
                        fresh.addr(),
                    ],
                    &[0, 1024, time as u32, n as u32],
                ),
            )?;
            dev.run(
                "index_bank32",
                [n as u32, 1, 1],
                256,
                Launch::args(
                    &[seq.addr(), row, original.addr(), expected.addr()],
                    &[time as u32],
                ),
            )?;
            dev.stream.zero(target.addr(), target.size())?;
        }
        launch("index_reset", 1, 1, 32, 0)?;
        launch("index_quant_queries", padded / 2, 1, 256, 0)?;
        launch("index_query_norms", total.div_ceil(256), 1, 256, 0)?;
        launch(quantize, width / 8, 1, 256, 0)?;
        launch("index_probe", 128, n.div_ceil(16), 128, 0)?;
        launch("index_sample", n, 1, 1024, 0)?;
        launch("index_bounds", width / 64, n.div_ceil(16), 128, 0)?;
        dev.sync()?;
        let mut flags = vec![0u32; 1 + 3 * n];
        status.read(0, &mut flags)?;
        ensure!((flags[0] != 0) == gate.iter().any(|g| g.abs() > 65536.));
        let mut mask = vec![0u32; width / 32];
        let mut scores = vec![0u32; width];
        // Inspect every decision, including omitted positions that
        // would not affect the top 2048 on this particular input.
        for t in 0..n {
            let live = history + first + t + 1;
            scratch.read(n * 8192 * 2 + t * width / 8, &mut mask)?;
            original.read(t * time * 4, &mut scores[..live])?;
            let limit = flags[1 + 3 * t];
            for (j, &score) in scores.iter().enumerate() {
                let b = j / 8192;
                let bits = mask[(b / 4 * 256 + j % 256) * 4 + b % 4];
                let kept = (bits >> (j / 256 % 32)) & 1 != 0;
                if j >= live {
                    ensure!(!kept, "non-causal key {j} survived in row {t}");
                } else if !kept {
                    ensure!(
                        flags[0] == 0 && score < limit,
                        "uncertified omission {j} in row {t} of {n}x{time}"
                    );
                }
            }
        }
        monitor.pace(dev, true)?;
        launch("index_prefix", n, 1, 1024, 0)?;
        launch("index_collect", width / CHUNK, n, 256, 0)?;
        launch(rescore, GRID, n, 128, 0)?;
        launch("index_certify", n, 1, 1024, 0)?;
        for skip in (0..n).step_by(8) {
            let retry = (n - skip).min(8);
            launch("index_retry_scores", GRID, retry, 256, skip)?;
            launch("index_retry_choose", retry, 1, 256, skip)?;
        }
        dev.sync()?;
        status.read(0, &mut flags)?;
        let rows = flags[1..].as_chunks::<3>().0;
        let certified = rows.iter().filter(|r| r[2] == 1).count();
        if n == 4 {
            ensure!(rows.iter().any(|r| r[1] < 2048 && r[2] == 0));
        }
        if gate == [0.; 4] || flags[0] != 0 {
            ensure!(certified == 0)
        }
        if time == 262147 {
            ensure!(certified > 0)
        }
        let mut exact = vec![0u32; n * 2048];
        let mut got = vec![0u32; n * 2048];
        expected.read(0, &mut exact)?;
        target.read(4 * first * 2048, &mut got)?;
        ensure!(got == exact, "ordered positions differ at {n}x{time}");
        println!(
            "{n}x{time} ordered positions match (transposed={transposed}, start={begin}), {certified} rows certified"
        );
    }
    Ok(())
}
