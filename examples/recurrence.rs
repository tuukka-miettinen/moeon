//! Compare the filter, outputs, final state and an interior checkpoint
//! of the gated delta recurrence. Fixed inputs allow a bit-for-bit comparison.
use anyhow::{Result, ensure};
use moeon_core::thermal::Monitor;
use moeon_hip::{Device, Launch};
use std::time::Instant;

fn main() -> Result<()> {
    const ROWS: usize = 4096;
    const V: usize = 1536;
    const STATE: usize = V * 128;
    let d = Device::open()?;
    let mut monitor = Monitor::new(&d.info.pci)?;
    let mut rng = 777u32;
    let mut sample = |n: usize, base: f32, range: f32| -> Result<_> {
        let v = (0..n)
            .map(|_| {
                rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
                (rng as i32 as f32 * (1. / 2147483648.)) * range + base
            })
            .collect::<Vec<_>>();
        d.upload(&v)
    };
    let qkv = sample(ROWS * 16896, 0., 0.11)?;
    let alpha = sample(ROWS * 24, 0.87, 0.12)?;
    let beta = sample(ROWS * 72, 0.5, 0.45)?;
    let gate = sample(ROWS * V, 0., 3.)?;
    let initial = sample(STATE, 0., 0.2)?;
    let norm = sample(V, 1., 0.2)?;
    // The first conversation started before this stripe. The next ones
    // exercise one- and two-token tails and resetting history mid-stripe.
    {
        const CHANNELS: usize = 16896;
        const MEMORY: usize = STATE + 3 * CHANNELS;
        let coeff = sample(CHANNELS * 4, 0., 0.8)?;
        let lengths = [7usize, 1, 2, 13];
        let history = sample(MEMORY * lengths.len(), 0., 0.15)?;
        let mut rows = vec![];
        let mut seq = vec![];
        for (i, n) in lengths.into_iter().enumerate() {
            let offset = if i == 0 { 103u32 } else { 0 };
            seq.push([
                history.addr() + (i * MEMORY * 4) as u64,
                0,
                ((u64::from(offset) + n as u64) << 32)
                    | (103 + rows.len() - offset as usize) as u64,
                0,
            ]);
            rows.extend((0..n).map(|t| [i as u32, offset + t as u32]));
        }
        let n = rows.len();
        let rows = d.upload(&rows)?;
        let seq = d.upload(&seq)?;
        let out = d.allocate(n * CHANNELS * 4)?;
        let mut reference = vec![0f32; n * CHANNELS];
        let mut observed = reference.clone();
        let args = [
            seq.addr(),
            rows.addr(),
            qkv.addr(),
            coeff.addr(),
            out.addr(),
        ];
        monitor.pace(&d, true)?;
        // SAFETY: layer zero has a complete history for each sequence.
        // All three grids cover full rows within the allocated buffers.
        unsafe {
            d.run(
                "causal_filter",
                [66, n as u32, 1],
                256,
                Launch::args(&args, &[0]),
            )?;
            d.run(
                "norm_keys",
                [12, n as u32, 1],
                256,
                Launch::args(&[out.addr()], &[]),
            )?;
            d.sync()?;
            out.read(0, &mut reference)?;
            d.stream.zero(out.addr(), out.size())?;
            d.run(
                "filter_norm",
                [33, n as u32, 1],
                128,
                Launch::args(&args, &[0]),
            )?;
        }
        d.sync()?;
        out.read(0, &mut observed)?;
        ensure!(
            reference
                .iter()
                .zip(&observed)
                .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()),
            "packed filter mismatch"
        );
        println!("{} packed filter values matched", observed.len());

        // The layout for long prompts groups Q, K and V by head. Compare
        // all outputs and state words with the unmodified row layout.
        let ordered = d.allocate(out.size())?;
        let rates = d.allocate(n * 96 * 4)?;
        let saved = d.allocate(history.size())?;
        let result = d.allocate(n * V * 4)?;
        let mut row_major = vec![0u32; history.size() / 4 + n * V];
        let mut by_head = row_major.clone();
        let dims = [0, 103, n as u32];
        monitor.pace(&d, true)?;
        // SAFETY: the two runs use independent copies of the initial
        // states and overwrite exactly n rows. No undo record is requested.
        unsafe {
            d.stream
                .copy(saved.addr(), history.addr(), history.size())?;
            d.run(
                "filter_heads",
                [33, n as u32, 1],
                128,
                Launch::args(
                    &[
                        seq.addr(),
                        rows.addr(),
                        qkv.addr(),
                        coeff.addr(),
                        ordered.addr(),
                        alpha.addr(),
                        beta.addr(),
                        rates.addr(),
                    ],
                    &dims,
                ),
            )?;
        }
        let offset = n * V;
        for (key, matrix, words) in [
            ("delta_long", out.addr(), &mut row_major),
            ("delta_heads", ordered.addr(), &mut by_head),
        ] {
            // SAFETY: each descriptor references one live history buffer.
            // Matrix, gate and result hold the whole stripe, including tails.
            unsafe {
                d.stream.copy(history.addr(), saved.addr(), saved.size())?;
                d.stream.zero(result.addr(), result.size())?;
                d.run(
                    key,
                    [96, lengths.len() as u32, 1],
                    256,
                    Launch::args(
                        &[
                            seq.addr(),
                            matrix,
                            alpha.addr(),
                            beta.addr(),
                            gate.addr(),
                            result.addr(),
                            0,
                            rates.addr(),
                        ],
                        &dims,
                    ),
                )?;
            }
            d.sync()?;
            result.read(0, &mut words[..offset])?;
            history.read(0, &mut words[offset..])?;
        }
        ensure!(
            row_major == by_head,
            "head-ordered recurrence differs on a shared stripe"
        );
        println!("{} recurrence and history words matched", row_major.len());
    }
    let out = d.allocate(4 * ROWS * V)?;
    let state = d.allocate(4 * STATE)?;
    let saved = d.allocate(4 * STATE)?;
    const NAMES: &[&str] = &["delta_state", "delta_pair", "delta_short", "delta_long"];
    const ROWS_PER_WAVE: [u32; NAMES.len()] = [1, 1, 2, 2];
    for (n, off, cut) in [
        (1usize, 0, 0),
        (2, 1, 0),
        (3, 2, 1),
        (4, 3, 3),
        (5, 1, 2),
        (7, 0, 4),
        (8, 0, 6),
        (32, 4, 3),
        (127, 3, 0),
        (128, 7, 26),
        (512, 0, 0),
        (1024, 23, 495),
        (1536, 0, 0),
        (2048, 0, 1287),
        (4095, 1, 0),
        (4096, 0, 4003),
    ] {
        let descriptor = [
            state.addr(),
            0,
            (n as u64) << 32 | off as u64,
            if cut == 0 {
                0
            } else {
                (1u64 << 48) | ((cut as u64) << 32)
            },
        ];
        let seq = d.upload(&descriptor)?;
        // SAFETY: all buffers cover the full range including the offset.
        // We always use layer zero and at most one checkpoint in slot zero.
        let launch = |i: usize| unsafe {
            d.run(
                NAMES[i],
                [V as u32 / (8 * ROWS_PER_WAVE[i]), 1, 1],
                256,
                Launch::args(
                    &[
                        seq.addr(),
                        qkv.addr(),
                        alpha.addr(),
                        beta.addr(),
                        gate.addr(),
                        out.addr(),
                        saved.addr(),
                    ],
                    &[0],
                ),
            )?;
            let offset = (off * V * 4) as u64;
            let normalize = if NAMES[i] == "delta_long" {
                "norm_gated_values"
            } else {
                "norm_values"
            };
            d.run(
                normalize,
                [3, n as u32, 1],
                256,
                Launch::args(
                    &[out.addr() + offset, norm.addr(), gate.addr() + offset],
                    &[],
                ),
            )
        };
        let count = n * V;
        let mut result = vec![0f32; count + 2 * STATE];
        let mut reference = result.clone();
        for (i, key) in NAMES.iter().enumerate() {
            monitor.pace(&d, true)?;
            unsafe {
                d.stream.copy(state.addr(), initial.addr(), state.size())?;
                d.stream.zero(saved.addr(), saved.size())?;
                d.stream.zero(out.addr(), out.size())?;
            }
            launch(i)?;
            d.sync()?;
            out.read(off * V * 4, &mut result[..count])?;
            state.read(0, &mut result[count..count + STATE])?;
            saved.read(0, &mut result[count + STATE..])?;
            if i == 0 {
                reference.copy_from_slice(&result);
            }
            if let Some(where_) = result
                .iter()
                .zip(&reference)
                .position(|(a, b)| !a.is_finite() || a.to_bits() != b.to_bits())
            {
                anyhow::bail!("mismatch at {where_} on {key} with {n} inputs");
            }
        }
        let mut times = vec![vec![]; NAMES.len()];
        for round in 0..15 {
            for j in 0..NAMES.len() {
                let i = (round + j) % NAMES.len();
                monitor.pace(&d, true)?;
                let begin = Instant::now();
                let repeats = (512 / n).clamp(1, 8);
                for _ in 0..repeats {
                    launch(i)?;
                }
                d.sync()?;
                times[i].push(begin.elapsed().as_nanos() / repeats as u128);
            }
        }
        let us = times
            .iter_mut()
            .map(|t| {
                t.sort_unstable();
                t[t.len() / 2] as f64 / 1000.
            })
            .collect::<Vec<_>>();
        ensure!(us.iter().all(|&v| v > 0.));
        println!("{n} rows, cut {cut}, µs {us:?} {NAMES:?}");
    }
    Ok(())
}
