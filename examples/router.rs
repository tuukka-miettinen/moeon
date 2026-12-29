//! Measure the unquantized 512-expert router on real weights.
use anyhow::{Result, ensure};
use moeon_core::{
    gguf::{Kind, Weights},
    thermal::Monitor,
};
use moeon_hip::{Device, Launch};
fn main() -> Result<()> {
    let w = Weights::open(std::env::var("MOEON_MODEL")?.as_ref())?;
    let d = Device::open()?;
    let mut mon = Monitor::new(&d.info.pci)?;
    let (a, b) = (d.timestamp()?, d.timestamp()?);
    let mut seed = 1234567u32;
    let bytes = w.checked("blk.3.ffn_gate_inp.weight", Kind::F32, &[3072, 512])?;
    let weight = d.upload(bytes)?;
    let halves: Vec<_> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| u16::from_le_bytes([b[2], b[3]]))
        .collect();
    let bf16 = d.upload(&halves)?;
    let lossless = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .all(|b| b[0] == 0 && b[1] == 0);
    for m in [
        1usize, 2, 3, 4, 8, 11, 12, 13, 16, 17, 64, 128, 255, 256, 257, 263, 264, 265, 271, 1058,
        2048, 4095, 4096, 4097, 16360,
    ] {
        let x = (0..m * 3072)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed as i32 as f32) * 4.656613e-10
            })
            .collect::<Vec<_>>();
        let input = d.upload(&x)?;
        let dest = d.allocate(m * 512 * 4)?;
        let packed = d.allocate((512 + m.next_multiple_of(4)) * 3072 * 4)?;
        let mut reference = vec![0f32; 512 * m];
        let mut res = vec![0f32; 512 * m];
        let mut report = vec![];
        for (name, r, t) in [
            ("mat32", 1usize, 1usize),
            ("gate8", 1, 8),
            ("gate4x4", 4, 4),
            ("gate8x12", 8, 12),
            ("gate_bf16_lds", 4, 32),
        ] {
            if name == "gate_bf16_lds" && !lossless {
                continue;
            }
            let dims = if name == "mat32" {
                [3072, 512, 512, 0]
            } else {
                [m as u32, 0, 0, 0]
            };
            // SAFETY: the two packed matrices cover complete groups of
            // four rows, including a zero-padded final activation group.
            // Include both packs in the measured time.
            let run = || unsafe {
                let (w, x) = if name == "gate8x12" {
                    let w = packed.addr();
                    let x = w + 512 * 3072 * 4;
                    d.run(
                        "pack_gate",
                        [12, 128 + m.div_ceil(4) as u32, 1],
                        256,
                        Launch::args(&[weight.addr(), input.addr(), w, x], &[m as u32]),
                    )?;
                    (w, x)
                } else if name == "gate_bf16_lds" {
                    (bf16.addr(), input.addr())
                } else {
                    (weight.addr(), input.addr())
                };
                d.run(
                    name,
                    [(64 / r) as u32, m.div_ceil(t) as u32, 1],
                    256,
                    Launch::args(&[w, x, dest.addr()], &dims),
                )
            };
            mon.pace(&d, true)?;
            unsafe {
                d.stream.zero(dest.addr(), dest.size())?;
            }
            run()?;
            d.sync()?;
            dest.read(0, &mut res)?;
            if name == "mat32" {
                reference.copy_from_slice(&res);
            }
            let wrong = res
                .iter()
                .zip(&reference)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            ensure!(wrong == 0, "{name} mismatched {wrong} values on {m} rows");
            let mut times = vec![];
            let repeats = (512 / m).clamp(1, 20);
            for _ in 0..7 {
                mon.pace(&d, true)?;
                a.record(&d.stream)?;
                for _ in 0..repeats {
                    run()?;
                }
                b.record(&d.stream)?;
                d.sync()?;
                times.push(b.micros_since(&a)? / repeats as f32);
            }
            times.sort_by(|x, y| x.total_cmp(y));
            report.push(format!("{name}={:.1}", times[3]));
        }
        println!("{m} rows µs {}", report.join(" "));
    }
    Ok(())
}
